/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "runtime/forward_request.h"
#include "runtime/model_input.h"
#include "runtime/schedule_output.h"
#include "utils/status.h"

namespace ksana_llm {

class ModelBuilder {
 public:
  enum class RequestOrderPolicy { kReorder, kOffsetsOnly };

  explicit ModelBuilder(std::shared_ptr<Context> context);

  Status BuildModelInput(std::shared_ptr<ScheduleOutput> schedule_output, std::shared_ptr<NewModelInput> model_input,
                         RunMode run_mode = RunMode::kMain,
                         RequestOrderPolicy order_policy = RequestOrderPolicy::kReorder);

  void SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager);

  void SetDraftBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> draft_block_allocator_manager);

  void SetSwaBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> swa_block_allocator_manager);

  void SetModelInstance(std::shared_ptr<ModelInstance> model_instance);

  // Reorder the infer_request list, placing the requests from the Multi-Token Forwarding at the front
  // and the requests from the Single-Token Forwarding at the back.
  template <typename T>
  // force_flash_hit_context: a context request that extends an already-cached prefix is forced to flash by
  // BuildModelInput (GLM5 KDA prefix hits), after this sort would otherwise have run. ForwardRequest::GetType()
  // includes that flag, so the sorter has to as well -- otherwise such a request sorts as paged (decode
  // segment) but routes as flash, and the attention segment row split mixes the two token ranges up.
  void ReorderInferRequests(std::vector<T> &reqs, bool replay_prefill = false, bool force_flash_hit_context = false) {
    // Due to the different calculation logic used for multi-token and single-token in the Attention layer,
    // the requests are first sorted to utilize contiguous space for accelerated inference.
    std::sort(reqs.begin(), reqs.end(), [replay_prefill, force_flash_hit_context](const auto &a, const auto &b) {
      // For dp case, the order is: [group1_prefill, group1_decode, group2_prefill, group2_decode, ...]
      // NOTE: prefill may appear after decode (if they are in different dp groups)
      if (a->attn_dp_group_id != b->attn_dp_group_id) {
        return a->attn_dp_group_id < b->attn_dp_group_id;
      }

      auto get_vec_size = [](const auto &item) {
        if constexpr (std::is_same_v<std::decay_t<decltype(item)>, std::vector<int>>) {
          return item.size();
        } else {
          return item->size();
        }
      };

      // For non-dp case, the order is: [prefill, decode]
      const size_t a_length = get_vec_size(a->forwarding_tokens);
      const size_t b_length = get_vec_size(b->forwarding_tokens);
      const size_t a_token_num = a_length - ComputeSkipTokenNum(a_length, a->kv_cached_token_num, a->prefix_cache_len);
      const size_t b_token_num = b_length - ComputeSkipTokenNum(b_length, b->kv_cached_token_num, b->prefix_cache_len);

      // kNextN bypasses this sorter, so its later whole-batch force_flash_attention override is intentionally false
      // here. All remaining routing priorities are identical to ForwardRequest::GetType(), including the
      // replay_prefill force-flash flag, which must enter ClassifyForwardRequest so remote-KV still wins.
      const bool replay_force_flash_a = replay_prefill && a->infer_stage == InferStage::kContext;
      const bool replay_force_flash_b = replay_prefill && b->infer_stage == InferStage::kContext;
      // Same condition as BuildModelInput's GLM5 rule: context stage with a non-zero skip is forced to flash,
      // and GetType() then reports kFlash. a_length > a_token_num is exactly "skip > 0".
      const bool hit_force_flash_a =
          force_flash_hit_context && a->infer_stage == InferStage::kContext && a_length > a_token_num;
      const bool hit_force_flash_b =
          force_flash_hit_context && b->infer_stage == InferStage::kContext && b_length > b_token_num;
      const bool is_a_decode = ClassifyForwardRequest(a->kv_from_remote, !a->pd_v2_decode_topology.empty(),
                                                      replay_force_flash_a || hit_force_flash_a, a_token_num,
                                                      a->kv_cached_token_num) == ForwardRequestType::kPage;
      const bool is_b_decode = ClassifyForwardRequest(b->kv_from_remote, !b->pd_v2_decode_topology.empty(),
                                                      replay_force_flash_b || hit_force_flash_b, b_token_num,
                                                      b->kv_cached_token_num) == ForwardRequestType::kPage;

      if (is_a_decode == is_b_decode) {
        // Both prefill or decode, sort the infer_reqs list based on a_token_num and b_token_num,
        // i.e., the number of tokens that need to be calculated for the KV cache.
        // NOTE: a_token_num or b_token_num may be zero
        if (a_token_num != b_token_num) {
          return a_token_num > b_token_num;
        }
        if (a->kv_cached_token_num != b->kv_cached_token_num) {
          return a->kv_cached_token_num < b->kv_cached_token_num;
        }
        return a->req_id < b->req_id;
      } else {
        // One is prefill, another is decode, prefill before decode
        return !is_a_decode;
      }
    });

    // 不满足时清空全批 shared_req_ids——它是三处消费者（此处 own 收缩 / model_input shared_r 行登记 / sampler gather）
    // 的唯一判据来源。 清空后 own==sampling、IsBatchSharedActive off、logits_idx 按 full 登记，全链路自动退化为 full。
    if (!IsBatchSharedEligible(reqs)) {
      for (auto &req : reqs) {
        req->shared_req_ids.clear();
      }
    }

    // reset logits offset after reorder
    //
    // 计算执行阶段的「自有行数」own_logits_row_num（slice 中 i >= shared_r 的自有位置数），logits_offset 随之紧凑累加。
    //
    // 字段拆分：
    //   sampling_token_num  —— 采样输出位置数（逻辑值），打分请求恒为 logits_custom_length，绝不收缩。
    //                          全复用共享前缀的请求若收缩到 0，会导致 sampling_result_tokens 为空断言失败。
    //   own_logits_row_num  —— 去重后自有 logits buffer 行数（物理值），此处收缩、logits_offset 按它累加。
    size_t logits_offset = 0;
    for (auto &req : reqs) {
      req->own_logits_row_num = ComputeExecutionSamplingTokenNum(req);
      req->logits_offset = logits_offset;
      logits_offset += req->own_logits_row_num;
    }
  }

  // BatchShared 激活判据（batch 级）：
  //   1) 无 input-refit 请求：refit 使 token 下标漂移，与 dedup 布局不自洽（per-request 特性，配置期无法排除）。
  //      判据与 model_input.cpp PrepareInputRefit 填 emb_tensors 的条件对齐（pos 非空）。
  //   2) 存在打分请求（"logits"+GATHER_TOKEN_ID）时 batch 必须全为打分请求：普通生成请求若先入队会成为共享源，而其
  //      logits 区只含 last token 行，消费端 gather 共享前缀行会落空。
  template <typename T>
  static bool IsBatchSharedEligible(const std::vector<T> &reqs);

  // 计算执行阶段的自有采样位置数（扣掉 BatchShared 共享前缀）。仅对 custom-logits 打分请求收缩，
  // 其余请求返回原 sampling_token_num（spec-aware，不改）。
  template <typename T>
  static size_t ComputeExecutionSamplingTokenNum(const T &req);

 private:
  // Build forward request, group by model name and stage.
  void BuildForwardRequests(std::vector<std::shared_ptr<ExecutorInferRequest>> &reqs,
                            std::vector<ForwardRequest> &forward_reqs);

 private:
  std::shared_ptr<Context> context_ = nullptr;

  std::shared_ptr<ModelInstance> model_instance_ = nullptr;
  bool decoder_replay_ = false;
  std::shared_ptr<BlockAllocatorManager> block_allocator_manager_ = nullptr;
  // EAGLE3 Draft KV has independent bytes but is indexed by Target-owned IDs.
  std::shared_ptr<BlockAllocatorManager> draft_block_allocator_manager_ = nullptr;
  // The SWA block allocator manager; nullptr when SWA is disabled.
  std::shared_ptr<BlockAllocatorManager> swa_block_allocator_manager_ = nullptr;
};

}  // namespace ksana_llm
