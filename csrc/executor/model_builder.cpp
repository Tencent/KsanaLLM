/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_builder.h"
#include "configure/environment.h"

#include "profiler/profile_event.h"
#include "runtime/executor_infer_request.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {

namespace {

// The last hit page in kv_cache_blocks is a private copy. Fill it from the shared
// page once, before any kernel reads it. Later NextN replay overwrites one row.
//
// kv_block_group_id is the EXECUTOR's own KV block allocator group (rank / attn_tp),
// which is the only valid index for GetBlockAllocatorGroup(). Do NOT take it from
// req.attn_dp_group_id: that is the scheduler's request-routing tag (0 or 1 under
// attention DP), does not correspond to any block-allocator group of that index, and
// resolves to a null allocator for every request routed to group 1 -- the same
// null-dereference that was fixed in ExecutorInferRequest::GetForwardRequest
// (see the comment there, 2026-11-05 investigation).
void CopyNextnBoundaryBlock(ExecutorInferRequest& req, size_t kv_block_group_id, size_t attn_dp_rank_id,
                            Stream& stream) {
  if (req.nextn_boundary_copied || req.nextn_boundary_src_block < 0 || req.prefix_cache_len <= 0 ||
      req.block_token_num == 0 || req.block_allocator_manager == nullptr) {
    return;
  }
  const size_t idx = NextnBoundaryIndex(static_cast<size_t>(req.prefix_cache_len), req.block_token_num);
  if (idx == kNoNextnBoundaryIndex || idx >= req.kv_cache_blocks.size()) {
    return;
  }
  const int dst = req.kv_cache_blocks[idx];
  const int src = req.nextn_boundary_src_block;
  if (src == dst) {
    req.nextn_boundary_copied = true;
    return;
  }
  auto group = req.block_allocator_manager->GetBlockAllocatorGroup(kv_block_group_id);
  if (group == nullptr) {
    KLLM_LOG_ERROR << "NextN boundary copy: no KV block allocator group " << kv_block_group_id
                   << ", req=" << req.req_id;
    return;
  }
  auto allocator = group->GetDeviceBlockAllocator(static_cast<int>(attn_dp_rank_id));
  if (allocator == nullptr) {
    KLLM_LOG_ERROR << "NextN boundary copy: no device block allocator group=" << kv_block_group_id
                   << " rank=" << attn_dp_rank_id << ", req=" << req.req_id;
    return;
  }
  std::vector<void*> ends;
  std::vector<void*> pages;
  if (!allocator->GetBlockPtrs({0, 1}, ends).OK() || !allocator->GetBlockPtrs({src, dst}, pages).OK() ||
      ends.size() != 2 || pages.size() != 2 || ends[1] <= ends[0]) {
    KLLM_LOG_ERROR << "NextN boundary copy failed to resolve block addresses, req=" << req.req_id;
    return;
  }
  const size_t bytes = static_cast<uint8_t*>(ends[1]) - static_cast<uint8_t*>(ends[0]);
  MemcpyAsync(pages[1], pages[0], bytes, MEMCPY_DEVICE_TO_DEVICE, stream);
  // The main forward is launched on this same stream immediately afterwards.
  // Finish the copy first so the hit reads the shared page, not a blank private one.
  StreamSynchronize(stream);
  req.nextn_boundary_copied = true;
  KLLM_LOG_INFO << "NextN boundary page copied req=" << req.req_id << " src=" << src << " dst=" << dst
                << " bytes=" << bytes;
}

}  // namespace

ModelBuilder::ModelBuilder(std::shared_ptr<Context> context) : context_(context) {}

void ModelBuilder::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  model_instance_ = model_instance;
  RuntimeConfig runtime;
  const Status status = Singleton<Environment>::GetInstance()->GetRuntimeConfig(runtime);
  KLLM_CHECK_WITH_INFO(status.OK(), status.ToString());
  decoder_replay_ = runtime.enable_decoder_swa_bounded_replay;
}

void ModelBuilder::SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  block_allocator_manager_ = block_allocator_manager;
}

void ModelBuilder::SetDraftBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> draft_block_allocator_manager) {
  draft_block_allocator_manager_ = draft_block_allocator_manager;
}

void ModelBuilder::SetSwaBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> swa_block_allocator_manager) {
  swa_block_allocator_manager_ = swa_block_allocator_manager;
}

void ModelBuilder::BuildForwardRequests(std::vector<std::shared_ptr<ExecutorInferRequest>> &reqs,
                                        std::vector<ForwardRequest> &forward_reqs) {
  PROFILE_EVENT_SCOPE(build_forward_requests, "Exec.BuildModelInput.BuildForwardRequests");
  // The KV/SWA block allocator stays node-wide under KLLM_PCP_OPT_8CARD_DP (one shared group,
  // rank/attn_tp) even though the request-routing DP group narrows to rank/(tp/cp). GetForwardRequest
  // and CopyNextnBoundaryBlock index the block allocator with this value, so it must be the
  // node-wide group/rank, not the routing-DP group/rank.
  const size_t kv_block_group_id =
      context_->device->GetDeviceId() / context_->global->GetAttentionTensorParallelSize();
  const size_t kv_block_rank_id =
      context_->device->GetDeviceId() % context_->global->GetAttentionTensorParallelSize();
  const uint32_t layer_num = model_instance_->GetLayerNum();

  forward_reqs.reserve(reqs.size());
  for (auto &req_ptr : reqs) {
    req_ptr->block_allocator_manager = block_allocator_manager_;
    // DeepSeek-V4: propagate the SWA block allocator manager so the pd_v2
    // dispatcher can resolve this request's SWA block source pointers via
    // ExecutorInferRequest::GetSWABlockPtrs. nullptr when SWA is disabled.
    req_ptr->swa_block_allocator_manager = swa_block_allocator_manager_;
    // EAGLE3: independent draft KV pool, indexed by Target-owned block IDs.
    req_ptr->draft_block_allocator_manager = draft_block_allocator_manager_;
    req_ptr->model_instance = model_instance_;
    // add-card decode DP grouping keeps the KV/SWA allocator node-wide (one shared group), so every
    // rank must append every request's blocks; other configs filter by the request's routing group.
    // Mirrors ParallelismBasicConfig::IsAddCardDpGrouping() (schedule_config_parser.h), the single
    // source of truth for this predicate; keep the two in lockstep.
    req_ptr->dp_grouping_active =
        (context_->global->GetContextParallelSize() > 1 && context_->global->GetDecodeGrouping() == 1);
    CopyNextnBoundaryBlock(*req_ptr, kv_block_group_id, kv_block_rank_id,
                           context_->device->GetPrimaryComputeStream());
    req_ptr->step += 1;

    // Pull from per-request cached ForwardRequest. The cache appends new kv_cache_ptrs and
    // atb_kv_cache_base_blk_ids in place across steps instead of rebuilding from scratch.
    ForwardRequest *cached_req = req_ptr->GetForwardRequest(kv_block_group_id, kv_block_rank_id, layer_num);

    forward_reqs.emplace_back(*cached_req);
  }
}

Status ModelBuilder::BuildModelInput(std::shared_ptr<ScheduleOutput> schedule_output,
                                     std::shared_ptr<NewModelInput> model_input, RunMode run_mode,
                                     RequestOrderPolicy order_policy) {
  PROFILE_EVENT_SCOPE(build_model_input, "Exec.BuildModelInput.Total");
  model_input->schedule_output = schedule_output;
  model_input->run_mode = run_mode;
  const bool replay_prefill = decoder_replay_ && run_mode == RunMode::kMain;
  const bool force_context_flash =
      replay_prefill || (run_mode == RunMode::kMain && model_instance_->RequiresUnifiedForward());
  model_input->needs_middle_prefill_snapshot = replay_prefill;

  // GLM-5.3 only. A context step that already has cached tokens is a prefix hit or a split-fuse tail. If the
  // new tokens fit in the decode threshold, GetType() calls it paged; Kunlun paged attention does not extend a
  // cached prefix at that width, so the flash prefill path is forced instead (it writes at prefix+local and
  // restores the KDA snapshot). That override has to be visible to the sorter below: ForwardRequest::GetType()
  // includes it, so a request that sorts as paged but routes as flash would land in the wrong segment.
  const bool glm5_next = model_instance_ != nullptr && model_instance_->GetBaseModelConfig() != nullptr &&
                         model_instance_->GetBaseModelConfig()->type == "glm5_next";
  const bool force_flash_hit_context = glm5_next && run_mode == RunMode::kMain;

  {
    PROFILE_EVENT_SCOPE(reorder_infer_requests, "Exec.BuildModelInput.Reorder");
    auto& running_reqs = model_input->schedule_output->executor_running_reqs;
    if (order_policy == RequestOrderPolicy::kReorder) {
      ReorderInferRequests(running_reqs, force_context_flash, force_flash_hit_context);
    } else {
      // Eagle3 keeps the main-forward request order for its auxiliary hidden chain, matching
      // the pre-replay behavior; only its per-step compact logits layout must be rebuilt.
      size_t logits_offset = 0;
      for (auto& req : running_reqs) {
        req->own_logits_row_num = ComputeExecutionSamplingTokenNum(req);
        req->logits_offset = logits_offset;
        logits_offset += req->own_logits_row_num;
      }
    }
  }
  BuildForwardRequests(model_input->schedule_output->executor_running_reqs, model_input->reqs);
  if (force_context_flash) {
    for (auto& req : model_input->reqs) {
      req.force_flash_attention = req.infer_stage == InferStage::kContext;
    }
  }

#ifdef ENABLE_KUNLUN
  // GLM-5.3 only. A context step that already has cached tokens is a prefix hit or a
  // split-fuse tail. If the new tokens fit in the decode threshold, GetType() calls it
  // paged. Kunlun paged attention does not extend a cached prefix at that width. The
  // flash prefill path already writes at prefix+local and restores the KDA snapshot.
  if (force_flash_hit_context) {
    for (auto& req : model_input->reqs) {
      if (req.infer_stage == InferStage::kContext && req.GetSkipTokenNum() > 0) {
        req.force_flash_attention = true;
      }
    }
  }
  // EAGLE3/DSpark draft (kNextN): keep the draft batch EITHER uniformly flash OR uniformly clean
  // q==1 paged — never a flash+paged mix (昆仑 paged 单桶、draft-MHA 混排未验证)。Force the whole
  // batch to flash unless every request is already a clean paged decode (GetType()==kPage AND q==1):
  //  - any q>1 request (draft_step=0 accepted a variable number of draft tokens) would need multi-bucket
  //    paged, which Kunlun paged cannot do; flash-extend absorbs the variable q via qlod.
  //  - any kFlash-by-type request (e.g. a fresh 1-token prefill with kv_cached==0) would otherwise mix
  //    with kPage decode once prefill+decode share one single forward — forcing flash keeps it uniform.
  // q==1 requests then run flash-extend (a correct degenerate case). A batch that is all clean q==1
  // paged stays paged (correct and cheaper). Only kNextN; no-op on non-KUNLUN backends because their
  // paged attention already supports q_seq_len>1 and the single/mixed forward needs no force.
  // ORDERING INVARIANT: this must run before ParseFromRequests -> BuildAttentionMetas (inside Forward):
  // multi_token_request_num is counted via GetType(), which consumes force_flash_attention. GetType() is
  // read here BEFORE force_flash is set, so it reflects the natural classification. A regression here is
  // caught by the KLLM_CHECK in PrepareATBDraftKVCache (model_input.cpp).
  if (run_mode == RunMode::kNextN) {
    bool need_force_flash = false;
    for (const auto& req : model_input->reqs) {
      if (req.GetInputIdsLength() > 1 || req.GetType() == ForwardRequestType::kFlash) {
        need_force_flash = true;
        break;
      }
    }
    if (need_force_flash) {
      for (auto& req : model_input->reqs) {
        req.force_flash_attention = true;
      }
    }
  }
#endif

  return Status();
}

// BatchShared 激活判据实现（判据说明见 model_builder.h 声明处注释）。
template <typename T>
bool ModelBuilder::IsBatchSharedEligible(const std::vector<T>& reqs) {
  bool has_input_refit = false;
  bool has_scoring = false;     // 打分请求（"logits"+GATHER_TOKEN_ID，采样阶段跨请求 gather）
  bool has_nonscoring = false;  // 普通生成（无 target）或带 GATHER_ALL target 的请求
  for (const auto& req : reqs) {
    if (!req->input_refit_embedding.pos.empty()) {
      has_input_refit = true;
      break;
    }
    if (req->request_target.empty()) {
      has_nonscoring = true;
      continue;
    }
    for (const auto& target : req->request_target) {
      if (target.second.token_reduce_mode == TokenReduceMode::GATHER_TOKEN_ID) {
        has_scoring = true;
      } else {
        has_nonscoring = true;
      }
    }
  }
  return !has_input_refit && !(has_scoring && has_nonscoring);
}

// 自有采样位置数实现（口径说明见 model_builder.h 声明处注释）。
template <typename T>
size_t ModelBuilder::ComputeExecutionSamplingTokenNum(const T& req) {
  if (req->logits_custom_length == 0) {
    return req->sampling_token_num;
  }
  // 无共享前缀 ⇒ 不收缩，直接返回原值（= logits_custom_length）。显式短路使开关判断与 model_input.cpp
  // 的 shared_r 计算对称，不再依赖「开关关闭时 AddBatchShared 清空 vector」这一跨文件隐式约定。
  if (req->shared_req_ids.empty()) {
    return req->sampling_token_num;
  }
  const size_t shared_prefix = req->shared_req_ids.size();
  auto it = req->request_target.find("logits");
  if (it == req->request_target.end()) {
    return req->sampling_token_num;
  }
  size_t own_num = 0;
  for (const auto& [l, r] : it->second.slice_pos) {
    if (static_cast<size_t>(r) >= shared_prefix) {
      own_num += r - std::max(l, static_cast<int>(shared_prefix)) + 1;
    }
  }
  return own_num;
}

// 显式实例化：ReorderInferRequests 唯一调用点是 executor_running_reqs。
template bool ModelBuilder::IsBatchSharedEligible<std::shared_ptr<ExecutorInferRequest>>(
    const std::vector<std::shared_ptr<ExecutorInferRequest>>&);
template size_t ModelBuilder::ComputeExecutionSamplingTokenNum<std::shared_ptr<ExecutorInferRequest>>(
    const std::shared_ptr<ExecutorInferRequest>&);

}  // namespace ksana_llm

