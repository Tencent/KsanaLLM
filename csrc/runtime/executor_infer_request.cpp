/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/executor_infer_request.h"

#include <atomic>
#include <limits>
#include <sstream>
#include <vector>

#include "runtime/fast_path_controller.h"
#include "runtime/forward_request.h"
#include "runtime/infer_stage.h"
#include "runtime/speculative/common/speculative_state.h"
#include "utils/memory_utils.h"
#include "utils/request.h"
#include "utils/singleton.h"
#include "utils/status.h"
#include "utils/string_utils.h"
#include "utils/tensor.h"

namespace ksana_llm {

ExecutorInferRequest::~ExecutorInferRequest() { KLLM_LOG_DEBUG << "req " << req_id << " destroyed."; }

std::string ExecutorInferRequest::PrintKVBlockIds(bool print_details) const {
  std::ostringstream ss;
  ss << ", kv_cache_blocks_size:" << kv_cache_blocks.size() << ", kv_cache_blocks: {";
  if (print_details) {
    ss << "{ ";
    for (auto blk_id : kv_cache_blocks) {
      ss << blk_id << ", ";
    }
    ss << "}, ";
  }
  ss << "}";
  return ss.str();
}

std::string ExecutorInferRequest::ToString(bool print_details) const {
  std::ostringstream oss;
  oss << " req(req_id:" << req_id << ", step:" << step << ", sampling_token_num:" << sampling_token_num
      << ", kv_cached_token_num:" << kv_cached_token_num << ", prefix_cache_len:" << prefix_cache_len
      << ", input_tokens_size:" << input_tokens.size() << ", output_tokens_size:" << output_tokens.size()
      << ", forwarding_tokens_size:" << forwarding_tokens.size()
      << ", draft_tokens_size:" << spec_state.draft_tokens.size()
      << ", accepted_tokens_size:" << spec_state.accepted_tokens.size()
      << ", generated_token_size:" << generated_tokens.size() << PrintKVBlockIds(print_details)
      << ", finished:" << finished << ", aborted:" << aborted << ", finish_status:" << finish_status.ToString()
      << " ) ";
  return oss.str();
}

std::ostream &operator<<(std::ostream &os, const ExecutorInferRequest &req) {
  os << req.ToString();
  return os;
}

void ExecutorInferRequest::Notify() {
  for (size_t i = 0; i < req_group.size(); i++) {
    if (!req_group[i]->finished) return;
  }

  if (sampling_config.num_beams > 1) {
    std::sort(beam_search_group.begin(), beam_search_group.end(),
              [](const OutputTuple &a, const OutputTuple &b) { return std::get<2>(a) > std::get<2>(b); });

    for (size_t i = 0; i < req_group.size() && i < beam_search_group.size(); i++) {
      req_group[i]->output_tokens = std::move(std::get<0>(beam_search_group[i]));
      req_group[i]->logprobs = std::move(std::get<1>(beam_search_group[i]));
    }
  }

  for (size_t i = 0; i < req_group.size(); i++) {
    req_group[i]->ClearReqGroup();
  }

  // After a notification, the corresponding request may be destructed.
  // So we return early to avoid accessing any variables referencing it.
  if (aborted) {
    abort_waiter->Notify();
    return;
  }
  if (waiter) {
    waiter->Notify();
    return;
  }
  if (step_waiter) {
    step_waiter->Notify();
  }
}

void ExecutorInferRequest::NotifyStep() {
  if (sampling_config.num_beams > 1) {
    int output_tokens_len = -1;
    for (size_t i = 0; i < req_group.size(); i++) {
      if (req_group[i]->finished) continue;
      output_tokens_len = output_tokens_len == -1 ? req_group[i]->output_tokens.size() : output_tokens_len;
      if (req_group[i]->output_tokens.size() != (size_t)output_tokens_len) return;
    }
  }

  if (step_waiter) {
    step_waiter->Notify();
  }
}

std::vector<int> ExecutorInferRequest::GetVerifiedTokens() {
  std::vector<int> tokens = forwarding_tokens;
  tokens.resize(forwarding_tokens.size() - spec_state.forwarding_tokens_draft_num);
  tokens.insert(tokens.end(), spec_state.accepted_tokens.begin(), spec_state.accepted_tokens.end());
  tokens.insert(tokens.end(), generated_tokens.begin(), generated_tokens.end());
  return tokens;
}

std::vector<void *> ExecutorInferRequest::GetBlockPtrs(int attn_dp_rank_id) {
  std::vector<void *> block_ptrs(kv_cache_blocks.size());
  block_allocator_manager->GetBlockAllocatorGroup(attn_dp_group_id)
      ->GetDeviceBlockAllocator(attn_dp_rank_id)
      ->GetBlockPtrs(kv_cache_blocks, block_ptrs);

  return block_ptrs;
}

std::vector<void *> ExecutorInferRequest::GetSWABlockPtrs(int attn_dp_rank_id) {
  // SWA disabled (non-DSv4 / sliding_window == 0) or request has no SWA blocks.
  if (swa_block_allocator_manager == nullptr || swa_kv_cache_blocks.empty()) {
    return {};
  }
  std::vector<void *> swa_block_ptrs(swa_kv_cache_blocks.size());
  swa_block_allocator_manager->GetBlockAllocatorGroup(attn_dp_group_id)
      ->GetDeviceBlockAllocator(attn_dp_rank_id)
      ->GetBlockPtrs(swa_kv_cache_blocks, swa_block_ptrs);
  return swa_block_ptrs;
}

std::vector<int> ExecutorInferRequest::GetKVOccupiedDevices() {
  std::vector<int> kv_occupied_devices;
  return kv_occupied_devices;
}

void ExecutorInferRequest::AppendBlockPtrs(size_t kv_block_group_id, size_t attn_dp_rank_id) {
  // Nothing to append when the request has no KV blocks yet, and the allocator is absent in unit
  // tests that construct ExecutorInferRequest directly (CreateReq leaves it null).
  if (block_allocator_manager == nullptr || kv_cache_blocks.empty()) {
    return;
  }
  block_allocator_manager->GetBlockAllocatorGroup(kv_block_group_id)
      ->GetDeviceBlockAllocator(attn_dp_rank_id)
      ->AppendBlockPtrs(kv_cache_blocks, forward_request_->kv_cache_ptrs);
}

ForwardRequest *ExecutorInferRequest::GetForwardRequest(size_t attn_dp_group_id_local, size_t attn_dp_rank_id,
                                                        uint32_t layer_num) {
  // attn_dp_group_id_local is this EXECUTOR's own KV block allocator group (node-wide, e.g. always 0
  // under KLLM_PCP_OPT_8CARD_DP since the KV allocator keeps one group covering all 8 devices) --
  // it must be used for every GetBlockAllocatorGroup() lookup below, NOT this request's own
  // attn_dp_group_id (the scheduler's routing tag, which can be 0 or 1 under 8CARD_DP routing and
  // does not correspond to any block-allocator group of that index). Using the request's routing
  // tag here returns nullptr for any request the scheduler routed to group 1, and the following
  // ->GetDeviceBlockAllocator() call on that null group is a null-pointer dereference -- this was
  // the root cause of the attn-dp concurrency hang/crash (2026-11-05 investigation).
  if (forward_request_ == nullptr) {
    forward_request_ = std::make_unique<ForwardRequest>();

    // Set pointer-based fields once (they don't change between steps).
    forward_request_->response = request_target.empty() ? nullptr : &response;
    forward_request_->flexible_cached_copy_tasks = &flexible_cached_copy_tasks;
    forward_request_->nextn_sidecar_copied_main = &nextn_sidecar_copied_main;
    forward_request_->nextn_sidecar_copied_draft = &nextn_sidecar_copied_draft;
    forward_request_->input_refit_embedding = &input_refit_embedding;
    forward_request_->mrotary_embedding_pos_offset = &mrotary_embedding_pos_offset;
    forward_request_->xdrotary_embedding_pos_offset = &xdrotary_embedding_pos_offset;
    forward_request_->sampling_config = &sampling_config;
    forward_request_->shared_req_ids = &shared_req_ids;
    forward_request_->request_target =
        std::make_shared<const std::unordered_map<std::string, TargetDescribe>>(request_target);
    forward_request_->block_allocator_manager = block_allocator_manager;

    forward_request_->req_id = req_id;
    forward_request_->internal_warmup = internal_warmup;
    forward_request_->logits_custom_length = logits_custom_length;
    forward_request_->attn_dp_group_id = attn_dp_group_id;

    // slow path: 非持有 aliasing — 无并发 launch，无覆写风险，仅初始化一次。
    if (!FastPathController::GetInstance().IsEnabledAtStartup()) {
      forward_request_->forwarding_tokens =
          std::shared_ptr<std::vector<int>>(std::shared_ptr<ExecutorInferRequest>{}, &forwarding_tokens);
    }
  }

  // forwarding_tokens 绑定策略 (与 build_ahead 开关联动):
  //   fast path: 深拷贝 — 每步刷新快照，后续 schedule 会覆写 ExecutorInferRequest::forwarding_tokens,
  //              缓存的 ForwardRequest 须与 live 向量隔离.
  if (FastPathController::GetInstance().IsEnabledAtStartup()) {
    forward_request_->forwarding_tokens = std::make_shared<std::vector<int>>(forwarding_tokens);
  }

  // Update dynamic fields that change per step.
  forward_request_->infer_stage = infer_stage;
  forward_request_->step = step;
  forward_request_->is_last_prefill_step = is_last_prefill_step;
  forward_request_->kv_cached_token_num = kv_cached_token_num;
  // decode 不得沿用首步 prefill 的 FA write skip。
  forward_request_->fa_cached_token_num =
      (infer_stage == InferStage::kDecode) ? 0 : static_cast<int>(fa_cached_token_num);
  forward_request_->kv_from_remote = kv_from_remote;
  // pd_v2 Prefill node: non-empty decode targets means this req must RDMA its
  // K/V to a Decode peer, so it must run the flash/context kernel (which holds
  // the RecordLayerProgress KV-dispatch hook) even for a 1-token full-hit.
  forward_request_->kv_to_remote = !pd_v2_decode_topology.empty();
  forward_request_->flexible_cache_len = flexible_cached_copy_tasks.size();
  forward_request_->prefix_cache_len = prefix_cache_len + forward_request_->flexible_cache_len;
  forward_request_->nextn_boundary_src_block = nextn_boundary_src_block;
  // boundary 私有页只从"命中那一刻"的 prefix 游标推导一次，随后冻结：
  // 命中后继续分块 prefill 会让 prefix_cache_len 继续增长，每步重算会把目标页挪到
  // 请求自己刚写好的块上，int8 sidecar 拷贝就会把共享页的内容盖到新 KV 上。
  // 只冻结一次：拿到 dst 之后不再随 prefix 游标变化，也不去动 nextn_boundary_copied。
  // 该标志与 KV 页拷贝绑定（model_builder 里"拷一次"），这里重置会让同一请求的
  // replay 在拷贝之前执行、跳过边界行重算并踩 NextN 账本洞。
  if (nextn_boundary_dst_block < 0 && nextn_boundary_src_block >= 0 && prefix_cache_len > 0 && block_token_num > 0) {
    const size_t boundary_index = NextnBoundaryIndex(static_cast<size_t>(prefix_cache_len), block_token_num);
    if (boundary_index != kNoNextnBoundaryIndex && boundary_index < kv_cache_blocks.size()) {
      nextn_boundary_dst_block = kv_cache_blocks[boundary_index];
    }
  }
  forward_request_->nextn_boundary_dst_block = nextn_boundary_dst_block;
  forward_request_->sampling_token_num = sampling_token_num;
  forward_request_->own_logits_row_num = own_logits_row_num;
  forward_request_->last_step_token_num = last_step_token_num;
  forward_request_->logits_offset = logits_offset;
  forward_request_->mamba_kv_cache_block_id = mamba_kv_cache_block_id;
  // MTP: 1 real token + accepted drafts。
  forward_request_->num_accepted_tokens = 1 + static_cast<int>(spec_state.accepted_tokens.size());

  // Update kv cache pointers incrementally. Under add-card (KLLM_PCP_OPT_8CARD_DP) KV/SWA blocks are
  // node-wide shared (one shared group, kv_block_group_id=rank/attn_tp), so every rank appends every
  // request's blocks -- the old attn_dp_group_id filter skipped the other routing group's requests
  // and left their atb_kv_cache_base_blk_ids empty (GetPhysicalChunkPos assertion). Non add-card
  // configs keep the per-group filter (see the append gate below).
  // The engine may rewrite kv_cache_blocks in place (prefix-cache invalidation shrinks it via
  // PrefixCacheManager::AllocateRequestBlocksInternal's resize).
  // Any divergence from the already-synced prefix invalidates every cached pointer / atb id,
  // so drop them and rebuild from scratch.
  if (kv_cache_blocks.size() >= synced_kv_block_ids_.size() &&
      std::equal(synced_kv_block_ids_.begin(), synced_kv_block_ids_.end(), kv_cache_blocks.begin())) {
    synced_kv_block_ids_.insert(synced_kv_block_ids_.end(), kv_cache_blocks.begin() + synced_kv_block_ids_.size(),
                                kv_cache_blocks.end());
  } else {
    KLLM_LOG_DEBUG << "req " << req_id << ": kv_cache_blocks diverged from synced prefix (synced "
                   << synced_kv_block_ids_.size() << " blocks, now " << kv_cache_blocks.size()
                   << "), rebuilding kv ptrs / atb ids from scratch";
    forward_request_->kv_cache_ptrs.clear();
    forward_request_->atb_kv_cache_base_blk_ids.clear();
    forward_request_->eagle3_draft_kv_page_ids.clear();
    synced_kv_block_ids_.assign(kv_cache_blocks.begin(), kv_cache_blocks.end());
  }

  // add-card keeps the KV allocator node-wide (one shared group), so every rank appends every
  // request's blocks regardless of the request's routing group; other configs only append requests
  // routed to this rank's own dp group.
  if (dp_grouping_active || attn_dp_group_id_local == attn_dp_group_id) {
    AppendBlockPtrs(attn_dp_group_id_local, attn_dp_rank_id);

    AppendFlatKVCacheBlkIds(attn_dp_group_id_local, layer_num, attn_dp_rank_id);

    UpdateDraftFields(attn_dp_group_id_local, attn_dp_rank_id);

    UpdateSwaFields(attn_dp_group_id_local, attn_dp_rank_id);
  }

  return forward_request_.get();
}

void ExecutorInferRequest::UpdateSwaFields(size_t kv_block_group_id, size_t attn_dp_rank_id) {
  // Static fields: Once initialized, never re-fetch.
  if (swa_block_allocator_manager != nullptr && !swa_kv_cache_blocks.empty() &&
      !forward_request_->swa_block_base_addr) {
    auto swa_group = swa_block_allocator_manager->GetBlockAllocatorGroup(kv_block_group_id);
    std::vector<void *> swa_block_ptrs(1);
    swa_group->GetDeviceBlockAllocator(attn_dp_rank_id)->GetBlockPtrs({0}, swa_block_ptrs);
    forward_request_->swa_block_base_addr = swa_block_ptrs[0];
    forward_request_->swa_pool_block_num =
        static_cast<int64_t>(swa_group->GetBlockAllocatorGroupConfig().device_block_num);
  }

  // Dynamic fields: swa_kv_cache_blocks slides (front erase / back push) at sliding-window
  // boundary steps. Most decode steps leave the contents unchanged; sync only on real
  // change to skip the copy. Both empty→non-empty and non-empty→empty transitions are
  // handled here — a stale cache from an earlier non-empty step would otherwise leak through.
  auto &dst_blocks = forward_request_->swa_kv_cache_blocks;
  auto &dst_offsets = forward_request_->swa_kv_cache_block_idx_offsets;
  const size_t cur_size = swa_kv_cache_block_idx_offsets.size();
  const size_t cur_front = cur_size ? swa_kv_cache_block_idx_offsets.front() : 0;
  const size_t dst_size = dst_offsets.size();
  const size_t dst_front = dst_size ? dst_offsets.front() : 0;
  if (cur_size != dst_size || cur_front != dst_front || dst_blocks != swa_kv_cache_blocks ||
      dst_offsets != swa_kv_cache_block_idx_offsets) {
    dst_blocks = swa_kv_cache_blocks;
    dst_offsets = swa_kv_cache_block_idx_offsets;
  }
}

void ExecutorInferRequest::AppendFlatKVCacheBlkIds(size_t kv_block_group_id, uint32_t layer_num,
                                                   size_t attn_dp_rank_id) {
  // The allocator and model_instance are absent when a unit test constructs ExecutorInferRequest
  // directly (CreateReq); there is no physical block metadata to append in that case.
  if (block_allocator_manager == nullptr || model_instance == nullptr) {
    return;
  }
  auto &blk_ids = forward_request_->atb_kv_cache_base_blk_ids;
  const size_t exist_blocks = blk_ids.size();
  const size_t total_blocks = kv_cache_blocks.size();
  if (exist_blocks == total_blocks) {
    return;
  } else if (total_blocks < exist_blocks) {
    // Append-only contract broken.
    KLLM_LOG_ERROR << "AppendFlatKVCacheBlkIds: req " << req_id << " kv_cache_blocks shrank from " << exist_blocks
                   << " to " << total_blocks << ", append-only assumption violated, " << (exist_blocks - total_blocks)
                   << " stale trailing block ids kept in atb_kv_cache_base_blk_ids";
    return;
  }

  size_t base_id = block_allocator_manager->GetBlockAllocatorGroup(kv_block_group_id)
                       ->GetDeviceBlockAllocator(attn_dp_rank_id)
                       ->GetBlocksBaseId();
  const auto *base_cfg = model_instance->GetBaseModelConfig().get();
  size_t layer_num_per_block = layer_num;
  {
    RuntimeConfig runtime_config;
    Singleton<Environment>::GetInstance()->GetRuntimeConfig(runtime_config);
    const auto &attn_cfg = runtime_config.attn_backend_config;
    // 页号 = 块号 × 每块层数（EAGLE3 草稿层、linear-attn 层不占块）。
    if (base_cfg->mla != nullptr && base_cfg->dsa == nullptr) {
      if (attn_cfg.layer_num_per_block > 0) layer_num_per_block = attn_cfg.layer_num_per_block;
    } else if (attn_cfg.full_attention_layer_num > 0) {
      layer_num_per_block = attn_cfg.full_attention_layer_num;
    }
  }

  // Only append new block ids.
  blk_ids.reserve(kv_cache_blocks.size());
  for (size_t i = exist_blocks; i < kv_cache_blocks.size(); ++i) {
    const size_t original_block_id = kv_cache_blocks[i] - base_id;
    if (base_cfg->dsa != nullptr) {
      blk_ids.emplace_back(original_block_id);
    } else if (base_cfg->mla != nullptr) {
      blk_ids.emplace_back(original_block_id * layer_num_per_block);
    } else {
      // Hybrid and DFlash-augmented layouts may contain padding or auxiliary
      // KV pages, so the physical stride is not necessarily layer_num * 2.
      // A zero layout stride preserves the legacy plain-MHA calculation.
      const size_t layout_stride = model_instance->GetKvCacheBlockStrideInPages();
      const size_t block_stride = layout_stride > 0 ? layout_stride : layer_num_per_block * 2;
      blk_ids.emplace_back(original_block_id * block_stride);
    }
  }
}

void ExecutorInferRequest::UpdateDraftFields(size_t kv_block_group_id, size_t attn_dp_rank_id) {
  if (draft_block_allocator_manager == nullptr) {
    return;
  }
  if (!forward_request_->draft_block_base_addr) {
    const auto draft_group = draft_block_allocator_manager->GetBlockAllocatorGroup(kv_block_group_id);
    const auto draft_allocator = draft_group->GetDeviceBlockAllocator(attn_dp_rank_id);
    forward_request_->draft_block_base_addr = draft_allocator->GetBlocksBasePtr();
    forward_request_->draft_pool_block_num =
        static_cast<int64_t>(draft_group->GetBlockAllocatorGroupConfig().device_block_num);
  }
  auto &page_ids = forward_request_->eagle3_draft_kv_page_ids;
  const size_t exist_blocks = page_ids.size();
  const size_t total_blocks = kv_cache_blocks.size();
  if (exist_blocks == total_blocks) {
    return;
  }
  if (total_blocks < exist_blocks) {
    KLLM_LOG_ERROR << "UpdateDraftFields: req " << req_id << " kv_cache_blocks shrank from " << exist_blocks << " to "
                   << total_blocks << ", append-only assumption violated, " << (exist_blocks - total_blocks)
                   << " stale trailing draft page ids kept in eagle3_draft_kv_page_ids";
    return;
  }
  const size_t base_id = block_allocator_manager->GetBlockAllocatorGroup(attn_dp_group_id)
                             ->GetDeviceBlockAllocator(attn_dp_rank_id)
                             ->GetBlocksBaseId();
  page_ids.reserve(total_blocks);
  for (size_t i = exist_blocks; i < total_blocks; ++i) {
    // 1-layer MHA: K page = logical_block * 2, same convention as ATB layer_num * 2.
    page_ids.emplace_back(static_cast<int32_t>(kv_cache_blocks[i] - base_id) * 2);
  }
}

SamplingRequest *ExecutorInferRequest::GetSamplingRequest(bool enable_main_layers_sampler,
                                                          ForwardRequest *frozen_forward_req) {
  if (sampling_request_ == nullptr) {
    sampling_request_ = std::make_unique<SamplingRequest>();

    // Set static fields (one-time initialization).
    sampling_request_->req_id = req_id;
    sampling_request_->logits_custom_length = logits_custom_length;
    sampling_request_->sampling_config = &sampling_config;
    sampling_request_->input_refit_embedding = &input_refit_embedding;
    sampling_request_->input_tokens =
        std::shared_ptr<std::vector<int>>(std::shared_ptr<ExecutorInferRequest>{}, &input_tokens);
    sampling_request_->forwarding_tokens = &forwarding_tokens;
    sampling_request_->sampling_result_tokens = &sampling_result_tokens;
    sampling_request_->response = request_target.empty() ? nullptr : &response;
    sampling_request_->request_target =
        std::make_shared<const std::unordered_map<std::string, TargetDescribe>>(request_target);
    sampling_request_->logprobs = std::shared_ptr<std::vector<std::vector<std::pair<int, float>>>>(
        std::shared_ptr<ExecutorInferRequest>{}, &logprobs);
    sampling_request_->ngram_dict = &ngram_dict;
    // BatchShared 采样 gather：指向本请求的共享前缀源 id 表（生命周期同 ExecutorInferRequest）。
    sampling_request_->shared_req_ids = &shared_req_ids;
  }

  // Always update dynamic fields that change per sampling pass.
  sampling_request_->sampling_result_tokens->clear();
  sampling_request_->logits_buf = model_instance ? model_instance->GetLogitsPtr() : nullptr;
  sampling_request_->prompt_scores_buf = model_instance ? model_instance->GetPromptScoresPtr() : nullptr;
  sampling_request_->prompt_scores_capacity = model_instance ? model_instance->GetPromptScoresCapacity() : 0;
  if (frozen_forward_req != nullptr) {
    for (int &token : *frozen_forward_req->forwarding_tokens) {
      if (token == kFastPathPlaceholderTokenId) {
        KLLM_CHECK(!generated_tokens.empty());
        token = generated_tokens.back();
      }
    }
    sampling_request_->logits_custom_length = frozen_forward_req->logits_custom_length;
    sampling_request_->forwarding_tokens = frozen_forward_req->forwarding_tokens.get();
    sampling_request_->input_refit_embedding = frozen_forward_req->input_refit_embedding;
    sampling_request_->response = frozen_forward_req->response;
    sampling_request_->request_target = frozen_forward_req->request_target;
    sampling_request_->logits_offset = frozen_forward_req->logits_offset;
    sampling_request_->sampling_token_num = frozen_forward_req->sampling_token_num;
    sampling_request_->own_logits_row_num = frozen_forward_req->own_logits_row_num;
    sampling_request_->last_step_token_num = frozen_forward_req->last_step_token_num;
  } else {
    sampling_request_->logits_custom_length = logits_custom_length;
    sampling_request_->forwarding_tokens = &forwarding_tokens;
    sampling_request_->response = request_target.empty() ? nullptr : &response;
    sampling_request_->logits_offset = logits_offset;
    sampling_request_->sampling_token_num = sampling_token_num;
    sampling_request_->own_logits_row_num = own_logits_row_num;
    sampling_request_->last_step_token_num = last_step_token_num;
  }
  sampling_request_->enable_mtp_sampler = !enable_main_layers_sampler;
  if (sampling_request_->sampling_config->num_beams > 1) {
    sampling_request_->sampling_config->logprobs_num =
        std::max(sampling_request_->sampling_config->logprobs_num, sampling_request_->sampling_config->num_beams);
    sampling_request_->sampling_config->topk =
        std::max(sampling_request_->sampling_config->topk, sampling_request_->sampling_config->num_beams);
  }

  return sampling_request_.get();
}

}  // namespace ksana_llm
