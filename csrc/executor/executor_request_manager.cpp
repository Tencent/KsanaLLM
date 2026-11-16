/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "executor/executor_request_manager.h"
#include "fmt/format.h"
#include "utils/logger.h"

namespace ksana_llm {

void ExecutorRequestManager::AddInferRequest(int64_t req_id, std::shared_ptr<ExecutorInferRequest> infer_req) {
  std::lock_guard<std::mutex> lock(mutex_);

  // If the request is existed yet, such as recompute, just replace it.
  // First admission is the only chance to inherit NextN coverage from a prefix hit.
  InheritNextnCacheFromPrefixHit(infer_req->spec_state, infer_req->prefix_cache_len);
  cached_requests_[req_id].infer_request = infer_req;
  KLLM_LOG_DEBUG << "req " << req_id << " cached." << std::endl;
}

void ExecutorRequestManager::UpdateInferRequest(int64_t req_id, std::shared_ptr<InferRequestPatch> infer_req_patch) {
  std::lock_guard<std::mutex> lock(mutex_);

  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    KLLM_THROW(fmt::format("Update req {} error, req not cached yet.", req_id));
  }

  auto& executor_request = it->second;

  if (infer_req_patch->forwarding_tokens_offset > executor_request.infer_request->forwarding_tokens.size()) {
    KLLM_LOG_ERROR << "Update req " << req_id << " error, forwarding_tokens_offset "
                   << infer_req_patch->forwarding_tokens_offset << " exceeds cached forwarding_tokens size "
                   << executor_request.infer_request->forwarding_tokens.size()
                   << ", engine and executor state desynced, patch skipped." << std::endl;
    return;
  }

  executor_request.infer_request->infer_stage = infer_req_patch->infer_stage;
  executor_request.infer_request->step = infer_req_patch->step;
  executor_request.infer_request->spec_state.forwarding_tokens_draft_num = infer_req_patch->forwarding_tokens_draft_num;
  executor_request.infer_request->kv_cached_token_num = infer_req_patch->kv_cached_token_num;
  executor_request.infer_request->fa_cached_token_num = infer_req_patch->fa_cached_token_num;
  executor_request.infer_request->kv_from_remote = infer_req_patch->kv_from_remote;
  executor_request.infer_request->is_last_prefill_step = infer_req_patch->is_last_prefill_step;
  executor_request.infer_request->prefix_cache_len = infer_req_patch->prefix_cache_len;
  // NextN 覆盖只在首次 admission（AddInferRequest）继承：patch 更新阶段
  // nextn_prefix_hit_applied 已置位，继承在这里不会再生效。
  executor_request.infer_request->shared_req_ids = infer_req_patch->shared_req_ids;
  executor_request.infer_request->sampling_token_num = infer_req_patch->sampling_token_num;

  // Apply incremental forwarding_tokens update.
  const size_t forwarding_tokens_offset = infer_req_patch->forwarding_tokens_offset;
  auto& forwarding_tokens = executor_request.infer_request->forwarding_tokens;
  if (forwarding_tokens_offset == 0) {
    forwarding_tokens = std::move(infer_req_patch->delta_forwarding_tokens);
  } else {
    // resize() drops any stale tail (e.g. rejected draft tokens) before the delta is copied in.
    forwarding_tokens.resize(forwarding_tokens_offset + infer_req_patch->delta_forwarding_tokens.size());
    std::copy(infer_req_patch->delta_forwarding_tokens.begin(), infer_req_patch->delta_forwarding_tokens.end(),
              forwarding_tokens.begin() + forwarding_tokens_offset);
  }

  // kv_cache_blocks are still transferred in full.
  executor_request.infer_request->kv_cache_blocks = std::move(infer_req_patch->delta_kv_cache_blocks);

  // Transfer full swa_kv_cache_blocks (SWA blocks are always sent in full).
  executor_request.infer_request->swa_kv_cache_blocks = infer_req_patch->swa_kv_cache_blocks;
  executor_request.infer_request->swa_kv_cache_block_idx_offsets = infer_req_patch->swa_kv_cache_block_idx_offsets;
  executor_request.infer_request->mamba_kv_cache_block_id = infer_req_patch->mamba_kv_cache_block_id;

  KLLM_LOG_DEBUG << "req " << req_id << " updated." << std::endl;
}

std::shared_ptr<ExecutorInferRequest> ExecutorRequestManager::GetInferRequest(int64_t req_id) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (auto it = cached_requests_.find(req_id); it != cached_requests_.end()) {
    return it->second.infer_request;
  }
  return nullptr;
}

void ExecutorRequestManager::EraseRequest(int64_t req_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  cached_requests_.erase(req_id);
  KLLM_LOG_DEBUG << "req " << req_id << " erased." << std::endl;
}

}  // namespace ksana_llm
