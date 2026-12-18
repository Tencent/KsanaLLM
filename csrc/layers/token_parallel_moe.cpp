/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>

#include "layers/base_moe_layer.h"
#include "device/device_utils.h"
#include "utils/logger.h"

namespace ksana_llm {

void BaseMoeLayer::SplitMoEInputByToken(const Tensor* hidden_states, const Tensor* gating_output, Tensor& local_hidden,
                                        Tensor& local_gating) {
  // Use GetTensorParallelSize() directly: tp_size_ may not be initialized in some Init paths.
  const size_t effective_tp = context_->global->GetTensorParallelSize();
  const size_t num_tokens = hidden_states->shape[0];
  const size_t chunk_size = TokenParallelChunkSize(num_tokens, effective_tp);
  const size_t hidden_size = hidden_states->shape[1];
  const size_t token_offset = TokenParallelTokenOffset(rank_, num_tokens, effective_tp);
  const size_t go_cols = gating_output->shape.size() >= 2 ? gating_output->shape[1] : 1;

  // Stored so GatherMoEOutput can truncate the padded result.
  original_num_tokens_ = num_tokens;

  if (num_tokens % effective_tp == 0) {
    local_hidden = hidden_states->GetView({chunk_size, hidden_size}, token_offset * hidden_size);
    local_gating = gating_output->GetView({chunk_size, go_cols}, token_offset * go_cols);
  } else {
    // Pad to equal chunks (required by ncclAllGather): copy valid tokens, zero-fill the rest.
    const size_t valid_tokens = (token_offset < num_tokens) ? std::min(chunk_size, num_tokens - token_offset) : 0;
    const size_t hs_dtype_size = hidden_states->GetDTypeSize();
    const size_t go_dtype_size = gating_output->GetDTypeSize();
    Stream& stream = context_->device->GetPrimaryComputeStream();

    local_hidden = Tensor(hidden_states->location, hidden_states->dtype, {chunk_size, hidden_size});
    local_gating = Tensor(gating_output->location, gating_output->dtype, {chunk_size, go_cols});

    if (valid_tokens > 0) {
      MemcpyAsync(
          local_hidden.GetPtr<void>(),
          reinterpret_cast<const uint8_t*>(hidden_states->GetPtr<void>()) + token_offset * hidden_size * hs_dtype_size,
          valid_tokens * hidden_size * hs_dtype_size, MEMCPY_DEVICE_TO_DEVICE, stream);
      MemcpyAsync(
          local_gating.GetPtr<void>(),
          reinterpret_cast<const uint8_t*>(gating_output->GetPtr<void>()) + token_offset * go_cols * go_dtype_size,
          valid_tokens * go_cols * go_dtype_size, MEMCPY_DEVICE_TO_DEVICE, stream);
    }
    if (valid_tokens < chunk_size) {
      MemsetAsync(reinterpret_cast<uint8_t*>(local_hidden.GetPtr<void>()) + valid_tokens * hidden_size * hs_dtype_size,
                  0, (chunk_size - valid_tokens) * hidden_size * hs_dtype_size, stream);
      MemsetAsync(reinterpret_cast<uint8_t*>(local_gating.GetPtr<void>()) + valid_tokens * go_cols * go_dtype_size, 0,
                  (chunk_size - valid_tokens) * go_cols * go_dtype_size, stream);
    }
  }
}

size_t BaseMoeLayer::LocalTokenNum(size_t num_tokens) const {
  if (!IsTokenParallelMoeEnabled()) return num_tokens;
  const size_t effective_tp = context_->global->GetTensorParallelSize();
  const size_t token_offset = TokenParallelTokenOffset(rank_, original_num_tokens_, effective_tp);
  if (token_offset >= original_num_tokens_) return 0;
  return std::min(num_tokens, original_num_tokens_ - token_offset);
}

Status BaseMoeLayer::GatherMoEOutput(Tensor* output, Tensor* workspace) {
  KLLM_LOG_DEBUG << fmt::format("GatherMoEOutput rank={} chunk={} hidden={} tp={} orig_tokens={}", rank_,
                                output->shape[0], output->shape[1], context_->global->GetTensorParallelSize(),
                                original_num_tokens_);
  return TokenParallelAllGather(output, workspace, original_num_tokens_, context_, rank_);
}

Status BaseMoeLayer::CheckDispatchRecvRows(size_t recv_rows, size_t layer_idx) const {
  if (dispatch_recv_capacity_rows_ == 0 || recv_rows <= dispatch_recv_capacity_rows_) {
    return Status();
  }
  return Status(RetCode::RET_INFER_FAILED,
                fmt::format("DeepEP dispatch recv rows out of bounds: layer={} rank={} recv_rows={} "
                            "capacity_rows={} tp={}. This means the collective was paired across "
                            "mismatched forward steps (moe_recv_counter inflated), or the recv "
                            "buffer capacity upper bound is wrong.",
                            layer_idx, rank_, recv_rows, dispatch_recv_capacity_rows_,
                            context_->global->GetTensorParallelSize()));
}

}  // namespace ksana_llm
