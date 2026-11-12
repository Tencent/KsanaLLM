/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/topk_layer.h"

#include "csrc/kernels/nvidia/others/sglang/main/dsa/kpool_topk_transform.h"
#include "csrc/kernels/nvidia/others/sglang/main/topk/topk_wrapper.h"
#include "device/nvidia/cuda_utils.h"
#include "utils/logger.h"

namespace ksana_llm {

using llm_kernels::nvidia::topk::kMaxTopK;
using llm_kernels::nvidia::topk::TopKWrapper;

Status TopKLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                       std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);

  // Parameter extraction (positional).
  int param_idx = 0;
  k_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(k_ > 0 && k_ <= kMaxTopK,
                       fmt::format("TopKLayer: unsupported k={} (must be in (0, {}])", k_, kMaxTopK));
  pool_size_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(pool_size_ > 0, fmt::format("TopKLayer: pool_size must be > 0, got {}", pool_size_));
  const uint32_t block_size = std::any_cast<uint32_t>(parameters[param_idx++]);
  KLLM_CHECK(block_size > 0 && (block_size & (block_size - 1)) == 0);
  page_bits_ = static_cast<uint32_t>(__builtin_ctz(block_size));

  return Status();
}

// V2 is the only supported path; all k values up to kMaxTopK(=2048) are handled by TransformV2.
Status TopKLayer::ForwardDispatch(const Tensor* scores, const Tensor* row_starts, const Tensor* row_ends,
                                  const Tensor* page_table, const Tensor* workspace, const Tensor* metadata,
                                  Tensor* output, const Tensor* batch_indices, const LayerExecContext& exec_ctx) {
  const int64_t workspace_stride_bytes = static_cast<int64_t>(workspace->shape[1]) * sizeof(int32_t);
  return ForwardV2(scores, row_ends, page_table, workspace, workspace_stride_bytes, metadata, output, batch_indices,
                   exec_ctx);
}

Status TopKLayer::Forward(const Tensor* scores, const Tensor* seq_lens, const Tensor* page_table,
                          const Tensor* metadata, Tensor* output, const Tensor* batch_indices,
                          const LayerExecContext& exec_ctx) {
  return ForwardV2(scores, seq_lens, page_table, metadata, 0, metadata, output, batch_indices, exec_ctx);
}

// ---------------------------------------------------------------------------
// Multi-path v2 (topk_v2.cuh)
// ---------------------------------------------------------------------------
Status TopKLayer::ForwardV2(const Tensor* scores, const Tensor* seq_lens, const Tensor* page_table,
                            const Tensor* workspace, int64_t workspace_stride_bytes, const Tensor* metadata,
                            Tensor* output, const Tensor* batch_indices, const LayerExecContext& exec_ctx) {
  const uint32_t num_works = static_cast<uint32_t>(scores->shape[0]);
  const int64_t score_stride = static_cast<int64_t>(scores->shape[1]);
  const uint32_t num_batches = static_cast<uint32_t>(page_table->shape[0]);
  // Zero-work launch guard. scores->shape[0] == 0 (or an empty page table) reaches the kernel
  // launcher with batch_size == 0, which builds a grid of {0, ...}; CUDA rejects that with
  // "invalid argument". The launch is a no-op anyway, but the rejected launch leaves the error
  // pending in the thread's last-error slot — and since most KsanaLLM kernels never check their
  // launches, it later surfaces at an unrelated CUDA_CHECK_LAST_ERROR and aborts the executor.
  // It also avoids the unguarded `num_works / num_batches` below (division by zero when the page
  // table has no rows). Nothing to compute for an empty row set: record the shape and return.
  if (num_works == 0 || num_batches == 0) {
    output->shape = {static_cast<size_t>(num_works), static_cast<size_t>(k_)};
    return Status();
  }

  const int64_t page_table_stride = static_cast<int64_t>(page_table->shape[1]);

  auto stream = context_->device->GetPrimaryComputeStream().Get();

  const int32_t* batch_indices_ptr = nullptr;
  uint32_t extend_len;
  if (batch_indices != nullptr) {
    batch_indices_ptr = batch_indices->GetPtr<int32_t>();
    extend_len = 0;
  } else {
    extend_len = num_works / num_batches;
  }

  CUDA_CHECK_LAST_ERROR(TopKWrapper<float, int32_t>::TransformV2(
      seq_lens->GetPtr<void>(), scores->GetPtr<void>(), page_table->GetPtr<void>(), output->GetPtr<void>(),
      /*raw_indices=*/nullptr, metadata->GetPtr<void>(),
      score_stride, page_table_stride, num_works, page_bits_, /*max_seq_len*/ score_stride,
      /*static_cluster_threshold=*/-1, batch_indices_ptr, extend_len, k_, stream));

  output->shape = {num_works, k_};
  output->dtype = DataType::TYPE_INT32;
  return Status();
}

// ---------------------------------------------------------------------------
// KPool path (dsa/kpool_topk_transform.cu)
// ---------------------------------------------------------------------------
Status TopKLayer::ForwardKPool(const Tensor* scores, const Tensor* lengths, const Tensor* seq_lens,
                               const Tensor* page_table, Tensor* output, const Tensor* batch_indices,
                               const LayerExecContext& exec_ctx) {
  const uint32_t num_works = static_cast<uint32_t>(scores->shape[0]);
  const int64_t score_stride = static_cast<int64_t>(scores->shape[1]);
  const uint32_t num_batches = static_cast<uint32_t>(page_table->shape[0]);
  // Zero-work launch guard. scores->shape[0] == 0 (or an empty page table) reaches the kernel
  // launcher with batch_size == 0, which builds a grid of {0, ...}; CUDA rejects that with
  // "invalid argument". The launch is a no-op anyway, but the rejected launch leaves the error
  // pending in the thread's last-error slot — and since most KsanaLLM kernels never check their
  // launches, it later surfaces at an unrelated CUDA_CHECK_LAST_ERROR and aborts the executor.
  // It also avoids the unguarded `num_works / num_batches` below (division by zero when the page
  // table has no rows). Nothing to compute for an empty row set: record the shape and return.
  if (num_works == 0 || num_batches == 0) {
    output->shape = {static_cast<size_t>(num_works), static_cast<size_t>(k_)};
    return Status();
  }

  const int64_t page_table_stride = static_cast<int64_t>(page_table->shape[1]);
  const int32_t out_cols = static_cast<int32_t>(output->shape[1]);

  auto stream = context_->device->GetPrimaryComputeStream().Get();

  const int32_t* batch_indices_ptr = nullptr;
  uint32_t extend_len;
  if (batch_indices != nullptr) {
    batch_indices_ptr = batch_indices->GetPtr<int32_t>();
    extend_len = 0;
  } else {
    extend_len = num_works / num_batches;
  }

  CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::kpool::launch_kpool_topk_transform(
      scores->GetPtr<float>(),           // score
      score_stride,                      // score_stride
      lengths->GetPtr<int32_t>(),        // lengths
      output->GetPtr<int32_t>(),         // dst_token_indices
      static_cast<int64_t>(out_cols),    // dst_stride (contiguous)
      static_cast<int32_t>(pool_size_),  // pool_size
      out_cols,                          // out_cols
      page_table->GetPtr<int32_t>(),     // page_table
      page_table_stride,                 // page_table_stride
      page_bits_,                        // page_bits
      batch_indices_ptr,                 // batch_indices
      extend_len,                        // extend_len
      nullptr,                           // row_starts (nullptr => 0)
      seq_lens->GetPtr<int32_t>(),       // seq_lens
      num_works,                         // batch_size
      stream));

  output->shape = {num_works, static_cast<size_t>(out_cols)};
  output->dtype = DataType::TYPE_INT32;
  return Status();
}

}  // namespace ksana_llm
