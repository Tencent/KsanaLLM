/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/topk_layer.h"

#include "csrc/kernels/nvidia/others/sglang/main/dsa/kpool_topk_transform.h"
#include "csrc/kernels/nvidia/others/sglang/main/topk/topk_wrapper.h"
#include "device/nvidia/cuda_utils.h"
#include "utils/logger.h"

namespace ksana_llm {

using llm_kernels::nvidia::topk::TopKWrapper;
using llm_kernels::nvidia::topk::kMaxTopK;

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

Status TopKLayer::Forward(const Tensor* scores, const Tensor* seq_lens, const Tensor* page_table,
                          const Tensor* metadata, Tensor* output, const Tensor* batch_indices,
                          const LayerExecContext& exec_ctx) {
  const uint32_t num_works = static_cast<uint32_t>(scores->shape[0]);
  const int64_t score_stride = static_cast<int64_t>(scores->shape[1]);
  const uint32_t num_batches = static_cast<uint32_t>(page_table->shape[0]);
  const int64_t page_table_stride = static_cast<int64_t>(page_table->shape[1]);

  const int32_t* batch_indices_ptr = nullptr;
  uint32_t extend_len;
  if (batch_indices != nullptr) {
    batch_indices_ptr = batch_indices->GetPtr<int32_t>();
    extend_len = 0;
  } else {
    extend_len = num_works / num_batches;
  }

  auto stream = context_->device->GetPrimaryComputeStream().Get();

  CUDA_CHECK_LAST_ERROR(TopKWrapper<float, int32_t>::TransformV2(
      seq_lens->GetPtr<void>(), scores->GetPtr<void>(), page_table->GetPtr<void>(), output->GetPtr<void>(),
      metadata->GetPtr<void>(), score_stride, page_table_stride, num_works, page_bits_, /*max_seq_len*/ score_stride,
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
