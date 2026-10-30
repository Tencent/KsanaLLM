/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

// Template-based dispatch layer: every method on TopKWrapper<InT, OutT>
// forwards to the underlying CUDA launcher with matching dtypes. The bottom
// of this file explicitly instantiates the supported (InT, OutT) combination;
// only those instantiations are available at link time.
//
// Current kernels only support (float scores, int32_t indices). The (InT, OutT)
// template parameters are kept so we can extend to half-precision scores without
// changing the API surface on the .cpp layer side.

#include "csrc/kernels/nvidia/others/sglang/main/topk/topk_wrapper.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#include "csrc/kernels/nvidia/others/sglang/main/topk/topk_v2.cuh"

namespace llm_kernels {
namespace nvidia {
namespace topk {

static_assert(kMaxTopK == impl::TopKConfig::kMaxTopK,
              "kMaxTopK in topk_wrapper.h must match impl::TopKConfig::kMaxTopK");

// =============================================================================
// TransformV2
// =============================================================================
template <typename InT, typename OutT>
void TopKWrapper<InT, OutT>::TransformV2(const void* seq_lens, const void* scores, const void* page_table,
                                         void* page_indices_out, void* raw_indices_out, void* metadata,
                                         int64_t score_stride, int64_t page_table_stride, uint32_t batch_size,
                                         uint32_t page_bits, uint32_t max_seq_len, int32_t static_cluster_threshold,
                                         const void* batch_indices, uint32_t extend_len, uint32_t k,
                                         cudaStream_t stream) {
  static_assert(std::is_same_v<InT, float>, "TopKWrapper currently only supports InT == float");
  static_assert(std::is_same_v<OutT, int32_t>, "TopKWrapper currently only supports OutT == int32_t");

  const uint32_t page_size = 1u << page_bits;

  launch_topk_v2(reinterpret_cast<const uint32_t*>(seq_lens), reinterpret_cast<const float*>(scores),
                 reinterpret_cast<const int32_t*>(page_table), reinterpret_cast<int32_t*>(page_indices_out),
                 reinterpret_cast<int32_t*>(raw_indices_out), score_stride, page_table_stride,
                 reinterpret_cast<PlanItem*>(metadata), batch_size, k, page_size, max_seq_len,
                 static_cluster_threshold, reinterpret_cast<const int32_t*>(batch_indices), extend_len, stream);
}

// =============================================================================
// Explicit instantiations — keep in sync with the header doc.
// =============================================================================
template class TopKWrapper<float, int32_t>;

}  // namespace topk
}  // namespace nvidia
}  // namespace llm_kernels
