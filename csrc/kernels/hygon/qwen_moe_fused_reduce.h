/* Copyright 2026 Tencent Inc.  All rights reserved. */
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

namespace ksana_llm {

// Reduce routed BF16 expert outputs, apply the BF16 shared-expert gate, and
// add both branches while retaining the legacy BF16 rounding boundaries.
// `fc2` is contiguous [token_num, routed_topk + 1, hidden_size], with the
// shared expert stored in the final route and hidden_size divisible by four.
hipError_t InvokeQwenMoeFusedSharedReduceBf16(const void* fc2, const void* shared_gate, void* output, size_t token_num,
                                              size_t hidden_size, size_t routed_topk, hipStream_t stream);

// Append one unweighted shared-expert route to routed top-k results.
hipError_t InvokeQwenMoeAppendSharedRoute(const float* routed_weights, const int32_t* routed_ids, float* output_weights,
                                          int32_t* output_ids, size_t token_num, size_t routed_topk,
                                          int32_t shared_expert_id, hipStream_t stream);

}  // namespace ksana_llm
