/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llm_kernels {
namespace hygon {

// RMSNorm: out = x / sqrt(mean(x^2) + eps) * gamma.
// Input/output are [num_tokens, hidden_units], gamma is [hidden_units].
template <typename T>
void InvokeRMSNorm(T* output, const T* input, const T* gamma, float eps, int32_t num_tokens, uint32_t hidden_units,
                   hipStream_t stream);

// LayerNorm without bias: out = (x - mean) / sqrt(var + eps) * gamma.
// Variance uses the population denominator, matching torch.nn.LayerNorm.
template <typename T>
void InvokeLayerNorm(T* output, const T* input, const T* gamma, float eps, int32_t num_tokens, uint32_t hidden_units,
                     hipStream_t stream);

}  // namespace hygon
}  // namespace llm_kernels
