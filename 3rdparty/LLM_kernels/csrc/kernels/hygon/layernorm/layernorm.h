/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_bfloat16.h>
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

template <typename T>
void InvokeFusedAddRMSNorm(T* output, const T* input, T* residual, const T* gamma, float eps, int32_t num_tokens,
                           uint32_t hidden_units, hipStream_t stream);

// LayerNorm without bias: out = (x - mean) / sqrt(var + eps) * gamma.
// Variance uses the population denominator, matching torch.nn.LayerNorm.
template <typename T>
void InvokeLayerNorm(T* output, const T* input, const T* gamma, float eps, int32_t num_tokens, uint32_t hidden_units,
                     hipStream_t stream);

// Qwen GDN: FP32 RMSNorm(core) * SiLU(z), accumulated in FP32 and stored as BF16.
// core/output are [num_tokens, num_heads, 128]. z is the BF16 gate slice of
// packed QKVZ, with z_token_stride measured in BF16 elements.
void InvokeQwenGdnGatedRMSNormBf16(hip_bfloat16* output, const hip_bfloat16* core, const hip_bfloat16* z,
                                   const hip_bfloat16* gamma, float eps, int32_t num_tokens, int32_t num_heads,
                                   int32_t z_token_stride, hipStream_t stream);

}  // namespace hygon
}  // namespace llm_kernels
