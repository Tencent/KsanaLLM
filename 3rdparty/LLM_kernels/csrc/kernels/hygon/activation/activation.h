/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llm_kernels {
namespace hygon {

// Fused SiLU-Mul (Swish-GLU) activation for gated MLPs.
// Input layout: [num_tokens, 2 * intermediate_size], arranged as [gate_half | up_half].
// Output layout: [num_tokens, intermediate_size]. For each element:
//   out = silu(gate) * up, where silu(x) = x / (1 + exp(-x)).
template <typename T>
void InvokeSiluMul(T* output, const T* input, int32_t num_tokens, uint32_t intermediate_size, hipStream_t stream);

// Same as above, but gate and up are in two separate row-major [num_tokens, intermediate_size]
// tensors. out = silu(gate) * up.
template <typename T>
void InvokeSiluMulSeparate(T* output, const T* gate, const T* up, int32_t num_tokens, uint32_t intermediate_size,
                           hipStream_t stream);

// output[i] = input[i] * sigmoid(gate[i]); all arrays contain num_elements.
// Supports float, half and bfloat16.
template <typename T>
void InvokeSigmoidGate(T* output, const T* input, const T* gate, size_t num_elements, hipStream_t stream);

template <typename T>
void InvokeSigmoid(T* inout, size_t num_elements, hipStream_t stream);

}  // namespace hygon
}  // namespace llm_kernels
