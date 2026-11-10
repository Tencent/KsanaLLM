/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llm_kernels {
namespace hygon {

// Element-wise residual add: output = a + b.
// a: [m, n], b: [m, n] (row-major). broadcast_b = false means b matches a row count.
// When broadcast_b = true, b is [n] and added to every row of a.
template <typename T>
void InvokeAddResidual(T* output, const T* a, const T* b, int32_t m, int32_t n, bool broadcast_b, hipStream_t stream);

}  // namespace hygon
}  // namespace llm_kernels
