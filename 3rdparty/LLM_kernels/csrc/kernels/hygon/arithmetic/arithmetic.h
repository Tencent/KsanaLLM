/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU scaled element-wise addition used by AddMulLayer.
==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llm_kernels {
namespace hygon {

// output[i] = input1[i] * scale1 + input2[i] * scale2 — used by AddMulLayer.
template <typename T>
void InvokeMulThenAdd(T* output, const T* input1, const T* input2, float scale1, float scale2, int64_t numel,
                      hipStream_t stream);

}  // namespace hygon
}  // namespace llm_kernels
