/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU argmax for greedy sampling — Phase-2 scaffolding.
==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace llm_kernels {
namespace hygon {

// input: [batch_size, vocab_size] row-major. output: [batch_size] uint32_t.
// Ties select the smallest index; rows containing only NaN or -infinity return index 0.
template <typename T>
void InvokeArgMax(const T* input, const int32_t batch_size, const int32_t vocab_size, uint32_t* output,
                  hipStream_t stream);

}  // namespace hygon
}  // namespace llm_kernels
