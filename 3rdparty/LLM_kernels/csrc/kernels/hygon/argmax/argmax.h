/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU argmax for greedy sampling — Phase-2 scaffolding.
==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llm_kernels {
namespace hygon {

constexpr int32_t kArgMaxBlocksPerRow = 32;

inline size_t GetArgMaxWorkspaceSize(int32_t max_batch_size) {
  return max_batch_size <= 0
             ? 0
             : static_cast<size_t>(max_batch_size) * kArgMaxBlocksPerRow * (sizeof(float) + sizeof(uint32_t));
}

// input: [batch_size, vocab_size] row-major. output: [batch_size] uint32_t.
// Ties select the smallest index; rows containing only NaN or -infinity return index 0.
template <typename T>
void InvokeArgMax(const T* input, const int32_t batch_size, const int32_t vocab_size, uint32_t* output,
                  hipStream_t stream, void* workspace = nullptr);

}  // namespace hygon
}  // namespace llm_kernels
