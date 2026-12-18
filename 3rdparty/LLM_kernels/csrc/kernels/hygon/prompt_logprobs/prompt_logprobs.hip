/* Copyright 2026 Tencent Inc.  All rights reserved.

Fused target-token probability reduction. One block processes one logits row.
==============================================================================*/
#include "prompt_logprobs.h"

#include <hip/hip_fp16.h>

#include <cfloat>
#include <cmath>
#include <cstddef>

namespace llm_kernels {
namespace hygon {
namespace {

template <typename T>
__device__ __forceinline__ float LoadAsFloat(T value) {
  return static_cast<float>(value);
}

template <typename T>
__global__ void PromptScoreKernel(const T* __restrict__ logits, const int32_t* __restrict__ target_ids,
                                  int32_t vocab_size, int32_t vocab_stride, float* __restrict__ output) {
  extern __shared__ float shared[];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const T* row_logits = logits + static_cast<size_t>(row) * vocab_stride;

  float thread_max = -FLT_MAX;
  for (int32_t column = static_cast<int32_t>(threadIdx.x); column < vocab_size;
       column += static_cast<int32_t>(blockDim.x)) {
    thread_max = fmaxf(thread_max, LoadAsFloat(row_logits[column]));
  }
  shared[threadIdx.x] = thread_max;
  __syncthreads();

  for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float row_max = shared[0];
  // All waves must finish reading the maximum before wave 0 reuses shared[0] for the sum.
  __syncthreads();

  float thread_sum = 0.0f;
  for (int32_t column = static_cast<int32_t>(threadIdx.x); column < vocab_size;
       column += static_cast<int32_t>(blockDim.x)) {
    thread_sum += expf(LoadAsFloat(row_logits[column]) - row_max);
  }
  shared[threadIdx.x] = thread_sum;
  __syncthreads();

  for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] += shared[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const int32_t target_id = target_ids[row];
    const float target_logit = LoadAsFloat(row_logits[target_id]);
    output[row] = expf(target_logit - row_max) * (1.0f / shared[0]);
  }
}

__global__ void ExpandPromptScoresKernel(const float* __restrict__ unique_scores,
                                         const int32_t* __restrict__ output_to_unique, int32_t output_count,
                                         float* __restrict__ output) {
  const int32_t index = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < output_count) {
    output[index] = unique_scores[output_to_unique[index]];
  }
}

__global__ void SoftmaxKernel(float* logits, int32_t vocab_size) {
  extern __shared__ float shared[];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  float* row_logits = logits + static_cast<size_t>(row) * vocab_size;

  float thread_max = -FLT_MAX;
  for (int32_t column = static_cast<int32_t>(threadIdx.x); column < vocab_size;
       column += static_cast<int32_t>(blockDim.x)) {
    thread_max = fmaxf(thread_max, row_logits[column]);
  }
  shared[threadIdx.x] = thread_max;
  __syncthreads();

  for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float row_max = shared[0];
  // The maximum and sum reductions share storage across waves.
  __syncthreads();

  float thread_sum = 0.0f;
  for (int32_t column = static_cast<int32_t>(threadIdx.x); column < vocab_size;
       column += static_cast<int32_t>(blockDim.x)) {
    thread_sum += expf(row_logits[column] - row_max);
  }
  shared[threadIdx.x] = thread_sum;
  __syncthreads();

  for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] += shared[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inverse_sum = 1.0f / shared[0];

  for (int32_t column = static_cast<int32_t>(threadIdx.x); column < vocab_size;
       column += static_cast<int32_t>(blockDim.x)) {
    row_logits[column] = expf(row_logits[column] - row_max) * inverse_sum;
  }
}

__global__ void CopyElementsKernel(float* const* source_ptrs, float* output, int32_t count) {
  const int32_t index = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < count) {
    output[index] = *source_ptrs[index];
  }
}

}  // namespace

void InvokePromptProbabilities(const float* logits, const int32_t* target_ids, int32_t row_count, int32_t vocab_size,
                               float* output, hipStream_t stream) {
  if (logits == nullptr || target_ids == nullptr || output == nullptr || row_count <= 0 || vocab_size <= 0) {
    return;
  }
  constexpr uint32_t kThreads = 256;
  PromptScoreKernel<float><<<static_cast<uint32_t>(row_count), kThreads, kThreads * sizeof(float), stream>>>(
      logits, target_ids, vocab_size, vocab_size, output);
}

void InvokePromptProbabilitiesFp16(const void* logits, const int32_t* target_ids, int32_t row_count, int32_t vocab_size,
                                   int32_t vocab_stride, float* output, hipStream_t stream) {
  if (logits == nullptr || target_ids == nullptr || output == nullptr || row_count <= 0 || vocab_size <= 0 ||
      vocab_stride < vocab_size) {
    return;
  }
  constexpr uint32_t kThreads = 256;
  PromptScoreKernel<__half><<<static_cast<uint32_t>(row_count), kThreads, kThreads * sizeof(float), stream>>>(
      static_cast<const __half*>(logits), target_ids, vocab_size, vocab_stride, output);
}

void InvokeExpandPromptScores(const float* unique_scores, const int32_t* output_to_unique, int32_t output_count,
                              float* output, hipStream_t stream) {
  if (unique_scores == nullptr || output_to_unique == nullptr || output == nullptr || output_count <= 0) {
    return;
  }
  constexpr uint32_t kThreads = 256;
  const uint32_t blocks = (static_cast<uint32_t>(output_count) + kThreads - 1) / kThreads;
  ExpandPromptScoresKernel<<<blocks, kThreads, 0, stream>>>(unique_scores, output_to_unique, output_count, output);
}

void InvokeSoftmax(float* logits, int32_t row_count, int32_t vocab_size, hipStream_t stream) {
  if (logits == nullptr || row_count <= 0 || vocab_size <= 0) {
    return;
  }
  constexpr uint32_t kThreads = 256;
  SoftmaxKernel<<<static_cast<uint32_t>(row_count), kThreads, kThreads * sizeof(float), stream>>>(logits, vocab_size);
}

void InvokeCopyElements(float* const* source_ptrs, float* output, int32_t count, hipStream_t stream) {
  if (source_ptrs == nullptr || output == nullptr || count <= 0) {
    return;
  }
  constexpr uint32_t kThreads = 256;
  const uint32_t blocks = (static_cast<uint32_t>(count) + kThreads - 1) / kThreads;
  CopyElementsKernel<<<blocks, kThreads, 0, stream>>>(source_ptrs, output, count);
}

}  // namespace hygon
}  // namespace llm_kernels
