/* Copyright 2026 Tencent Inc.  All rights reserved.

Greedy argmax over the last dim. One block per batch row, cooperative
reduction within the block (power-of-two sweep using shared memory). Input is
[batch, vocab]; output is a [batch] uint32 of indices.
==============================================================================*/
#include "argmax.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <cmath>

namespace llm_kernels {
namespace hygon {

namespace {
__device__ inline float ToFloat(float x) { return x; }
__device__ inline float ToFloat(__half x) { return __half2float(x); }
__device__ inline float ToFloat(hip_bfloat16 x) { return static_cast<float>(x); }
__device__ inline bool IsBetter(float candidate_value, uint32_t candidate_index, float current_value,
                                uint32_t current_index) {
  return candidate_value > current_value || (candidate_value == current_value && candidate_index < current_index);
}
}  // namespace

// Block does a strided sweep over [vocab] then a tree reduction to find argmax. Shared memory
// holds `threads_per_block` (val, idx) pairs.
template <typename T>
__global__ void ArgMaxKernel(const T* __restrict__ input, int32_t vocab, uint32_t* __restrict__ output) {
  extern __shared__ unsigned char smem[];
  float* s_val = reinterpret_cast<float*>(smem);
  uint32_t* s_idx = reinterpret_cast<uint32_t*>(s_val + blockDim.x);

  const int row = blockIdx.x;
  const T* row_ptr = input + static_cast<size_t>(row) * vocab;

  float best_val = -INFINITY;
  uint32_t best_idx = UINT32_MAX;
  for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
    float v = ToFloat(row_ptr[i]);
    if (IsBetter(v, static_cast<uint32_t>(i), best_val, best_idx)) {
      best_val = v;
      best_idx = static_cast<uint32_t>(i);
    }
  }
  s_val[threadIdx.x] = best_val;
  s_idx[threadIdx.x] = best_idx;
  __syncthreads();

  for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      float v0 = s_val[threadIdx.x];
      float v1 = s_val[threadIdx.x + stride];
      if (v1 > v0 || (v1 == v0 && s_idx[threadIdx.x + stride] < s_idx[threadIdx.x])) {
        s_val[threadIdx.x] = v1;
        s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    output[row] = s_idx[0] == UINT32_MAX ? 0 : s_idx[0];
  }
}

// Stage 1 spreads each vocabulary row over multiple blocks. Consecutive
// threads read consecutive elements, while successive iterations advance by
// the complete row grid. This turns the large-vocabulary greedy path from one
// long-running block into a bandwidth-parallel reduction.
template <typename T>
__global__ void ArgMaxStage1Kernel(const T* __restrict__ input, int32_t vocab, float* __restrict__ partial_values,
                                   uint32_t* __restrict__ partial_indices) {
  extern __shared__ unsigned char smem[];
  float* s_val = reinterpret_cast<float*>(smem);
  uint32_t* s_idx = reinterpret_cast<uint32_t*>(s_val + blockDim.x);

  const int row = blockIdx.x / kArgMaxBlocksPerRow;
  const int row_block = blockIdx.x % kArgMaxBlocksPerRow;
  const T* row_ptr = input + static_cast<size_t>(row) * vocab;

  float best_val = -INFINITY;
  uint32_t best_idx = UINT32_MAX;
  for (int i = row_block * blockDim.x + threadIdx.x; i < vocab; i += kArgMaxBlocksPerRow * blockDim.x) {
    const float value = ToFloat(row_ptr[i]);
    const uint32_t index = static_cast<uint32_t>(i);
    if (IsBetter(value, index, best_val, best_idx)) {
      best_val = value;
      best_idx = index;
    }
  }
  s_val[threadIdx.x] = best_val;
  s_idx[threadIdx.x] = best_idx;
  __syncthreads();

  for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride &&
        IsBetter(s_val[threadIdx.x + stride], s_idx[threadIdx.x + stride], s_val[threadIdx.x], s_idx[threadIdx.x])) {
      s_val[threadIdx.x] = s_val[threadIdx.x + stride];
      s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const size_t partial_offset = static_cast<size_t>(row) * kArgMaxBlocksPerRow + row_block;
    partial_values[partial_offset] = s_val[0];
    partial_indices[partial_offset] = s_idx[0];
  }
}

__global__ void ArgMaxStage2Kernel(const float* __restrict__ partial_values,
                                   const uint32_t* __restrict__ partial_indices, uint32_t* __restrict__ output) {
  constexpr uint32_t kThreads = 64;
  __shared__ float s_val[kThreads];
  __shared__ uint32_t s_idx[kThreads];
  const int row = blockIdx.x;

  float best_val = -INFINITY;
  uint32_t best_idx = UINT32_MAX;
  if (threadIdx.x < kArgMaxBlocksPerRow) {
    const size_t offset = static_cast<size_t>(row) * kArgMaxBlocksPerRow + threadIdx.x;
    best_val = partial_values[offset];
    best_idx = partial_indices[offset];
  }
  s_val[threadIdx.x] = best_val;
  s_idx[threadIdx.x] = best_idx;
  __syncthreads();

  for (unsigned stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride &&
        IsBetter(s_val[threadIdx.x + stride], s_idx[threadIdx.x + stride], s_val[threadIdx.x], s_idx[threadIdx.x])) {
      s_val[threadIdx.x] = s_val[threadIdx.x + stride];
      s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    output[row] = s_idx[0] == UINT32_MAX ? 0 : s_idx[0];
  }
}

template <typename T>
void InvokeArgMax(const T* input, const int32_t batch_size, const int32_t vocab_size, uint32_t* output,
                  hipStream_t stream, void* workspace) {
  if (batch_size <= 0 || vocab_size <= 0) return;
  const uint32_t threads = 256;
  const size_t shared_bytes = threads * (sizeof(float) + sizeof(uint32_t));
  // Small rows do not expose enough work to amortize a second launch. A null
  // workspace is also the compatibility and emergency fallback path.
  if (workspace == nullptr || vocab_size < kArgMaxBlocksPerRow * static_cast<int32_t>(threads)) {
    ArgMaxKernel<T><<<static_cast<uint32_t>(batch_size), threads, shared_bytes, stream>>>(input, vocab_size, output);
    return;
  }

  const size_t partial_count = static_cast<size_t>(batch_size) * kArgMaxBlocksPerRow;
  float* partial_values = static_cast<float*>(workspace);
  uint32_t* partial_indices = reinterpret_cast<uint32_t*>(partial_values + partial_count);
  const uint32_t stage1_blocks = static_cast<uint32_t>(batch_size) * kArgMaxBlocksPerRow;
  ArgMaxStage1Kernel<T>
      <<<stage1_blocks, threads, shared_bytes, stream>>>(input, vocab_size, partial_values, partial_indices);
  ArgMaxStage2Kernel<<<static_cast<uint32_t>(batch_size), 64, 0, stream>>>(partial_values, partial_indices, output);
}

template void InvokeArgMax<float>(const float*, const int32_t, const int32_t, uint32_t*, hipStream_t, void*);
template void InvokeArgMax<__half>(const __half*, const int32_t, const int32_t, uint32_t*, hipStream_t, void*);
template void InvokeArgMax<hip_bfloat16>(const hip_bfloat16*, const int32_t, const int32_t, uint32_t*, hipStream_t,
                                         void*);

}  // namespace hygon
}  // namespace llm_kernels
