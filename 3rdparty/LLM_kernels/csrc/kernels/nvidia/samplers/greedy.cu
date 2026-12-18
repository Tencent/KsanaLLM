/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include "greedy.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/cub.cuh>

#include "csrc/utils/nvidia/cuda_utils.h"

using namespace llm_kernels::utils;

namespace llm_kernels {
namespace nvidia {

// Preserve the original 512-thread tree's tie order, including across warps.
template <typename T>
__device__ __forceinline__ void SelectArgMax(T other_value, uint32_t other_index, T& value, uint32_t& index) {
  constexpr uint32_t kThreadMask = DEFAULT_CUDA_BLOCK_THREADS_NUM - 1;
  if (value < other_value ||
      (value == other_value && __brev(other_index & kThreadMask) < __brev(index & kThreadMask))) {
    value = other_value;
    index = other_index;
  }
}

template <typename T>
__global__ void InvokeNewArgMaxReduceKernel(const T* input, const int32_t batch_size, const int32_t vocab_size,
                                            uint32_t* result) {
  constexpr uint32_t kThreads = DEFAULT_CUDA_BLOCK_THREADS_NUM;
  constexpr uint32_t kTileSize = 4;
  constexpr uint32_t kWarps = kThreads / DEFAULT_CUDA_WARP_SIZE;
  static_assert(kThreads == 512, "Argmax tie order depends on the original 512-thread scan.");
  __shared__ T warp_values[kWarps];
  __shared__ uint32_t warp_indices[kWarps];

  const uint32_t row = blockIdx.x;
  const T* __restrict__ d_value = input + row * vocab_size;
  uint32_t max_id = 0u;
  T max_value = NegativeInfinity<T>();

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  const uint32_t vocab = static_cast<uint32_t>(vocab_size);
  const uint32_t full_tiles_end = vocab / (kThreads * kTileSize) * (kThreads * kTileSize);
  for (uint32_t offset = 0; offset < full_tiles_end; offset += kThreads * kTileSize) {
    T values[kTileSize];
#pragma unroll
    for (uint32_t i = 0; i < kTileSize; ++i) {
      values[i] = d_value[offset + threadIdx.x + i * kThreads];
    }
#pragma unroll
    for (uint32_t i = 0; i < kTileSize; ++i) {
      if (max_value < values[i]) {
        max_value = values[i];
        max_id = offset + threadIdx.x + i * kThreads;
      }
    }
  }
#pragma unroll
  for (uint32_t i = 0; i < kTileSize; ++i) {
    const uint32_t index = full_tiles_end + threadIdx.x + i * kThreads;
    if (index < vocab) {
      const T value = d_value[index];
      if (max_value < value) {
        max_value = value;
        max_id = index;
      }
    }
  }

  T value = max_value;
#pragma unroll
  for (uint32_t offset = DEFAULT_CUDA_HALF_WARP_SIZE; offset > 0; offset >>= 1) {
    const T other_value = __shfl_down_sync(0xffffffff, value, offset);
    const uint32_t other_index = __shfl_down_sync(0xffffffff, max_id, offset);
    SelectArgMax(other_value, other_index, value, max_id);
  }

  const uint32_t lane = threadIdx.x % DEFAULT_CUDA_WARP_SIZE;
  const uint32_t warp = threadIdx.x / DEFAULT_CUDA_WARP_SIZE;
  if (lane == 0) {
    warp_values[warp] = value;
    warp_indices[warp] = max_id;
  }
  __syncthreads();

  if (warp == 0) {
    value = lane < kWarps ? warp_values[lane] : NegativeInfinity<T>();
    max_id = lane < kWarps ? warp_indices[lane] : 0u;
#pragma unroll
    for (uint32_t offset = DEFAULT_CUDA_HALF_WARP_SIZE; offset > 0; offset >>= 1) {
      const T other_value = __shfl_down_sync(0xffffffff, value, offset);
      const uint32_t other_index = __shfl_down_sync(0xffffffff, max_id, offset);
      SelectArgMax(other_value, other_index, value, max_id);
    }
    if (lane == 0) {
      result[row] = max_id;
    }
  }
}

template <typename T>
using ArgMaxPair = cub::KeyValuePair<int, T>;  // (idx, val)

template <typename T>
__global__ void InvokeArgMaxReduceKernel(const T* input, const int32_t batch_size, const int32_t vocab_size,
                                         uint32_t* result) {
  using BlockReduce = cub::BlockReduce<ArgMaxPair<T>, DEFAULT_CUDA_BLOCK_THREADS_NUM>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  // First reduce in each thread.
  const int offset = blockIdx.x * vocab_size;
  int idx = 0;
  T val = input[offset];
  for (int compare_idx = threadIdx.x; compare_idx < vocab_size; compare_idx += blockDim.x) {
    T compare_val = input[offset + compare_idx];
    if (val < compare_val) {
      idx = compare_idx;
      val = compare_val;
    }
  }

  // Then reduce in the block.
  cub::ArgMax argmax_op;
  idx = BlockReduce(temp_storage).Reduce(ArgMaxPair<T>{idx, val}, argmax_op).key;

  // Write result to global memory.
  if (threadIdx.x == 0) {
    result[blockIdx.x] = idx;
  }
}

template <typename T>
void InvokeArgMaxReduce(const T* input, const int32_t batch_size, const int32_t vocab_size, uint32_t* result,
                        cudaStream_t& stream) {
  dim3 grid(batch_size);
  dim3 block(DEFAULT_CUDA_BLOCK_THREADS_NUM);

  constexpr auto kernel = InvokeNewArgMaxReduceKernel<T>;
  LAUNCH_KERNEL_WITH_PDL(kernel, grid, block, 0, stream, input, batch_size, vocab_size, result);
}

#define INSTANTIATE_INVOKE_ARG_MAX_REDUCE(T)                                                           \
  template void InvokeArgMaxReduce(const T* input, const int32_t batch_size, const int32_t vocab_size, \
                                   uint32_t* result, cudaStream_t& stream);

INSTANTIATE_INVOKE_ARG_MAX_REDUCE(float);
INSTANTIATE_INVOKE_ARG_MAX_REDUCE(half);
INSTANTIATE_INVOKE_ARG_MAX_REDUCE(__nv_bfloat16);

#undef INSTANTIATE_INVOKE_ARG_MAX_REDUCE

}  // namespace nvidia
}  // namespace llm_kernels
