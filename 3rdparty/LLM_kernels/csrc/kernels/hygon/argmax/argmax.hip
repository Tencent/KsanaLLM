/* Copyright 2026 Tencent Inc.  All rights reserved.

Greedy argmax over the last dim. One block per batch row, cooperative
reduction within the block (power-of-two sweep using shared memory). Input is
[batch, vocab]; output is a [batch] uint32 of indices.
==============================================================================*/
#include "argmax.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <cfloat>

namespace llm_kernels {
namespace hygon {

namespace {
__device__ inline float ToFloat(float x) { return x; }
__device__ inline float ToFloat(__half x) { return __half2float(x); }
__device__ inline float ToFloat(hip_bfloat16 x) { return static_cast<float>(x); }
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

  float best_val = -FLT_MAX;
  uint32_t best_idx = 0;
  for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
    float v = ToFloat(row_ptr[i]);
    if (v > best_val) {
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
    output[row] = s_idx[0];
  }
}

template <typename T>
void InvokeArgMax(const T* input, const int32_t batch_size, const int32_t vocab_size, uint32_t* output,
                  hipStream_t stream) {
  if (batch_size <= 0 || vocab_size <= 0) return;
  const uint32_t threads = 256;
  const size_t shared_bytes = threads * (sizeof(float) + sizeof(uint32_t));
  ArgMaxKernel<T><<<static_cast<uint32_t>(batch_size), threads, shared_bytes, stream>>>(input, vocab_size, output);
}

template void InvokeArgMax<float>(const float*, const int32_t, const int32_t, uint32_t*, hipStream_t);
template void InvokeArgMax<__half>(const __half*, const int32_t, const int32_t, uint32_t*, hipStream_t);
template void InvokeArgMax<hip_bfloat16>(const hip_bfloat16*, const int32_t, const int32_t, uint32_t*, hipStream_t);

}  // namespace hygon
}  // namespace llm_kernels
