/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layernorm.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

namespace llm_kernels {
namespace hygon {

namespace {
// Convert any supported element type to float for accumulation.
__device__ inline float ToFloat(float x) { return x; }
__device__ inline float ToFloat(__half x) { return __half2float(x); }
__device__ inline float ToFloat(hip_bfloat16 x) { return static_cast<float>(x); }

__device__ inline void FromFloat(float v, float& out) { out = v; }
__device__ inline void FromFloat(float v, __half& out) { out = __float2half(v); }
__device__ inline void FromFloat(float v, hip_bfloat16& out) { out = hip_bfloat16(v); }
}  // namespace

// One block handles one token row.
template <typename T, int32_t kBlockSize>
__global__ void RMSNormKernel(T* __restrict__ output, const T* __restrict__ input, const T* __restrict__ gamma,
                              float eps, uint32_t hidden_units) {
  __shared__ float s_variance;
  const size_t row_off = static_cast<size_t>(blockIdx.x) * hidden_units;

  float sumsq = 0.0f;
  for (uint32_t h = threadIdx.x; h < hidden_units; h += blockDim.x) {
    const float v = ToFloat(input[row_off + h]);
    sumsq += v * v;
  }

  // Block-wide sum via shared memory (works on 64-lane wavefronts; simple and correct).
  __shared__ float s_partial[kBlockSize];
  s_partial[threadIdx.x] = sumsq;
  __syncthreads();
  for (int32_t stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_partial[threadIdx.x] += s_partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_variance = rsqrtf(s_partial[0] / static_cast<float>(hidden_units) + eps);
  }
  __syncthreads();

  const float rstd = s_variance;
  for (uint32_t h = threadIdx.x; h < hidden_units; h += blockDim.x) {
    const float v = ToFloat(input[row_off + h]) * rstd * ToFloat(gamma[h]);
    T out_v;
    FromFloat(v, out_v);
    output[row_off + h] = out_v;
  }
}

template <typename T, int32_t kBlockSize>
__global__ void LayerNormKernel(T* __restrict__ output, const T* __restrict__ input, const T* __restrict__ gamma,
                                float eps, uint32_t hidden_units) {
  __shared__ float s_partial[kBlockSize];
  __shared__ float s_mean;
  __shared__ float s_rstd;
  const size_t row_off = static_cast<size_t>(blockIdx.x) * hidden_units;

  float sum = 0.0f;
  for (uint32_t h = threadIdx.x; h < hidden_units; h += blockDim.x) {
    sum += ToFloat(input[row_off + h]);
  }
  s_partial[threadIdx.x] = sum;
  __syncthreads();
  for (int32_t stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_partial[threadIdx.x] += s_partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) s_mean = s_partial[0] / static_cast<float>(hidden_units);
  __syncthreads();

  float sq_sum = 0.0f;
  for (uint32_t h = threadIdx.x; h < hidden_units; h += blockDim.x) {
    const float centered = ToFloat(input[row_off + h]) - s_mean;
    sq_sum += centered * centered;
  }
  s_partial[threadIdx.x] = sq_sum;
  __syncthreads();
  for (int32_t stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_partial[threadIdx.x] += s_partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_rstd = rsqrtf(s_partial[0] / static_cast<float>(hidden_units) + eps);
  }
  __syncthreads();

  for (uint32_t h = threadIdx.x; h < hidden_units; h += blockDim.x) {
    const float normalized = (ToFloat(input[row_off + h]) - s_mean) * s_rstd * ToFloat(gamma[h]);
    T out_v;
    FromFloat(normalized, out_v);
    output[row_off + h] = out_v;
  }
}

template <typename T>
void InvokeRMSNorm(T* output, const T* input, const T* gamma, float eps, int32_t num_tokens, uint32_t hidden_units,
                   hipStream_t stream) {
  if (num_tokens <= 0) return;
  constexpr int32_t kBlockSize = 256;
  const dim3 grid(static_cast<unsigned>(num_tokens));
  const dim3 block(kBlockSize);
  RMSNormKernel<T, kBlockSize><<<grid, block, 0, stream>>>(output, input, gamma, eps, hidden_units);
}

template <typename T>
void InvokeLayerNorm(T* output, const T* input, const T* gamma, float eps, int32_t num_tokens, uint32_t hidden_units,
                     hipStream_t stream) {
  if (num_tokens <= 0) return;
  constexpr int32_t kBlockSize = 256;
  LayerNormKernel<T, kBlockSize><<<num_tokens, kBlockSize, 0, stream>>>(output, input, gamma, eps, hidden_units);
}

#define INSTANTIATE_NORMS(T)                                                                                  \
  template void InvokeRMSNorm<T>(T * output, const T* input, const T* gamma, float eps, int32_t num_tokens,   \
                                 uint32_t hidden_units, hipStream_t stream);                                  \
  template void InvokeLayerNorm<T>(T * output, const T* input, const T* gamma, float eps, int32_t num_tokens, \
                                   uint32_t hidden_units, hipStream_t stream);

INSTANTIATE_NORMS(float)
INSTANTIATE_NORMS(__half)
INSTANTIATE_NORMS(hip_bfloat16)

#undef INSTANTIATE_NORMS

}  // namespace hygon
}  // namespace llm_kernels
