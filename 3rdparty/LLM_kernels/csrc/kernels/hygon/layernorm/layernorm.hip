/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layernorm.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <type_traits>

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
__global__ void FusedAddRMSNormKernel(T* output, const T* input, T* __restrict__ residual, const T* __restrict__ gamma,
                                      float eps, uint32_t hidden_units) {
  __shared__ float s_partial[kBlockSize];
  __shared__ float s_rstd;
  const size_t row_off = static_cast<size_t>(blockIdx.x) * hidden_units;

  float sumsq = 0.0f;
  for (uint32_t h = threadIdx.x; h < hidden_units; h += blockDim.x) {
    T sum;
    FromFloat(ToFloat(input[row_off + h]) + ToFloat(residual[row_off + h]), sum);
    residual[row_off + h] = sum;
    const float rounded_sum = ToFloat(sum);
    sumsq += rounded_sum * rounded_sum;
  }

  s_partial[threadIdx.x] = sumsq;
  __syncthreads();
  for (int32_t stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_partial[threadIdx.x] += s_partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_rstd = rsqrtf(s_partial[0] / static_cast<float>(hidden_units) + eps);
  }
  __syncthreads();

  for (uint32_t h = threadIdx.x; h < hidden_units; h += blockDim.x) {
    T normalized;
    FromFloat(ToFloat(residual[row_off + h]) * s_rstd * ToFloat(gamma[h]), normalized);
    output[row_off + h] = normalized;
  }
}

// Qwen3.6 BF16 hidden_size=2048 specialization, based on LightOp's
// fused_add_rms_kernel_opt<BF16, float, 8, 256> data path. Every thread owns
// one contiguous 16-byte pack, so input/residual/output use 128-bit memory
// transactions. Four gfx9 wavefronts reduce locally with shuffle operations;
// only their four partial sums pass through shared memory.
__global__ void FusedAddRMSNorm2048Bf16Kernel(hip_bfloat16* output, const hip_bfloat16* input,
                                              hip_bfloat16* __restrict__ residual,
                                              const hip_bfloat16* __restrict__ gamma, float eps) {
  using Pack = uint4;
  constexpr uint32_t kHiddenUnits = 2048;
  constexpr int32_t kBlockSize = 256;
  constexpr int32_t kWaveSize = 64;
  constexpr int32_t kWaveCount = kBlockSize / kWaveSize;
  constexpr int32_t kItemsPerThread = sizeof(Pack) / sizeof(hip_bfloat16);
  static_assert(kItemsPerThread * kBlockSize == kHiddenUnits);

  __shared__ float s_wave_sums[kWaveCount];
  __shared__ float s_rstd;
  const size_t row_off = static_cast<size_t>(blockIdx.x) * kHiddenUnits;
  const size_t pack_off = row_off / kItemsPerThread + threadIdx.x;

  const Pack input_pack = reinterpret_cast<const Pack*>(input)[pack_off];
  const Pack residual_pack = reinterpret_cast<const Pack*>(residual)[pack_off];
  const auto* input_values = reinterpret_cast<const hip_bfloat16*>(&input_pack);
  const auto* residual_values = reinterpret_cast<const hip_bfloat16*>(&residual_pack);
  Pack rounded_pack;
  auto* rounded_values = reinterpret_cast<hip_bfloat16*>(&rounded_pack);

  float sumsq = 0.0f;
#pragma unroll
  for (int32_t item = 0; item < kItemsPerThread; ++item) {
    FromFloat(ToFloat(input_values[item]) + ToFloat(residual_values[item]), rounded_values[item]);
    const float rounded_sum = ToFloat(rounded_values[item]);
    sumsq += rounded_sum * rounded_sum;
  }
  reinterpret_cast<Pack*>(residual)[pack_off] = rounded_pack;

  const int32_t lane = static_cast<int32_t>(threadIdx.x) & (kWaveSize - 1);
  const int32_t wave = static_cast<int32_t>(threadIdx.x) / kWaveSize;
#pragma unroll
  for (int32_t offset = kWaveSize / 2; offset > 0; offset >>= 1) {
    sumsq += __shfl_down(sumsq, offset, kWaveSize);
  }
  if (lane == 0) s_wave_sums[wave] = sumsq;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float total = s_wave_sums[0] + s_wave_sums[1] + s_wave_sums[2] + s_wave_sums[3];
    s_rstd = rsqrtf(total / static_cast<float>(kHiddenUnits) + eps);
  }
  __syncthreads();

  const Pack gamma_pack = reinterpret_cast<const Pack*>(gamma)[threadIdx.x];
  const auto* gamma_values = reinterpret_cast<const hip_bfloat16*>(&gamma_pack);
  Pack output_pack;
  auto* output_values = reinterpret_cast<hip_bfloat16*>(&output_pack);
#pragma unroll
  for (int32_t item = 0; item < kItemsPerThread; ++item) {
    FromFloat(ToFloat(rounded_values[item]) * s_rstd * ToFloat(gamma_values[item]), output_values[item]);
  }
  reinterpret_cast<Pack*>(output)[pack_off] = output_pack;
}

// Scalar fallback for FP16 and for an unusually unaligned BF16 buffer. Keep
// the rounded residual values in registers, preserving the phase-1 behavior
// without forcing the generic kernel to reload residual from global memory.
template <typename T, int32_t kBlockSize>
__global__ void FusedAddRMSNorm2048ScalarKernel(T* output, const T* input, T* __restrict__ residual,
                                                const T* __restrict__ gamma, float eps) {
  constexpr uint32_t kHiddenUnits = 2048;
  constexpr uint32_t kItemsPerThread = kHiddenUnits / kBlockSize;
  __shared__ float s_partial[kBlockSize];
  __shared__ float s_rstd;
  const size_t row_off = static_cast<size_t>(blockIdx.x) * kHiddenUnits;
  T values[kItemsPerThread];

  float sumsq = 0.0f;
#pragma unroll
  for (uint32_t item = 0; item < kItemsPerThread; ++item) {
    const uint32_t h = threadIdx.x + item * kBlockSize;
    FromFloat(ToFloat(input[row_off + h]) + ToFloat(residual[row_off + h]), values[item]);
    residual[row_off + h] = values[item];
    const float rounded_sum = ToFloat(values[item]);
    sumsq += rounded_sum * rounded_sum;
  }

  s_partial[threadIdx.x] = sumsq;
  __syncthreads();
  for (int32_t stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_partial[threadIdx.x] += s_partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_rstd = rsqrtf(s_partial[0] / static_cast<float>(kHiddenUnits) + eps);
  }
  __syncthreads();

#pragma unroll
  for (uint32_t item = 0; item < kItemsPerThread; ++item) {
    const uint32_t h = threadIdx.x + item * kBlockSize;
    T normalized;
    FromFloat(ToFloat(values[item]) * s_rstd * ToFloat(gamma[h]), normalized);
    output[row_off + h] = normalized;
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

__global__ void QwenGdnGatedRMSNormBf16Kernel(hip_bfloat16* __restrict__ output, const hip_bfloat16* __restrict__ core,
                                              const hip_bfloat16* __restrict__ z,
                                              const hip_bfloat16* __restrict__ gamma, float eps, int32_t num_tokens,
                                              int32_t num_heads, int32_t z_token_stride) {
  constexpr int kHeadDim = 128;
  constexpr int kWaveSize = 64;
  const int row = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x) / kWaveSize;
  const int lane = static_cast<int>(threadIdx.x) % kWaveSize;
  if (row >= num_tokens * num_heads) return;

  const size_t core_offset = static_cast<size_t>(row) * kHeadDim;
  const size_t z_offset =
      static_cast<size_t>(row / num_heads) * z_token_stride + static_cast<size_t>(row % num_heads) * kHeadDim;
  const float x0 = ToFloat(core[core_offset + lane]);
  const float x1 = ToFloat(core[core_offset + lane + kWaveSize]);
  float sumsq = x0 * x0 + x1 * x1;
  for (int offset = kWaveSize / 2; offset > 0; offset >>= 1) {
    sumsq += __shfl_xor(sumsq, offset);
  }
  const float rstd = rsqrtf(sumsq / kHeadDim + eps);
  const float z0 = ToFloat(z[z_offset + lane]);
  const float z1 = ToFloat(z[z_offset + lane + kWaveSize]);
  const float norm0 = (x0 * rstd) * ToFloat(gamma[lane]);
  const float norm1 = (x1 * rstd) * ToFloat(gamma[lane + kWaveSize]);
  output[core_offset + lane] = hip_bfloat16(norm0 * (z0 / (1.0f + expf(-z0))));
  output[core_offset + lane + kWaveSize] = hip_bfloat16(norm1 * (z1 / (1.0f + expf(-z1))));
}

void InvokeQwenGdnGatedRMSNormBf16(hip_bfloat16* output, const hip_bfloat16* core, const hip_bfloat16* z,
                                   const hip_bfloat16* gamma, float eps, int32_t num_tokens, int32_t num_heads,
                                   int32_t z_token_stride, hipStream_t stream) {
  if (num_tokens <= 0 || num_heads <= 0) return;
  const int64_t rows = static_cast<int64_t>(num_tokens) * num_heads;
  const dim3 grid(static_cast<unsigned>((rows + 3) / 4));
  QwenGdnGatedRMSNormBf16Kernel<<<grid, 256, 0, stream>>>(output, core, z, gamma, eps, num_tokens, num_heads,
                                                          z_token_stride);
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
void InvokeFusedAddRMSNorm(T* output, const T* input, T* residual, const T* gamma, float eps, int32_t num_tokens,
                           uint32_t hidden_units, hipStream_t stream) {
  if (num_tokens <= 0 || hidden_units == 0) return;
  constexpr int32_t kBlockSize = 256;
  const dim3 grid(static_cast<unsigned>(num_tokens));
  const dim3 block(kBlockSize);
  if constexpr (std::is_same_v<T, hip_bfloat16>) {
    const uintptr_t combined_address = reinterpret_cast<uintptr_t>(output) | reinterpret_cast<uintptr_t>(input) |
                                       reinterpret_cast<uintptr_t>(residual) | reinterpret_cast<uintptr_t>(gamma);
    if (hidden_units == 2048 && (combined_address & (alignof(uint4) - 1)) == 0) {
      FusedAddRMSNorm2048Bf16Kernel<<<grid, block, 0, stream>>>(output, input, residual, gamma, eps);
      return;
    }
  }
  if (hidden_units == 2048) {
    FusedAddRMSNorm2048ScalarKernel<T, kBlockSize><<<grid, block, 0, stream>>>(output, input, residual, gamma, eps);
    return;
  }
  FusedAddRMSNormKernel<T, kBlockSize><<<grid, block, 0, stream>>>(output, input, residual, gamma, eps, hidden_units);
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

template void InvokeFusedAddRMSNorm<float>(float*, const float*, float*, const float*, float, int32_t, uint32_t,
                                           hipStream_t);
template void InvokeFusedAddRMSNorm<__half>(__half*, const __half*, __half*, const __half*, float, int32_t, uint32_t,
                                            hipStream_t);
template void InvokeFusedAddRMSNorm<hip_bfloat16>(hip_bfloat16*, const hip_bfloat16*, hip_bfloat16*,
                                                  const hip_bfloat16*, float, int32_t, uint32_t, hipStream_t);

#undef INSTANTIATE_NORMS

}  // namespace hygon
}  // namespace llm_kernels
