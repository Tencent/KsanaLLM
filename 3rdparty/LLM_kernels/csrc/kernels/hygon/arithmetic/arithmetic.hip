/* Copyright 2026 Tencent Inc.  All rights reserved.

Scaled element-wise addition for DCU AddMulLayer.
==============================================================================*/
#include "arithmetic.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

namespace llm_kernels {
namespace hygon {

namespace {
__device__ inline float ToFloat(float x) { return x; }
__device__ inline float ToFloat(__half x) { return __half2float(x); }
__device__ inline float ToFloat(hip_bfloat16 x) { return static_cast<float>(x); }

__device__ inline void FromFloat(float v, float& out) { out = v; }
__device__ inline void FromFloat(float v, __half& out) { out = __float2half(v); }
__device__ inline void FromFloat(float v, hip_bfloat16& out) { out = hip_bfloat16(v); }
}  // namespace

template <typename T>
__global__ void MulThenAddKernel(T* __restrict__ output, const T* __restrict__ input1, const T* __restrict__ input2,
                                 float scale1, float scale2, int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  T out_v;
  FromFloat(ToFloat(input1[idx]) * scale1 + ToFloat(input2[idx]) * scale2, out_v);
  output[idx] = out_v;
}

template <typename T>
void InvokeMulThenAdd(T* output, const T* input1, const T* input2, float scale1, float scale2, int64_t numel,
                      hipStream_t stream) {
  if (numel <= 0) return;
  const uint32_t threads = 256;
  const uint32_t blocks = static_cast<uint32_t>((numel + threads - 1) / threads);
  MulThenAddKernel<T><<<blocks, threads, 0, stream>>>(output, input1, input2, scale1, scale2, numel);
}

#define INSTANTIATE_MUL_THEN_ADD(T) \
  template void InvokeMulThenAdd<T>(T*, const T*, const T*, float, float, int64_t, hipStream_t);
INSTANTIATE_MUL_THEN_ADD(float)
INSTANTIATE_MUL_THEN_ADD(__half)
INSTANTIATE_MUL_THEN_ADD(hip_bfloat16)
#undef INSTANTIATE_MUL_THEN_ADD

}  // namespace hygon
}  // namespace llm_kernels
