/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "add.h"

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
// Equal-shape residual addition permits output == a or output == b (AddNorm uses the latter).
__global__ void AddResidualKernel(T* output, const T* a, const T* b, int32_t n, bool broadcast_b) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const size_t off = row * n;
  const size_t b_off = broadcast_b ? 0 : off;
  for (int32_t h = threadIdx.x; h < n; h += blockDim.x) {
    const float va = ToFloat(a[off + h]);
    const float vb = ToFloat(b[b_off + h]);
    T out_v;
    FromFloat(va + vb, out_v);
    output[off + h] = out_v;
  }
}

template <typename T>
void InvokeAddResidual(T* output, const T* a, const T* b, int32_t m, int32_t n, bool broadcast_b, hipStream_t stream) {
  if (m <= 0 || n <= 0) return;
  const uint32_t threads = n < 256 ? static_cast<uint32_t>(n) : 256u;
  const dim3 grid(static_cast<unsigned>(m));
  const dim3 block(threads > 0 ? threads : 1);
  AddResidualKernel<T><<<grid, block, 0, stream>>>(output, a, b, n, broadcast_b);
}

#define INSTANTIATE_ADD_RESIDUAL(T)                                                                              \
  template void InvokeAddResidual<T>(T * output, const T* a, const T* b, int32_t m, int32_t n, bool broadcast_b, \
                                     hipStream_t stream);

INSTANTIATE_ADD_RESIDUAL(float)
INSTANTIATE_ADD_RESIDUAL(__half)
INSTANTIATE_ADD_RESIDUAL(hip_bfloat16)

#undef INSTANTIATE_ADD_RESIDUAL

}  // namespace hygon
}  // namespace llm_kernels
