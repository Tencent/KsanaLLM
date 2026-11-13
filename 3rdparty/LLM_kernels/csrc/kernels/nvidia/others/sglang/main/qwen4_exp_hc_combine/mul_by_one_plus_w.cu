/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_hc_combine/mul_by_one_plus_w.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace llm_kernels {
namespace nvidia {
namespace qwen4_exp {

namespace {

template <typename T>
__global__ void mul_by_one_plus_w_kernel(const T* __restrict__ x, const T* __restrict__ w, T* __restrict__ out,
                                         int rows, int cols) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows || c >= cols) return;
  const float xv = static_cast<float>(x[r * cols + c]);
  const float wv = static_cast<float>(w[c]);
  const float ov = xv * (1.0f + wv);
  out[r * cols + c] = static_cast<T>(ov);
}

}  // namespace

template <typename T>
void mul_by_one_plus_w(const T* x, const T* w, T* out, int rows, int cols, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  constexpr int kBlock = 256;
  dim3 block(kBlock);
  dim3 grid((cols + kBlock - 1) / kBlock, rows);
  mul_by_one_plus_w_kernel<T><<<grid, block, 0, stream>>>(x, w, out, rows, cols);
}

template void mul_by_one_plus_w<__half>(const __half*, const __half*, __half*, int, int, cudaStream_t);
template void mul_by_one_plus_w<__nv_bfloat16>(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int,
                                                cudaStream_t);

}  // namespace qwen4_exp
}  // namespace nvidia
}  // namespace llm_kernels
