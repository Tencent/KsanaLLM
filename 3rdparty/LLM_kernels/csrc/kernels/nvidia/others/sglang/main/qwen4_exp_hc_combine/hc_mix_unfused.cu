/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_hc_combine/hc_mix_unfused.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace llm_kernels {
namespace nvidia {
namespace qwen4_exp {

namespace {

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

template <typename T>
__global__ void ple_hc_silu_scale_kernel(T* __restrict__ x, int rows, int cols, float inv_hc) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows || c >= cols) return;
  const int idx = r * cols + c;
  float v = static_cast<float>(x[idx]) * inv_hc;
  v = v * sigmoid_f(v);  // silu(v)
  x[idx] = static_cast<T>(v);
}

// One block per row; each block reduces the hc branches for a fixed c into
// a mean.  hs is bounded by 2560 → we tile c across threads by kBlock.
template <typename T>
__global__ void ple_hc_sigmoid_reshape_mean_kernel(const T* __restrict__ u, const T* __restrict__ normed,
                                                    T* __restrict__ out, int hc, int hs) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hs) return;
  const T* u_row = u + r * hc * hs;
  const T* n_row = normed + r * hc * hs;
  float acc = 0.0f;
#pragma unroll 1
  for (int h = 0; h < hc; ++h) {
    const int off = h * hs + c;
    const float uf = static_cast<float>(u_row[off]);
    const float nf = static_cast<float>(n_row[off]);
    acc += sigmoid_f(uf) * nf;
  }
  out[r * hs + c] = static_cast<T>(acc / static_cast<float>(hc));
}

// One block per (row, hc branch); each thread handles one c.
template <typename T>
__global__ void ple_hc_combine_broadcast_kernel(const T* __restrict__ residual, const T* __restrict__ block_output,
                                                 const T* __restrict__ inject, T* __restrict__ out, int hc, int hs,
                                                 float two_over_hc) {
  const int r = blockIdx.z;
  const int h = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hs) return;
  const float bi = static_cast<float>(inject[r * hc + h]);
  const float scaled = two_over_hc * sigmoid_f(bi);
  const int r_off = r * hc * hs + h * hs + c;
  const float rv = static_cast<float>(residual[r_off]);
  const float bv = static_cast<float>(block_output[r * hs + c]);
  out[r_off] = static_cast<T>(rv + bv * scaled);
}

}  // namespace

template <typename T>
void ple_hc_silu_scale(T* x, int rows, int cols, int hc, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || hc <= 0) return;
  constexpr int kBlock = 256;
  dim3 block(kBlock);
  dim3 grid((cols + kBlock - 1) / kBlock, rows);
  const float inv_hc = 1.0f / static_cast<float>(hc);
  ple_hc_silu_scale_kernel<T><<<grid, block, 0, stream>>>(x, rows, cols, inv_hc);
}

template <typename T>
void ple_hc_sigmoid_reshape_mean(const T* u, const T* normed, T* out, int rows, int hc, int hs, cudaStream_t stream) {
  if (rows <= 0 || hc <= 0 || hs <= 0) return;
  constexpr int kBlock = 256;
  dim3 block(kBlock);
  dim3 grid((hs + kBlock - 1) / kBlock, rows);
  ple_hc_sigmoid_reshape_mean_kernel<T><<<grid, block, 0, stream>>>(u, normed, out, hc, hs);
}

template <typename T>
void ple_hc_combine_broadcast(const T* residual, const T* block_output, const T* inject, T* out, int rows, int hc,
                               int hs, cudaStream_t stream) {
  if (rows <= 0 || hc <= 0 || hs <= 0) return;
  constexpr int kBlock = 256;
  dim3 block(kBlock);
  dim3 grid((hs + kBlock - 1) / kBlock, hc, rows);
  const float two_over_hc = 2.0f / static_cast<float>(hc);
  ple_hc_combine_broadcast_kernel<T><<<grid, block, 0, stream>>>(residual, block_output, inject, out, hc, hs,
                                                                  two_over_hc);
}

template void ple_hc_silu_scale<__half>(__half*, int, int, int, cudaStream_t);
template void ple_hc_silu_scale<__nv_bfloat16>(__nv_bfloat16*, int, int, int, cudaStream_t);

template void ple_hc_sigmoid_reshape_mean<__half>(const __half*, const __half*, __half*, int, int, int, cudaStream_t);
template void ple_hc_sigmoid_reshape_mean<__nv_bfloat16>(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int,
                                                          int, int, cudaStream_t);

template void ple_hc_combine_broadcast<__half>(const __half*, const __half*, const __half*, __half*, int, int, int,
                                                cudaStream_t);
template void ple_hc_combine_broadcast<__nv_bfloat16>(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
                                                       __nv_bfloat16*, int, int, int, cudaStream_t);

}  // namespace qwen4_exp
}  // namespace nvidia
}  // namespace llm_kernels
