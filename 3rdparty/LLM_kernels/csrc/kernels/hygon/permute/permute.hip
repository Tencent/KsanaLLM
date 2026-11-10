/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "permute.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace llm_kernels {
namespace hygon {

namespace {

// Vectorized path: row_bytes % 16 == 0. Each (t, h_idx) tile is one block; the
// block streams uint4 (128-bit) chunks across the row. blockDim.x = 128 covers
// 2 KiB per pass — enough to hit DRAM at near-peak even for narrow rows.
__global__ void Permute102Bytes16Kernel(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int tp_size, int h,
                                        size_t row_bytes) {
  const int t = blockIdx.x;
  const int h_idx = blockIdx.y;
  const size_t src_off = (static_cast<size_t>(t) * h + h_idx) * row_bytes;
  const size_t dst_off = (static_cast<size_t>(h_idx) * tp_size + t) * row_bytes;
  const uint4* src = reinterpret_cast<const uint4*>(in + src_off);
  uint4* dst = reinterpret_cast<uint4*>(out + dst_off);
  const size_t n_vec = row_bytes / sizeof(uint4);
  for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// Scalar fallback for unaligned row_bytes. Not exercised on Qwen2 / Llama but
// kept correct for general callers.
__global__ void Permute102BytesScalarKernel(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int tp_size,
                                            int h, size_t row_bytes) {
  const int t = blockIdx.x;
  const int h_idx = blockIdx.y;
  const size_t src_off = (static_cast<size_t>(t) * h + h_idx) * row_bytes;
  const size_t dst_off = (static_cast<size_t>(h_idx) * tp_size + t) * row_bytes;
  for (size_t i = threadIdx.x; i < row_bytes; i += blockDim.x) {
    out[dst_off + i] = in[src_off + i];
  }
}

}  // namespace

void InvokePermute102Bytes(const void* in, void* out, int tp_size, int h, size_t row_bytes, hipStream_t stream) {
  if (tp_size <= 0 || h <= 0 || row_bytes == 0) return;

  constexpr int kThreads = 128;
  dim3 grid(static_cast<unsigned int>(tp_size), static_cast<unsigned int>(h));
  const uint8_t* in_b = reinterpret_cast<const uint8_t*>(in);
  uint8_t* out_b = reinterpret_cast<uint8_t*>(out);

  if ((row_bytes % sizeof(uint4)) == 0) {
    Permute102Bytes16Kernel<<<grid, kThreads, 0, stream>>>(in_b, out_b, tp_size, h, row_bytes);
  } else {
    Permute102BytesScalarKernel<<<grid, kThreads, 0, stream>>>(in_b, out_b, tp_size, h, row_bytes);
  }
}

}  // namespace hygon
}  // namespace llm_kernels
