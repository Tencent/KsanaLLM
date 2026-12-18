/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Pre-op of the grouped blockwise-FP8 Bmm (attn.wo_a in DSv4.1): quantize one
// group of the strided [tokens, G, K] activation straight into the DeepGEMM A
// layout, replacing the per-group `Memcpy2DAsync` gather + zero pad `MemsetAsync`
// + `InvokePerTokenGroupQuantFp8E4m3` chain with a single launch.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace llm_kernels {
namespace nvidia {

// Layout contract (identical to BlockwiseMatMulLayer's block-32 quant buffers):
//   input : [tokens, group_num, k] contiguous bf16/fp16, only `group` is read
//   a_q   : [rows, k] FP8 e4m3, row pitch k
//   a_s   : column-major [k / block_size][rows] FP32, element (t, c) at c * rows + t
//   rows  : RoundUp(tokens, 4); the tail rows are zero-filled because DeepGEMM's
//           activation-scale TMA descriptor walks align(tokens, 4) rows.
//
// The arithmetic matches llm_kernels::nvidia::per_token_group_quant_fp8 with
// is_column_major=true (32-element group amax with the 1e-10 floor, division by
// amax / 448, __NV_SATFINITE E4M3 conversion), so the fused path is numerically
// identical to the eager one it replaces.
template <typename T>
void InvokeBmmGroupedPrequantFp8E4m3(const void* input, void* a_q, void* a_s, int tokens, int rows, int group_num,
                                     int group, int k, int block_size, cudaStream_t stream);

// Same arithmetic, but every group of the [tokens, group_num, k] activation is quantized by one
// launch into the grouped DeepGEMM A layout:
//   a_q : [group_num, rows, k] FP8, row pitch k
//   a_s : [group_num, k / block_size, rows] FP32, element (g, c, t) at (g * (k / block_size) + c) * rows + t
// Rows [tokens, rows) are zeroed; `rows` is the per-group capacity of this call (a multiple of 4,
// and of one M tile for the masked grouped GEMM). The live row count is published to
// masked_m[0 .. group_num) so the masked GEMM never needs a per-step host memcpy.
template <typename T>
void InvokeBmmAllGroupsPrequantFp8E4m3(const void* input, void* a_q, void* a_s, int* masked_m, int tokens, int rows,
                                       int group_num, int k, int block_size, cudaStream_t stream);

// Writes the grouped GEMM output back as the caller's layout: [group_num, rows, n] group-major ->
// [tokens, group_num, n] token-major, 16-byte vectorized.
template <typename T>
void InvokeBmmUnpackGroupedOutput(const void* grouped, void* output, int tokens, int rows, int group_num, int n,
                                  cudaStream_t stream);

// Quantizes BF16 [G, grouped_rows, width] directly into the following block-32 Linear's
// FP8 [rows, G*width] and column-major FP32 scales [G*width/32, rows], without unpacking.
void InvokeBmmGroupedOutputQuantFp8E4m3(const void* input, void* a_q, void* a_s, int tokens, int rows, int group_num,
                                        int width, int grouped_rows, cudaStream_t stream);

}  // namespace nvidia
}  // namespace llm_kernels
