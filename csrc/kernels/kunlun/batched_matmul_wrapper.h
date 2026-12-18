/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "kernels/kunlun/basic_kernel_wrapper.h"

namespace ksana_llm {

// Template naming convention: see KUNLUN_TEMPLATE_NAMING.md for the shared glossary.
// The public API here uses only T (in == out); the .cpp uses TOutput internally.

// ── BF16/FP16 Batched MatMul ─────────────────────────────────────────────────
// C[M, B, N] = A[M, B, K] × B[B, N, K]^T
// Weight B is stored in [B, N, K] layout; xblas::fc_batch uses trans_b=true.
// float specialization returns -1 (not supported by SDK).
template <typename T>
int XpuBatchedMatMul(xdnn::Context* ctx,
                     const T* a,  // [M, B, K]
                     const T* b,  // [B, N, K]
                     T* c,        // [M, B, N]
                     int64_t m, int64_t n, int64_t k, int64_t batch);

// ── [未使用] NdScaleTensor 路径，原 deep_gemm 风格实现，保留备用 ─────────────
// C[M, B, N] = A[M, B, K] × B[B, N, K]^T
// 与 XpuBatchedMatMul 功能相同，使用 NdScaleTensor + FcBatchDescV2 API。
template <typename T>
int XpuBatchedMatMulNdScale(xdnn::Context* ctx,
                            const T* a,  // [M, B, K]
                            const T* b,  // [B, N, K]
                            T* c,        // [M, B, N]
                            int64_t m, int64_t n, int64_t k, int64_t batch);

// ── INT8 Batched MatMul (dynamic activation quantization) ────────────────────
// C[M, B, N] = dequant(quant(A[M, B, K]) × B_int8[B, N, K]^T, a_scale, b_scale)
// Activation is bf16/fp16, internally quantized to INT8 via quant2d_with_scale_transpose.
// Weight B is stored in [B, N, K] layout; xblas::fc_batch uses trans_b=true.
// float specialization returns -1.
//
// Stride (D-dim reservation) support, mirroring xsglang mla_int8_bmm:
//   A may be [M, B, K+D_in]  (in_stride > 0, typically = K + qk_rope_head_dim)
//   C may be [M, B, N+D_out] (out_stride > 0, typically = N + qk_rope_head_dim)
//   When in_stride/out_stride <= 0 (default), the layout is compact ([M,B,K] / [M,B,N]).
//   When T_IN == T_OUT (same-type path only), D_in == D_out > 0 triggers a copy2d
//   of the reserved tail from A to C (xsglang do_copy_2d).
template <typename T>
int XpuBatchedMatMulInt8(xdnn::Context* ctx,
                         const T* a,             // [M, B, K] or [M, B, K+D] (bf16/fp16 activation)
                         const int8_t* b,        // [B, N, K] int8 weight
                         const float* b_scales,  // [B, N] per-channel weight scale
                         T* c,                   // [M, B, N] or [M, B, N+D] output
                         int64_t m, int64_t n, int64_t k, int64_t batch,
                         int64_t in_stride = -1,    // A leading dim, -1 = K (compact)
                         int64_t out_stride = -1);  // C leading dim, -1 = N (compact)

// ── Mixed-dtype INT8 Batched MatMul ──────────────────────────────────────────
// Like XpuBatchedMatMulInt8 but the input and output dtypes may differ: A is
// quantized using T_IN, and the GEMM output C/D use T_OUT. Used by the MLA absorb
// bmm in the fast-bf16 path (w_uk_t: bf16→xbf16, w_uv: xbf16→bf16) and decode q
// bmm (bf16→xbf16). Accumulator config comes from BmmInt8MixedTypeTraits<T_OUT>.
//
// Stride (D-dim reservation) support, mirroring xsglang mla_int8_bmm:
//   A may be [M, B, K+D_in]  (in_stride > 0)
//   C may be [M, B, N+D_out] (out_stride > 0)
//   Defaults (-1) give compact [M,B,K] / [M,B,N] layout (backwards compatible).
//   No copy2d in Mixed path: when T_IN != T_OUT the reserved tail is written by
//   the caller (e.g. RoPE v2 writes q_input[..., kv_lora_rank:]).
// Explicit instantiations: <bfloat16, xbfloat16_t>, <xbfloat16_t, bfloat16>, and the fp16
// variants <float16, xbfloat16_t>, <xbfloat16_t, float16> (linkage-only, for ForwardT<float16>).
template <typename T_IN, typename T_OUT>
int XpuBatchedMatMulInt8Mixed(xdnn::Context* ctx,
                              const T_IN* a,          // [M, B, K] or [M, B, K+D] activation (T_IN)
                              const int8_t* b,        // [B, N, K] int8 weight
                              const float* b_scales,  // [B, N] per-channel weight scale
                              T_OUT* c,               // [M, B, N] or [M, B, N+D] output (T_OUT)
                              int64_t m, int64_t n, int64_t k, int64_t batch,
                              int64_t in_stride = -1,    // A leading dim, -1 = K (compact)
                              int64_t out_stride = -1);  // C leading dim, -1 = N (compact)

}  // namespace ksana_llm
