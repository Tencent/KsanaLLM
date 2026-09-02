/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/batched_matmul_wrapper.h"

#include <infer_ops.h>
#include <xblas_legacy_api.h>
#include <xpu/xdnn.h>

#include "utils/logger.h"

namespace xblas = baidu::xpu::xblas;

namespace ksana_llm {

// ── Type traits for fc_batch ─────────────────────────────────────────────────
// Mirrors xsglang mla_bfp16_bmm.cc FC_BATCH_T pattern.

template <typename T>
struct BmmTypeTraits;

template <>
struct BmmTypeTraits<bfloat16> {
  using TGEMM = float;  // fp32 accumulation for bf16 numerical stability
  using TGEMMO = float;
  using TINTER_RES = xdnn_bf16;
};

template <>
struct BmmTypeTraits<float16> {
  using TGEMM = xdnn_fp16;  // fp16 accumulation
  using TGEMMO = xdnn_fp16;
  using TINTER_RES = xdnn_fp16;
};

// INT8 path type traits (mirrors mla_int8_bmm.cc FC_BATCH_T)
template <typename TOutput>
struct BmmInt8TypeTraits;

template <>
struct BmmInt8TypeTraits<bfloat16> {
  using TGEMMO = float;
  using TINTER_RES = float;
};

template <>
struct BmmInt8TypeTraits<float16> {
  using TGEMMO = float;
  using TINTER_RES = xdnn_fp16;
};

// Mixed-dtype INT8 path type traits (mirrors mla_int8_bmm.cc FC_BATCH_T<TD>),
// keyed on the OUTPUT dtype. bf16 output → fp32 accumulators; fp16 output → fp32/fp16
// accumulators (linkage-only, matches same-type fp16); xbf16 output → all-xbf16 accumulators
// (matches the linked fc_batch<..., xbf16, xbf16, float>).
template <typename TOutput>
struct BmmInt8MixedTypeTraits;

template <>
struct BmmInt8MixedTypeTraits<bfloat16> {
  using TGEMMO = float;
  using TINTER_RES = float;
};

template <>
struct BmmInt8MixedTypeTraits<float16> {
  using TGEMMO = float;
  using TINTER_RES = xdnn_fp16;
};

template <>
struct BmmInt8MixedTypeTraits<xbfloat16_t> {
  using TGEMMO = xbfloat16_t;      // == ::xbfloat16
  using TINTER_RES = xbfloat16_t;  // == ::xbfloat16
};

// ── BF16/FP16 Batched MatMul (FcFusionBatchTensor 路径，参照 klx_t_fc_t.cc) ───

template <typename T>
int XpuBatchedMatMul(xdnn::Context* ctx, const T* a, const T* b, T* c, int64_t m, int64_t n, int64_t k, int64_t batch) {
  using XT = xdnn_t<T>;
  using Traits = BmmTypeTraits<T>;
  using TGEMM = typename Traits::TGEMM;
  using TGEMMO = typename Traits::TGEMMO;
  using TINTER_RES = typename Traits::TINTER_RES;

  // A 物理布局 [M, B, K] → 逻辑 [B, M, K]
  // lda=K (batch维步长), stride=B*K (M维步长)
  xblas::FcFusionBatchTensor<const XT> A{xcast(a),       nullptr, batch, m, k, /*lda=*/k, /*stride=*/batch * k,
                                         /*trans=*/false};

  // B 物理布局 [B, N, K]，连续，trans_b=true
  // lda=N*K (batch维步长), stride=K (N维步长)
  xblas::FcFusionBatchTensor<const XT> B{xcast(b), nullptr, batch, n, k, /*lda=*/n * k, /*stride=*/k, /*trans=*/true};

  // C placeholder (beta=0 不读取)
  xblas::FcFusionBatchTensor<const XT> C{xcast(a),       nullptr, batch, m, n, /*lda=*/n, /*stride=*/batch * n,
                                         /*trans=*/false};

  // D 物理布局 [M, B, N] → 逻辑 [B, M, N]
  // lda=N (batch维步长), stride=B*N (M维步长)
  xblas::FcFusionBatchTensor<XT> D{xcast_m(c), nullptr, batch, m, n, /*lda=*/n, /*stride=*/batch * n, /*trans=*/false};

  xblas::FcBatchDesc<TGEMM, TGEMMO, TINTER_RES> desc;
  xblas::FcBatchEpilogue<float> epilogue;

  return xblas::fc_batch(ctx, A, B, C, D, desc, epilogue);
}

template int XpuBatchedMatMul<bfloat16>(xdnn::Context*, const bfloat16*, const bfloat16*, bfloat16*, int64_t, int64_t,
                                        int64_t, int64_t);
template int XpuBatchedMatMul<float16>(xdnn::Context*, const float16*, const float16*, float16*, int64_t, int64_t,
                                       int64_t, int64_t);

// float specialization: not supported by xblas fc_batch
template <>
int XpuBatchedMatMul<float>(xdnn::Context* /*ctx*/, const float* /*a*/, const float* /*b*/, float* /*c*/, int64_t /*m*/,
                            int64_t /*n*/, int64_t /*k*/, int64_t /*batch*/) {
  return -1;
}

// ── [未使用] NdScaleTensor 路径，原 deep_gemm 风格实现，保留备用 ─────────────
template <typename T>
int XpuBatchedMatMulNdScale(xdnn::Context* ctx, const T* a, const T* b, T* c, int64_t m, int64_t n, int64_t k,
                            int64_t batch) {
  using XT = xdnn_t<T>;
  using Traits = BmmTypeTraits<T>;
  using TGEMM = typename Traits::TGEMM;
  using TGEMMO = typename Traits::TGEMMO;
  using TINTER_RES = typename Traits::TINTER_RES;

  // A physical layout: [M, B, K] contiguous, stride = {B*K, K, 1}
  // Reinterpret as batch-first: shape {batch, m, k}, stride {k, batch*k, 1}
  const xblas::NdScaleTensor<3, const XT, const float> A{
      xcast(a), nullptr, {batch, m, k}, {k, batch * k, 1}, nullptr, {1, 1, k}, {batch, m, 1}, {1, 1, 1},
  };

  // B physical layout: [B, N, K] contiguous, stride = {N*K, K, 1}
  // trans_b=true: xblas treats B as [N, K] per batch and transposes to [K, N] internally.
  const xblas::NdScaleTensor<3, const XT, const float> B{
      xcast(b), nullptr, {batch, n, k}, {n * k, k, 1}, nullptr, {1, 1, k}, {batch, n, 1}, {n, 1, 1},
  };

  // C (unused input for beta=0): placeholder
  const xblas::NdScaleTensor<3, const XT, const float> C{
      nullptr, nullptr, {batch, m, n}, {n, batch * n, 1}, nullptr, {1, 1, 1}, {batch, m, 1}, {1, 1, 1},
  };

  // D physical layout: [M, B, N] contiguous, stride = {B*N, N, 1}
  // Reinterpret as batch-first: shape {batch, m, n}, stride {n, batch*n, 1}
  const xblas::NdScaleTensor<3, XT, const float> D{
      xcast_m(c), nullptr, {batch, m, n}, {n, batch * n, 1}, nullptr, {1, 1, 1}, {1, 1, 1}, {1, 1, 1},
  };

  // trans_b=true: B is stored as [N, K] per batch, xblas transposes internally to get [K, N].
  const xblas::FcBatchDescV2<TGEMM, TGEMMO, TINTER_RES> desc{
      false,  // trans_a
      true,   // trans_b
      false,  // trans_c
      false,  // trans_d
      1.0f,   // alpha
      0.0f,   // beta
  };

  const xblas::FcBatchEpilogue<float> epilogue;

  return xblas::fc_batch<3, XT, float, 0, 3, XT, float, 0, 3, XT, float, 0, 3, XT, float, 0, TGEMM, TGEMMO, TINTER_RES,
                         float>(ctx, A, B, C, D, desc, epilogue);
}

template int XpuBatchedMatMulNdScale<bfloat16>(xdnn::Context*, const bfloat16*, const bfloat16*, bfloat16*, int64_t,
                                               int64_t, int64_t, int64_t);
template int XpuBatchedMatMulNdScale<float16>(xdnn::Context*, const float16*, const float16*, float16*, int64_t,
                                              int64_t, int64_t, int64_t);

// float specialization: not supported by xblas fc_batch
template <>
int XpuBatchedMatMulNdScale<float>(xdnn::Context* /*ctx*/, const float* /*a*/, const float* /*b*/, float* /*c*/,
                                   int64_t /*m*/, int64_t /*n*/, int64_t /*k*/, int64_t /*batch*/) {
  return -1;
}

// ── INT8 Batched MatMul ──────────────────────────────────────────────────────

template <typename T>
int XpuBatchedMatMulInt8(xdnn::Context* ctx, const T* a, const int8_t* b, const float* b_scales, T* c, int64_t m,
                         int64_t n, int64_t k, int64_t batch, int64_t in_stride, int64_t out_stride) {
  using XT = xdnn_t<T>;
  using Traits = BmmInt8TypeTraits<T>;
  using TGEMMO = typename Traits::TGEMMO;
  using TINTER_RES = typename Traits::TINTER_RES;

  xdnn::ctx_guard guard(ctx);

  // Stride resolution: -1 → compact (K or N).
  // Mirrors xsglang mla_int8_bmm: in_stride = K + D_in (e.g. qk_nope + qk_rope),
  // out_stride = N + D_out (e.g. kv_lora_rank + qk_rope).
  const int64_t a_ldn = (in_stride > 0) ? in_stride : k;
  const int64_t d_stride = (out_stride > 0) ? out_stride : n;
  const int64_t d_in = a_ldn - k;      // reserved tail in A (e.g. qk_rope_head_dim)
  const int64_t d_out = d_stride - n;  // reserved tail in C

  // Step 1: Per-token INT8 quantization of A with scale transpose.
  // A is [M, B, K(+D)] physically. quant2d_with_scale_transpose treats it as:
  //   x[m, group_num, n] → y_int8[m, group_num, n] + scale[group_num, m, 1]
  // Here: m=M, group_num=B(batch), n=K. ldn=a_ldn to stride-read (skip D_in tail).
  int8_t* a_int8 = guard.alloc_l3_or_gm<int8_t>(m * batch * k);
  float* a_scale = guard.alloc_l3_or_gm<float>(batch * m);
  if (!a_int8 || !a_scale) return -1;

  int ret = infer_ops::quant2d_with_scale_transpose<XT>(ctx, xcast(a), a_int8, a_scale, m, batch, k,
                                                        /*ldn=*/a_ldn, /*force_sdnn=*/false);
  if (ret != 0) return ret;

  // Step 2: INT8 fc_batch
  // A_int8: [M, B, K] → batch-first {batch, m, k}, stride {k, batch*k, 1}
  // a_scale: [B, M] (output of quant2d_with_scale_transpose) → scale for A
  const xblas::NdScaleTensor<3, const int8_t, const float> A_nd{
      a_int8, nullptr, {batch, m, k}, {k, batch * k, 1}, a_scale, {1, 1, k}, {batch, m, 1}, {m, 1, 1},
  };

  // B_int8: [B, N, K] contiguous, with per-channel scale [B, N]
  const xblas::NdScaleTensor<3, const int8_t, const float> B_nd{
      b, nullptr, {batch, n, k}, {n * k, k, 1}, const_cast<float*>(b_scales), {1, 1, k}, {batch, n, 1}, {n, 1, 1},
  };

  // C placeholder (beta=0)
  const xblas::NdScaleTensor<3, const XT, const float> C_nd{
      nullptr, nullptr, {batch, m, n}, {d_stride, batch * d_stride, 1}, nullptr, {1, 1, 1}, {batch, m, 1}, {1, 1, 1},
  };

  // D output: [M, B, N(+D)] → batch-first {batch, m, n}, stride {d_stride, batch*d_stride, 1}
  const xblas::NdScaleTensor<3, XT, const float> D_nd{
      xcast_m(c), nullptr, {batch, m, n}, {d_stride, batch * d_stride, 1}, nullptr, {1, 1, 1}, {1, 1, 1}, {1, 1, 1},
  };

  const xblas::FcBatchDescV2<int8_t, TGEMMO, TINTER_RES> desc{
      false,  // trans_a
      true,   // trans_b
      false,  // trans_c
      false,  // trans_d
      1.0f,   // alpha
      0.0f,   // beta
  };

  const xblas::FcBatchEpilogue<float> epilogue;

  ret = xblas::fc_batch<3, int8_t, float, 0, 3, int8_t, float, 0, 3, XT, float, 0, 3, XT, float, 0, int8_t, TGEMMO,
                        TINTER_RES, float>(ctx, A_nd, B_nd, C_nd, D_nd, desc, epilogue);
  if (ret != 0) return ret;

  // Step 3 (same-type only): copy reserved tail from A to C.
  // Mirrors xsglang mla_int8_bmm do_copy_2d: when T_IN == T_OUT (same-type path)
  // and both D_in and D_out > 0, copy A[..., K:K+D] → C[..., N:N+D].
  // In MLA decode, D_in == D_out == qk_rope_head_dim (A is [M,B,K+rope], C is [M,B,N+rope]).
  // xsglang enforces out.size(2) == n + d (where d = D_in), so D_out == D_in is required.
  if (d_in > 0 && d_out > 0) {
    KLLM_CHECK_WITH_INFO(d_in == d_out, fmt::format("XpuBatchedMatMulInt8 copy2d: D_in({}) must equal D_out({}) "
                                                    "(in_stride={}, k={}, out_stride={}, n={})",
                                                    d_in, d_out, in_stride, k, out_stride, n));
    // copy2d(ctx, src, dst, m_count, ldx, ldy, n_copy)
    // src = A + K  (offset to rope region in A's last dim)
    // dst = C + N  (offset to rope region in C's last dim)
    // m_count = M * B, ldx = a_ldn, ldy = d_stride, n_copy = d_in
    ret = baidu::xpu::api::copy2d(ctx, xcast(a) + k, xcast_m(c) + n, m * batch, a_ldn, d_stride, d_in);
    if (ret != 0) return ret;
  } else if (d_in > 0 || d_out > 0) {
    // D tail present in only one side: nothing to copy (asymmetric reservation is a
    // caller error for same-type path). In MLA decode D_in == D_out == qk_rope always
    // holds, so reaching here means the caller passed inconsistent strides. We do NOT
    // write the C tail [N, N+D_out) — it stays uninitialized and will be read as RoPE
    // tail garbage by downstream attention. Surface this loudly so caller bugs surface
    // instead of silently corrupting attention.
    KLLM_LOG_WARNING << "XpuBatchedMatMulInt8: asymmetric reserved tail (D_in=" << d_in << ", D_out=" << d_out
                     << ", in_stride=" << in_stride << ", k=" << k << ", out_stride=" << out_stride
                     << ", n=" << n << ") — C tail [" << n << ", " << n + d_out
                     << ") will be left UNINITIALIZED. MLA same-type path expects D_in == D_out == qk_rope.";
  }

  return 0;
}

template int XpuBatchedMatMulInt8<bfloat16>(xdnn::Context*, const bfloat16*, const int8_t*, const float*, bfloat16*,
                                            int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
template int XpuBatchedMatMulInt8<float16>(xdnn::Context*, const float16*, const int8_t*, const float*, float16*,
                                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

// float specialization: not supported
template <>
int XpuBatchedMatMulInt8<float>(xdnn::Context* /*ctx*/, const float* /*a*/, const int8_t* /*b*/,
                                const float* /*b_scales*/, float* /*c*/, int64_t /*m*/, int64_t /*n*/, int64_t /*k*/,
                                int64_t /*batch*/, int64_t /*in_stride*/, int64_t /*out_stride*/) {
  return -1;
}

// ── Mixed-dtype INT8 Batched MatMul ──────────────────────────────────────────

template <typename T_IN, typename T_OUT>
int XpuBatchedMatMulInt8Mixed(xdnn::Context* ctx, const T_IN* a, const int8_t* b, const float* b_scales, T_OUT* c,
                              int64_t m, int64_t n, int64_t k, int64_t batch, int64_t in_stride, int64_t out_stride) {
  using XIN = xdnn_t<T_IN>;
  using XOUT = xdnn_t<T_OUT>;
  using Traits = BmmInt8MixedTypeTraits<T_OUT>;
  using TGEMMO = typename Traits::TGEMMO;
  using TINTER_RES = typename Traits::TINTER_RES;

  xdnn::ctx_guard guard(ctx);

  // Stride resolution: -1 → compact (K or N).
  // Mirrors xsglang mla_int8_bmm: in_stride = K + D_in, out_stride = N + D_out.
  const int64_t a_ldn = (in_stride > 0) ? in_stride : k;
  const int64_t d_stride = (out_stride > 0) ? out_stride : n;

  // Step 1: Per-token INT8 quantization of A using the INPUT dtype T_IN.
  // ldn=a_ldn to stride-read A (skip D_in tail, e.g. qk_rope in decode q bmm).
  int8_t* a_int8 = guard.alloc_l3_or_gm<int8_t>(m * batch * k);
  float* a_scale = guard.alloc_l3_or_gm<float>(batch * m);
  if (!a_int8 || !a_scale) return -1;

  int ret = infer_ops::quant2d_with_scale_transpose<XIN>(ctx, xcast(a), a_int8, a_scale, m, batch, k,
                                                         /*ldn=*/a_ldn, /*force_sdnn=*/false);
  if (ret != 0) return ret;

  // Step 2: INT8 fc_batch, GEMM output in the OUTPUT dtype T_OUT.
  const xblas::NdScaleTensor<3, const int8_t, const float> A_nd{
      a_int8, nullptr, {batch, m, k}, {k, batch * k, 1}, a_scale, {1, 1, k}, {batch, m, 1}, {m, 1, 1},
  };
  const xblas::NdScaleTensor<3, const int8_t, const float> B_nd{
      b, nullptr, {batch, n, k}, {n * k, k, 1}, const_cast<float*>(b_scales), {1, 1, k}, {batch, n, 1}, {n, 1, 1},
  };
  const xblas::NdScaleTensor<3, const XOUT, const float> C_nd{
      nullptr, nullptr, {batch, m, n}, {d_stride, batch * d_stride, 1}, nullptr, {1, 1, 1}, {batch, m, 1}, {1, 1, 1},
  };
  // D output: stride {d_stride, batch*d_stride, 1} — reserves D_out tail in last dim.
  const xblas::NdScaleTensor<3, XOUT, const float> D_nd{
      xcast_m(c), nullptr, {batch, m, n}, {d_stride, batch * d_stride, 1}, nullptr, {1, 1, 1}, {1, 1, 1}, {1, 1, 1},
  };

  const xblas::FcBatchDescV2<int8_t, TGEMMO, TINTER_RES> desc{
      false,  // trans_a
      true,   // trans_b
      false,  // trans_c
      false,  // trans_d
      1.0f,   // alpha
      0.0f,   // beta
  };

  const xblas::FcBatchEpilogue<float> epilogue;

  return xblas::fc_batch<3, int8_t, float, 0, 3, int8_t, float, 0, 3, XOUT, float, 0, 3, XOUT, float, 0, int8_t, TGEMMO,
                         TINTER_RES, float>(ctx, A_nd, B_nd, C_nd, D_nd, desc, epilogue);
  // No copy2d in Mixed path: T_IN != T_OUT means the reserved tail (qk_rope)
  // is written by a different kernel (e.g. XpuDpskDecodeRotaryEmbeddingV2),
  // not copied from A.
}

template int XpuBatchedMatMulInt8Mixed<bfloat16, xbfloat16_t>(xdnn::Context*, const bfloat16*, const int8_t*,
                                                              const float*, xbfloat16_t*, int64_t, int64_t, int64_t,
                                                              int64_t, int64_t, int64_t);
template int XpuBatchedMatMulInt8Mixed<xbfloat16_t, bfloat16>(xdnn::Context*, const xbfloat16_t*, const int8_t*,
                                                              const float*, bfloat16*, int64_t, int64_t, int64_t,
                                                              int64_t, int64_t, int64_t);
// fp16 variants: needed for linkage when inter_data_type_ is fp16 (DISPATCH_BY_3_DTYPE instantiates
// ForwardT<float16>, which references these). Never taken at runtime — the fast xbf16 path is bf16-only
// — but xsglang mla_int8_bmm dispatches TA/TD independently, so fp16-quant + xbf16-GEMM is valid.
template int XpuBatchedMatMulInt8Mixed<float16, xbfloat16_t>(xdnn::Context*, const float16*, const int8_t*,
                                                             const float*, xbfloat16_t*, int64_t, int64_t, int64_t,
                                                             int64_t, int64_t, int64_t);
template int XpuBatchedMatMulInt8Mixed<xbfloat16_t, float16>(xdnn::Context*, const xbfloat16_t*, const int8_t*,
                                                             const float*, float16*, int64_t, int64_t, int64_t, int64_t,
                                                             int64_t, int64_t);

}  // namespace ksana_llm
