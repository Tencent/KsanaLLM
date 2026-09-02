/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/batched_matmul_layer.h"

#include <type_traits>

#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/batched_matmul_wrapper.h"

namespace ksana_llm {

Status BatchedMatMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;
  inter_data_type_ = runtime_config.inter_data_type;
  return Status();
}

size_t BatchedMatMulLayer::GetWorkspaceSize() { return 0; }

Status BatchedMatMulLayer::Forward(const Tensor* a, const Tensor* b, Tensor* output, const LayerExecContext& exec_ctx) {
  // Single dispatch on inter_data_type_ (the model's activation type). The same-type vs
  // mixed-dtype (Kunlun fast-bf16) split is decided inside ForwardT by comparing a.dtype and
  // output.dtype — mirroring xsglang mla_int8_bmm, which quantizes A by mat_a.dtype and runs
  // the GEMM in out.dtype independently. The two paths differ ONLY by the copy2d of the reserved
  // RoPE tail: same-type does it (in the wrapper), mixed-type leaves it to a later kernel.
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *a, *b, *output, exec_ctx);
}

template <typename T>
Status BatchedMatMulLayer::ForwardT(const Tensor& a, const Tensor& b, Tensor& output,
                                    const LayerExecContext& exec_ctx) {
  // Input convention for Kunlun backend:
  //   a: A [M, B, K(+D_in)]   activation; shape[2] may exceed the weight K to reserve a RoPE tail.
  //   b: B [B, N, K]          weight stored in [B, N, K] for xblas::fc_batch trans_b=true.
  //   output: C [M, B, N(+D_out)]  result; shape[2] (if 3-D) may exceed N to reserve a RoPE tail.
  KLLM_CHECK_WITH_INFO(a.shape.size() == 3, "a shape size should be 3.");
  KLLM_CHECK_WITH_INFO(b.shape.size() == 3, "b shape size should be 3.");
  // output may be 3-D (rope-tail-reserved, e.g. w_uk_t) or 2-D compact (e.g. w_uv, whose caller
  // passes a flattened [tokens, bs*n] view). Only a 3-D output can carry an out-stride.
  KLLM_CHECK_WITH_INFO(output.shape.size() == 2 || output.shape.size() == 3, "output shape size should be 2 or 3.");
  KLLM_CHECK_WITH_INFO(a.shape[1] == b.shape[0], "input batch size should be equal.");
  // Contraction dim K comes from the weight (b.shape[2]); the activation's last dim may exceed it
  // to carry a reserved RoPE tail (stride), so require >= not ==.
  KLLM_CHECK_WITH_INFO(a.shape[2] >= b.shape[2], "input k dim must be >= weight k dim.");

  const int64_t m = static_cast<int64_t>(a.shape[0]);
  const int64_t bs = static_cast<int64_t>(a.shape[1]);
  const int64_t k = static_cast<int64_t>(b.shape[2]);  // true contraction dim from weight
  const int64_t n = static_cast<int64_t>(b.shape[1]);  // weight dim1 is N

  // Derive stride (D-dim reservation) from shapes: -1 → compact. A 2-D output is always compact
  // (out_last = n); only a 3-D output whose last dim exceeds N reserves a tail.
  const int64_t a_last = static_cast<int64_t>(a.shape[2]);
  const int64_t out_last = (output.shape.size() == 3) ? static_cast<int64_t>(output.shape[2]) : n;
  const int64_t in_stride = (a_last > k) ? a_last : -1;
  const int64_t out_stride = (out_last > n) ? out_last : -1;

  // Mixed-dtype (Kunlun fast-bf16) INT8 bmm: the activation and output dtypes differ. One side is
  // xbf16 (marked TYPE_FP16, 2-byte like bf16); the other is T (== inter_data_type_). Reached only
  // via the fast path (bf16 model), so T is bf16/fp16 here, never fp32. Same-type otherwise.
  //
  // === Kunlun fast-bf16 xbf16 marker convention (centralized here) ===
  // xbfloat16 (xbf16) is a 2-byte Kunlun internal type with the same bit-width as fp16/bf16 but a
  // distinct numeric format. To avoid adding a DataType enum (which would ripple through
  // serialization, Python bindings, weight loading, etc.), the fast-bf16 path reuses TYPE_FP16 as a
  // marker: any Tensor whose dtype == TYPE_FP16 inside this path carries xbf16 data, NOT real fp16.
  // This is a LOCAL convention — only the fast-bf16 decode path (bf16 model, enable_fast_xbfp16_attn)
  // sets this marker, and only the following dtype pairs are legal in the mixed INT8 bmm:
  //   - (a=TYPE_BF16, output=TYPE_FP16): T→xbf16  (w_uk_t: bf16 in, xbf16 out)
  //   - (a=TYPE_FP16, output=TYPE_BF16): xbf16→T   (w_uv:   xbf16 in, bf16 out)
  // The dispatch direction is read off output.dtype: TYPE_FP16 → out is xbf16, else in is xbf16.
  //
  // Marker lifecycle & caller obligations:
  //   1. PRODUCERS set output->dtype = TYPE_FP16 at these sites (all gated by enable_fast_xbfp16_attn_):
  //      - paged_mla_attention_layer.cpp Step 5: attention output is xbf16
  //      - multihead_latent_attention.cpp w_uk_t bmm: q_nope output marked xbf16
  //      - multihead_latent_attention.cpp w_uv bmm: reduce_buffer input marked xbf16
  //   2. CONSUMERS (BatchedMatMulLayer mixed path) read the marker to dispatch XpuBatchedMatMulInt8Mixed.
  //   3. CONSUMERS MUST reset the marker dtype immediately after the bmm returns, because the same
  //      buffer is reused downstream as a shared scratch (e.g. reduce_buffer → o_proj). A leaked
  //      TYPE_FP16 marker on bf16 data would mislead a later INT8 bmm into the mixed path, silently
  //      misreading bf16 as xbf16.
  // This file (BatchedMatMulLayer::ForwardT) deliberately PRESERVES the caller-set marker on the
  // mixed path's exit (line "if (!mixed) output.dtype = a.dtype" — mixed branch skips the overwrite)
  // because the dispatch direction depends on it. Reset is the caller's responsibility, not ours.
  const bool mixed = (a.dtype != output.dtype);

  if (m == 0) {
    output.shape = {0, static_cast<size_t>(bs), static_cast<size_t>(out_last)};
    // Same-type path: propagate a.dtype. Mixed path preserves caller-set xbf16 marker (see above).
    if (!mixed) output.dtype = a.dtype;
    return Status();
  }

  xdnn::Context* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));

  int ret = 0;
  if (b.dtype == TYPE_INT8) {
    // INT8 weight path: activation dynamically quantized, then INT8 BMM.
    KLLM_CHECK_WITH_INFO(b.weight_scales != nullptr,
                         "BatchedMatMulLayer INT8 path: weight tensor must have weight_scales bound.");
    const int8_t* b_ptr = b.GetPtr<int8_t>();
    const float* b_scales = b.weight_scales->GetPtr<float>();
    if (mixed) {
      // Mixed path: quantize A by T_IN, run GEMM in T_OUT, NO copy2d (a later kernel — RoPE v2 —
      // writes the reserved tail). The xbf16 side is xbfloat16_t; the other side is T. Direction is
      // read off output.dtype: TYPE_FP16 (xbf16) → T→xbf16 (w_uk_t / decode-q), else xbf16→T (w_uv).
      if constexpr (std::is_same_v<T, float>) {
        KLLM_THROW("BatchedMatMulLayer mixed INT8 bmm is not supported for fp32.");
      } else {
        // Whitelist the only two legal mixed-dtype combinations: (bf16, xbf16) and (xbf16, bf16).
        // xbf16 data is tagged TYPE_FP16 (same 2-byte width); any other dtype pair is a caller bug.
        const bool bf16_in_xbf16_out = (a.dtype == TYPE_BF16) && (output.dtype == TYPE_FP16);
        const bool xbf16_in_bf16_out = (a.dtype == TYPE_FP16) && (output.dtype == TYPE_BF16);
        KLLM_CHECK_WITH_INFO(bf16_in_xbf16_out || xbf16_in_bf16_out,
                             fmt::format("BatchedMatMulLayer mixed INT8 bmm: only (bf16,xbf16) or (xbf16,bf16) "
                                         "dtype pairs are allowed, got a.dtype={}, output.dtype={}.",
                                         a.dtype, output.dtype));
        if (output.dtype == TYPE_FP16) {
          ret = XpuBatchedMatMulInt8Mixed<T, xbfloat16_t>(
              xctx, a.GetPtr<T>(), b_ptr, b_scales, output.GetPtr<xbfloat16_t>(), m, n, k, bs, in_stride, out_stride);
        } else {
          ret = XpuBatchedMatMulInt8Mixed<xbfloat16_t, T>(xctx, a.GetPtr<xbfloat16_t>(), b_ptr, b_scales,
                                                          output.GetPtr<T>(), m, n, k, bs, in_stride, out_stride);
        }
      }
    } else {
      // Same-type INT8: the wrapper copy2d's the reserved tail (A[.., K:] → C[.., N:]) when both
      // strides are present, so the (non-fast) decode-q path needs no separate q split/concat.
      ret = XpuBatchedMatMulInt8<T>(xctx, a.GetPtr<T>(), b_ptr, b_scales, output.GetPtr<T>(), m, n, k, bs, in_stride,
                                    out_stride);
    }
  } else {
    // Same-type non-INT8 dense bmm (bf16×bf16 / fp16×fp16). No stride support in this SDK path.
    KLLM_CHECK_WITH_INFO(
        in_stride < 0 && out_stride < 0,
        fmt::format(
            "non-INT8 dense batched matmul (XpuBatchedMatMul, same-type bf16/fp16) does not support "
            "strided (D-tail) inputs — only the INT8 path (XpuBatchedMatMulInt8 / Int8Mixed) does. "
            "Got in_stride={} (a.shape[2]={} vs k={}), out_stride={} (out_last={} vs n={}). "
            "Tensor shapes: a={}, b={}, output={}; dtypes: a={}, b={}, output={} (mixed={}). "
            "If this is a RoPE-tail-reserved MLA bmm (e.g. w_uk_t / decode-q), route it through the "
            "INT8 weight path (b.dtype=TYPE_INT8); if non-INT8 is required, drop the tail reservation "
            "and pass compact last-dim tensors (a.shape[2]==k, output last-dim==n).",
            in_stride, a_last, k, out_stride, out_last, n, Vector2Str(a.shape), Vector2Str(b.shape),
            Vector2Str(output.shape), GetTypeString(a.dtype), GetTypeString(b.dtype), GetTypeString(output.dtype),
            mixed));
    ret = XpuBatchedMatMul<T>(xctx, a.GetPtr<T>(), b.GetPtr<T>(), output.GetPtr<T>(), m, n, k, bs);
  }

  if (ret != 0) {
    KLLM_LOG_ERROR << "BatchedMatMulLayer failed with ret=" << ret << " (m=" << m << ", bs=" << bs << ", n=" << n
                   << ", k=" << k << ", in_stride=" << in_stride << ", out_stride=" << out_stride << ", mixed=" << mixed
                   << ")";
    return Status(RET_RUNTIME_FAILED, "XpuBatchedMatMul failed in BatchedMatMulLayer.");
  }

  output.shape = {static_cast<size_t>(m), static_cast<size_t>(bs), static_cast<size_t>(out_last)};
  // Same-type path: propagate a.dtype to output. Mixed path deliberately PRESERVES the caller-set
  // TYPE_FP16 (xbf16 marker) — see "xbf16 marker convention" block above. Reset is the caller's job.
  if (!mixed) output.dtype = a.dtype;
  return Status();
}

}  // namespace ksana_llm
