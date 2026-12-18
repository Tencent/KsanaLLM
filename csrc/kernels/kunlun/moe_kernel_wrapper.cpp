/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/moe_kernel_wrapper.h"
#include "kernels/kunlun/moe_topk_softplus_sqrt_fused_launcher.h"

#include <infer_ops.h>         // infer_ops::moe_softmax_topk, moe_ffn_pre_sorted, etc.
#include <xblas_legacy_api.h>  // xblas::moe_fc_fusion
#include <xpu/kernel/cluster3_type.h>
#include <xpu/refactor/util/int4.h>          // ::int4_t
#include <xpu/refactor/util/int4_wo_int8.h>  // ::int4_wo_int8
#include <xpu/refactor/xpukernel_aten.h>
#include <xpu/xdnn.h>

#include <type_traits>

namespace xblas = baidu::xpu::xblas;

namespace ksana_llm {

// ── sigmoid ──────────────────────────────────────────────────────────────────

template <typename T>
int XpuSigmoid(xdnn::Context* ctx, const T* x, T* y, int64_t len) {
  return xdnn::sigmoid<xdnn_t<T>>(ctx, xcast(x), xcast_m(y), len);
}

template int XpuSigmoid<float>(xdnn::Context*, const float*, float*, int64_t);
template int XpuSigmoid<float16>(xdnn::Context*, const float16*, float16*, int64_t);
template int XpuSigmoid<bfloat16>(xdnn::Context*, const bfloat16*, bfloat16*, int64_t);

// ── element-wise mul ─────────────────────────────────────────────────────────

template <typename T>
int XpuMul(xdnn::Context* ctx, const T* x, const T* y, T* z, int64_t len) {
  return xdnn::mul<xdnn_t<T>>(ctx, xcast(x), xcast(y), xcast_m(z), len);
}

template int XpuMul<float>(xdnn::Context*, const float*, const float*, float*, int64_t);
template int XpuMul<float16>(xdnn::Context*, const float16*, const float16*, float16*, int64_t);
template int XpuMul<bfloat16>(xdnn::Context*, const bfloat16*, const bfloat16*, bfloat16*, int64_t);

// ── broadcast mul ────────────────────────────────────────────────────────────

template <typename T>
int XpuBroadcastMul(xdnn::Context* ctx, const T* x, const T* y, T* z, const std::vector<int64_t>& x_shape,
                    const std::vector<int64_t>& y_shape) {
  return xdnn::broadcast_mul<xdnn_t<T>>(ctx, xcast(x), xcast(y), xcast_m(z), x_shape, y_shape);
}

template int XpuBroadcastMul<float>(xdnn::Context*, const float*, const float*, float*, const std::vector<int64_t>&,
                                    const std::vector<int64_t>&);
template int XpuBroadcastMul<float16>(xdnn::Context*, const float16*, const float16*, float16*,
                                      const std::vector<int64_t>&, const std::vector<int64_t>&);
template int XpuBroadcastMul<bfloat16>(xdnn::Context*, const bfloat16*, const bfloat16*, bfloat16*,
                                       const std::vector<int64_t>&, const std::vector<int64_t>&);

// ── fused swiglu (row-based, for MoE) ────────────────────────────────────────

template <typename T>
int XpuSwiglu(xdnn::Context* ctx, const T* x, T* z, int64_t m, int64_t n, float limit, int limit_mode) {
  // swiglu: input x [m, 2*n], output z [m, n]
  // turn=true means layout is [gate|up] (first half is gate, second half is up)
  // NOTE: infer_ops::swiglu dispatches swiglu_fwd (not swish_glu_sdnn).
  // When KunlunXin provides a force_sdnn overload for the non-EP swiglu,
  // switch to that to align with XSGLANG's swish_glu_sdnn kernel.
  std::vector<int64_t> xshape = {m, 2 * n};
  return infer_ops::swiglu<xdnn_t<T>>(ctx, xcast(x), (const xdnn_t<T>*)nullptr, xcast_m(z), xshape, /*axis=*/1,
                                      /*turn=*/true, limit, limit_mode);
}

template int XpuSwiglu<float>(xdnn::Context*, const float*, float*, int64_t, int64_t, float, int);
template int XpuSwiglu<float16>(xdnn::Context*, const float16*, float16*, int64_t, int64_t, float, int);
template int XpuSwiglu<bfloat16>(xdnn::Context*, const bfloat16*, bfloat16*, int64_t, int64_t, float, int);

// ── fast_swiglu (uses xdnn::fast_swiglu, enabled by XSGL_FAST_SWIGLU=1) ─────

template <typename T>
int XpuFastSwiglu(xdnn::Context* ctx, const T* x, T* z, int64_t m, int64_t n) {
  // fast_swiglu: input x [m, 2*n], output z [m, n]
  // turn=true: first half is gate (SiLU applied), second half is up (element-wise mul)
  std::vector<int64_t> xshape = {m, 2 * n};
  return xdnn::fast_swiglu<xdnn_t<T>>(ctx, xcast(x), xcast_m(z), xshape, /*axis=*/1, /*turn=*/true);
}

template int XpuFastSwiglu<float>(xdnn::Context*, const float*, float*, int64_t, int64_t);
template int XpuFastSwiglu<float16>(xdnn::Context*, const float16*, float16*, int64_t, int64_t);
template int XpuFastSwiglu<bfloat16>(xdnn::Context*, const bfloat16*, bfloat16*, int64_t, int64_t);

// ── fast_sigmoid (对应 xsglang: sigmoid_sdnn, 用于 Kimi-K2.6 MoE scoring) ────

template <typename T>
int XpuFastSigmoid(xdnn::Context* ctx, const T* x, T* y, int64_t len) {
  // xpytorch::xpu::api::fast_sigmoid 在 xsglang 中通过 xpukernel context 调用
  // 对于 KsanaLLM 通过 xdnn::sigmoid 路由, 性能已优化
  return xdnn::sigmoid<xdnn_t<T>>(ctx, xcast(x), xcast_m(y), len);
}

template int XpuFastSigmoid<float>(xdnn::Context*, const float*, float*, int64_t);
template int XpuFastSigmoid<float16>(xdnn::Context*, const float16*, float16*, int64_t);
template int XpuFastSigmoid<bfloat16>(xdnn::Context*, const bfloat16*, bfloat16*, int64_t);

// ── moe_fused_gate_kimi_k2: Sigmoid + TopK (Kimi-K2.6 专用) ─────────────────

template <typename T, typename TS, typename TID>
int XpuMoeFusedGateKimiK2(xdnn::Context* ctx, const T* input, const float* bias, TS* topk_score, TID* topk_idx,
                          int64_t m, int64_t num_experts, int64_t topk, bool renormalize, float routed_scaling_factor,
                          int32_t* block_statistic, int64_t block_num) {
  // 对应 xsglang: infer_ops::moe_fused_gate_kimi_k2
  // input [m, num_experts] + bias [num_experts] → sigmoid → topk → score
  // TBIAS 默认是 TI，这里必须显式写 float，否则 bf16/fp16 激活下会把 FP32 bias 当成半精度读。
  return infer_ops::moe_fused_gate_kimi_k2<xdnn_t<T>, xdnn_t<TS>, TID, float>(
      ctx,
      xcast(input),                               // input_ptr
      bias,                                       // bias_ptr (nullable, fp32)
      reinterpret_cast<xdnn_t<TS>*>(topk_score),  // output_ptr
      topk_idx,                                   // indices_ptr
      m,                                          // num_rows
      num_experts,                                // num_experts
      topk,                                       // topk
      renormalize,                                // renormalize
      routed_scaling_factor,                      // routed_scaling_factor
      true,                                       // apply_routed_scaling_factor_on_output
      block_statistic,                            // block_statistic
      block_num);                                 // block_num
}

template int XpuMoeFusedGateKimiK2<bfloat16, float, int>(xdnn::Context*, const bfloat16*, const float*, float*, int*,
                                                         int64_t, int64_t, int64_t, bool, float, int32_t*, int64_t);
template int XpuMoeFusedGateKimiK2<float16, float, int>(xdnn::Context*, const float16*, const float*, float*, int*,
                                                        int64_t, int64_t, int64_t, bool, float, int32_t*, int64_t);
template int XpuMoeFusedGateKimiK2<float, float, int>(xdnn::Context*, const float*, const float*, float*, int*, int64_t,
                                                      int64_t, int64_t, bool, float, int32_t*, int64_t);

// ── moe_sigmoid_topk_norm_fusion: Sigmoid + Group TopK + Norm ────────────────

template <typename T, typename TS, typename TID>
int XpuMoeSigmoidTopkNorm(xdnn::Context* ctx, const T* input, const float* bias, float scale, TS* topk_score,
                          TID* topk_idx, int32_t* block_statistic, int64_t m, int64_t num_experts,
                          int64_t num_expert_group, int64_t topk_group, int64_t topk, int64_t block_num) {
  // 对应 xsglang: infer_ops::moe_sigmoid_topk_norm_fusion
  // Note: infer_ops API takes non-const float* bias (legacy API design), but does not modify it
  return infer_ops::moe_sigmoid_topk_norm_fusion<xdnn_t<T>, xdnn_t<TS>, TID>(
      ctx,
      xcast(input),                               // x
      const_cast<float*>(bias),                   // bias (fp32, nullable) — API takes non-const but doesn't modify
      scale,                                      // scale (routed_scaling_factor)
      reinterpret_cast<xdnn_t<TS>*>(topk_score),  // score
      topk_idx,                                   // index
      block_statistic,                            // block_statistic
      m,                                          // m
      num_experts,                                // n (num_experts)
      num_expert_group,                           // n_group
      topk_group,                                 // topk_group
      topk,                                       // top_k
      block_num);                                 // block_num
}

template int XpuMoeSigmoidTopkNorm<bfloat16, float, int>(xdnn::Context*, const bfloat16*, const float*, float, float*,
                                                         int*, int32_t*, int64_t, int64_t, int64_t, int64_t, int64_t,
                                                         int64_t);
template int XpuMoeSigmoidTopkNorm<float16, float, int>(xdnn::Context*, const float16*, const float*, float, float*,
                                                        int*, int32_t*, int64_t, int64_t, int64_t, int64_t, int64_t,
                                                        int64_t);
template int XpuMoeSigmoidTopkNorm<float, float, int>(xdnn::Context*, const float*, const float*, float, float*, int*,
                                                      int32_t*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

// ── MoE infer_ops wrappers ───────────────────────────────────────────────────

template <typename TI, typename TO, typename TID>
int XpuMoeSoftmaxTopk(xdnn::Context* ctx, const TI* gate, TO* topk_score, TID* topk_index, int32_t* block_statistic,
                      int64_t m, int64_t expert_num, int64_t topk, int64_t block_num) {
  // softmax + topk WITHOUT normalization (for models with norm_topk_prob=false, e.g. Qwen2-MoE)
  xdnn::ctx_guard guard(ctx);
  return infer_ops::moe_softmax_topk<xdnn_t<TI>, xdnn_t<TO>, TID>(ctx, xcast(gate),
                                                                  reinterpret_cast<xdnn_t<TO>*>(topk_score), topk_index,
                                                                  block_statistic, m, expert_num, topk, block_num);
}

template int XpuMoeSoftmaxTopk<float, float, int>(xdnn::Context*, const float*, float*, int*, int32_t*, int64_t,
                                                  int64_t, int64_t, int64_t);
template int XpuMoeSoftmaxTopk<float16, float, int>(xdnn::Context*, const float16*, float*, int*, int32_t*, int64_t,
                                                    int64_t, int64_t, int64_t);
template int XpuMoeSoftmaxTopk<bfloat16, float, int>(xdnn::Context*, const bfloat16*, float*, int*, int32_t*, int64_t,
                                                     int64_t, int64_t, int64_t);

// TBIAS: correct_bias 的元素类型。算子库 D20260908 起给 moe_softmax_topk_norm_fusion
// 新增了第 4 个模板参数 TBIAS（默认 float），correct_bias 形参类型随之由 const float* 变为
// const TBIAS*。此处透传 TBIAS 与算子对齐（而非写死 float），但本 wrapper 不使用
// correct_bias（传 nullptr），因此下方仅实例化 TBIAS=float。默认值写在头文件声明处。
template <typename TI, typename TO, typename TID, typename TBIAS>
int XpuMoeSoftmaxTopkNorm(xdnn::Context* ctx, const TI* gate, TO* norm_score, TID* topk_index, int32_t* block_statistic,
                          int64_t m, int64_t expert_num, int64_t topk, int64_t block_num, bool stable) {
  // softmax + topk WITH normalization (for models with norm_topk_prob=true, e.g. Qwen3-MoE)
  return infer_ops::moe_softmax_topk_norm_fusion<xdnn_t<TI>, xdnn_t<TO>, TID, TBIAS>(
      ctx, xcast(gate), reinterpret_cast<xdnn_t<TO>*>(norm_score), topk_index, block_statistic, m, expert_num, topk,
      block_num, nullptr, stable);
}

template int XpuMoeSoftmaxTopkNorm<float, float, int>(xdnn::Context*, const float*, float*, int*, int32_t*, int64_t,
                                                      int64_t, int64_t, int64_t, bool);
template int XpuMoeSoftmaxTopkNorm<float16, float, int>(xdnn::Context*, const float16*, float*, int*, int32_t*, int64_t,
                                                        int64_t, int64_t, int64_t, bool);
template int XpuMoeSoftmaxTopkNorm<bfloat16, float, int>(xdnn::Context*, const bfloat16*, float*, int*, int32_t*,
                                                         int64_t, int64_t, int64_t, int64_t, bool);

template <typename TID>
int XpuGenBlockStatistic(xdnn::Context* ctx, const TID* topk_ids, int32_t* block_statistic, int64_t seq_num,
                         int64_t expert_num, int64_t topk, int64_t block_num) {
  return infer_ops::gen_block_statistic<TID>(ctx, topk_ids, block_statistic, seq_num, expert_num, topk, block_num);
}

template int XpuGenBlockStatistic<int>(xdnn::Context*, const int*, int32_t*, int64_t, int64_t, int64_t, int64_t);

template <typename T, typename TID>
int XpuMoeFfnPreSorted(xdnn::Context* ctx, const T* x, const TID* index, const int32_t* block_statistic, T* sorted_x,
                       TID* moe_index, TID* expert_m, TID* sorted_tokens_num_lod, int64_t m, int64_t n,
                       int64_t expert_num, int64_t topk, int64_t block_num) {
  xdnn::ctx_guard guard(ctx);
  return infer_ops::moe_ffn_pre_sorted<xdnn_t<T>, TID>(ctx, xcast(x), index, block_statistic, xcast_m(sorted_x),
                                                       moe_index, expert_m, sorted_tokens_num_lod, m, n, expert_num,
                                                       topk, block_num);
}

template int XpuMoeFfnPreSorted<float, int>(xdnn::Context*, const float*, const int*, const int32_t*, float*, int*,
                                            int*, int*, int64_t, int64_t, int64_t, int64_t, int64_t);
template int XpuMoeFfnPreSorted<float16, int>(xdnn::Context*, const float16*, const int*, const int32_t*, float16*,
                                              int*, int*, int*, int64_t, int64_t, int64_t, int64_t, int64_t);
template int XpuMoeFfnPreSorted<bfloat16, int>(xdnn::Context*, const bfloat16*, const int*, const int32_t*, bfloat16*,
                                               int*, int*, int*, int64_t, int64_t, int64_t, int64_t, int64_t);

// ── moe_topk_softplus_sqrt: DeepSeek-V4 的 sqrt(softplus) 路由 ────────────────
template <typename TI, typename TO, typename TID, typename TBIAS>
int XpuMoeTopkSoftplusSqrt(xdnn::Context* ctx, const TI* x, const TBIAS* correction_bias, TO* topk_score,
                           TID* topk_index, int32_t* block_statistic, int64_t num_rows, int64_t expert_num,
                           int64_t topk, bool renormalize, float routed_scaling_factor, int64_t block_num,
                           int64_t shared_num, int64_t vocab_size, const TBIAS* bias_vl, const int32_t* image_mask) {
  if constexpr (std::is_same_v<TO, float> && std::is_same_v<TID, int32_t> && std::is_same_v<TBIAS, float>) {
    if (ctx && ctx->dev().type() == xdnn::kXPU3 && shared_num == 0) {
      constexpr int dtype = std::is_same_v<TI, float> ? 0 : (std::is_same_v<TI, float16> ? 1 : 2);
      int ret = launch_moe_topk_softplus_sqrt_fused(
          x, dtype, correction_bias, bias_vl, image_mask, topk_score, topk_index, block_statistic, num_rows,
          expert_num, topk, renormalize, routed_scaling_factor, ctx->ncluster(), block_num, ctx->xpu_stream);
      if (ret == 0) return ret;
    }
  }
  return infer_ops::moe_topk_softplus_sqrt<xdnn_t<TI>, xdnn_t<TO>, TID, TBIAS>(
      ctx, xcast(x), xcast(correction_bias), /*input_ids=*/nullptr, /*tid2eid=*/nullptr, xcast_m(topk_score),
      topk_index, block_statistic, num_rows, expert_num, topk, renormalize, routed_scaling_factor, block_num,
      shared_num, vocab_size, xcast(bias_vl), image_mask);
}

template int XpuMoeTopkSoftplusSqrt<float, float, int, float>(xdnn::Context*, const float*, const float*, float*, int*,
                                                              int32_t*, int64_t, int64_t, int64_t, bool, float, int64_t,
                                                              int64_t, int64_t, const float*, const int32_t*);
template int XpuMoeTopkSoftplusSqrt<float16, float, int, float>(xdnn::Context*, const float16*, const float*, float*,
                                                                int*, int32_t*, int64_t, int64_t, int64_t, bool, float,
                                                                int64_t, int64_t, int64_t, const float*,
                                                                const int32_t*);
template int XpuMoeTopkSoftplusSqrt<bfloat16, float, int, float>(xdnn::Context*, const bfloat16*, const float*, float*,
                                                                 int*, int32_t*, int64_t, int64_t, int64_t, bool, float,
                                                                 int64_t, int64_t, int64_t, const float*,
                                                                 const int32_t*);

// Compare directly into the gate's int32 mask.
int XpuMoeImageMask(xpytorch::xpu::api::Context* xpuctx, xdnn::Context* /*ctx*/, const int32_t* input_ids,
                    int32_t* image_mask, int32_t image_token_id, int64_t num_tokens) {
  return xpytorch::xpu::api::eq_scalar<int32_t, int32_t>(xpuctx, input_ids, image_mask, image_token_id, num_tokens);
}

template <typename T, typename TID>
int XpuMoeFfnPostFusion(xdnn::Context* ctx, const T* expert_hidden, const TID* moe_index, const T* topk_score, T* y,
                        int64_t m, int64_t n, int64_t topk) {
  return infer_ops::moe_ffn_post_fusion<xdnn_t<T>, TID, float>(ctx, xcast(expert_hidden), moe_index, xcast(topk_score),
                                                               /*dequant_score=*/(const float*)nullptr, xcast_m(y), m,
                                                               n, topk);
}

template int XpuMoeFfnPostFusion<float, int>(xdnn::Context*, const float*, const int*, const float*, float*, int64_t,
                                             int64_t, int64_t);
template int XpuMoeFfnPostFusion<float16, int>(xdnn::Context*, const float16*, const int*, const float16*, float16*,
                                               int64_t, int64_t, int64_t);
template int XpuMoeFfnPostFusion<bfloat16, int>(xdnn::Context*, const bfloat16*, const int*, const bfloat16*, bfloat16*,
                                                int64_t, int64_t, int64_t);

// ── XpuMoeFfnPostFusionF32Score: float score → cast → post_fusion ───────────
// 对齐 xsglang klx_fused_moe.cc: 当 TD != TWEIGHT 时，先 cast topk_weight 到 TD。

template <typename T, typename TID>
int XpuMoeFfnPostFusionF32Score(xdnn::Context* ctx, const T* expert_hidden, const TID* moe_index,
                                const float* topk_score, T* y, int64_t m, int64_t n, int64_t topk,
                                const T* shared_output) {
  if constexpr (std::is_same_v<T, float>) {
    if (shared_output != nullptr) return -1;  // SDK EP post-fusion has no FP32 output instantiation.
    // float data + float score: 直接转发到 existing wrapper
    return XpuMoeFfnPostFusion<float, TID>(ctx, expert_hidden, moe_index, topk_score, y, m, n, topk);
  } else {
    // bf16/fp16 data + float score: 需要先 cast score 到 T
    using XT = xdnn_t<T>;
    int64_t score_len = m * topk;

    // 使用 ctx_guard 分配临时 L3/GM 内存
    xdnn::ctx_guard guard(ctx);
    XT* score_cast = guard.alloc_l3_or_gm<XT>(score_len);
    if (!score_cast) return -1;

    // cast float → T
    int ret = xdnn::cast_v2<float, XT>(ctx, topk_score, score_cast, score_len);
    if (ret != 0) return ret;

    // Both kernels consume the same (token, k) -> sorted row index. Keep the
    // activation-dtype score cast on EP=1 when using the EP kernel for shared add.
    if (shared_output != nullptr) {
      ret = infer_ops::moe_ep_ffn_post_fusion<XT, TID, float, XT>(ctx, xcast(expert_hidden), moe_index, score_cast,
                                                                  nullptr, xcast_m(y), m, n, topk, 0, false,
                                                                  xcast(shared_output));
    } else {
      ret = infer_ops::moe_ffn_post_fusion<XT, TID, float>(ctx, xcast(expert_hidden), moe_index, score_cast,
                                                           /*dequant_score=*/(const float*)nullptr, xcast_m(y), m, n,
                                                           topk);
    }
    // The ctx_guard scope protects the workspace; xsglang's klx_fused_moe.cc does
    // the same without a host drain.
    return ret;
  }
}

template int XpuMoeFfnPostFusionF32Score<float, int>(xdnn::Context*, const float*, const int*, const float*, float*,
                                                     int64_t, int64_t, int64_t, const float*);
template int XpuMoeFfnPostFusionF32Score<float16, int>(xdnn::Context*, const float16*, const int*, const float*,
                                                       float16*, int64_t, int64_t, int64_t, const float16*);
template int XpuMoeFfnPostFusionF32Score<bfloat16, int>(xdnn::Context*, const bfloat16*, const int*, const float*,
                                                        bfloat16*, int64_t, int64_t, int64_t, const bfloat16*);

// Same as XpuMoeFfnPostFusionF32Score but with no float->T cast: the float scores go straight to the
// (T, TID, TD=float, TN=float) instantiation. Kept separate on purpose — XpuMoeFfnPostFusionF32Score is
// shared by every Kunlun MoE model, so only gpt_moe (which calls this one) changes numerics.
// The three instantiations are confirmed present in libapiinfer.so:
//   <float,int,float,float> <float16,int,float,float> <bfloat16,int,float,float>
template <typename T, typename TID>
int XpuMoeFfnPostFusionFloatScore(xdnn::Context* ctx, const T* expert_hidden, const TID* moe_index,
                                  const float* topk_score, T* y, int64_t m, int64_t n, int64_t topk,
                                  const T* shared_output) {
  if (shared_output != nullptr) {
    if constexpr (std::is_same_v<T, float>) {
      return -1;  // SDK EP post-fusion has no FP32 output instantiation.
    } else {
      return XpuMoeEpFfnPostFusion<T, TID>(ctx, expert_hidden, moe_index, topk_score, y, m, n, topk, shared_output);
    }
  }
  using XT = xdnn_t<T>;
  xdnn::ctx_guard guard(ctx);
  int ret = infer_ops::moe_ffn_post_fusion<XT, TID, float, float>(ctx, xcast(expert_hidden), moe_index, topk_score,
                                                                  /*dequant_score=*/(const float*)nullptr, xcast_m(y),
                                                                  m, n, topk);
  return ret;
}

template int XpuMoeFfnPostFusionFloatScore<float, int>(xdnn::Context*, const float*, const int*, const float*, float*,
                                                       int64_t, int64_t, int64_t, const float*);
template int XpuMoeFfnPostFusionFloatScore<float16, int>(xdnn::Context*, const float16*, const int*, const float*,
                                                         float16*, int64_t, int64_t, int64_t, const float16*);
template int XpuMoeFfnPostFusionFloatScore<bfloat16, int>(xdnn::Context*, const bfloat16*, const int*, const float*,
                                                          bfloat16*, int64_t, int64_t, int64_t, const bfloat16*);

// ── xblas MoE FC wrapper ─────────────────────────────────────────────────────

// Type traits for MoE FC fusion — determines internal compute types per data type.
// Following xsglang's MOE_FC_T pattern (klx_fused_moe.cc lines 8-53).
// These must match the template instantiations available in libxpu_blas.so.
template <typename T>
struct MoeFcTypeTraits;

template <>
struct MoeFcTypeTraits<float16> {
  // float16 model: GEMM in float16, intermediate/weight in float16
  // Matches symbol: moe_fc_fusion<float16,float16,float16,float16, float,float,float16,float16, int,float,float>
  using TGEMM = float;
  using TGEMM_O = float;
  using TINTER_RES = xdnn_fp16;
  using TWEIGHT = xdnn_fp16;
};

template <>
struct MoeFcTypeTraits<bfloat16> {
  // bfloat16 model: GEMM in float32 for numerical stability
  // Matches symbol: moe_fc_fusion<bfloat16,bfloat16,bfloat16,bfloat16, float,float,float,float, int,float,float>
  using TGEMM = float;
  using TGEMM_O = float;
  using TINTER_RES = float;
  using TWEIGHT = float;
};

template <typename T, typename TID>
int XpuMoeFcFusion(xdnn::Context* ctx, const T* sorted_x, const T* weight, T* out, int64_t tokens, int64_t topk,
                   int64_t m_total, int64_t n, int64_t k, int64_t num_experts, const TID* sorted_tokens_ids,
                   const TID* sorted_tokens_num_lod) {
  using XT = xdnn_t<T>;
  using Traits = MoeFcTypeTraits<T>;
  using TGEMM = typename Traits::TGEMM;
  using TGEMM_O = typename Traits::TGEMM_O;
  using TINTER_RES = typename Traits::TINTER_RES;
  using TWEIGHT = typename Traits::TWEIGHT;
  using TBIAS = float;
  using TSCALE = float;

  xdnn::ctx_guard guard(ctx);

  // MoeDesc (deprecated API, same as xsglang uses)
  xblas::MoeDesc<TGEMM, TGEMM_O, TINTER_RES, TWEIGHT, TID> desc{
      1.0f,                             // alpha
      0.0f,                             // beta
      tokens,                           // tokens
      topk,                             // topk
      (const TWEIGHT*)nullptr,          // topk_weights (not needed here)
      sorted_tokens_ids,                // topk_ids (= moe_index from pre_sorted)
      sorted_tokens_num_lod,            // sorted_tokens_num_lod
      sorted_tokens_ids,                // sorted_tokens_ids (= moe_index)
      xblas::SortMode::SortedByExpert,  // a_sort_mode
      xblas::SortMode::Normal,          // c_sort_mode
      xblas::SortMode::SortedByExpert,  // d_sort_mode
      xblas::SortMode::SortedByExpert   // topk_weights_sort_mode
  };

  xblas::MoeEpilogue<TBIAS, TSCALE> epilogue{
      xdnn::Activation_t::LINEAR,  // act
      nullptr,                     // bias
      nullptr,                     // scale_a
      nullptr,                     // scale_b
      nullptr,                     // smooth
      0,                           // bias_mode
      0,                           // scale_a_mode
      0,                           // scale_b_mode
      nullptr                      // res_maxptr
  };

  // a: input [m_total, k] (flattened sorted tokens)
  xblas::FcFusionTensor<const XT> a{xcast(sorted_x), nullptr, m_total, k, k, false};

  // b: weight [num_experts, n, k] (trans_b=true, so shape is [n, k] per expert)
  xblas::FcFusionBatchTensor<const XT> b{
      xcast(weight),  // ptr
      nullptr,        // maxptr
      num_experts,    // batch_count
      n,              // rows (output dim)
      k,              // cols (input dim)
      n * k,          // batch_offset
      k,              // ld
      true            // trans
  };

  // c: not used
  xblas::FcFusionBatchTensor<const XT> c{nullptr, nullptr, 0, 0, 0, 0, 0, false};

  // d: output [m_total, n]
  xblas::FcFusionBatchTensor<XT> d{xcast_m(out), nullptr, m_total, 1, n, n, n, false};

  int ret = xblas::moe_fc_fusion<XT, XT, XT, XT, TGEMM, TGEMM_O, TINTER_RES, TWEIGHT, TID, TBIAS, TSCALE>(
      ctx, a, b, c, d, desc, epilogue);
  return ret;
}

// float16 instantiation — matches libxpu_blas.so symbol
template int XpuMoeFcFusion<float16, int>(xdnn::Context*, const float16*, const float16*, float16*, int64_t, int64_t,
                                          int64_t, int64_t, int64_t, int64_t, const int*, const int*);

// bfloat16 instantiation — matches libxpu_blas.so symbol
template int XpuMoeFcFusion<bfloat16, int>(xdnn::Context*, const bfloat16*, const bfloat16*, bfloat16*, int64_t,
                                           int64_t, int64_t, int64_t, int64_t, int64_t, const int*, const int*);

// ── xblas MoE FC wrapper — current (non-deprecated) entry ────────────────────
//
// Binds to the MoeDescV5 + MoeEpilogueV2 + NdScaleTensor overload instead of the deprecated
// MoeDesc + MoeEpilogue one used by XpuMoeFcFusion above. Verified against the XHPC 20260426 headers
// (xblas_legacy_api.h:112): that overload takes 19 template parameters — five (rank, type,
// scale-type) triples for a/b/c/d followed by TGEMM..TSMOOTH — and every one of them is deducible
// from the arguments, so no explicit template arguments are needed.
//
// xsglang's MoE impls all use this entry (klx_fused_moe.cc / klx_fused_experts.cc via
// klx_moe_common.h); the deprecated overload has no xsglang coverage at all and mishandles a fused
// activation on bf16 — which is why the fused GELU below is only offered here.
constexpr size_t kMoeActRank = 2;     // a / c / d : [rows, cols]
constexpr size_t kMoeWeightRank = 3;  // b         : [experts, n, k]

// apply_gelu: fold GELU into the FC1 GEMM epilogue, i.e. the non-gated GELU path writes the
// activated result straight into the caller's activation buffer and no separate activation kernel
// runs. Mirrors xsglang's klx_fused_experts.cc (`fuse_fc_activation = !is_gated`, `fc_activation =
// Activation_t::GELU`). Only valid when FC1's output width is already the expert intermediate size
// (n = I, i.e. non-gated), and never for the gated SwiGLU path or for FC2.
//
// The caller must pass an `out` that does not alias `sorted_x`: the GEMM reads its input A and writes
// its output D, so overlapping them is a read-after-write hazard inside the kernel (observed as
// non-deterministic results). KunlunMoeLayer's buffer roles take care of this.
//
// No scales are used on this path, so every derived scale layout is the identity ({...}, {1,..,1},
// {1,..,1}) — exactly what the deprecated overload computes internally when scale_a/scale_b are null.
template <typename T, typename TID>
int XpuMoeFcFusionV5(xdnn::Context* ctx, const T* sorted_x, const T* weight, T* out, int64_t tokens, int64_t topk,
                     int64_t m_total, int64_t n, int64_t k, int64_t num_experts, const TID* sorted_tokens_ids,
                     const TID* sorted_tokens_num_lod, bool apply_gelu) {
  using XT = xdnn_t<T>;
  using Traits = MoeFcTypeTraits<T>;
  using TGEMM = typename Traits::TGEMM;
  using TGEMM_O = typename Traits::TGEMM_O;
  using TINTER_RES = typename Traits::TINTER_RES;
  using TWEIGHT = typename Traits::TWEIGHT;
  using TBIAS = float;
  using TSCALE = float;

  xdnn::ctx_guard guard(ctx);

  // a: activations [m_total, k] (flattened sorted tokens), row-major, unscaled.
  xblas::NdScaleTensor<kMoeActRank, const XT, const TSCALE> a{xcast(sorted_x), nullptr,      {m_total, k}, {k, 1},
                                                              nullptr,         {m_total, k}, {1, 1},       {1, 1}};

  // b: per-expert weight [num_experts, n, k], row-major, unscaled.
  xblas::NdScaleTensor<kMoeWeightRank, const XT, const TSCALE> b{
      xcast(weight), nullptr, {num_experts, n, k}, {n * k, k, 1}, nullptr, {num_experts, n, k}, {1, 1, 1}, {1, 1, 1}};

  // c: unused (empty shape, as in xsglang).
  xblas::NdScaleTensor<kMoeActRank, const XT, const TSCALE> c{nullptr, nullptr, {0, 0}, {0, 1}, nullptr, {}, {}, {}};

  // d: output [m_total, n].
  xblas::NdScaleTensor<kMoeActRank, XT, const TSCALE> d{xcast_m(out), nullptr, {m_total, n}, {n, 1},
                                                        nullptr,      {},      {},           {}};

  xblas::MoeDescV5<TGEMM, TGEMM_O, TINTER_RES, TID> desc{
      false,                                                  // trans_a
      true,                                                   // trans_b
      1.0f,                                                   // alpha
      0.0f,                                                   // beta
      tokens,                                                 // tokens
      topk,                                                   // topk
      sorted_tokens_ids,                                      // topk_ids
      sorted_tokens_num_lod,                                  // sorted_tokens_num_lod
      sorted_tokens_ids,                                      // sorted_tokens_ids
      nullptr,                                                // sorted_tokens_num
      xblas::SortMode::SortedByExpert,                        // a_sort_mode
      xblas::SortMode::Normal,                                // c_sort_mode
      xblas::SortMode::SortedByExpert,                        // d_sort_mode
      -1,                                                     // recommended_tokens (struct default)
      xblas::GroupMode::DYNAMIC_SORT_TWO_GROUP_BY_M_BOUNDARY  // groupmode (struct default)
  };

  // topk_weights is null (the weighted combine happens later in moe_ffn_post_fusion), so
  // topk_weights_sort_mode is inert; Normal matches xsglang's non-xbf16 core.
  xblas::MoeEpilogueV2<TBIAS, TWEIGHT, TSCALE> epilogue{
      apply_gelu ? xdnn::Activation_t::GELU : xdnn::Activation_t::LINEAR,  // act
      nullptr,                                                             // bias
      nullptr,                                                             // topk_weights
      nullptr,                                                             // smooth
      0,                                                                   // bias_mode
      nullptr,                                                             // res_maxptr
      xblas::SortMode::Normal                                              // topk_weights_sort_mode
  };

  // Deduces the 19-parameter modern overload from the NdScaleTensor / MoeDescV5 / MoeEpilogueV2 args.
  int ret = xblas::moe_fc_fusion(ctx, a, b, c, d, desc, epilogue);
  return ret;
}

template int XpuMoeFcFusionV5<float16, int>(xdnn::Context*, const float16*, const float16*, float16*, int64_t, int64_t,
                                            int64_t, int64_t, int64_t, int64_t, const int*, const int*, bool);
template int XpuMoeFcFusionV5<bfloat16, int>(xdnn::Context*, const bfloat16*, const bfloat16*, bfloat16*, int64_t,
                                             int64_t, int64_t, int64_t, int64_t, int64_t, const int*, const int*, bool);

// float32: ForwardT's BF16 branch is compiled for TYPE_FP32 as well (DISPATCH_BY_3_DTYPE), so this
// stub is required for the same reason as XpuMoeFcFusion's.
template <>
int XpuMoeFcFusionV5<float, int>(xdnn::Context* /*ctx*/, const float* /*sorted_x*/, const float* /*weight*/,
                                 float* /*out*/, int64_t /*tokens*/, int64_t /*topk*/, int64_t /*m_total*/,
                                 int64_t /*n*/, int64_t /*k*/, int64_t /*num_experts*/,
                                 const int* /*sorted_tokens_ids*/, const int* /*sorted_tokens_num_lod*/,
                                 bool /*apply_gelu*/) {
  return -1;  // unsupported: xblas::moe_fc_fusion has no fp32 instantiation in SDK
}

// float32: no xblas::moe_fc_fusion<float,...> exists in libxpu_blas.so.
// Use per-expert xdnn::fc loop as fallback (Plan C, implemented in test code).
template <>
int XpuMoeFcFusion<float, int>(xdnn::Context* /*ctx*/, const float* /*sorted_x*/, const float* /*weight*/,
                               float* /*out*/, int64_t /*tokens*/, int64_t /*topk*/, int64_t /*m_total*/, int64_t /*n*/,
                               int64_t /*k*/, int64_t /*num_experts*/, const int* /*sorted_tokens_ids*/,
                               const int* /*sorted_tokens_num_lod*/) {
  return -1;  // unsupported: xblas::moe_fc_fusion has no fp32 instantiation in SDK
}

// ═══════════════════════════════════════════════════════════════════════════════
// EP (Expert Parallel) MoE kernel wrappers
// Aligned with xsglang/sgl-kernel/csrc/klx/klx_ep_moe.cc
// ═══════════════════════════════════════════════════════════════════════════════

// ── EP pre-sorted (BF16 path) ────────────────────────────────────────────────

template <typename T, typename TID>
int XpuMoeEpFfnPreSorted(xdnn::Context* ctx, const T* x, const TID* index, const int32_t* block_statistic, T* sorted_x,
                         TID* moe_index, TID* expert_m, TID* sorted_tokens_num_lod, int64_t m, int64_t n,
                         int64_t expert_num, int64_t topk, int64_t block_num, int64_t ep_size, int64_t ep_rank) {
  return infer_ops::moe_ep_ffn_pre_sorted<xdnn_t<T>, TID>(ctx, xcast(x), index, block_statistic, xcast_m(sorted_x),
                                                          moe_index, expert_m, sorted_tokens_num_lod, m, n, expert_num,
                                                          topk, block_num, ep_size, ep_rank);
}

template <>
int XpuMoeEpFfnPreSorted<float, int>(xdnn::Context*, const float*, const int*, const int32_t*, float*, int*, int*, int*,
                                     int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {
  return -1;
}

template int XpuMoeEpFfnPreSorted<float16, int>(xdnn::Context*, const float16*, const int*, const int32_t*, float16*,
                                                int*, int*, int*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                                int64_t);
template int XpuMoeEpFfnPreSorted<bfloat16, int>(xdnn::Context*, const bfloat16*, const int*, const int32_t*, bfloat16*,
                                                 int*, int*, int*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                                 int64_t);

// ── EP pre-sorted + quant2d (W4A8 path) ─────────────────────────────────────

template <typename T, typename TID>
int XpuMoeEpPreSortedQuant2d(xdnn::Context* ctx, const T* x, const TID* index, const int32_t* block_statistic,
                             int8_t* quanted_y, TID* moe_index, TID* expert_m, TID* sorted_tokens_num_lod,
                             float* quant_scale, int64_t m, int64_t n, int64_t expert_num, int64_t topk,
                             int64_t block_num, int64_t ep_size, int64_t ep_rank) {
  return infer_ops::moe_ep_pre_sorted_quant2d<xdnn_t<T>, TID>(ctx, xcast(x), index, block_statistic, quanted_y,
                                                              moe_index, expert_m, sorted_tokens_num_lod, quant_scale,
                                                              m, n, expert_num, topk, block_num, ep_size, ep_rank);
}

template int XpuMoeEpPreSortedQuant2d<float16, int>(xdnn::Context*, const float16*, const int*, const int32_t*, int8_t*,
                                                    int*, int*, int*, float*, int64_t, int64_t, int64_t, int64_t,
                                                    int64_t, int64_t, int64_t);
template int XpuMoeEpPreSortedQuant2d<bfloat16, int>(xdnn::Context*, const bfloat16*, const int*, const int32_t*,
                                                     int8_t*, int*, int*, int*, float*, int64_t, int64_t, int64_t,
                                                     int64_t, int64_t, int64_t, int64_t);

// ── W4A8 MoE FC fusion ──────────────────────────────────────────────────────

namespace {

struct MoeW4A8TuningConfig {
  int recommended_tokens = -1;  // SDK scheduling hint; -1 keeps the legacy path.
  xblas::GroupMode group_mode = xblas::GroupMode::DYNAMIC_SORT_TWO_GROUP_BY_M_BOUNDARY;
};

// Offline-tuned token ranges for DeepSeek V4.1 EP4 on P800. tokens includes
// top-k expansion (main=6, draft=3); shapes outside these ranges use the legacy path.
// The small-token and extended-prefill rules require 12 SDNN resources.
MoeW4A8TuningConfig GetMoeW4A8TuningConfig(int64_t tokens, int64_t n, int64_t k, int64_t num_experts, int nsdnn) {
  MoeW4A8TuningConfig config;
  const bool fc1 = n == 4608 && k == 5120;
  const bool fc2 = n == 5120 && k == 2304;
  if (num_experts == 96 && tokens % 6 == 0) {
    const int64_t input_tokens = tokens / 6;
    const bool full_sdnn = nsdnn == 12;
    const int64_t min_tokens = full_sdnn && fc2 ? 8 : 32;
    const int64_t max_tokens = full_sdnn ? 12288 : 8192;
    if (input_tokens < min_tokens || input_tokens > max_tokens) return config;
    if (full_sdnn && input_tokens <= 128 && (fc1 || fc2)) {
      // Small-token operator measurements favor no grouping. Keep FC1 below
      // 32 input tokens on the legacy path because balanced routing regressed.
      config.recommended_tokens = 32;
      config.group_mode = xblas::GroupMode::NO_SORT_NO_GROUP;
      return config;
    }
    if (fc1) {
      if (input_tokens > 8192) {
        // Two-group scheduling: the larger hint is faster in the upper band.
        config.recommended_tokens = input_tokens <= 8961 ? 144 : 256;
        return config;
      }
      if (input_tokens <= 448) {
        config.recommended_tokens = 128;
        config.group_mode = xblas::GroupMode::DYNAMIC_SORT_THREE_GROUP;
      } else {
        // The middle bucket uses 240 to tolerate skewed expert routing.
        config.recommended_tokens = input_tokens >= 896 && input_tokens < 1280 ? 240 : 144;
      }
    } else if (fc2) {
      config.recommended_tokens = 128;
    }
  } else if (num_experts == 32 && fc1 && tokens % 3 == 0) {
    const int64_t input_tokens = tokens / 3;
    if (input_tokens >= 60 && input_tokens <= 192) config.recommended_tokens = 128;
  } else if (num_experts == 72 && tokens % 8 == 0) {
    const int64_t input_tokens = tokens / 8;
    if (input_tokens >= 32 && input_tokens <= 8192) {
      if (n == 4096 && k == 4096) {
        config.recommended_tokens = 144;
      } else if (n == 4096 && k == 2048) {
        config.recommended_tokens = 128;
      }
    }
  }
  return config;
}

}  // namespace

template <typename T, typename TID>
int XpuMoeW4A8FcFusion(xdnn::Context* ctx, const int8_t* input, const void* weight, T* output, const float* act_scale,
                       const float* weight_scale, int64_t tokens, int64_t topk, int64_t m_total, int64_t n, int64_t k,
                       int64_t num_experts, const TID* sorted_tokens_ids, const TID* sorted_tokens_num_lod) {
  if constexpr (std::is_same_v<T, float>) {
    return -1;  // W4A8 not supported for fp32
  } else {
    using XT = xdnn_t<T>;
    const int4_t* w_int4 = reinterpret_cast<const int4_t*>(weight);

    if constexpr (std::is_same_v<T, bfloat16>) {
      const auto config = GetMoeW4A8TuningConfig(tokens, n, k, num_experts, ctx->nsdnn());
      if (config.recommended_tokens > 0 && topk == 1 && m_total == tokens && ctx->dev().type() == xdnn::kXPU3 &&
          ctx->ncluster() == 12) {
        xblas::NdScaleTensor<2, const int8_t, const float> a{input,     nullptr, {m_total, k}, {k, 1},
                                                             act_scale, {1, k},  {m_total, 1}, {1, 1}};
        xblas::NdScaleTensor<3, const int4_t, const float> b{
            w_int4,       nullptr,   {num_experts, n, k}, {n * k, k, 1},
            weight_scale, {1, 1, k}, {num_experts, n, 1}, {n, 1, 1}};
        xblas::NdScaleTensor<2, const XT, const float> c{nullptr, nullptr, {0, 0}, {0, 1}, nullptr, {}, {}, {}};
        xblas::NdScaleTensor<2, XT, const float> d{xcast_m(output), nullptr, {m_total, n}, {n, 1}, nullptr, {}, {}, {}};
        xblas::MoeDescV5<int4_wo_int8, float, XT, TID> desc{false,
                                                            true,
                                                            1.0f,
                                                            0.0f,
                                                            tokens,
                                                            topk,
                                                            sorted_tokens_ids,
                                                            sorted_tokens_num_lod,
                                                            sorted_tokens_ids,
                                                            nullptr,
                                                            xblas::SortMode::SortedByExpert,
                                                            xblas::SortMode::Normal,
                                                            xblas::SortMode::SortedByExpert,
                                                            config.recommended_tokens,
                                                            config.group_mode};
        xblas::MoeEpilogueV2<float, XT, float> epilogue{
            xdnn::Activation_t::LINEAR, nullptr, nullptr, nullptr, 0, nullptr, xblas::SortMode::SortedByExpert};
        return xblas::moe_fc_fusion(ctx, a, b, c, d, desc, epilogue);
      }
    }

    // MoeDesc: tokens/topk with SortedByExpert (matches klx_ep_moe.cc)
    xblas::MoeDesc<int4_wo_int8, float, XT, XT, TID> desc{1.0f,
                                                          0.0f,
                                                          tokens,
                                                          topk,
                                                          (const XT*)nullptr,
                                                          sorted_tokens_ids,
                                                          sorted_tokens_num_lod,
                                                          sorted_tokens_ids,
                                                          xblas::SortMode::SortedByExpert,
                                                          xblas::SortMode::Normal,
                                                          xblas::SortMode::SortedByExpert,
                                                          xblas::SortMode::SortedByExpert};

    // MoeEpilogue: scale_a_mode=1 (per-token act scale), scale_b_mode=2 (per-channel weight scale)
    xblas::MoeEpilogue<float, float> epilogue{xdnn::Activation_t::LINEAR,
                                              nullptr,       // bias
                                              act_scale,     // scale_a (per-token activation scale)
                                              weight_scale,  // scale_b (per-channel weight scale)
                                              nullptr,       // smooth
                                              0,             // bias_mode
                                              1,             // scale_a_mode (per-token)
                                              2,             // scale_b_mode (per-channel)
                                              nullptr};      // res_maxptr

    // a: quantized activation [m_total, k, int8]
    xblas::FcFusionTensor<const int8_t> a{input, nullptr, m_total, k, k, false};

    // b: INT4 weight [num_experts, n, k] (logical dims, SDK handles int4 packing)
    xblas::FcFusionBatchTensor<const int4_t, 0> b{w_int4,
                                                  nullptr,
                                                  static_cast<int>(num_experts),
                                                  static_cast<int>(n),
                                                  static_cast<int>(k),
                                                  static_cast<int>(n * k),
                                                  static_cast<int>(k),
                                                  true};

    // c: not used
    xblas::FcFusionBatchTensor<const XT, 0> c{nullptr, nullptr, 0, 0, 0, 0, 0, false};

    // d: output [m_total, n]
    xblas::FcFusionBatchTensor<XT, 0> d{
        xcast_m(output),     nullptr, static_cast<int>(m_total), 1, static_cast<int>(n), static_cast<int>(n),
        static_cast<int>(n), false};

    int ret = xblas::moe_fc_fusion(ctx, a, b, c, d, desc, epilogue);
    return ret;
  }
}

template int XpuMoeW4A8FcFusion<float16, int>(xdnn::Context*, const int8_t*, const void*, float16*, const float*,
                                              const float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                              const int*, const int*);
template int XpuMoeW4A8FcFusion<bfloat16, int>(xdnn::Context*, const int8_t*, const void*, bfloat16*, const float*,
                                               const float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                               const int*, const int*);

// ── INT8 (W8A8) MoE FC fusion ───────────────────────────────────────────────
//
// Bound to the current MoeDescV5 + MoeEpilogueV2 + NdScaleTensor entry (the same one
// XpuMoeFcFusionV5 uses), NOT the deprecated MoeDesc + MoeEpilogue overload: the SDK exports no
// int8 instantiation of the deprecated overload, so a build that referenced one failed at load with
//   undefined symbol: ...xblas::moe_fc_fusion<signed char, signed char, bfloat16, bfloat16,
//                       signed char, float, bfloat16, bfloat16, int, float, float>(...)
// whereas xsglang's use_int8_w8a8 path (klx_fused_moe.cc) drives the modern entry and therefore
// exercises (and requires) it.
//
// The type choices below mirror xsglang's use_int8_w8a8 instantiation exactly, so the symbol we
// request is one the SDK actually exports:
//   TGEMM = int8_t, TGEMM_O = float, TINTER_RES = XT (the activation dtype; xsglang passes TA),
//   TWEIGHT (MoeEpilogueV2's topk_weights dtype) = MoeFcTypeTraits<T>::TWEIGHT (fp16 -> float16,
//   bf16 -> float, matching xsglang's MOE_FC_T<TA, int8_t>::TWEIGHT).
// The scale layouts reproduce, verbatim, what xsglang's make_moe_scale_a / make_moe_scale_b
// (klx_moe_common.h) derive for (scale_a_mode=1, trans_a=false) and (scale_b_mode=2, trans_b=true):
//   a: block {1,k},    shape {m_total,1}, stride {1,1}
//   b: block {1,1,k},  shape {E,n,1},     stride {n,1,1}
// i.e. one fp32 per-token scale for the activation and one fp32 per-output-channel scale per expert
// for the weight ([E*n] flat, row-major) — exactly what the load-time quantizer writes.
template <typename T, typename TID>
int XpuMoeFcFusionInt8(xdnn::Context* ctx, const int8_t* input, const int8_t* weight, T* output, const float* act_scale,
                       const float* weight_scale, int64_t tokens, int64_t topk, int64_t m_total, int64_t n, int64_t k,
                       int64_t num_experts, const TID* sorted_tokens_ids, const TID* sorted_tokens_num_lod,
                       bool apply_gelu) {
  if constexpr (std::is_same_v<T, float>) {
    return -1;  // INT8 MoE is only reachable for float16/bfloat16 (see the caller's if constexpr)
  } else {
    using XT = xdnn_t<T>;
    using TGEMM_O = float;
    using TWEIGHT = typename MoeFcTypeTraits<T>::TWEIGHT;  // topk_weights dtype (unused: nullptr below)
    using TBIAS = float;
    using TSCALE = float;

    xdnn::ctx_guard guard(ctx);

    // a: INT8 activations [m_total, k], row-major, per-token scale.
    xblas::NdScaleTensor<kMoeActRank, const int8_t, const TSCALE> a{input,     nullptr, {m_total, k}, {k, 1},
                                                                    act_scale, {1, k},  {m_total, 1}, {1, 1}};

    // b: INT8 per-expert weight [num_experts, n, k], row-major with trans_b=true, per-output-channel
    //    scale.
    xblas::NdScaleTensor<kMoeWeightRank, const int8_t, const TSCALE> b{
        weight, nullptr, {num_experts, n, k}, {n * k, k, 1}, weight_scale, {1, 1, k}, {num_experts, n, 1}, {n, 1, 1}};

    // c: unused (empty shape, as in xsglang).
    xblas::NdScaleTensor<kMoeActRank, const XT, const TSCALE> c{nullptr, nullptr, {0, 0}, {0, 1}, nullptr, {}, {}, {}};

    // d: output [m_total, n].
    xblas::NdScaleTensor<kMoeActRank, XT, const TSCALE> d{xcast_m(output), nullptr, {m_total, n}, {n, 1},
                                                          nullptr,         {},      {},           {}};

    xblas::MoeDescV5<int8_t, TGEMM_O, XT, TID> desc{
        false,                                                  // trans_a
        true,                                                   // trans_b
        1.0f,                                                   // alpha
        0.0f,                                                   // beta
        tokens,                                                 // tokens
        topk,                                                   // topk
        sorted_tokens_ids,                                      // topk_ids
        sorted_tokens_num_lod,                                  // sorted_tokens_num_lod
        sorted_tokens_ids,                                      // sorted_tokens_ids
        nullptr,                                                // sorted_tokens_num
        xblas::SortMode::SortedByExpert,                        // a_sort_mode
        xblas::SortMode::Normal,                                // c_sort_mode
        xblas::SortMode::SortedByExpert,                        // d_sort_mode
        -1,                                                     // recommended_tokens (struct default)
        xblas::GroupMode::DYNAMIC_SORT_TWO_GROUP_BY_M_BOUNDARY  // groupmode (struct default)
    };

    // topk_weights is null (the weighted combine happens later in moe_ffn_post_fusion), so
    // topk_weights_sort_mode is inert; Normal matches xsglang's non-xbf16 core.
    // `act` is a runtime member, so folding GELU here costs no extra SDK instantiation.
    xblas::MoeEpilogueV2<TBIAS, TWEIGHT, TSCALE> epilogue{
        apply_gelu ? xdnn::Activation_t::GELU : xdnn::Activation_t::LINEAR,  // act
        nullptr,                                                             // bias
        nullptr,                                                             // topk_weights
        nullptr,                                                             // smooth
        0,                                                                   // bias_mode
        nullptr,                                                             // res_maxptr
        xblas::SortMode::Normal                                              // topk_weights_sort_mode
    };

    // Deduces the 19-parameter modern overload from the NdScaleTensor / MoeDescV5 / MoeEpilogueV2 args.
    return xblas::moe_fc_fusion(ctx, a, b, c, d, desc, epilogue);
  }
}

template int XpuMoeFcFusionInt8<float16, int>(xdnn::Context*, const int8_t*, const int8_t*, float16*, const float*,
                                              const float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                              const int*, const int*, bool);
template int XpuMoeFcFusionInt8<bfloat16, int>(xdnn::Context*, const int8_t*, const int8_t*, bfloat16*, const float*,
                                               const float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                               const int*, const int*, bool);

// ── Fused SwiGLU + INT8 quant ────────────────────────────────────────────────

template <typename T>
int XpuSiluAndMulQuantUnt(xdnn::Context* ctx, const T* x, int8_t* y, float* scale, int64_t m, int64_t n, int64_t max_m,
                          const int32_t* recv_counts, float limit) {
  // limit > 0 → limit_mode=1 (xsglang's swiglu_limit semantics):
  // silu(min(gate, limit)) * clamp(up, -limit, limit), no product clamp.
  return infer_ops::silu_and_mul_quant_unt<xdnn_t<T>>(ctx, xcast(x), y, scale, m, n,
                                                      /*scale_m=*/1,
                                                      /*scale_n=*/n / 2,
                                                      /*turn=*/true, max_m,
                                                      /*num_groups=*/1, const_cast<int32_t*>(recv_counts),
                                                      /*force_sdnn=*/true, limit,
                                                      /*limit_mode=*/limit > 0.f ? 1 : 0,
                                                      /*alpha=*/1.f,
                                                      /*beta=*/0.f);
}

template int XpuSiluAndMulQuantUnt<float16>(xdnn::Context*, const float16*, int8_t*, float*, int64_t, int64_t, int64_t,
                                            const int32_t*, float);
template int XpuSiluAndMulQuantUnt<bfloat16>(xdnn::Context*, const bfloat16*, int8_t*, float*, int64_t, int64_t,
                                             int64_t, const int32_t*, float);

// ── EP post-fusion (with float score) ────────────────────────────────────────

template <typename T, typename TID>
int XpuMoeEpFfnPostFusion(xdnn::Context* ctx, const T* expert_hidden, const TID* moe_index, const float* topk_score,
                          T* y, int64_t m, int64_t n, int64_t topk, const T* shared_output) {
  using XT = xdnn_t<T>;
  return infer_ops::moe_ep_ffn_post_fusion<XT, TID, float, float>(ctx, xcast(expert_hidden), moe_index, topk_score,
                                                                  (const float*)nullptr, xcast_m(y), m, n, topk, 0,
                                                                  false, xcast(shared_output));
}

template <>
int XpuMoeEpFfnPostFusion<float, int>(xdnn::Context*, const float*, const int*, const float*, float*, int64_t, int64_t,
                                      int64_t, const float*) {
  return -1;
}

template int XpuMoeEpFfnPostFusion<float16, int>(xdnn::Context*, const float16*, const int*, const float*, float16*,
                                                 int64_t, int64_t, int64_t, const float16*);
template int XpuMoeEpFfnPostFusion<bfloat16, int>(xdnn::Context*, const bfloat16*, const int*, const float*, bfloat16*,
                                                  int64_t, int64_t, int64_t, const bfloat16*);

}  // namespace ksana_llm
