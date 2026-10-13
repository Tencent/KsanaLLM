/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/mhc_kernel_wrapper.h"

#include <infer_ops.h>
#include <xpu/xdnn.h>

#include "utils/logger.h"

namespace ksana_llm {

// The XPU-side layout is row-major everywhere; hc_mult must be 4 (the infer_ops mHC kernels only support it).
static constexpr int64_t kMhcHcMult = 4;

// gemm_out[t, j] = residual[t, :] . fn[j, :] (fp32), mean_sq[t] = mean(residual[t, :]^2).
// Everything runs on the single xdnn context so the GEMM, reduce and cast share one stream.
template <typename T>
int XpuMhcMixesGemm(xdnn::Context* ctx, const T* residual, const float* fn, float* gemm_out, float* mean_sq,
                    int64_t num_tokens, int64_t hidden_flat, int64_t mix_hc) {
  xdnn::ctx_guard guard(ctx);
  const int64_t len = num_tokens * hidden_flat;
  float* x_f32 = guard.alloc_l3_or_gm<float>(len);
  float* x_sq = guard.alloc_l3_or_gm<float>(len);
  if (!x_f32 || !x_sq) return -1;

  // hc_fn is stored fp32, so the GEMM runs in fp32 to keep the mixes at the reference precision.
  int ret = xdnn::cast<xdnn_t<T>, float>(ctx, xcast(residual), x_f32, len);
  if (ret != 0) return ret;
  ret = XpuFcFusion<float, float, float>(ctx, x_f32, fn, gemm_out, num_tokens, mix_hc, hidden_flat,
                                         /*x_trans=*/false, /*w_trans=*/true, nullptr, nullptr, nullptr);
  if (ret != 0) return ret;

  ret = xdnn::square<float>(ctx, x_f32, x_sq, len);
  if (ret != 0) return ret;
  return xdnn::reduce_mean<float>(ctx, x_sq, mean_sq, {num_tokens, hidden_flat}, {1});
}

template int XpuMhcMixesGemm<bfloat16>(xdnn::Context*, const bfloat16*, const float*, float*, float*, int64_t, int64_t,
                                       int64_t);
template int XpuMhcMixesGemm<float16>(xdnn::Context*, const float16*, const float*, float*, float*, int64_t, int64_t,
                                      int64_t);
template int XpuMhcMixesGemm<float>(xdnn::Context*, const float*, const float*, float*, float*, int64_t, int64_t,
                                    int64_t);

int XpuMhcHcMixes(xdnn::Context* ctx, const float* gemm_out, const float* mean_sq, const float* hc_scale,
                  const float* hc_base, float* pre, float* post, float* comb, int64_t num_tokens, int64_t hc_mult,
                  int64_t sinkhorn_iters, float rms_eps, float sinkhorn_eps) {
  KLLM_CHECK_WITH_INFO(hc_mult == kMhcHcMult, "XpuMhcHcMixes: infer_ops mHC kernels require hc_mult == 4");
  if (num_tokens == 0) return 0;
  return infer_ops::fused_deepseek_v4_hc_mixes(ctx, gemm_out, mean_sq, hc_scale, hc_base, pre, post, comb, num_tokens,
                                               hc_mult, sinkhorn_iters, rms_eps, sinkhorn_eps);
}

template <typename T>
int XpuMhcPreWeightedSum(xdnn::Context* ctx, const T* residual, const float* pre_mix, T* out, int64_t num_tokens,
                         int64_t hidden_size, int64_t hc_mult, const T* scale, float eps) {
  if (num_tokens == 0) return 0;
  return infer_ops::mhc_pre_weighted_sum<xdnn_t<T>>(ctx, xcast(residual), pre_mix, xcast_m(out), num_tokens,
                                                    hidden_size, hc_mult, scale ? xcast(scale) : nullptr, eps);
}

template int XpuMhcPreWeightedSum<bfloat16>(xdnn::Context*, const bfloat16*, const float*, bfloat16*, int64_t, int64_t,
                                            int64_t, const bfloat16*, float);
template int XpuMhcPreWeightedSum<float16>(xdnn::Context*, const float16*, const float*, float16*, int64_t, int64_t,
                                           int64_t, const float16*, float);

template <typename T, typename TM>
int XpuMhcPostFusion(xdnn::Context* ctx, const T* x, const T* residual, const TM* post_mix, const TM* comb_mix, T* out,
                     int64_t num_tokens, int64_t hidden_size, int64_t hc_mult) {
  if (num_tokens == 0) return 0;
  // out may alias residual at the call site (the residual stream is updated in place). The infer_ops header gives
  // only the formula for mhc_post_fusion and does not state its alias semantics, so the residual is copied to a
  // private buffer first. This is a conservative copy; remove it once infer_ops guarantees alias-safe reads.
  xdnn::ctx_guard guard(ctx);
  const int64_t residual_len = num_tokens * hc_mult * hidden_size;
  T* residual_copy = guard.alloc_l3_or_gm<T>(residual_len);
  if (!residual_copy) return -1;
  int ret = xdnn::cast<xdnn_t<T>, xdnn_t<T>>(ctx, xcast(residual), xcast_m(residual_copy), residual_len);
  if (ret != 0) return ret;
  return infer_ops::mhc_post_fusion<xdnn_t<T>, TM>(ctx, xcast(x), xcast(residual_copy), post_mix, comb_mix,
                                                   xcast_m(out), num_tokens, hidden_size, hc_mult);
}

template int XpuMhcPostFusion<bfloat16, float>(xdnn::Context*, const bfloat16*, const bfloat16*, const float*,
                                               const float*, bfloat16*, int64_t, int64_t, int64_t);
template int XpuMhcPostFusion<float16, float>(xdnn::Context*, const float16*, const float16*, const float*,
                                              const float*, float16*, int64_t, int64_t, int64_t);

template <typename T>
int XpuMhcHeadBigFuse(xdnn::Context* ctx, const T* residual, const float* gemm_out, const float* hc_scale,
                      const float* hc_base, T* out, int64_t num_tokens, int64_t hidden_size, int64_t hc_mult,
                      float rms_eps, float hc_eps) {
  if (num_tokens == 0) return 0;
  return infer_ops::fused_dpsk_v4_hc_head_nofc<xdnn_t<T>>(ctx, xcast(residual), gemm_out, hc_scale, hc_base,
                                                          xcast_m(out), num_tokens, hidden_size, rms_eps, hc_eps,
                                                          hc_mult);
}

template int XpuMhcHeadBigFuse<bfloat16>(xdnn::Context*, const bfloat16*, const float*, const float*, const float*,
                                         bfloat16*, int64_t, int64_t, int64_t, float, float);
template int XpuMhcHeadBigFuse<float16>(xdnn::Context*, const float16*, const float*, const float*, const float*,
                                        float16*, int64_t, int64_t, int64_t, float, float);

template <typename T>
int XpuMhcPreShift(xdnn::Context* ctx, const T* residual, const float* fn, const float* hc_scale, const float* hc_base,
                   float* gemm_out, float* mean_sq, float* h_pre, float* h_post, float* h_res, int64_t num_tokens,
                   int64_t hidden_flat, int64_t hc_mult, int64_t sinkhorn_iters, float rms_eps, float sinkhorn_eps) {
  if (num_tokens == 0) return 0;
  const int64_t mix_hc = (2 + hc_mult) * hc_mult;
  int ret = XpuMhcMixesGemm<T>(ctx, residual, fn, gemm_out, mean_sq, num_tokens, hidden_flat, mix_hc);
  if (ret != 0) return ret;
  return XpuMhcHcMixes(ctx, gemm_out, mean_sq, hc_scale, hc_base, h_pre, h_post, h_res, num_tokens, hc_mult,
                       sinkhorn_iters, rms_eps, sinkhorn_eps);
}

template int XpuMhcPreShift<bfloat16>(xdnn::Context*, const bfloat16*, const float*, const float*, const float*, float*,
                                      float*, float*, float*, float*, int64_t, int64_t, int64_t, int64_t, float, float);
template int XpuMhcPreShift<float16>(xdnn::Context*, const float16*, const float*, const float*, const float*, float*,
                                     float*, float*, float*, float*, int64_t, int64_t, int64_t, int64_t, float, float);

template <typename T>
int XpuMhcPreWithNorm(xdnn::Context* ctx, const T* residual, const float* fn, const float* hc_scale,
                      const float* hc_base, const T* norm_weight, float* gemm_out, float* mean_sq, float* h_post,
                      float* h_res, T* out, int64_t num_tokens, int64_t hidden_flat, int64_t hc_mult,
                      int64_t sinkhorn_iters, float rms_eps, float sinkhorn_eps) {
  if (num_tokens == 0) return 0;
  const int64_t hidden_size = hidden_flat / hc_mult;
  xdnn::ctx_guard guard(ctx);
  float* h_pre = guard.alloc_l3_or_gm<float>(num_tokens * hc_mult);
  if (!h_pre) return -1;
  int ret = XpuMhcPreShift<T>(ctx, residual, fn, hc_scale, hc_base, gemm_out, mean_sq, h_pre, h_post, h_res,
                              num_tokens, hidden_flat, hc_mult, sinkhorn_iters, rms_eps, sinkhorn_eps);
  if (ret != 0) return ret;
  return XpuMhcPreWeightedSum<T>(ctx, residual, h_pre, out, num_tokens, hidden_size, hc_mult, norm_weight, rms_eps);
}

template int XpuMhcPreWithNorm<bfloat16>(xdnn::Context*, const bfloat16*, const float*, const float*, const float*,
                                         const bfloat16*, float*, float*, float*, float*, bfloat16*, int64_t, int64_t,
                                         int64_t, int64_t, float, float);
template int XpuMhcPreWithNorm<float16>(xdnn::Context*, const float16*, const float*, const float*, const float*,
                                        const float16*, float*, float*, float*, float*, float16*, int64_t, int64_t,
                                        int64_t, int64_t, float, float);

// fp32 activations are not supported on Kunlun: infer_ops has no fp32 kernel for these stages. See the declarations in
// mhc_kernel_wrapper.h.
template <>
int XpuMhcPreShift<float>(xdnn::Context*, const float*, const float*, const float*, const float*, float*, float*,
                          float*, float*, float*, int64_t, int64_t, int64_t, int64_t, float, float) {
  KLLM_THROW("XpuMhcPreShift: fp32 activations are not supported on Kunlun (infer_ops has no fp32 kernel)");
}

template <>
int XpuMhcPreWithNorm<float>(xdnn::Context*, const float*, const float*, const float*, const float*,
                             const float*, float*, float*, float*, float*, float*, int64_t, int64_t, int64_t,
                             int64_t, float, float) {
  KLLM_THROW("XpuMhcPreWithNorm: fp32 activations are not supported on Kunlun (infer_ops has no fp32 kernel)");
}

template <>
int XpuMhcPreWeightedSum<float>(xdnn::Context*, const float*, const float*, float*, int64_t, int64_t, int64_t,
                                const float*, float) {
  KLLM_THROW("XpuMhcPreWeightedSum: fp32 activations are not supported on Kunlun (infer_ops has no fp32 kernel)");
}

template <>
int XpuMhcPostFusion<float, float>(xdnn::Context*, const float*, const float*, const float*, const float*, float*,
                                   int64_t, int64_t, int64_t) {
  KLLM_THROW("XpuMhcPostFusion: fp32 activations are not supported on Kunlun (infer_ops has no fp32 kernel)");
}

template <>
int XpuMhcHeadBigFuse<float>(xdnn::Context*, const float*, const float*, const float*, const float*, float*, int64_t,
                             int64_t, int64_t, float, float) {
  KLLM_THROW("XpuMhcHeadBigFuse: fp32 activations are not supported on Kunlun (infer_ops has no fp32 kernel)");
}

}  // namespace ksana_llm
