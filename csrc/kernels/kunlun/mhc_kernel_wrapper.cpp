/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/mhc_kernel_wrapper.h"

#include <infer_ops.h>
#include <xblas_legacy_api.h>
#include <xpu/refactor/xpukernel_aten.h>
#include <xpu/xdnn.h>

#include <type_traits>

#include "utils/logger.h"

namespace ksana_llm {

namespace xblas = baidu::xpu::xblas;
namespace xpukernel = xpytorch::xpu::api;

// The XPU-side layout is row-major everywhere; hc_mult must be 4 (the infer_ops mHC kernels only support it).
static constexpr int64_t kMhcHcMult = 4;

// gemm_out[t, j] = residual[t, :] . fn[j, :] (fp32), mean_sq[t] = mean(residual[t, :]^2).
// GEMM and mean-square run together on the context's stream.
template <typename T>
int XpuMhcMixesGemm(xdnn::Context* ctx, const T* residual, const float* fn, float* gemm_out, float* mean_sq,
                    int64_t num_tokens, int64_t hidden_flat, int64_t mix_hc) {
  static_assert(std::is_same_v<T, bfloat16> || std::is_same_v<T, float16>);
  if (num_tokens == 0) return 0;
  xdnn::ctx_guard guard(ctx);
  // BF16/FP16 activations with FP32 weights, output and accumulation. The
  // auxiliary epilogue computes each row's mean(A^2) alongside GEMM, including
  // the head's four pre mixes, without a separate square or reduction buffer.
  xblas::NdScaleTensor<2, const xdnn_t<T>, const float> a{xcast(residual),  nullptr, {num_tokens, hidden_flat},
                                                          {hidden_flat, 1}, nullptr, {num_tokens, hidden_flat},
                                                          {1, 1},           {1, 1}};
  xblas::NdScaleTensor<2, const float, const float> b{
      fn, nullptr, {mix_hc, hidden_flat}, {hidden_flat, 1}, nullptr, {mix_hc, hidden_flat}, {1, 1}, {1, 1}};
  xblas::FcFusionTensor<const float> c{nullptr, nullptr, num_tokens, mix_hc, mix_hc, false};
  xblas::FcFusionTensor<float> d{gemm_out, nullptr, num_tokens, mix_hc, mix_hc, false};
  xblas::FcFusionDescV2<float, float, float> desc{false, true, 1.0f, 0.0f, nullptr};
  xblas::FcFusionEpilogueV3<float> epilogue{xdnn::Activation_t::MEAN_SQUARE_A_AUX, nullptr, nullptr, mean_sq};
  return xblas::fc_fusion(ctx, a, b, c, d, desc, epilogue);
}
template int XpuMhcMixesGemm<bfloat16>(xdnn::Context*, const bfloat16*, const float*, float*, float*, int64_t, int64_t,
                                       int64_t);
template int XpuMhcMixesGemm<float16>(xdnn::Context*, const float16*, const float*, float*, float*, int64_t, int64_t,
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

template <typename T>
int XpuMhcMeanReduce(xpukernel::Context* ctx, const T* residual, T* out, int64_t num_tokens, int64_t hidden_size,
                     int64_t hc_mult) {
  if (num_tokens == 0) return 0;
  KLLM_CHECK_WITH_INFO(num_tokens > 0 && hidden_size > 0 && hc_mult == kMhcHcMult,
                       "XpuMhcMeanReduce requires positive dimensions and hc_mult == 4");
  return xpukernel::mean_dim<xdnn_t<T>>(ctx, xcast(residual), xcast_m(out), {num_tokens, hc_mult, hidden_size}, {1});
}
template int XpuMhcMeanReduce<bfloat16>(xpukernel::Context*, const bfloat16*, bfloat16*, int64_t, int64_t, int64_t);
template int XpuMhcMeanReduce<float16>(xpukernel::Context*, const float16*, float16*, int64_t, int64_t, int64_t);
template int XpuMhcMeanReduce<float>(xpukernel::Context*, const float*, float*, int64_t, int64_t, int64_t);

template <typename T, typename TM>
int XpuMhcPostFusion(xdnn::Context* ctx, const T* x, const T* residual, const TM* post_mix, const TM* comb_mix, T* out,
                     int64_t num_tokens, int64_t hidden_size, int64_t hc_mult) {
  if (num_tokens == 0) return 0;
  // The deployed SDK supports residual == out.
  return infer_ops::mhc_post_fusion<xdnn_t<T>, TM>(ctx, xcast(x), xcast(residual), post_mix, comb_mix, xcast_m(out),
                                                   num_tokens, hidden_size, hc_mult);
}
template int XpuMhcPostFusion<bfloat16, float>(xdnn::Context*, const bfloat16*, const bfloat16*, const float*,
                                               const float*, bfloat16*, int64_t, int64_t, int64_t);
template int XpuMhcPostFusion<float16, float>(xdnn::Context*, const float16*, const float16*, const float*,
                                              const float*, float16*, int64_t, int64_t, int64_t);

template <typename T>
int XpuMhcPostPreWithNorm(xdnn::Context* ctx, const T* x, T* residual, const float* post_mix, const float* comb_mix,
                          const float* pre_mix, const T* norm_weight, T* normed, int64_t num_tokens,
                          int64_t hidden_size, float eps) {
  if (num_tokens == 0) return 0;
  return infer_ops::mhc_post_pre_fused<xdnn_t<T>>(ctx, xcast(x), xcast(residual), post_mix, comb_mix, pre_mix,
                                                  xcast_m(residual), xcast_m(normed), xcast(norm_weight), eps,
                                                  num_tokens, hidden_size);
}
template int XpuMhcPostPreWithNorm<bfloat16>(xdnn::Context*, const bfloat16*, bfloat16*, const float*, const float*,
                                             const float*, const bfloat16*, bfloat16*, int64_t, int64_t, float);
template int XpuMhcPostPreWithNorm<float16>(xdnn::Context*, const float16*, float16*, const float*, const float*,
                                            const float*, const float16*, float16*, int64_t, int64_t, float);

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
                      const float* hc_base, const T* norm_weight, float* gemm_out, float* mean_sq, float* h_pre,
                      float* h_post, float* h_res, T* out, int64_t num_tokens, int64_t hidden_flat, int64_t hc_mult,
                      int64_t sinkhorn_iters, float rms_eps, float sinkhorn_eps) {
  if (num_tokens == 0) return 0;
  const int64_t hidden_size = hidden_flat / hc_mult;
  int ret = XpuMhcPreShift<T>(ctx, residual, fn, hc_scale, hc_base, gemm_out, mean_sq, h_pre, h_post, h_res, num_tokens,
                              hidden_flat, hc_mult, sinkhorn_iters, rms_eps, sinkhorn_eps);
  if (ret != 0) return ret;
  return XpuMhcPreWeightedSum<T>(ctx, residual, h_pre, out, num_tokens, hidden_size, hc_mult, norm_weight, rms_eps);
}
template int XpuMhcPreWithNorm<bfloat16>(xdnn::Context*, const bfloat16*, const float*, const float*, const float*,
                                         const bfloat16*, float*, float*, float*, float*, float*, bfloat16*, int64_t,
                                         int64_t, int64_t, int64_t, float, float);
template int XpuMhcPreWithNorm<float16>(xdnn::Context*, const float16*, const float*, const float*, const float*,
                                        const float16*, float*, float*, float*, float*, float*, float16*, int64_t,
                                        int64_t, int64_t, int64_t, float, float);

// FP32 activations are unsupported by the xBLAS auxiliary epilogue and infer_ops
// mHC stages. Reject them explicitly instead of changing their precision.
template <>
int XpuMhcMixesGemm<float>(xdnn::Context*, const float*, const float*, float*, float*, int64_t, int64_t, int64_t) {
  KLLM_THROW("XpuMhcMixesGemm: fp32 activations are not supported on Kunlun (xBLAS MEAN_SQUARE_A_AUX)");
}

template <>
int XpuMhcPreShift<float>(xdnn::Context*, const float*, const float*, const float*, const float*, float*, float*,
                          float*, float*, float*, int64_t, int64_t, int64_t, int64_t, float, float) {
  KLLM_THROW("XpuMhcPreShift: fp32 activations are not supported on Kunlun (infer_ops has no fp32 kernel)");
}

template <>
int XpuMhcPreWithNorm<float>(xdnn::Context*, const float*, const float*, const float*, const float*, const float*,
                             float*, float*, float*, float*, float*, float*, int64_t, int64_t, int64_t, int64_t, float,
                             float) {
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
int XpuMhcPostPreWithNorm<float>(xdnn::Context*, const float*, float*, const float*, const float*, const float*,
                                 const float*, float*, int64_t, int64_t, float) {
  KLLM_THROW("XpuMhcPostPreWithNorm: fp32 activations are not supported on Kunlun (infer_ops has no fp32 kernel)");
}

template <>
int XpuMhcHeadBigFuse<float>(xdnn::Context*, const float*, const float*, const float*, const float*, float*, int64_t,
                             int64_t, int64_t, float, float) {
  KLLM_THROW("XpuMhcHeadBigFuse: fp32 activations are not supported on Kunlun (infer_ops has no fp32 kernel)");
}

}  // namespace ksana_llm
