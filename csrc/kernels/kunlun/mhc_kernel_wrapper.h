/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

#include "kernels/kunlun/basic_kernel_wrapper.h"

namespace ksana_llm {

// Template naming convention: see KUNLUN_TEMPLATE_NAMING.md for the shared glossary.
// mHC (manifold hyper-connection) for DeepSeek-V4.1 on Kunlun. The CUDA side is one Triton/TileLang
// kernel per stage; here each stage is composed from infer_ops primitives. The GEMM runs in fp32
// (hc_fn is stored fp32) and the sublayer / head math keeps the same fp32 accumulation as the
// reference kernels in 3rdparty/LLM_kernels/csrc/kernels/nvidia/mhc/mhc_kernel.py.

// Down-projection GEMM + row mean-square for the mHC mixes.
//   gemm_out[t, j] = sum_k residual[t, k] * fn[j, k]              (fp32, [num_tokens, mix_hc])
//   mean_sq[t]     = mean_k(residual[t, k]^2)                     (fp32, [num_tokens])
// residual is [num_tokens, hidden_size * hc_mult] in bf16/fp16. All projections fuse GEMM and
// mean-square with FP32 accumulation. FP32 activations are unsupported and throw.
template <typename T>
int XpuMhcMixesGemm(xdnn::Context* ctx, const T* residual, const float* fn, float* gemm_out, float* mean_sq,
                    int64_t num_tokens, int64_t hidden_flat, int64_t mix_hc);

// Mixes epilogue: RMS-rescale the GEMM mixes, sigmoid pre/post, Sinkhorn-normalise comb.
// Outputs are fp32: pre [num_tokens, hc_mult], post [num_tokens, hc_mult], comb [num_tokens, hc_mult^2].
int XpuMhcHcMixes(xdnn::Context* ctx, const float* gemm_out, const float* mean_sq, const float* hc_scale,
                  const float* hc_base, float* pre, float* post, float* comb, int64_t num_tokens, int64_t hc_mult,
                  int64_t sinkhorn_iters, float rms_eps, float sinkhorn_eps);

// Shifted stage 1: GEMM + mixes epilogue. Stores h_pre (applied by the next sublayer), h_post and h_res.
// gemm_out [num_tokens, mix_hc] and mean_sq [num_tokens] are caller-provided scratch.
template <typename T>
int XpuMhcPreShift(xdnn::Context* ctx, const T* residual, const float* fn, const float* hc_scale, const float* hc_base,
                   float* gemm_out, float* mean_sq, float* h_pre, float* h_post, float* h_res, int64_t num_tokens,
                   int64_t hidden_flat, int64_t hc_mult, int64_t sinkhorn_iters, float rms_eps, float sinkhorn_eps);

// Non-shifted pre: GEMM + mixes epilogue, then the collapse with the sublayer RMSNorm fused in.
// h_pre is caller-provided FP32 scratch [num_tokens, hc_mult].
// Outputs h_post, h_res and the collapsed layer input.
template <typename T>
int XpuMhcPreWithNorm(xdnn::Context* ctx, const T* residual, const float* fn, const float* hc_scale,
                      const float* hc_base, const T* norm_weight, float* gemm_out, float* mean_sq, float* h_pre,
                      float* h_post, float* h_res, T* out, int64_t num_tokens, int64_t hidden_flat, int64_t hc_mult,
                      int64_t sinkhorn_iters, float rms_eps, float sinkhorn_eps);

// Pre-collapse: y[t, h] = sum_i pre[t, i] * residual[t, i, h], with optional fused RMSNorm (scale != nullptr).
template <typename T>
int XpuMhcPreWeightedSum(xdnn::Context* ctx, const T* residual, const float* pre_mix, T* out, int64_t num_tokens,
                         int64_t hidden_size, int64_t hc_mult, const T* scale = nullptr, float eps = 1e-6f);

// Mean-collapse via SDK mean_dim over the HC axis of [num_tokens, hc_mult, hidden_size].
// out is contiguous [num_tokens, hidden_size].
// residual and out must not overlap.
template <typename T>
int XpuMhcMeanReduce(xpytorch::xpu::api::Context* ctx, const T* residual, T* out, int64_t num_tokens,
                     int64_t hidden_size, int64_t hc_mult);

// Post-combine: out[t, i, :] = post[t, i] * x[t, :] + sum_j comb[t, j, i] * residual[t, j, :].
template <typename T, typename TM>
int XpuMhcPostFusion(xdnn::Context* ctx, const T* x, const T* residual, const TM* post_mix, const TM* comb_mix, T* out,
                     int64_t num_tokens, int64_t hidden_size, int64_t hc_mult);

// Shifted boundary: update residual in place and collapse it with the already-known pre,
// using the next sublayer's RMSNorm weight. x and normed may alias; residual and normed must not.
template <typename T>
int XpuMhcPostPreWithNorm(xdnn::Context* ctx, const T* x, T* residual, const float* post_mix, const float* comb_mix,
                          const float* pre_mix, const T* norm_weight, T* normed, int64_t num_tokens,
                          int64_t hidden_size, float eps);

// Final head: RMS-rescale from the residual itself, sigmoid pre over the first hc_mult mix columns, and
// collapse residual to [num_tokens, hidden_size]. gemm_out is [num_tokens, hc_mult] (fn rows 0..hc_mult-1).
template <typename T>
int XpuMhcHeadBigFuse(xdnn::Context* ctx, const T* residual, const float* gemm_out, const float* hc_scale,
                      const float* hc_base, T* out, int64_t num_tokens, int64_t hidden_size, int64_t hc_mult,
                      float rms_eps, float hc_eps);

// fp32 activations: infer_ops ships no fp32 kernel for these stages. The explicit specializations are declared
// here so every caller sees them, and they are defined in mhc_kernel_wrapper.cpp to fail with a clear message. The
// dispatch in mhc_layer.cpp keeps its float branch; no vendor symbol is referenced for float.
template <>
int XpuMhcPreShift<float>(xdnn::Context* ctx, const float* residual, const float* fn, const float* hc_scale,
                          const float* hc_base, float* gemm_out, float* mean_sq, float* h_pre, float* h_post,
                          float* h_res, int64_t num_tokens, int64_t hidden_flat, int64_t hc_mult,
                          int64_t sinkhorn_iters, float rms_eps, float sinkhorn_eps);

template <>
int XpuMhcPreWithNorm<float>(xdnn::Context* ctx, const float* residual, const float* fn, const float* hc_scale,
                             const float* hc_base, const float* norm_weight, float* gemm_out, float* mean_sq,
                             float* h_pre, float* h_post, float* h_res, float* out, int64_t num_tokens,
                             int64_t hidden_flat, int64_t hc_mult, int64_t sinkhorn_iters, float rms_eps,
                             float sinkhorn_eps);

template <>
int XpuMhcPreWeightedSum<float>(xdnn::Context* ctx, const float* residual, const float* pre_mix, float* out,
                                int64_t num_tokens, int64_t hidden_size, int64_t hc_mult, const float* scale,
                                float eps);

template <>
int XpuMhcPostFusion<float, float>(xdnn::Context* ctx, const float* x, const float* residual, const float* post_mix,
                                   const float* comb_mix, float* out, int64_t num_tokens, int64_t hidden_size,
                                   int64_t hc_mult);

template <>
int XpuMhcPostPreWithNorm<float>(xdnn::Context* ctx, const float* x, float* residual, const float* post_mix,
                                 const float* comb_mix, const float* pre_mix, const float* norm_weight, float* normed,
                                 int64_t num_tokens, int64_t hidden_size, float eps);

template <>
int XpuMhcHeadBigFuse<float>(xdnn::Context* ctx, const float* residual, const float* gemm_out, const float* hc_scale,
                             const float* hc_base, float* out, int64_t num_tokens, int64_t hidden_size, int64_t hc_mult,
                             float rms_eps, float hc_eps);

}  // namespace ksana_llm
