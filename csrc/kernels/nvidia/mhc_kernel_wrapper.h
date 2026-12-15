/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>

namespace ksana_llm {

// mHC (Hyper-Connection) CUDA and AOT TileLang kernels for mHC models.

// Normal mHC pre: fuse split-K partial reduction, RMS scaling, sigmoid /
// sinkhorn coefficient computation, and the pre-weighted collapse of the
// residual into the sublayer input.
void InvokeMhcPreBigFuse(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale, void* mhc_base, void* residual,
                         void* post_mix, void* comb_mix, void* layer_input, int num_tokens, int hidden_size,
                         float rms_eps, float mhc_pre_eps, float mhc_sinkhorn_eps, float mhc_post_mult_value,
                         int sinkhorn_repeat, int n_splits, int mhc_mult, cudaStream_t stream);

// Normal mHC pre with fused RMSNorm on the sublayer input.
void InvokeMhcPreBigFuseWithNorm(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale, void* mhc_base,
                                 void* residual, void* norm_weight, void* post_mix, void* comb_mix, void* layer_input,
                                 int num_tokens, int hidden_size, float rms_eps, float mhc_pre_eps,
                                 float mhc_sinkhorn_eps, float mhc_post_mult_value, int sinkhorn_repeat, int n_splits,
                                 int mhc_mult, cudaStream_t stream);

// Normal mHC head: pre-only variant used before the lm_head, where the GEMM
// produces only the 2 * mhc_mult pre/projection coefficients.
void InvokeMhcHeadBigFuse(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale, void* mhc_base, void* residual,
                          void* layer_input, int num_tokens, int hidden_size, float rms_eps, float mhc_pre_eps,
                          int n_splits, int mhc_mult, cudaStream_t stream);

// Shifted mHC stage 1: reduce split-K GEMM partials into pre/post/comb.
// pre_mix is stored for the next sublayer's InvokeMhcApplyPre[WithNorm];
// post_mix and comb_mix update the current sublayer's residual.
// Uses native CUDA; requires mhc_mult == 4.
void InvokeMhcReduceSinkhorn(void* gemm_out_mul, void* gemm_out_sqrsum, void* mhc_scale, void* mhc_base, void* pre_mix,
                             void* post_mix, void* comb_mix, int num_tokens, int hidden_size, float rms_eps,
                             float mhc_pre_eps, float mhc_sinkhorn_eps, float mhc_post_mult_value, int sinkhorn_repeat,
                             int n_splits, int mhc_mult, cudaStream_t stream);

// Shifted mHC stage 2 (no norm): collapse the residual with the previous
// sublayer's pre coefficients.
void InvokeMhcApplyPre(void* pre_mix, void* residual, void* layer_input, int num_tokens, int hidden_size, int mhc_mult,
                       cudaStream_t stream);

// Shifted mHC stage 2 with fused RMSNorm on the sublayer input.
void InvokeMhcApplyPreWithNorm(void* pre_mix, void* residual, void* norm_weight, void* layer_input, int num_tokens,
                               int hidden_size, float norm_eps, int mhc_mult, cudaStream_t stream);

}  // namespace ksana_llm
