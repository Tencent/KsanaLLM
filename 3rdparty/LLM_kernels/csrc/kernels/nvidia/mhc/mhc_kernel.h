/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace llm_kernels {
namespace nvidia {

// Post big-fuse:
//   out[t, hc, d] = x[t, d] * post_layer_mix[t, hc]
//                   + sum_{j=0..3} comb_res_mix[t, j, hc] * residual[t, j, d]
// hc fixed at 4. d must be > 0.
// When d % 8 == 0 a vec8 path is used; otherwise a scalar fallback runs.
void mhc_post(void* out,                    // [t, hc, d]
              const void* x,                // [t, d]
              const void* residual,         // [t, hc, d]
              const float* post_layer_mix,  // [t, hc]
              const float* comb_res_mix,    // [t, hc, hc]
              size_t total_tokens, size_t d, cudaStream_t stream);

// Shifted mHC post, pre collapse and RMSNorm for BF16, hidden=5120 and hc=4.
// The residual is updated in place. Hidden and out may alias.
cudaError_t mhc_post_pre_norm(const void* hidden, void* residual, const float* pre, const float* post,
                              const float* comb, const void* weight, void* out, unsigned tokens, float eps,
                              bool use_clusters, cudaStream_t stream);

// Shifted mHC coefficient generation, hc fixed at 4. All tensors are FP32.
// mul: [n_splits, total_tokens, 24], sqrsum: [n_splits, total_tokens],
// scale: [3], base: [24], pre/post: [total_tokens, 4], comb: [total_tokens, 16].
// The pre coefficients are stored for the next sublayer; post and comb update
// the current sublayer's residual. Empty batches do not launch a kernel.
void mhc_reduce_sinkhorn(const float* mul, const float* sqrsum, const float* scale, const float* base, float* pre,
                         float* post, float* comb, size_t total_tokens, int hidden_size, float rms_eps, float pre_eps,
                         float sinkhorn_eps, float post_mult, int sinkhorn_repeat, int n_splits, cudaStream_t stream);

}  // namespace nvidia
}  // namespace llm_kernels
