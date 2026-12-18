/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * Unfused (cublas + tiny CUDA) fallback for `HyperConnectionLayer::ForwardMix`
 * — mirrors sglang `GatedResidual._mix_compute`
 * (python/sglang/srt/layers/hyperconnection.py) when the triton persistent
 * kernel's shape contract is not met (MTP hc=5, hc*hs=12800 not a multiple of
 * 2048; or prefill rows>16).  Two elementwise kernels only; the two GEMMs are
 * plain `InvokeMatMul` calls at the layer level.
 *
 * sglang math:
 *   t = F.silu(F.linear(normed, w_down) / hc)             # [R, L]
 *   u = torch.sigmoid(F.linear(t, w_up))                  # [R, H*hs]
 *   out = (u.unflatten(-1,(H,hs)) * normed.unflatten(-1,(H,hs))).mean(-2)  # [R, hs]
 *
 * This header exports:
 *   ple_hc_silu_scale   — apply `silu(x / hc)` in-place on the first GEMM's
 *                         output.  In-place is safe because the epilogue is
 *                         elementwise.
 *   ple_hc_sigmoid_reshape_mean — fuse `sigmoid(x)`, the `unflatten(-1,(H,hs))`
 *                         reshape (identity strides), the multiply with the
 *                         corresponding normed row window, and the mean over
 *                         the H axis.  Loading normed and u simultaneously
 *                         avoids a second pass over 12800-column rows.
 */
#pragma once

#include <cuda_runtime.h>

namespace llm_kernels {
namespace nvidia {
namespace qwen4_exp {

/**
 * \brief In-place  `x[i] = silu(x[i] / hc)` (SiLU = x * sigmoid(x)).
 *
 *   x    : [rows, cols]  dtype T (fp16 / bf16)
 *   rows : rows
 *   cols : cols
 *   hc   : hyper-connection branch count (broadcast scalar divisor)
 */
template <typename T>
void ple_hc_silu_scale(T* x, int rows, int cols, int hc, cudaStream_t stream);

/**
 * \brief `out[r, c] = mean_h(sigmoid(u[r, h * hs + c]) * normed[r, h * hs + c])`
 *
 * With `u` and `normed` in [rows, hc * hs] row-major layout, this fuses the
 * sigmoid, the reshape to [rows, hc, hs], the elementwise multiply and the
 * mean over the `hc` axis into a single kernel launch.  Mean-over-hc is done
 * in fp32 to preserve numerics; output is stored in T (bf16/fp16).
 *
 *   u      : [rows, hc*hs] dtype T (post-`w_up` GEMM output)
 *   normed : [rows, hc*hs] dtype T (hyper_input passed through hc_norm+(1+w))
 *   out    : [rows, hs]     dtype T
 *   hc     : hyper-connection branches
 *   hs     : per-branch hidden size
 */
template <typename T>
void ple_hc_sigmoid_reshape_mean(const T* u, const T* normed, T* out, int rows, int hc, int hs, cudaStream_t stream);

/**
 * \brief `out[r, h * hs + c] = residual[r, h * hs + c]
 *                              + block_output[r, c] * (2 * sigmoid(inject[r, h] / hc))`
 *
 * Fused epilogue of sglang `GatedResidual._combine_compute` after the
 * `F.linear(normed_residual, block_inject_weight)` GEMM (small: hc <= 16).
 * Reads inject[R, hc], sigmoids it, scales by `2 / hc`, then broadcasts along
 * the hs dim while adding to residual[R, hc*hs].  Fused because block_output
 * is [R, hs] and the same value is reused across every hc branch.
 *
 *   residual     : [rows, hc*hs] dtype T
 *   block_output : [rows, hs]     dtype T
 *   inject       : [rows, hc]     dtype T (post-GEMM raw linear output)
 *   out          : [rows, hc*hs] dtype T (may alias residual for in-place)
 */
template <typename T>
void ple_hc_combine_broadcast(const T* residual, const T* block_output, const T* inject, T* out, int rows, int hc,
                               int hs, cudaStream_t stream);

}  // namespace qwen4_exp
}  // namespace nvidia
}  // namespace llm_kernels
