/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "layers/base_layer.h"

namespace ksana_llm {

// HyperConnection (Gated Residual) layer for Qwen4-Exp / Qwen3.8-Flash-Next.
//
// Mirrors sglang's `GatedResidual` (python/sglang/srt/layers/hyperconnection.py):
//   * `Mix()`  : `hyper_input [rows, hc*hs]` → `(mixed [rows, hs], residual_pair)`
//                pipeline is `hc_norm → down/up gemm → sigmoid → mul → mean over hc`.
//   * `Combine()`: `(block_output [rows, hs], residual_pair, inject_w) →
//                   updated_residual [rows, hc*hs]`.
//
// Fast-path fused kernels (used when `HC*HS % 2048 == 0`, matching sglang's
// `_jit_mix_ok` / `_jit_combine_ok` predicates):
//   * `InvokeHcMix`  : triton persistent kernel, see 3rdparty/.../moe/qwen4_exp_hc_mix
//   * `hc_combine`   : single-CTA-per-row CUDA kernel, see
//                      3rdparty/.../others/sglang/main/qwen4_exp_hc_combine
//
// Slow-path unfused fallback (used when the shape doesn't fit the fast-path
// alignment, e.g. MTP layer with `mtp_hc=True → hc=5`, `5*2560=12800 % 2048 ≠ 0`;
// also engages on prefill rows>16 for the fused-eligible shapes since the
// triton kernel bakes ROWS_PAD=16):
//   - Mix: cublas GEMM (w_down) + `ple_hc_silu_scale` (silu(y/hc)) + cublas
//     GEMM (w_up) + `ple_hc_sigmoid_reshape_mean` (sigmoid + reshape + mean).
//   - Combine: cublas GEMM (w_inject) + `ple_hc_combine_broadcast` (sigmoid +
//     2/hc + broadcast add).
//   Scratch tensors (`unfused_t_`, `unfused_u_`, `unfused_inject_`) are
//   allocated at Init() when `fused_path_ok_` is false, sized to
//   `runtime_config.max_step_token_num`. hc_norm still runs the fast path
//   (InvokeRMSNorm + `mul_by_one_plus_w`) — that step doesn't depend on the
//   alignment constraint.
//
// TP semantics: **hyper_connection weights are replicated per rank**
// (sglang's `input_mix_weight_{down,up}` / `block_inject_weight` are plain
// `nn.Linear`, not `Column/RowParallelLinear`). Do NOT shard these tensors.
class HyperConnectionLayer : public BaseLayer {
 public:
  // parameters (in order):
  //   0: hc_count       (uint32_t) — HyperConnectionConfig::hc_count (may be +1 for MTP layers)
  //   1: hidden_size    (uint32_t) — per-branch hidden size H
  //   2: hc_lowrank     (uint32_t) — lowrank dim R
  //   3: rms_norm_eps   (float)    — matches HyperConnectionConfig::rms_norm_eps
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;

  size_t GetWorkspaceSize() override;

  // Forward for the Mix half of GatedResidual.
  //   inputs:
  //     hyper_input     [rows, hc*hs] — raw residual bank from previous layer
  //     hc_norm_weight  [hc*hs]       — GroupedGemmaRMSNorm weight, per-branch
  //                                     (distinct values, group = hs; kernel
  //                                     normalizes each hs slice and scales by
  //                                     (1 + w) elementwise)
  //     w_down          [lowrank, hc*hs]
  //     w_up            [hc*hs, lowrank]
  //   outputs (both allocated by caller with correct dtype):
  //     normed_residual [rows, hc*hs] — kept for Combine phase (residual_pair.second)
  //     mixed_input     [rows, hs]    — the block input for the next attn/mlp
  //
  // hyper_input is also the residual_pair.first passed to Combine (caller keeps it).
  Status ForwardMix(const Tensor* hyper_input, const Tensor* hc_norm_weight, const Tensor* w_down,
                    const Tensor* w_up, Tensor* normed_residual, Tensor* mixed_input,
                    const LayerExecContext& exec_ctx = {});

  // Forward for the Combine half of GatedResidual.
  //   inputs:
  //     block_output    [rows, hs] — attn/mlp block output
  //     residual        [rows, hc*hs] — residual_pair.first (== hyper_input from Mix)
  //     normed_residual [rows, hc*hs] — residual_pair.second (produced by Mix)
  //     inject_weight   [hc, hc*hs]   — block_inject_weight
  //   output:
  //     updated_residual [rows, hc*hs] — feeds into the next hyper_input
  Status ForwardCombine(const Tensor* block_output, const Tensor* residual, const Tensor* normed_residual,
                        const Tensor* inject_weight, Tensor* updated_residual,
                        const LayerExecContext& exec_ctx = {});

  // Whether the current shape triggers the fused fast path (sglang parity).
  bool IsFusedPathEligible() const;

 private:
  template <typename T>
  Status ForwardMixT(const Tensor& hyper_input, const Tensor& hc_norm_weight, const Tensor& w_down,
                     const Tensor& w_up, Tensor& normed_residual, Tensor& mixed_input,
                     const LayerExecContext& exec_ctx);

  template <typename T>
  Status ForwardCombineT(const Tensor& block_output, const Tensor& residual, const Tensor& normed_residual,
                         const Tensor& inject_weight, Tensor& updated_residual,
                         const LayerExecContext& exec_ctx);

  // Params captured from Init().
  uint32_t hc_count_{0u};
  uint32_t hidden_size_{0u};
  uint32_t hc_lowrank_{0u};
  float rms_norm_eps_{1e-6f};

  // Fast-path eligibility computed once at Init(). Corresponds to sglang's
  // (`HC*HS % 2048 == 0` && `HS % 8 == 0` && `LOWRANK > 0 && LOWRANK % 8 == 0`).
  bool fused_path_ok_{false};

  // Cached from `runtime_config.max_step_token_num` at Init(); bounds the
  // unfused fallback scratch allocation.
  uint32_t max_step_tokens_{0u};

  // Unfused-path scratch (device tensors, allocated at Init() when
  // `fused_path_ok_` is false). Reused across every forward call.
  Tensor unfused_t_;       // [max_step_tokens, hc_lowrank]           dtype T
  Tensor unfused_u_;       // [max_step_tokens, hc_count * hidden]    dtype T
  Tensor unfused_inject_;  // [max_step_tokens, hc_count]             dtype T
};

}  // namespace ksana_llm
