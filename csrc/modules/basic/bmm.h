/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "layers/matmul_base_layer.h"
#include "models/base/layer_creation_context.h"

namespace ksana_llm {

class Bmm {
 public:
  // Enable workspace borrowing in ForwardForLinear when the consumer supports group-major input.
  Bmm(const std::string& weight_name, const LayerCreationContext& creation_context,
      const LinearComputeBackend& linear_compute_backend, bool group_major_output = false);

  ~Bmm() = default;

  // Write [T, G, N] to the caller's buffer and set its shape, dtype and contiguous outer stride.
  Status Forward(const Tensor& input, Tensor& output);

  // Return input ready for Linear: contiguous [T, G * N] in the caller's buffer, or a borrowed
  // [G, T, N] workspace view with its actual outer stride when group_major_output is enabled.
  // Pass a borrowed view directly to Linear before any other shared workspace use; no reshape is needed.
  Status ForwardForLinear(const Tensor& input, Tensor& output);

 protected:
#ifdef ENABLE_CUDA
  // Grouped blockwise-FP8 GEMM: [T, G, K] x [G, N, K]^T -> [T, G, N].
  // The whole path runs out of the shared layer workspace, so keeping attn.wo_a
  // quantized costs no standing device memory beyond the weight itself.
  Status ForwardFp8Grouped(const Tensor& input, Tensor& output, bool group_major_output);

  // Single-launch variant of the grouped path: one all-group pre-quant, one masked M-grouped
  // DeepGEMM and an optional unpack, instead of G x (pre-quant + blockwise GEMM) launches.
  Status ForwardFp8MaskedGrouped(const Tensor& input, Tensor& output, bool group_major_output);

  // Detects the grouped blockwise-FP8 weight the loader keeps quantized as
  // [G, N, K] with [G, N/block, K/block] scales, and builds one blockwise GEMM
  // per group. Returns false to keep the batched BF16/cuBLAS path.
  bool InitFp8Grouped(const LayerCreationContext& creation_context);
#endif

  std::shared_ptr<MatMulBaseLayer> bmm_layer_;
  Tensor weight_;
  std::string weight_name_;

  int rank_;
  std::shared_ptr<Context> context_;

#ifdef ENABLE_CUDA
  bool fp8_grouped_{false};
  size_t fp8_group_num_{0};
  size_t fp8_n_{0};
  size_t fp8_k_{0};
  size_t fp8_max_m_{0};
  // Activation quant block of the grouped weight (32 for DSv4.1 blockwise FP8).
  size_t fp8_block_{0};
  // True when ForwardFp8Grouped can fuse the whole pre-op chain into one launch and
  // write each group's GEMM result straight into its column of [T, G, N].
  bool fp8_fused_prequant_{false};
  // True when two decode-TP groups or eight prefill groups run in one masked DeepGEMM launch.
  bool fp8_masked_grouped_{false};
  bool fp8_group_major_output_{false};
  // Per-group row capacity of the masked grouped path (fp8_max_m_ rounded up to a 128-row tile).
  size_t fp8_masked_m_pad_{0};
  // Sub-buffers of fp8_workspace_ used by the masked grouped path, all 256B aligned:
  // FP8 A [G, m_pad, K], FP32 MN-major A scales [G, K/block, m_pad], BF16 grouped out
  // [G, m_pad, N] and the [G] int32 live row counts the grouped GEMM masks on.
  size_t fp8_masked_aq_offset_{0};
  size_t fp8_masked_as_offset_{0};
  size_t fp8_masked_d_offset_{0};
  size_t fp8_masked_mm_offset_{0};
  // Groups run back to back inside one forward, so one blockwise workspace region
  // serves all of them. Everything below lives in the shared layer workspace:
  // [blockwise quant workspace | BF16 gather [max_m, K] | BF16 output [max_m, N]].
  // Only offsets are kept: the workspace manager may grow (reallocate) the shared
  // buffer while the model initializes, which moves the base pointer.
  std::shared_ptr<Tensor> fp8_workspace_;
  size_t fp8_input_scratch_offset_{0};
  size_t fp8_output_scratch_offset_{0};
  std::vector<std::shared_ptr<MatMulBaseLayer>> fp8_group_layers_;
  // [N, K] views of the [G, N, K] weight and [N/block, K/block] views of its scales.
  std::vector<Tensor> fp8_group_weights_;
  std::vector<Tensor> fp8_group_scales_;
#endif
};
}  // namespace ksana_llm
