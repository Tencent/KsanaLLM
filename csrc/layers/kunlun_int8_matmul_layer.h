/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/matmul_base_layer.h"

namespace ksana_llm {

// Kunlun INT8 MatMul layer for W4A8_KLX quantized models.
// Uses klx_int8_scaled_mm for W8 layers (Attention/Dense/SharedExpert)
// and klx_w4a8_per_chn_scaled_mm for W4 layers (MoE Experts via MoE layer).
// Quantized activations and per-token scales live in the shared layer workspace.
// A skip_quant layer reuses a preceding projection's quantization of the same input;
// both layers must have the same K and run without intervening workspace writes.
class KunlunInt8MatMulLayer : public MatMulBaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  virtual Status Forward(const Tensor* input, const Tensor* weight, Tensor* output,
                         const LayerExecContext& exec_ctx = {}) override;

  virtual size_t GetWorkspaceSize() override;

 private:
  template <typename T>
  Status ForwardT(const Tensor& input, const Tensor& weight, Tensor& output, const LayerExecContext& exec_ctx);

  size_t max_m_ = 0;
  size_t k_ = 0;
  size_t scale_offset_ = 0;
  bool skip_quant_ = false;
  float swiglu_limit_ = 0.f;
};

}  // namespace ksana_llm
