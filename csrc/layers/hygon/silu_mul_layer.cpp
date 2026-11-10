/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/silu_mul_layer.h"

#include <limits>

#include "kernels/hygon/kernel_wrapper.h"

namespace ksana_llm {

Status SiluMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                          std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  swiglu_limit_ = parameters.empty() ? 0.0f : std::any_cast<float>(parameters[0]);
  if (swiglu_limit_ != 0.0f) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU SiluMul does not support a nonzero swiglu_limit.");
  }
  return Status();
}

template <typename T>
Status SiluMulLayer::ForwardFusedT(const Tensor& fused_gate_up, Tensor& output, const LayerExecContext& exec_ctx) {
  if (fused_gate_up.shape.size() != 2 || fused_gate_up.dtype != inter_data_type_ || fused_gate_up.shape[1] % 2 != 0 ||
      fused_gate_up.shape[0] > std::numeric_limits<int>::max() ||
      fused_gate_up.shape[1] > std::numeric_limits<int>::max()) {
    return Status(RET_INVALID_ARGUMENT, "DCU fused SiluMul expects an even-width matrix of the configured dtype.");
  }
  if (fused_gate_up.GetElementNumber() == 0) {
    output.shape = {fused_gate_up.shape[0], fused_gate_up.shape[1] / 2};
    output.dtype = fused_gate_up.dtype;
    return Status();
  }
  if (fused_gate_up.GetPtr<void>() == output.GetPtr<void>()) {
    return Status(RET_INVALID_ARGUMENT, "DCU merged SiluMul requires distinct input/output buffers.");
  }
  InvokeRowBasedGatedActivation<SiluActivation, T>(
      fused_gate_up.GetPtr<void>(), static_cast<int>(fused_gate_up.shape[0]), static_cast<int>(fused_gate_up.shape[1]),
      output.GetPtr<void>(), (exec_ctx.stream ? *exec_ctx.stream : context_->device->GetPrimaryComputeStream()).Get());
  output.shape = fused_gate_up.shape;
  output.shape[1] /= 2;
  output.dtype = fused_gate_up.dtype;
  return Status();
}

template <typename T>
Status SiluMulLayer::ForwardSplitT(const Tensor& gate, const Tensor& up, Tensor& output,
                                   const LayerExecContext& exec_ctx) {
  if (gate.shape.size() != 2 || gate.shape != up.shape || gate.dtype != inter_data_type_ || up.dtype != gate.dtype ||
      gate.shape[0] > std::numeric_limits<int>::max() || gate.shape[1] > std::numeric_limits<int>::max()) {
    return Status(RET_INVALID_ARGUMENT, "DCU split SiluMul expects equal matrices of the configured dtype.");
  }
  output.shape = gate.shape;
  output.dtype = gate.dtype;
  if (gate.GetElementNumber() == 0) return Status();
  // Separate SiLU reads each gate/up element before writing it; exact in-place output is valid.
  InvokeGatedActivation<SiluActivation, T>(
      gate.GetPtr<void>(), nullptr, up.GetPtr<void>(), nullptr, static_cast<int>(gate.shape[0]),
      static_cast<int>(gate.shape[1]), output.GetPtr<void>(),
      (exec_ctx.stream ? *exec_ctx.stream : context_->device->GetPrimaryComputeStream()).Get());
  output.shape = gate.shape;
  output.dtype = gate.dtype;
  return Status();
}

Status SiluMulLayer::Forward(const Tensor* fused_gate_up, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardFusedT, *fused_gate_up, *output, exec_ctx);
}

Status SiluMulLayer::Forward(const Tensor* gate, const Tensor* up, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardSplitT, *gate, *up, *output, exec_ctx);
}

}  // namespace ksana_llm
