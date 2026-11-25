/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/layernorm_layer.h"

#include "kernels/hygon/kernel_wrapper.h"

namespace ksana_llm {

Status LayernormLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                            std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  int parameter_index = 0;
  rms_norm_eps_ = std::any_cast<const float>(parameters[parameter_index++]);
  if (parameter_index < parameters.size() && parameters[parameter_index].type() == typeid(NormType)) {
    norm_type_ = std::any_cast<const NormType>(parameters[parameter_index]);
  }
  return Status();
}

template <typename T>
Status LayernormLayer::ForwardWeightT(const Tensor& input, const Tensor& weight, Tensor& output, const Tensor* bias) {
  if (input.shape.size() != 2 || input.dtype != inter_data_type_ || weight.dtype != input.dtype ||
      weight.GetElementNumber() != input.shape[1]) {
    return Status(RET_INVALID_ARGUMENT, "DCU LayerNorm expects a matrix and one matching weight per column.");
  }
  output.shape = input.shape;
  output.dtype = input.dtype;
  if (input.GetElementNumber() == 0) return Status();
  if (bias) {
    return Status(RET_UNDEFINED_REFERENCE, "LayerNorm with bias is not implemented on DCU.");
  }
  if (norm_type_ == NormType::LAYERNORM) {
    STATUS_CHECK_RETURN(InvokeLayerNorm<T>(input.GetPtr<void>(), weight.GetPtr<void>(), nullptr, rms_norm_eps_,
                                           static_cast<int>(input.shape[0]), static_cast<int>(input.shape[1]),
                                           output.GetPtr<void>(), context_->device->GetPrimaryComputeStream().Get()));
  } else {
    InvokeRMSNorm<T>(input.GetPtr<void>(), weight.GetPtr<void>(), rms_norm_eps_, static_cast<int>(input.shape[0]),
                     static_cast<int>(input.shape[1]), output.GetPtr<void>(),
                     context_->device->GetPrimaryComputeStream().Get());
  }
  output.shape = input.shape;
  output.dtype = input.dtype;
  return Status();
}

Status LayernormLayer::Forward(const Tensor* input, const Tensor* weight, Tensor* output, const Tensor* bias,
                               const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardWeightT, *input, *weight, *output, bias);
}

Status LayernormLayer::Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx) {
  return Status(RET_UNDEFINED_REFERENCE, "No-weight RMSNorm is not supported on DCU.");
}

Status LayernormLayer::Forward(const Tensor* input1, const Tensor* weight1, const Tensor* input2, const Tensor* weight2,
                               Tensor* output1, Tensor* output2, int stride1, int stride2,
                               const LayerExecContext& exec_ctx) {
  if (stride1 != 0 || stride2 != 0) {
    return Status(RET_UNDEFINED_REFERENCE, "Strided parallel RMSNorm is not supported on DCU.");
  }
  STATUS_CHECK_RETURN(Forward(input1, weight1, output1, nullptr, exec_ctx));
  return Forward(input2, weight2, output2, nullptr, exec_ctx);
}

}  // namespace ksana_llm
