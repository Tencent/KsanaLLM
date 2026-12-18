/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/activation_layer.h"

#include <limits>

#include "3rdparty/LLM_kernels/csrc/kernels/hygon/activation/activation.h"
#include "kernels/hygon/kernel_wrapper.h"

namespace ksana_llm {

Status ActivationLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                             std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  activation_type_ = std::any_cast<const ActivationType>(parameters[0]);
  return Status();
}

template <typename T>
Status ActivationLayer::ForwardT(const Tensor* input, Tensor* output, const Tensor* gated_weight, const Tensor* bias,
                                 const Tensor* gated_bias) {
  // Phase-1 DCU supports only Swiglu (used by Qwen2 / LLaMA).
  if (activation_type_ != ActivationType::Swiglu) {
    return Status(RET_UNDEFINED_REFERENCE, "ActivationLayer only supports Swiglu on DCU in Phase-1.");
  }
  if (bias != nullptr || gated_bias != nullptr) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU Swiglu does not support bias tensors.");
  }
  if (input->shape.size() != 2 || input->dtype != inter_data_type_ ||
      input->shape[0] > std::numeric_limits<int>::max() || input->shape[1] > std::numeric_limits<int>::max() ||
      (gated_weight && (gated_weight->shape != input->shape || gated_weight->dtype != input->dtype)) ||
      (!gated_weight && input->shape[1] % 2 != 0)) {
    return Status(RET_INVALID_ARGUMENT, "DCU Swiglu expects equal split tensors or an even-width merged tensor.");
  }
  const size_t width = gated_weight ? input->shape[1] : input->shape[1] / 2;
  const std::vector<size_t> result_shape{input->shape[0], width};
  if (input->shape[0] == 0 || width == 0) {
    output->shape = result_shape;
    output->dtype = input->dtype;
    return Status();
  }
  if (output->GetPtr<void>() == input->GetPtr<void>() ||
      (gated_weight && output->GetPtr<void>() == gated_weight->GetPtr<void>())) {
    return Status(RET_INVALID_ARGUMENT, "DCU Swiglu requires distinct input/output buffers.");
  }
  const void* gated_weight_ptr = gated_weight ? gated_weight->GetPtr<void>() : nullptr;
  const void* bias_ptr = bias ? bias->GetPtr<void>() : nullptr;
  const void* gated_bias_ptr = gated_bias ? gated_bias->GetPtr<void>() : nullptr;
  InvokeGatedActivation<SiluActivation, T>(input->GetPtr<void>(), bias_ptr, gated_weight_ptr, gated_bias_ptr,
                                           static_cast<int>(input->shape[0]), static_cast<int>(width),
                                           output->GetPtr<void>(), context_->device->GetPrimaryComputeStream().Get());
  output->shape = result_shape;
  output->dtype = input->dtype;
  return Status();
}

Status ActivationLayer::Forward(const Tensor* input, Tensor* output, const Tensor* gated_weight, const Tensor* bias,
                                const Tensor* gated_bias, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, input, output, gated_weight, bias, gated_bias);
}

Status SigmoidLayer::Forward(Tensor* inout, const LayerExecContext& exec_ctx) {
  if (inout == nullptr) return Status(RET_INVALID_ARGUMENT, "DCU sigmoid requires a tensor.");
  const size_t elements = inout->GetElementNumber();
  const hipStream_t stream = GetComputeStream(exec_ctx);
  switch (inout->dtype) {
    case TYPE_BF16:
      llm_kernels::hygon::InvokeSigmoid(inout->GetPtr<hip_bfloat16>(), elements, stream);
      break;
    case TYPE_FP16:
      llm_kernels::hygon::InvokeSigmoid(inout->GetPtr<__half>(), elements, stream);
      break;
    case TYPE_FP32:
      llm_kernels::hygon::InvokeSigmoid(inout->GetPtr<float>(), elements, stream);
      break;
    default:
      return Status(RET_INVALID_ARGUMENT, "DCU sigmoid requires BF16, FP16 or FP32.");
  }
  const hipError_t error = hipGetLastError();
  return error == hipSuccess ? Status() : Status(RET_RUNTIME_FAILED, hipGetErrorString(error));
}

}  // namespace ksana_llm
