/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/add_norm_layer.h"

#include "kernels/hygon/kernel_wrapper.h"

namespace ksana_llm {

Status AddNormLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                          std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  int parameter_index = 0;
  rms_norm_eps_ = std::any_cast<const float>(parameters[parameter_index++]);
  if (parameter_index < parameters.size()) {
    norm_type_ = std::any_cast<const NormType>(parameters[parameter_index++]);
  }
  return Status();
}

template <typename T>
Status AddNormLayer::ForwardT(const Tensor* input, const Tensor* residual, const Tensor* weight, Tensor* output) {
  if (input->GetPtr<void>() != output->GetPtr<void>()) {
    KLLM_THROW("AddNormLayer input[0] and output[0] tensors must be the same because it is an inplace operation.");
  }
  const int m = static_cast<int>(input->shape[0]);
  const int n = static_cast<int>(input->shape[1]);
  hipStream_t stream = context_->device->GetPrimaryComputeStream().Get();

  // Step 1: residual = residual + input (in-place on residual).
  InvokeAddBiasResidual<T>(input->GetPtr<void>(), residual->GetPtr<void>(), nullptr, m, n, residual->GetPtr<void>(),
                           stream);

  // GPT2 uses mean-subtracting LayerNorm; dense Qwen retains RMSNorm.
  if (norm_type_ == NormType::LAYERNORM) {
    STATUS_CHECK_RETURN(InvokeLayerNorm<T>(residual->GetPtr<void>(), weight->GetPtr<void>(), nullptr, rms_norm_eps_, m,
                                           n, output->GetPtr<void>(), stream));
  } else {
    InvokeRMSNorm<T>(residual->GetPtr<void>(), weight->GetPtr<void>(), rms_norm_eps_, m, n, output->GetPtr<void>(),
                     stream);
  }

  output->shape = input->shape;
  output->dtype = input->dtype;
  return Status();
}

Status AddNormLayer::Forward(const Tensor* input, const Tensor* residual, const Tensor* weight, Tensor* output,
                             const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, input, residual, weight, output);
}

}  // namespace ksana_llm
