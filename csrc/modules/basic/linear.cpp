/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/linear.h"

#ifdef ENABLE_KUNLUN
#  include "layers/kunlun_int8_matmul_layer.h"
#endif
#if defined(ENABLE_CUDA) && defined(ENABLE_FP8)
#  include "layers/blockwise_matmul_layer.h"
#endif

namespace ksana_llm {

bool Linear::SupportsGroupMajorInput() const {
#if defined(ENABLE_CUDA) && defined(ENABLE_FP8)
  const auto* layer = dynamic_cast<const BlockwiseMatMulLayer*>(proj_layer_.get());
  return layer != nullptr && layer->SupportsGroupMajorInput();
#else
  return false;
#endif
}

#if defined(ENABLE_KUNLUN) || defined(ENABLE_CUDA)
Status Linear::GetQuantizedInput(size_t rows, Tensor& quantized, Tensor& scales, const LayerExecContext& exec_ctx) {
#  ifdef ENABLE_KUNLUN
  auto* layer = dynamic_cast<KunlunInt8MatMulLayer*>(proj_layer_.get());
  KLLM_CHECK_WITH_INFO(layer != nullptr, "Linear backend does not support INT8 input quantization");
  return layer->GetQuantizedInput(rows, quantized, scales, exec_ctx);
#  elif defined(ENABLE_FP8)
  auto* layer = dynamic_cast<BlockwiseMatMulLayer*>(proj_layer_.get());
  KLLM_CHECK_WITH_INFO(layer != nullptr, "Linear backend does not support blockwise FP8 input quantization");
  return layer->GetQuantizedInput(rows, quantized, scales);
#  else
  return Status(RET_INVALID_ARGUMENT, "FP8 input quantization is not available");
#  endif
}

Status Linear::QuantizeInput(const Tensor& input, Tensor& quantized, Tensor& scales, const LayerExecContext& exec_ctx) {
#  ifdef ENABLE_KUNLUN
  auto* layer = dynamic_cast<KunlunInt8MatMulLayer*>(proj_layer_.get());
  KLLM_CHECK_WITH_INFO(layer != nullptr, "Linear backend does not support INT8 input quantization");
  return layer->QuantizeInput(input, quantized, scales, exec_ctx);
#  elif defined(ENABLE_FP8)
  auto* layer = dynamic_cast<BlockwiseMatMulLayer*>(proj_layer_.get());
  KLLM_CHECK_WITH_INFO(layer != nullptr, "Linear backend does not support blockwise FP8 input quantization");
  return layer->QuantizeInput(input, quantized, scales, exec_ctx);
#  else
  return Status(RET_INVALID_ARGUMENT, "FP8 input quantization is not available");
#  endif
}

#endif

Linear::Linear(const std::string& weight_name, const LayerCreationContext& creation_context,
               const LinearComputeBackend& linear_compute_backend, const bool skip_quant) {
  std::vector<std::any> init_params{skip_quant, creation_context.base_cfg->swiglu_limit};
  proj_layer_ = creation_context.matmul_layer_factory->AutoCreateLayer(
      creation_context.base_weight, weight_name, creation_context.weight_type, creation_context.input_type,
      creation_context.output_type, linear_compute_backend, init_params);
  proj_layer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(proj_layer_->GetWorkspaceSize()));

  auto linear_layer_info = ConvertModelConfigToLayerCreateInfo(*creation_context.base_cfg);
  proj_layer_->Preprocess(linear_layer_info, creation_context.runtime_config);

#ifdef ENABLE_ACL
  proj_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
#endif

  weight_ = creation_context.base_weight->GetModelWeights(weight_name);
  // INT8（W8A8）权重：weight_scales 借用自权重 map 的 {name}.int8_scale 节点，而消费端
  // （KunlunInt8MatMulLayer / BatchedMatMulLayer 等）每步 forward 都会解引用它。这里拷一份
  // 自持（Tensor 引用计数，共享底层显存、无拷贝开销），把生命周期从"map 存活"改成"Linear 存活"。
  if (weight_.weight_scales != nullptr) {
    weight_scale_holder_ = std::make_shared<Tensor>(*weight_.weight_scales);
    weight_.weight_scales = weight_scale_holder_.get();
  }
}

Status Linear::Forward(const Tensor& input, Tensor& output, const LayerExecContext& exec_ctx) {
  return proj_layer_->Forward(&input, &weight_, &output, exec_ctx);
}

Status Linear::Forward(Tensor input_tensor, std::vector<Tensor>& output_tensors, const LayerExecContext& exec_ctx) {
  return Forward(input_tensor, output_tensors[0], exec_ctx);
}

}  // namespace ksana_llm
