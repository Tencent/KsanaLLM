/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models_new/llama/new_llama_model.h"

#include <memory>
#include <vector>
namespace ksana_llm {

template <typename T>
Status Llama<T>::GetModelRunConfig(NewModelRunConfig& model_run_config, const ModelConfig& model_config) {
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.layernorm_position = NewLayerNormPosition::PRE_NORM;
  return Status();
}

template <typename T>
Status Llama<T>::CreateLayers(LayerCreationContext<T>& creation_context, ModelCreationConfig& model_creation_config) {
  bool is_neox = true;
  bool add_qkv_bias = false;
  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; layer_idx++) {
    decoder_layers_[layer_idx] = std::make_shared<SimpleDecoderLayer<T>>(layer_idx, is_neox, add_qkv_bias,
                                                                         creation_context, model_creation_config);
  }
  return Status();
}

template <typename T>
Status Llama<T>::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext<T>& forwarding_context_) {
  const bool is_multi_token_forward = forwarding_context_.model_input_->multi_token_request_num > 0;
  for (int layer_idx = forwarding_context_.pipeline_config_.lower_layer_idx;
       layer_idx <= forwarding_context_.pipeline_config_.upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(
        decoder_layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context_));
  }
  return Status();
}

template class Llama<float>;
template class Llama<float16>;
#ifdef ENABLE_BFLOAT16
template class Llama<bfloat16>;
#endif

/* **************************************
 * NewLlamaModel
 */
template <typename T>
NewLlamaModel<T>::NewLlamaModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                                std::shared_ptr<BaseWeight> base_weight)
    : NewCommonModel<T>(model_config, rank, context) {
  NewModelRunConfig model_run_config;
  llama_.GetModelRunConfig(model_run_config, model_config);
  NewCommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status NewLlamaModel<T>::CreateLayers(LayerCreationContext<T>& creation_context,
                                      ModelCreationConfig& model_creation_config) {
  return llama_.CreateLayers(creation_context, model_creation_config);
}

template <typename T>
Status NewLlamaModel<T>::LayerForward(ForwardingContext<T>& forwarding_context_, const RunMode run_mode) {
  std::vector<Tensor>& residual_buffer =
      GetHiddenUnitBuffer(forwarding_context_, !forwarding_context_.context_->IsChief());
  STATUS_CHECK_RETURN(llama_.Forward(residual_buffer, forwarding_context_));
  SetHiddenUnitBuffer(residual_buffer, forwarding_context_);

  return Status();
}

template class NewLlamaModel<float>;
template class NewLlamaModel<float16>;
#ifdef ENABLE_BFLOAT16
template class NewLlamaModel<bfloat16>;
#endif

}  // namespace ksana_llm
