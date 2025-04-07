/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models_new/baichuan/new_baichuan_model.h"

#include <memory>
#include <vector>
namespace ksana_llm {

template <typename T>
Status Baichuan<T>::GetModelRunConfig(NewModelRunConfig& model_run_config, const ModelConfig& model_config) {
// The Baichuan1-7B and Baichuan2-7B models do not use the Alibi mode for loading,
  // and both of these models have a hidden_units value of 4096.
  model_run_config.position_encoding =
      (model_config.size_per_head * model_config.head_num != 4096) ? PositionEncoding::ALIBI : PositionEncoding::ROPE;
  model_run_config.layernorm_position = NewLayerNormPosition::PRE_NORM;
  return Status();
}

template <typename T>
Status Baichuan<T>::CreateLayers(LayerCreationContext<T>& creation_context,
                                 ModelCreationConfig& model_creation_config) {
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
Status Baichuan<T>::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext<T>& forwarding_context_) {
  const bool is_multi_token_forward = forwarding_context_.model_input_->multi_token_request_num > 0;
  for (int layer_idx = forwarding_context_.pipeline_config_.lower_layer_idx;
       layer_idx <= forwarding_context_.pipeline_config_.upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(
        decoder_layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context_));
  }
  return Status();
}

template class Baichuan<float>;
template class Baichuan<float16>;
#ifdef ENABLE_BFLOAT16
template class Baichuan<bfloat16>;
#endif

/* **************************************
 * NewBaichuanModel
 */
template <typename T>
NewBaichuanModel<T>::NewBaichuanModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                                      std::shared_ptr<BaseWeight> base_weight)
    : NewCommonModel<T>(model_config, rank, context) {
  NewModelRunConfig model_run_config;
  baichuan_.GetModelRunConfig(model_run_config, model_config);
  NewCommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status NewBaichuanModel<T>::CreateLayers(LayerCreationContext<T>& creation_context,
                                         ModelCreationConfig& model_creation_config) {
  return baichuan_.CreateLayers(creation_context, model_creation_config);
}

template <typename T>
Status NewBaichuanModel<T>::LayerForward(ForwardingContext<T>& forwarding_context_, const RunMode run_mode) {
  std::vector<Tensor>& residual_buffer =
      GetHiddenUnitBuffer(forwarding_context_, !forwarding_context_.context_->IsChief());
  STATUS_CHECK_RETURN(baichuan_.Forward(residual_buffer, forwarding_context_));
  SetHiddenUnitBuffer(residual_buffer, forwarding_context_);

  return Status();
}

template class NewBaichuanModel<float>;
template class NewBaichuanModel<float16>;
#ifdef ENABLE_BFLOAT16
template class NewBaichuanModel<bfloat16>;
#endif

}  // namespace ksana_llm
