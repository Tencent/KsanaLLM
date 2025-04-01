/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models_new/llama/new_llama_model.h"

#include <memory>
#include <vector>

#include "fmt/core.h"
#include "ksana_llm/data_hub/data_hub.h"
#include "ksana_llm/runtime/infer_stage.h"
#include "ksana_llm/utils/common_device.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/memory_utils.h"
#include "ksana_llm/utils/request.h"
#include "ksana_llm/utils/singleton.h"
#include "ksana_llm/utils/string_utils.h"

namespace ksana_llm {

template <typename T>
LlamaDecoderLayer<T>::LlamaDecoderLayer(int layer_idx, LayerCreationContext<T>& creation_context,
                                        ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  input_layernorms_ = std::make_shared<Layernorm<T>>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);
  post_attention_layernorms_ =
      std::make_shared<Layernorm<T>>(layer_prefix + ".post_attention_layernorm.weight",
                                     model_creation_config.layernorm_config.layernorm_eps, creation_context);

  adds_ = std::make_shared<Add<T>>(creation_context);

  bool is_neox = true;
  bool add_qkv_bias = false;
  bool use_qk_norm = false;

  mha_ = std::make_shared<MultiHeadAttention<T>>(layer_idx, is_neox, add_qkv_bias, use_qk_norm, creation_context,
                                                 model_creation_config);
  mlps_ = std::make_shared<TwoLayeredFFN<T>>(layer_idx, creation_context, model_creation_config);
  tp_comm_ = std::make_shared<TpCommunicator<T>>();
}

template <typename T>
Status LlamaDecoderLayer<T>::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                     ForwardingContext<T>& forwarding_context_) {
  // Pre attn layernorm
  // Pre layernorm uses layernorm input for residual connection.
  input_layernorms_->Forward(residual_buffer, forwarding_context_.f_buffers_.hidden_buffer_0_);

  // MultiHeadAttention
  STATUS_CHECK_RETURN(mha_->Forward(is_multi_token_forward, forwarding_context_));

  // AllReduce Sum
  tp_comm_->AllReduce(is_multi_token_forward, forwarding_context_);

  // Attn residual add
  STATUS_CHECK_RETURN(
      adds_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0], residual_buffer[0], residual_buffer));

  // Pre mlp layernorm
  // Pre layernorm uses layernorm input for residual connection.
  post_attention_layernorms_->Forward(residual_buffer, forwarding_context_.f_buffers_.hidden_buffer_0_);

  // Common mlp
  STATUS_CHECK_RETURN(
      mlps_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_, is_multi_token_forward, forwarding_context_));
  // AllReduce Sum
  tp_comm_->AllReduce(is_multi_token_forward, forwarding_context_);

  // Mlp residual add
  STATUS_CHECK_RETURN(
      adds_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0], residual_buffer[0], residual_buffer));

  return Status();
}

template class LlamaDecoderLayer<float>;
template class LlamaDecoderLayer<float16>;
#ifdef ENABLE_BFLOAT16
template class LlamaDecoderLayer<bfloat16>;
#endif

/**********************************************************
 * NewLlamaModel
 ***********************************************************/
template <typename T>
NewLlamaModel<T>::NewLlamaModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                                std::shared_ptr<BaseWeight> base_weight)
    : NewCommonModel<T>(model_config, rank, context) {
  NewModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.layernorm_position = NewLayerNormPosition::PRE_NORM;
  NewCommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status NewLlamaModel<T>::CreateLayers(LayerCreationContext<T>& creation_context,
                                      ModelCreationConfig& model_creation_config) {
  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; layer_idx++) {
    decoder_layers_[layer_idx] =
        std::make_shared<LlamaDecoderLayer<T>>(layer_idx, creation_context, model_creation_config);
  }
  return Status();
}

template <typename T>
Status NewLlamaModel<T>::LayerForward(ForwardingContext<T>& forwarding_context_) {
  const bool is_multi_token_forward = forwarding_context_.model_input_->multi_token_request_num > 0;

  std::vector<Tensor>& residual_buffer =
      GetHiddenUnitBuffer(forwarding_context_, !forwarding_context_.context_->IsChief());
  for (int layer_idx = forwarding_context_.pipeline_config_.lower_layer_idx;
       layer_idx <= forwarding_context_.pipeline_config_.upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(
        decoder_layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context_));
  }
  SetHiddenUnitBuffer(residual_buffer, forwarding_context_);

  return Status();
}

template class NewLlamaModel<float>;
template class NewLlamaModel<float16>;
#ifdef ENABLE_BFLOAT16
template class NewLlamaModel<bfloat16>;
#endif

}  // namespace ksana_llm
