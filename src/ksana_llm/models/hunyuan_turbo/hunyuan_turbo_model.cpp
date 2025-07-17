/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/hunyuan_turbo/hunyuan_turbo_model.h"

namespace ksana_llm {
/************************************************************************
 * HunyuanTurboModel
 ************************************************************************/

template <typename T>
HunyuanTurboModel<T>::HunyuanTurboModel(const ModelConfig& model_config, const RuntimeConfig& runtime_config,
                                        const int rank, std::shared_ptr<Context> context,
                                        std::shared_ptr<BaseWeight> base_weight)
    : CommonModel<T>(model_config, runtime_config, rank, context), cla_share_factor_(model_config.cla_share_factor) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  CommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status HunyuanTurboModel<T>::CreateLayers(LayerCreationContext<T>& creation_context,
                                          ModelCreationConfig& model_creation_config) {
  auto& model_config = model_creation_config.attn_config.model_config;
  DataType weight_type = model_config.weight_data_type;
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
Status HunyuanTurboModel<T>::LayerForward(ForwardingContext<T>& forwarding_context, const RunMode run_mode) {
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;

  std::vector<Tensor>& residual_buffer =
      GetHiddenUnitBuffer(forwarding_context, !forwarding_context.GetContext()->IsChief());
  for (int layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
       layer_idx <= forwarding_context.GetPipelineConfig().upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(
        decoder_layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context));
  }
  SetHiddenUnitBuffer(residual_buffer, forwarding_context);

  return Status();
}

template class HunyuanTurboModel<float>;
template class HunyuanTurboModel<float16>;
template class HunyuanTurboModel<bfloat16>;

}  // namespace ksana_llm
