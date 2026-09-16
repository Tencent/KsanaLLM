/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/gpt_moe/gpt_moe_model.h"

namespace ksana_llm {

GptMoeDecoderLayer::GptMoeDecoderLayer(int layer_idx, LayerCreationContext& creation_context,
                                       ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  // GPT-style mean-subtracting LayerNorm (no bias); same wiring as SimpleDecoderLayer
  // with the layernorm flavor.
  const std::string norm_type_str = "layernorm";

  adds_ = std::make_unique<Add>(creation_context);
  pre_attention_add_norm_ = std::make_unique<FusePreAttentionAddNorm>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps,
      creation_context, norm_type_str);
  fused_all_reduce_norm_add_pre_attn_ = std::make_unique<FusedAllReduceNormAdd>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps,
      creation_context, norm_type_str);
  fused_all_reduce_norm_add_post_attn_ = std::make_unique<FusedAllReduceNormAdd>(
      layer_prefix + ".post_attention_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps,
      creation_context, norm_type_str);

  // Mha blocks
  const bool is_neox = true;
  const bool add_qkv_bias = false;
  const bool use_qk_norm = false;
  mha_ = std::make_unique<MultiHeadAttention>(layer_idx, is_neox, add_qkv_bias, use_qk_norm, creation_context,
                                              model_creation_config);
  // MoE blocks
  expert_gates_ = std::make_unique<Linear>(layer_prefix + ".mlp.gate.weight", creation_context,
                                           model_creation_config.attn_config.layer_info.quant_backend);
  moes_ = std::make_unique<MoE>(layer_idx, layer_prefix + ".mlp.experts.gate_proj.weight",
                                layer_prefix + ".mlp.experts.down_proj.weight", creation_context,
                                MoeScaleNormMode::RE_NORM);
  tp_comm_ = std::make_shared<TpCommunicator>();

  if (creation_context.weight_type == TYPE_FP16 || creation_context.weight_type == TYPE_BF16) {
    // determine if it is the first layer, if it is not the first layer
    // then we need to add the last MoE output of the previous layer
    // to make a fused pre-attention add_norm
    if (layer_idx_ != creation_context.pipeline_config.lower_layer_idx) {
      need_add_residual_before_attn_ = true;
    }
    // determine if it is the last layer in the pipeline, if it is not the last layer
    // then we skip the last layer add operation and add the residual of the last layer
    // to the start of the next layer
    if (layer_idx_ != creation_context.pipeline_config.upper_layer_idx) {
      need_add_residual_after_mlp_ = false;
    }
  }
}

Status GptMoeDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                   ForwardingContext& forwarding_context) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);

  if (need_add_residual_before_attn_ && forwarding_context.GetModelCommunicator()) {
    // AllReduce Fused Norm Add (TP>1 only): the cross-layer residual handoff relies
    // on AllReduce actually moving the previous layer's MoE output (left in the
    // shared buffer) into hidden_buffer_0. With TP=1 AllReduce is a no-op and the
    // residual is already complete, so those layers take the plain-layernorm path.
    STATUS_CHECK_RETURN(fused_all_reduce_norm_add_pre_attn_->Forward(
        reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
        need_add_residual_before_attn_));
  } else {
    // Fused Norm Add
    STATUS_CHECK_RETURN(
        pre_attention_add_norm_->Forward(hidden_buffer_tensors_0, residual_buffer, /*need_add_residual=*/false));
  }

  // MultiHeadAttention
  STATUS_CHECK_RETURN(
      mha_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));

  // AllReduce Fused Norm Add
  STATUS_CHECK_RETURN(fused_all_reduce_norm_add_post_attn_->Forward(
      reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
      /*need_add_residual*/ true));

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  STATUS_CHECK_RETURN(expert_gates_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));

  // Moe
  STATUS_CHECK_RETURN(moes_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0],
                                     /*unused*/ reduce_buffer_tensors[0], reduce_buffer_tensors));

  if (need_add_residual_after_mlp_ || !forwarding_context.GetModelCommunicator()) {
    if (forwarding_context.GetModelCommunicator()) {
      // AllReduce Fused Add
      STATUS_CHECK_RETURN(fused_all_reduce_norm_add_pre_attn_->Forward(
          reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
          /*need_add_residual*/ true, /*need_apply_norm*/ false));
    } else {
      // TP=1: AllReduce is a no-op and the MoE output sits in reduce_buffer_tensors,
      // fold it into the residual directly (legacy behavior).
      STATUS_CHECK_RETURN(adds_->Forward(reduce_buffer_tensors[0], residual_buffer[0], residual_buffer));
    }
  }
  return Status();
}

Status GptMoe::GetModelRunConfig(ModelRunConfig& model_run_config) {
  model_run_config.position_encoding = PositionEncoding::LEARNED_ABSOLUTE;
  model_run_config.norm_type = NormType::LAYERNORM;
  model_run_config.emb_lookup_use_rotary_embedding_pos = true;
  model_run_config.layernorm_position = LayerNormPosition::PRE_NORM;
  return Status();
}

Status GptMoe::CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) {
  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; layer_idx++) {
    decoder_layers_[layer_idx] =
        std::make_unique<GptMoeDecoderLayer>(layer_idx, creation_context, model_creation_config);
  }
  return Status();
}

Status GptMoe::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) {
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  for (int layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
       layer_idx <= forwarding_context.GetPipelineConfig().upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(
        decoder_layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context));
  }
  return Status();
}

/**********************************************************
 * GptMoeModel
 ***********************************************************/
GptMoeModel::GptMoeModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                         std::shared_ptr<BaseWeight> base_weight,
                         std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context) {
  ModelRunConfig model_run_config;
  gptmoe_.GetModelRunConfig(model_run_config);
  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
}

Status GptMoeModel::CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) {
  return gptmoe_.CreateLayers(creation_context, model_creation_config);
}

Status GptMoeModel::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
  return gptmoe_.Forward(residual_buffer, forwarding_context);
}

}  // namespace ksana_llm
