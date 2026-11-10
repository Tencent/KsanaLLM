/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/gpt_moe/gpt_moe_model.h"
#include "profiler/profile_event.h"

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
  const int rank = forwarding_context.GetCurrentRank();
  const std::string layer_event_name =
      ProfileEvent::IsEnabled() ? fmt::format("GPT-MOE.Layer.{}", layer_idx_) : "GPT-MOE.Layer";
  PROFILE_EVENT_SCOPE(decoder_layer, layer_event_name, rank);
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);

  // Cross-layer residual handoff: fold the previous layer's MoE output into this layer's fused
  // pre-attention add+norm (residual += input; input = norm(residual)) instead of running a standalone
  // residual add in the previous layer plus a standalone norm here. Bit-identical math, one kernel
  // less and one fewer [tokens, hidden] round trip per layer.
  if (need_add_residual_before_attn_) {
    if (forwarding_context.GetModelCommunicator()) {
      // TP>1: AllReduce moves the previous layer's MoE output (left in the shared buffer) into
      // hidden_buffer_0, then FusedAllReduceNormAdd folds it into the residual and norms in place.
      STATUS_CHECK_RETURN(fused_all_reduce_norm_add_pre_attn_->Forward(
          reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
          /*need_add_residual=*/true));
    } else {
      // TP=1: there is no AllReduce to move it, so the previous layer's MoE wrote its output straight
      // into hidden_buffer_0 (see the MoE call below). Fold it into the residual and norm in place.
      STATUS_CHECK_RETURN(
          pre_attention_add_norm_->Forward(hidden_buffer_tensors_0, residual_buffer, /*need_add_residual=*/true));
    }
  } else {
    // First layer in the pipeline: the residual is still just the embedding output, nothing to add.
    STATUS_CHECK_RETURN(
        pre_attention_add_norm_->Forward(hidden_buffer_tensors_0, residual_buffer, /*need_add_residual=*/false));
  }

  // MultiHeadAttention
  {
    PROFILE_EVENT_SCOPE(attention, "GPT-MOE.Attention", rank);
    STATUS_CHECK_RETURN(
        mha_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  }

  // AllReduce Fused Norm Add
  STATUS_CHECK_RETURN(fused_all_reduce_norm_add_post_attn_->Forward(
      reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
      /*need_add_residual*/ true));

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  STATUS_CHECK_RETURN(expert_gates_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));

  // Cross-layer residual handoff (TP=1): when a following layer exists, hand the MoE output over in
  // hidden_buffer_0 so that layer's fused pre-attention add+norm can consume it in place — this is
  // what AllReduce does for TP>1. The last layer has no following layer, so it keeps the legacy path:
  // MoE output into the shared buffer, then the standalone residual add below.
  //
  // NOTE the buffer roles this creates: hidden_buffer_0 becomes the MoE's *output* while it is also
  // the MoE's *input* (KunlunMoeLayer reads it in the pre-sort) and the *next layer's* input. The
  // in-place handoff is only correct if the MoE's pre-sort read has completed before its post-fusion
  // write lands, i.e. it relies on the fusion GEMMs in KunlunMoeLayer having completed — see
  // FusionGemmWaitEnabled() in basic_kernel_wrapper.h. Reverting this to the legacy path was A/B'd
  // and did not change the precision outcome, so the reliance holds.
  const bool defer_moe_residual = !forwarding_context.GetModelCommunicator() && !need_add_residual_after_mlp_;

  {
    PROFILE_EVENT_SCOPE(moe, "GPT-MOE.MoE", rank);
    if (defer_moe_residual) {
      STATUS_CHECK_RETURN(moes_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0],
                                         /*unused*/ reduce_buffer_tensors[0], hidden_buffer_tensors_0));
    } else {
      STATUS_CHECK_RETURN(moes_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0],
                                         /*unused*/ reduce_buffer_tensors[0], reduce_buffer_tensors));
    }
  }

  if (!defer_moe_residual && (need_add_residual_after_mlp_ || !forwarding_context.GetModelCommunicator())) {
    if (forwarding_context.GetModelCommunicator()) {
      // AllReduce Fused Add
      STATUS_CHECK_RETURN(fused_all_reduce_norm_add_pre_attn_->Forward(
          reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
          /*need_add_residual*/ true, /*need_apply_norm*/ false));
    } else {
      // TP=1, last layer: no following layer to hand the residual to, fold it in directly.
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
  const auto& model_input = forwarding_context.GetModelInput();
  const bool is_multi_token_forward = model_input->multi_token_request_num > 0;
  const bool is_single_token_forward = model_input->single_token_request_num > 0;
  const char* stage_name = is_multi_token_forward
                               ? (is_single_token_forward ? "GPT-MOE.MixedPrefillDecode" : "GPT-MOE.Prefill")
                               : (is_single_token_forward ? "GPT-MOE.Decode" : "GPT-MOE.EmptyForward");
  PROFILE_EVENT_SCOPE(gpt_moe_forward, stage_name, forwarding_context.GetCurrentRank());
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
