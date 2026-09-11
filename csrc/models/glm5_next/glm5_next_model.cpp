/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/glm5_next_model.h"

#include "device/device_utils.h"
#include "executor/inflight_resource.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/glm5_next/glm5_next_config.h"
#include "profiler/profile_event.h"
#include "runtime/profile_metrics.h"

namespace ksana_llm {

Glm5NextDecoderLayer::Glm5NextDecoderLayer(int layer_idx, LayerCreationContext& creation_context,
                                           ModelCreationConfig& model_creation_config, MhcBuffers& mhc_buffers,
                                           MlaBuffers& mla_buffers, TensorBuffer* moe_buffer)
    : layer_idx_(layer_idx),
      rank_(creation_context.rank),
      mhc_buffers_(mhc_buffers),
      mla_buffers_(mla_buffers),
      moe_buffer_(moe_buffer) {
  MoeScaleNormMode moe_scale_norm_mode = MoeScaleNormMode::RE_NORM;

  const auto& layer_info = model_creation_config.attn_config.layer_info;
  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  pre_attention_mhc_ = std::make_unique<Mhc>(layer_prefix + ".hc_attn", creation_context, mhc_buffers_,
                                             layer_prefix + ".input_layernorm.weight");
  post_attention_mhc_ = std::make_unique<Mhc>(layer_prefix + ".hc_ffn", creation_context, mhc_buffers_,
                                              layer_prefix + ".post_attention_layernorm.weight");

  add_ = std::make_shared<Add>(creation_context);

  // The first `first_k_dense_replace` layers are dense; the rest are MoE.
  if (layer_idx >= static_cast<int>(layer_info.moe->first_k_dense_replace)) {
    shared_expert_ = std::make_shared<SharedExpertLayer>(layer_idx, creation_context, model_creation_config,
                                                         ".mlp.shared_expert.{}.weight");
    expert_gate_ =
        std::make_shared<Linear>(layer_prefix + ".mlp.gate.weight", creation_context, layer_info.quant_backend);
    if (layer_info.moe->use_e_score_correction_bias) {
      moe_ = std::make_shared<MoE>(
          layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight", layer_prefix + ".mlp.experts.down_proj.weight",
          layer_prefix + ".mlp.gate.e_score_correction_bias", creation_context, moe_scale_norm_mode);
    } else {
      moe_ =
          std::make_shared<MoE>(layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                layer_prefix + ".mlp.experts.down_proj.weight", creation_context, moe_scale_norm_mode);
    }
  } else {
    mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config);
  }

  if (static_cast<const Glm5NextConfig*>(layer_info.base_cfg)->kimi_linear_config.IsKdaLayer(layer_idx)) {
    kda_ = std::make_unique<KimiDeltaAttention>(layer_idx, creation_context, model_creation_config);
  } else {
    mla_ = std::make_unique<MultiHeadLatentAttention>(layer_idx, /*is_neox*/ false, creation_context,
                                                      model_creation_config, mla_buffers_);
  }

  tp_comm_ = std::make_shared<TpCommunicator>();
}

Status Glm5NextDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                     ForwardingContext& forwarding_context) {
  PROFILE_EVENT_SCOPE(decoder_layer_forward,
                      fmt::format("glm5_next_decoder_layer{}_seq{}", layer_idx_, residual_buffer[0].shape[0]), rank_);
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);

  // ==================== ATTN block start ====================
  // ATTN mhc pre + fused RMSNorm
  STATUS_CHECK_RETURN(pre_attention_mhc_->PreForwardWithNorm(residual_buffer, hidden_buffer_tensors_0));

  // ATTN core
  MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, attn_t);
  STATUS_CHECK_RETURN(
      CommonAttn(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  STATUS_CHECK_RETURN(
      tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context));
  MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kAttn, attn_t);

  // ATTN mhc post
  STATUS_CHECK_RETURN(pre_attention_mhc_->PostForward(hidden_buffer_tensors_0, residual_buffer));
  // ==================== ATTN block end ======================

  // ==================== FFN block start ====================
  // FFN mhc pre + fused RMSNorm
  STATUS_CHECK_RETURN(post_attention_mhc_->PreForwardWithNorm(residual_buffer, hidden_buffer_tensors_0));

  // FFN core — routed-expert gating + MoE + shared MLP + fusion add.
  MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, ffn_t);
  STATUS_CHECK_RETURN(
      CommonMlp(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));

  STATUS_CHECK_RETURN(
      tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context));
  MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kFfn, ffn_t);

  // FFN mhc post
  STATUS_CHECK_RETURN(post_attention_mhc_->PostForward(hidden_buffer_tensors_0, residual_buffer));
  // ==================== FFN block end ====================
  return Status();
}

Status Glm5NextDecoderLayer::CommonAttn(std::vector<Tensor>& hidden_buffer_tensors_0,
                                        std::vector<Tensor>& reduce_buffer_tensors, const bool is_multi_token_forward,
                                        ForwardingContext& forwarding_context) {
  if (mla_) {
    return mla_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, tp_comm_, is_multi_token_forward,
                         forwarding_context);
  } else {
    return kda_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context);
  }
}

Status Glm5NextDecoderLayer::CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0,
                                       std::vector<Tensor>& reduce_buffer_tensors, const bool is_multi_token_forward,
                                       ForwardingContext& forwarding_context) {
  size_t seq_len = hidden_buffer_tensors_0[0].shape[0];
  size_t hidden_units = hidden_buffer_tensors_0[0].shape[1];

  PROFILE_EVENT_SCOPE(GLM5_CommonMlp, fmt::format("GLM5_CommonMlp_seq_len_{}_hidden_units_{}", seq_len, hidden_units),
                      forwarding_context.GetCurrentRank());

  if (mlp_) {
    PROFILE_EVENT_SCOPE(CommonMlp, "CommonMlp", forwarding_context.GetCurrentRank());
    STATUS_CHECK_RETURN(
        mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  } else {
    CREATE_BUFFER_SCOPE(moe_buffer_tensors, moe_buffer_);
    auto& gated_buffer_ = moe_buffer_tensors;

    {
      PROFILE_EVENT_SCOPE(expert_gate, "expert_gate", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(expert_gate_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0]));
    }
    {
      PROFILE_EVENT_SCOPE(moe, "MOE", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(
          moe_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0], reduce_buffer_tensors[0], moe_buffer_tensors));
    }
    {
      PROFILE_EVENT_SCOPE(CommonShareMlp, "CommonShareMlp", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(shared_expert_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors,
                                                  is_multi_token_forward, forwarding_context));
    }

    if (forwarding_context.GetModelCommunicator()) {
      PROFILE_EVENT_SCOPE(add_layer, "add_layer_with_comm", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(add_->Forward(reduce_buffer_tensors[0], moe_buffer_tensors[0], reduce_buffer_tensors));
    } else {
      PROFILE_EVENT_SCOPE(add_layer, "add_layer", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], hidden_buffer_tensors_0));
    }
  }
  return Status();
}

/**********************************************************
 * Glm5NextModel
 ***********************************************************/

Glm5NextModel::Glm5NextModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                             std::shared_ptr<BaseWeight> base_weight,
                             std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context),
      first_k_dense_replace_(base_model_config_->moe ? base_model_config_->moe->first_k_dense_replace : 0) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding =
      base_model_config_->mla->mla_use_nope ? PositionEncoding::NO_ROPE : PositionEncoding::ROPE;

  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
}

void Glm5NextModel::RegisterInflightResources(InflightResourceManager& mgr) {
  // Register mamba slot (for KDA layers).
  auto mamba_res = std::make_shared<CompressorSlotResource>();
  mamba_res->Init(runtime_config_);
  mgr.RegisterResource("mamba_slot", std::move(mamba_res));

  // Register kpool slot (for DSA kpool layers).
  auto kpool_res = std::make_shared<CompressorSlotResource>();
  kpool_res->Init(runtime_config_);
  mgr.RegisterResource("kpool_slot", std::move(kpool_res));
}

Status Glm5NextModel::CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) {
  const auto& layer_info = model_creation_config.attn_config.layer_info;
  const DataType weight_type = layer_info.base_cfg->weight_data_type;
  const size_t max_token_num = creation_context.runtime_config.max_step_token_num;
  const size_t moe_buffer_size = max_token_num * layer_info.base_cfg->hidden_units;

  // GLM-5-next runs pure-nope MLA (mla_use_nope defaults true), whose softmax
  // scale is not derived inside the NO_ROPE path; set it to the standard scale.
  model_creation_config.attn_config.layer_info.attn_scale =
      1.0f / std::sqrt(static_cast<float>(layer_info.base_cfg->size_per_head));

  Mhc::CreateBuffers(CommonModel::GetBufferManager(), *base_model_config_->mhc, creation_context.runtime_config,
                     mhc_buffers_);

  MultiHeadLatentAttention::CreateBuffers(CommonModel::GetBufferManager(), model_creation_config.attn_config,
                                          creation_context.runtime_config, mla_buffers_);

  moe_buffer_ = CommonModel::GetBufferManager()->CreateBufferTensor("moe_buffer_", {moe_buffer_size}, weight_type);

  initial_mhc_ = std::make_unique<Mhc>("", creation_context, mhc_buffers_);

  for (int layer_idx = pipeline_config_.lower_layer_idx; layer_idx <= pipeline_config_.upper_layer_idx; ++layer_idx) {
    layers_[layer_idx] = std::make_shared<Glm5NextDecoderLayer>(layer_idx, creation_context, model_creation_config,
                                                                mhc_buffers_, mla_buffers_, moe_buffer_);
  }

  if (context_->global->IsSamplingNode()) {
    // GLM5-next has no hc_head weights; the final squeeze averages over the
    // hc axis (x.unflatten(-1, (hc, -1)).mean(dim=-2)).
    final_mhc_ = std::make_unique<Mhc>("", creation_context, mhc_buffers_);
  }

  return Status();
}

Status Glm5NextModel::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
  PROFILE_EVENT_SCOPE(GLM5_LayerForward_, "GLM5_LayerForward", forwarding_context.GetCurrentRank());
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);

  for (int layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
       layer_idx <= forwarding_context.GetPipelineConfig().upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context));
  }

  return Status();
}

}  // namespace ksana_llm
