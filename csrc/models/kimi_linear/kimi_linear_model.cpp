/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_linear/kimi_linear_model.h"

#include <fmt/core.h>

#include <utility>

#include "executor/inflight_resource.h"
#include "models/base/buffer_manager.h"
#include "models/base/forwarding_context.h"
#include "models/kimi_k3/attention_meta/kimi_k3_compressor_slot_resource.h"
#include "models/kimi_linear/kimi_linear_config.h"
#include "profiler/profile_event.h"
#include "runtime/profile_metrics.h"
#include "utils/logger.h"

namespace ksana_llm {

KimiLinearDecoderLayer::KimiLinearDecoderLayer(int layer_idx, LayerCreationContext& creation_context,
                                               ModelCreationConfig& model_creation_config, MlaBuffers& mla_buffers,
                                               TensorBuffer* moe_buffer)
    : is_kda_(static_cast<const KimiLinearConfig*>(model_creation_config.attn_config.layer_info.base_cfg)
                  ->kimi_linear_config.IsKdaLayer(layer_idx)),
      moe_buffer_(moe_buffer) {
  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  const float eps = model_creation_config.layernorm_config.layernorm_eps;
  input_layernorm_ = std::make_shared<Layernorm>(layer_prefix + ".input_layernorm.weight", eps, creation_context);
  fused_all_reduce_norm_add_pre_attn_ =
      std::make_shared<FusedAllReduceNormAdd>(layer_prefix + ".input_layernorm.weight", eps, creation_context);
  fused_all_reduce_norm_add_post_attn_ =
      std::make_shared<FusedAllReduceNormAdd>(layer_prefix + ".post_attention_layernorm.weight", eps, creation_context);
  add_ = std::make_shared<Add>(creation_context);

  const MoeScaleNormMode moe_scale_norm_mode = model_creation_config.attn_config.layer_info.mla->q_lora_rank != 0
                                                   ? MoeScaleNormMode::RE_NORM
                                                   : MoeScaleNormMode::NO_NORM;
  if (layer_idx >= static_cast<int>(model_creation_config.attn_config.layer_info.moe->first_k_dense_replace)) {
    shared_mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config,
                                                  ".mlp.shared_expert.{}.weight");
    expert_gate_ = std::make_shared<Linear>(layer_prefix + ".mlp.gate.weight", creation_context,
                                            model_creation_config.attn_config.layer_info.quant_backend);
    moe_ = std::make_shared<MoE>(
        layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight", layer_prefix + ".mlp.experts.down_proj.weight",
        layer_prefix + ".mlp.gate.e_score_correction_bias", creation_context, moe_scale_norm_mode);
  } else {
    mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config);
  }

  if (is_kda_) {
    kda_ = std::make_shared<KimiDeltaAttention>(layer_idx, creation_context, model_creation_config);
  } else {
    tp_comm_ = std::make_shared<TpCommunicator>();
    mla_ = std::make_shared<MultiHeadLatentAttention>(layer_idx, /*is_neox=*/false, creation_context,
                                                      model_creation_config, mla_buffers);
  }
}

Status KimiLinearDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, bool is_multi_token_forward,
                                       ForwardingContext& forwarding_context, bool need_add_residual_before_attn,
                                       bool need_add_residual_after_mlp) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);
  if (!need_add_residual_before_attn) {
    STATUS_CHECK_RETURN(input_layernorm_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0]));
  } else {
    STATUS_CHECK_RETURN(fused_all_reduce_norm_add_pre_attn_->Forward(
        reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
        /*need_add_residual=*/true));
  }

  {
    PROFILE_EVENT_SCOPE(attn, "attn", forwarding_context.GetCurrentRank());
    MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, attn_t);
    if (is_kda_) {
      STATUS_CHECK_RETURN(kda_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context));
    } else {
      STATUS_CHECK_RETURN(mla_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, tp_comm_,
                                        /*cp_communicator*/ nullptr, is_multi_token_forward, forwarding_context));
    }
    MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kAttn, attn_t);
  }

  STATUS_CHECK_RETURN(fused_all_reduce_norm_add_post_attn_->Forward(
      reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
      /*need_add_residual=*/true));

  {
    PROFILE_EVENT_SCOPE(ffn, "ffn", forwarding_context.GetCurrentRank());
    MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, ffn_t);
    STATUS_CHECK_RETURN(
        CommonMlp(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
    MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kFfn, ffn_t);
  }

  if (need_add_residual_after_mlp) {
    STATUS_CHECK_RETURN(fused_all_reduce_norm_add_pre_attn_->Forward(
        reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
        /*need_add_residual=*/true, /*need_apply_norm=*/false));
  }
  return Status();
}

Status KimiLinearDecoderLayer::CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0,
                                         std::vector<Tensor>& reduce_buffer_tensors, bool is_multi_token_forward,
                                         ForwardingContext& forwarding_context) {
  PROFILE_EVENT_SCOPE(DS_CommonMlp_seq_len_,
                      fmt::format("DS_CommonMlp_seq_len_{}_hidden_units_{}", hidden_buffer_tensors_0[0].shape[0],
                                  hidden_buffer_tensors_0[0].shape[1]),
                      forwarding_context.GetCurrentRank());
  if (mlp_) {
    PROFILE_EVENT_SCOPE(CommonMlp, "CommonMlp", forwarding_context.GetCurrentRank());
    return mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context);
  }

  KLLM_CHECK_WITH_INFO(moe_buffer_ != nullptr, "Kimi-Linear MoE buffer was not created");
  CREATE_BUFFER_SCOPE(moe_buffer_tensors, moe_buffer_);
  {
    PROFILE_EVENT_SCOPE(expert_gate, "expert_gate", forwarding_context.GetCurrentRank());
    STATUS_CHECK_RETURN(expert_gate_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0]));
  }
  {
    PROFILE_EVENT_SCOPE(moe, "MOE", forwarding_context.GetCurrentRank());
    STATUS_CHECK_RETURN(
        moe_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], reduce_buffer_tensors[0], moe_buffer_tensors));
  }
  {
    PROFILE_EVENT_SCOPE(CommonShareMlp, "CommonShareMlp", forwarding_context.GetCurrentRank());
    STATUS_CHECK_RETURN(shared_mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward,
                                             forwarding_context));
  }
  if (forwarding_context.GetModelCommunicator()) {
    PROFILE_EVENT_SCOPE(add_layer, "add_layer_with_comm", forwarding_context.GetCurrentRank());
    return add_->Forward(reduce_buffer_tensors[0], moe_buffer_tensors[0], reduce_buffer_tensors);
  }
  PROFILE_EVENT_SCOPE(add_layer, "add_layer", forwarding_context.GetCurrentRank());
  return add_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], hidden_buffer_tensors_0);
}

KimiLinearModel::KimiLinearModel(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context,
                                 std::shared_ptr<BaseWeight> base_weight,
                                 std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding =
      base_model_config_->mla->mla_use_nope ? PositionEncoding::NO_ROPE : PositionEncoding::ROPE;
  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
}

void KimiLinearModel::RegisterInflightResources(InflightResourceManager& mgr) {
  auto slot_res = std::make_shared<KimiK3CompressorSlotResource>();
  slot_res->Init(runtime_config_);
  mgr.RegisterResource("mamba_slot", std::move(slot_res));
}

Status KimiLinearModel::CreateLayers(LayerCreationContext& creation_context,
                                     ModelCreationConfig& model_creation_config) {
  // Kimi-Linear runs NO_ROPE attention (mla_use_nope defaults true), whose softmax
  // scale is not derived inside the NO_ROPE path; set it to the standard scale.
  model_creation_config.attn_config.layer_info.attn_scale =
      1.0f / std::sqrt(static_cast<float>(base_model_config_->size_per_head));
  moe_buffer_ = nullptr;
  if (base_model_config_->mla != nullptr) {
    STATUS_CHECK_RETURN(MultiHeadLatentAttention::CreateBuffers(CommonModel::GetBufferManager(),
                                                                model_creation_config.attn_config,
                                                                creation_context.runtime_config, mla_buffers_));
  }
  if (base_model_config_->moe != nullptr) {
    const DataType weight_type = model_creation_config.attn_config.layer_info.base_cfg->weight_data_type;
    const size_t max_token_num = creation_context.runtime_config.max_step_token_num;
    const size_t moe_buffer_size = max_token_num * model_creation_config.attn_config.layer_info.base_cfg->hidden_units;
    moe_buffer_ =
        CommonModel::GetBufferManager()->CreateBufferTensor("kimi_linear.moe_buffer", {moe_buffer_size}, weight_type);
  }
  for (int layer_idx = pipeline_config_.lower_layer_idx; layer_idx <= pipeline_config_.upper_layer_idx; ++layer_idx) {
    linear_layers_[layer_idx] = std::make_shared<KimiLinearDecoderLayer>(
        layer_idx, creation_context, model_creation_config, mla_buffers_, moe_buffer_);
  }
  return Status();
}

Status KimiLinearModel::LayerForward(ForwardingContext& forwarding_context, RunMode run_mode) {
  KLLM_CHECK_WITH_INFO(run_mode == RunMode::kMain, "Kimi-Linear supports only the main forward path");
  PROFILE_EVENT_SCOPE(KimiLinear_LayerForward, "KimiLinear.LayerForward", forwarding_context.GetCurrentRank());
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  for (int layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
       layer_idx <= forwarding_context.GetPipelineConfig().upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(linear_layers_.at(layer_idx)->Forward(
        residual_buffer, is_multi_token_forward, forwarding_context,
        /*need_add_residual_before_attn=*/layer_idx != forwarding_context.GetPipelineConfig().lower_layer_idx,
        /*need_add_residual_after_mlp=*/layer_idx == forwarding_context.GetPipelineConfig().upper_layer_idx));
  }
  return Status();
}

}  // namespace ksana_llm
