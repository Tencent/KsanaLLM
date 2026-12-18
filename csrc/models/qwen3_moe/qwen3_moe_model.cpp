/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_moe/qwen3_moe_model.h"

#include <memory>

#include "models/eagle3/eagle3_draft_config.h"
#include "modules/basic/layernorm.h"

namespace ksana_llm {

Qwen3MoeDecoderLayer::Qwen3MoeDecoderLayer(int layer_idx, TensorBuffer* moe_buffer,
                                           LayerCreationContext& creation_context,
                                           ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx), moe_buffer_(moe_buffer) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  // Common blocks
  adds_ = std::make_shared<Add>(creation_context);
  tp_comm_ = std::make_shared<TpCommunicator>();

  input_layernorms_ = std::make_shared<Layernorm>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);
  post_attention_layernorms_ =
      std::make_shared<Layernorm>(layer_prefix + ".post_attention_layernorm.weight",
                                  model_creation_config.layernorm_config.layernorm_eps, creation_context);

  bool is_neox = true;
  bool add_qkv_bias = false;
  bool use_qk_norm = model_creation_config.attn_config.layer_info.base_cfg->use_qk_norm;
  KLLM_LOG_DEBUG << "use_qk_norm: " << use_qk_norm;
  KLLM_LOG_DEBUG << "add_qkv_bias: " << add_qkv_bias;
  mha_ = std::make_shared<MultiHeadAttention>(layer_idx, is_neox, add_qkv_bias, use_qk_norm, creation_context,
                                              model_creation_config);
  // // MoE related blocks
  expert_gates_ = std::make_shared<Linear>(layer_prefix + ".mlp.gate.weight", creation_context,
                                           model_creation_config.attn_config.layer_info.quant_backend);
  moes_ = std::make_shared<MoE>(layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                layer_prefix + ".mlp.experts.down_proj.weight", creation_context,
                                MoeScaleNormMode::RE_NORM);
}

Status Qwen3MoeDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                     ForwardingContext& forwarding_context) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);
  CREATE_BUFFER_SCOPE(moe_buffer_tensors, moe_buffer_);

  input_layernorms_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0]);
  // MHA output buffer policy:
  // - When tp>1, MHA outputs to reduce_buffer_tensors for AllReduce.
  // - When tp=1, MHA outputs directly to hidden_buffer_tensors_0.
  STATUS_CHECK_RETURN(
      mha_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));

  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);

  // Attn residual add.
  STATUS_CHECK_RETURN(adds_->Forward(hidden_buffer_tensors_0[0], residual_buffer[0], residual_buffer));

  // Pre layernorm uses layernorm input for residual connection.
  post_attention_layernorms_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0]);

  STATUS_CHECK_RETURN(expert_gates_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0]));

  if (forwarding_context.GetContext()->global->GetTensorParallelSize() > 1) {
    STATUS_CHECK_RETURN(moes_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], reduce_buffer_tensors[0],
                                       reduce_buffer_tensors));
  } else {
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
    STATUS_CHECK_RETURN(moes_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], reduce_buffer_tensors[0],
                                       hidden_buffer_tensors_1));
    std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  }

  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
  // Mlp residual add
  STATUS_CHECK_RETURN(adds_->Forward(hidden_buffer_tensors_0[0], residual_buffer[0], residual_buffer));
  return Status();
}

Status Qwen3Moe::GetModelRunConfig(ModelRunConfig& model_run_config) {
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.layernorm_position = LayerNormPosition::PRE_NORM;
  return Status();
}

Status Qwen3Moe::CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) {
  // norm_topk_prob is already set by Qwen3MoeConfigParser during parsing (default: true).
  DataType weight_type = Singleton<Environment>::GetInstance()->GetBaseModelConfig()->weight_data_type;
  size_t max_token_num = creation_context.runtime_config.max_step_token_num;
  size_t moe_buffer_size = max_token_num * Singleton<Environment>::GetInstance()->GetBaseModelConfig()->hidden_units;
  KLLM_LOG_DEBUG << "moe_buffer_size: " << moe_buffer_size;
  KLLM_LOG_DEBUG << "max_token_num: " << max_token_num;
  KLLM_LOG_DEBUG << "weight_type: " << Singleton<Environment>::GetInstance()->GetBaseModelConfig()->weight_data_type;
  moe_buffer_ = creation_context.buffer_mgr_->CreateBufferTensor("moe_buffer_", {moe_buffer_size}, weight_type);
  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; layer_idx++) {
    decoder_layers_[layer_idx] =
        std::make_shared<Qwen3MoeDecoderLayer>(layer_idx, moe_buffer_, creation_context, model_creation_config);
  }
  return Status();
}

Status Qwen3Moe::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) {
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  for (int layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
       layer_idx <= forwarding_context.GetPipelineConfig().upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(
        decoder_layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context));
    // Aux id k is captured at the end of layer k - 1; unlike Qwen, every MoE layer already leaves a
    // complete residual, so no residual overrides are needed.
    const int aux_slot = eagle3_draft_ ? eagle3_draft_->GetAuxSlot(layer_idx + 1) : -1;
    if (aux_slot >= 0) {
      STATUS_CHECK_RETURN(eagle3_draft_->CaptureAuxHidden(aux_slot, residual_buffer));
    }
  }
  return Status();
}

/* **************************************
 * Qwen3MoeModel
 */
Qwen3MoeModel::Qwen3MoeModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                             std::shared_ptr<BaseWeight> base_weight,
                             std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context) {
  ModelRunConfig model_run_config;
  qwen3moe_.GetModelRunConfig(model_run_config);
  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
}

Status Qwen3MoeModel::CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) {
  STATUS_CHECK_RETURN(qwen3moe_.CreateLayers(creation_context, model_creation_config));
  // Same gate as the weight loader: a draft config is bound only when a draft checkpoint was discovered,
  // so `step_num > 0` alone is not enough to create the runtime the draft weights were loaded for.
  if (IsEagle3Active(creation_context.base_cfg->eagle3, creation_context.runtime_config.eagle3_step_num)) {
    eagle3_draft_ = std::make_unique<Eagle3DraftRuntime>();
    Eagle3DraftHead draft_head;
    STATUS_CHECK_RETURN(eagle3_draft_->Init(creation_context, model_creation_config,
                                            model_buffers_.compress_cos_sin_cache_tensor_, draft_head));
    nextn_shared_head_norm_ = std::move(draft_head.norm);
    nextn_lm_head_ = std::move(draft_head.lm_head);
    qwen3moe_.SetEagle3Draft(eagle3_draft_.get());
  }
  return Status();
}

Status Qwen3MoeModel::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
  std::shared_ptr<ModelInput>& model_input = forwarding_context.GetModelInput();
  const bool is_multi_token_forward = model_input->multi_token_request_num > 0;
  if (run_mode == RunMode::kNextN) {
    // Qwen3-MoE has no target-side NextN/MTP layers, so kNextN is only reachable through an EAGLE3 draft.
    // Fail loudly instead of returning an unwritten hidden state.
    if (!eagle3_draft_) {
      return Status(RET_INVALID_ARGUMENT,
                    "Qwen3-MoE kNextN forward requires an EAGLE3 draft runtime (eagle3_step_num > 0).");
    }
    Tensor* const nextn_gather_idx = model_input->GetEffectiveNextNGatherIdxTensor();
    if (nextn_gather_idx == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "EAGLE3 draft forward requires a nextn gather index tensor.");
    }
    // Only disable the event after the checks above, so a failing call still records ForwardingLayers.
    forwarding_context.SetIsForwardingLayers(false);  // Don't record ForwardingLayers event
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
    STATUS_CHECK_RETURN(
        eagle3_draft_->Forward(residual_buffer, *nextn_gather_idx, is_multi_token_forward, forwarding_context));
    return Status();
  }

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
  STATUS_CHECK_RETURN(qwen3moe_.Forward(residual_buffer, forwarding_context));

  return Status();
}

}  // namespace ksana_llm
