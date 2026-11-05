/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen/qwen_model.h"

#include <memory>
#include <string>
#include <vector>

#include "models/eagle3/eagle3_draft_config.h"

namespace ksana_llm {

Status Qwen::GetModelRunConfig(ModelRunConfig& model_run_config) {
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.layernorm_position = LayerNormPosition::PRE_NORM;
  return Status();
}

Status Qwen::CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) {
  bool is_neox = true;
  bool add_qkv_bias = model_creation_config.attn_config.layer_info.base_cfg->enable_add_qkv_bias;
  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; layer_idx++) {
    decoder_layers_[layer_idx] =
        std::make_shared<SimpleDecoderLayer>(layer_idx, is_neox, add_qkv_bias, creation_context, model_creation_config);
  }
  if (Singleton<Environment>::GetInstance()->GetBaseModelConfig()->num_deepstack_layers > 0) {
    deepstack_add_ = std::make_shared<Add>(creation_context);
  }
  return Status();
}

Status Qwen::InjectDeepstack(std::vector<Tensor>& residual_buffer, const ModelInput::DeepstackData& deepstack,
                             int layer_idx) {
  auto it = deepstack.layer_to_deepstack_idx.find(layer_idx);
  if (it == deepstack.layer_to_deepstack_idx.end()) return Status();

  const Tensor& layer_embed = deepstack.layer_embeds[it->second];
  size_t hidden_size = layer_embed.shape[1];

  for (const auto& seg : deepstack.segments) {
    Tensor residual_view = residual_buffer[0].GetView({static_cast<size_t>(seg.length), hidden_size},
                                                      static_cast<size_t>(seg.batch_pos) * hidden_size);
    Tensor embed_view = layer_embed.GetView({static_cast<size_t>(seg.length), hidden_size},
                                            static_cast<size_t>(seg.embed_offset) * hidden_size);
    std::vector<Tensor> output = {residual_view};
    STATUS_CHECK_RETURN(deepstack_add_->Forward(residual_view, embed_view, output));
  }
  return Status();
}

Status Qwen::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) {
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  auto& deepstack = forwarding_context.GetModelInput()->deepstack_data;
  const int lower_layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
  const int upper_layer_idx = forwarding_context.GetPipelineConfig().upper_layer_idx;

  for (int layer_idx = lower_layer_idx; layer_idx <= upper_layer_idx; ++layer_idx) {
    // EAGLE3 aux id k is captured at the end of layer k - 1 and must see a complete output, so pull the
    // deferred residual add into that layer and tell layer k it was already applied.
    const int aux_slot = eagle3_draft_ ? eagle3_draft_->GetAuxSlot(layer_idx + 1) : -1;
    const bool previous_layer_was_aux = eagle3_draft_ && eagle3_draft_->GetAuxSlot(layer_idx) >= 0;
    STATUS_CHECK_RETURN(decoder_layers_[layer_idx]->Forward(
        residual_buffer, is_multi_token_forward, forwarding_context,
        /* before_attn_override */ layer_idx != lower_layer_idx && !previous_layer_was_aux,
        /* after_mlp_override */ layer_idx == upper_layer_idx || aux_slot >= 0));

    if (is_multi_token_forward && deepstack.active) {
      STATUS_CHECK_RETURN(InjectDeepstack(residual_buffer, deepstack, layer_idx));
    }

    // Capture after the DeepStack injection: the target's decoder output for this layer already contains
    // the visual deepstack add, and that complete output is what the draft's FC consumes.
    if (aux_slot >= 0) {
      STATUS_CHECK_RETURN(eagle3_draft_->CaptureAuxHidden(aux_slot, residual_buffer));
    }
  }

  return Status();
}

/* **************************************
 * QwenModel
 */
QwenModel::QwenModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                     std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context) {
  ModelRunConfig model_run_config;
  qwen_.GetModelRunConfig(model_run_config);
  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
}

Status QwenModel::CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) {
  STATUS_CHECK_RETURN(qwen_.CreateLayers(creation_context, model_creation_config));
  // Same gate as the weight loader: a draft config is bound only when a draft checkpoint was discovered,
  // so `step_num > 0` alone is not enough to create the runtime the draft weights were loaded for.
  if (IsEagle3Active(creation_context.base_cfg->eagle3, creation_context.runtime_config.eagle3_step_num)) {
    eagle3_draft_ = std::make_unique<Eagle3DraftRuntime>();
    Eagle3DraftHead draft_head;
    STATUS_CHECK_RETURN(eagle3_draft_->Init(creation_context, model_creation_config,
                                            model_buffers_.compress_cos_sin_cache_tensor_, draft_head));
    nextn_shared_head_norm_ = std::move(draft_head.norm);
    nextn_lm_head_ = std::move(draft_head.lm_head);
    qwen_.SetEagle3Draft(eagle3_draft_.get());
  }
  return Status();
}

Status QwenModel::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
  std::shared_ptr<ModelInput>& model_input = forwarding_context.GetModelInput();
  const bool is_multi_token_forward = model_input->multi_token_request_num > 0;
  if (run_mode == RunMode::kNextN) {
    // Qwen has no target-side NextN/MTP layers (num_nextn_predict_layers stays 0), so kNextN is only
    // reachable through an EAGLE3 draft. Fail loudly instead of returning an unwritten hidden state.
    if (!eagle3_draft_) {
      return Status(RET_INVALID_ARGUMENT,
                    "Qwen kNextN forward requires an EAGLE3 draft runtime (eagle3_step_num > 0).");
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
  STATUS_CHECK_RETURN(qwen_.Forward(residual_buffer, forwarding_context));

  return Status();
}

}  // namespace ksana_llm
