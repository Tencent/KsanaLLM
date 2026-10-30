/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/common_attention.h"

namespace ksana_llm {

CommonAttention::CommonAttention(int layer_idx, bool is_neox, bool use_qk_norm, LayerCreationContext& creation_context,
                                 ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  attn_o_projs_ = std::make_shared<Linear>(layer_prefix + ".self_attn.o_proj.weight", creation_context,
                                           model_creation_config.attn_config.layer_info.quant_backend);

  if (use_qk_norm || model_creation_config.attn_config.layer_info.base_cfg->enable_qk_pre_norm_before_rotary_pos) {
    query_layernorm_weight_ =
        creation_context.base_weight->GetModelWeights(layer_prefix + ".self_attn.query_layernorm.weight");
    key_layernorm_weight_ =
        creation_context.base_weight->GetModelWeights(layer_prefix + ".self_attn.key_layernorm.weight");
  }

  model_creation_config.attn_config.idx = layer_idx - creation_context.pipeline_config.lower_layer_idx;
  if (layer_idx >= static_cast<int>(model_creation_config.attn_config.layer_info.base_cfg->num_layer)) {
    model_creation_config.attn_config.idx = creation_context.pipeline_config.upper_layer_idx -
                                            creation_context.pipeline_config.lower_layer_idx + layer_idx -
                                            model_creation_config.attn_config.layer_info.base_cfg->num_layer + 1;
  }
  flash_attentions_ = std::make_shared<FlashAttention>(is_neox, creation_context, model_creation_config.attn_config);
  paged_attentions_ = std::make_shared<PagedAttention>(is_neox, creation_context, model_creation_config.attn_config);

  // Fused output gate (out = attn_out * sigmoid(gate)) used only when a caller supplies an attn gate.
  attn_output_gate_ = std::make_unique<MlaOutputGateLayer>();
  attn_output_gate_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
  // Batch-shared prefix gather (full <-> shared), only when batch shared is active.
  gather_first_dim_layer_ = std::make_unique<GatherFirstDimLayer>();
  gather_first_dim_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
}

Status CommonAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                std::vector<Tensor>& reduce_buffer_tensors, const bool is_multi_token_forward,
                                ForwardingContext& forwarding_context, std::vector<Tensor>* attn_gate) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  auto& shared_buffer_tensors = reduce_buffer_tensors;
  auto& paged_buffer_tensors = reduce_buffer_tensors;

  // Restore the batch shared prefix before attention
  if (forwarding_context.GetModelInput()->IsBatchSharedActive()) {
    STATUS_CHECK_RETURN(gather_first_dim_layer_->Forward(
        &hidden_buffer_tensors_0[0], &forwarding_context.GetModelInput()->full_idx_from_shared_tensor,
        &hidden_buffer_tensors_1[0]));
    std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  }

  // MMHA Flash/Paged Attention
  if (layer_idx_ == 0 && !forwarding_context.IsGraphCapturing()) {
    // only need sync in the first layer; skip during graph capture (cross-stream events break capture)
    const auto& model_input = forwarding_context.GetModelInput();
    if (model_input->wait_kvcache_offset_event_) {
      StreamWaitEvent(forwarding_context.GetContext()->device->GetPrimaryComputeStream(),
                      model_input->kvcache_offset_event);
    }
    StreamWaitEvent(forwarding_context.GetContext()->device->GetPrimaryComputeStream(),
                    model_input->rotary_embedding_event);
    if (model_input->h2d_atb_wait_h2d_stream_) {
      StreamWaitEvent(forwarding_context.GetContext()->device->GetPrimaryComputeStream(),
                      model_input->h2d_atb_event);
    }
  }
  if (forwarding_context.GetModelInput()->multi_token_request_num) {
    flash_attentions_->Forward(hidden_buffer_tensors_0, forwarding_context.GetModelInput(), hidden_buffer_tensors_1,
                               shared_buffer_tensors, forwarding_context.GetAttentionForwardContext(),
                               query_layernorm_weight_, key_layernorm_weight_);
    if (forwarding_context.GetModelInput()->single_token_request_num) {
      std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
    }
  }

  if (forwarding_context.GetModelInput()->single_token_request_num) {
    CREATE_BUFFER_SCOPE(kv_cache_buffer_tensors, forwarding_context.GetForwardingBuffers()->kv_cache_buffer);
    paged_attentions_->Forward(hidden_buffer_tensors_0, forwarding_context.GetModelInput(), hidden_buffer_tensors_1,
                               paged_buffer_tensors, kv_cache_buffer_tensors[0],
                               forwarding_context.GetAttentionForwardContext(), query_layernorm_weight_,
                               key_layernorm_weight_);
  }

  // attn_output_gate: out = attn_out * sigmoid(gate), fused in MlaOutputGateLayer
  // (gate is the raw g_proj output; sigmoid happens inside the kernel).
  // Ref: HF transformers Qwen3NextAttention. Skipped when attn_gate==nullptr.
  //
  // NOTE(batch shared): the gate is produced by MultiHeadAttention from the **pre-qkv** hidden,
  // i.e. in DEDUP layout, while `hidden_buffer_tensors_0[0]` is in FULL layout here (restored
  // above for the attention kernel). Applying the gate at this point would trip
  // MlaOutputGateLayer's `x->shape == gate->shape` check. The multiply is elementwise per row,
  // so it commutes with the row-gather below — apply it AFTER the dedup gather instead, where
  // both sides are dedup. Order is otherwise unchanged (o_proj still consumes the gated result).
  const bool batch_shared = forwarding_context.GetModelInput()->IsBatchSharedActive();

  // Remove the batch shared prefix after attention.
  if (batch_shared) {
    STATUS_CHECK_RETURN(gather_first_dim_layer_->Forward(
        &hidden_buffer_tensors_0[0], &forwarding_context.GetModelInput()->shared_idx_from_full_tensor,
        &hidden_buffer_tensors_1[0]));
    std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  }

  if (attn_gate != nullptr) {
    STATUS_CHECK_RETURN(
        attn_output_gate_->Forward(&hidden_buffer_tensors_0[0], &(*attn_gate)[0], &hidden_buffer_tensors_0[0]));
  }

  // Attn o_proj MatMul
  if (forwarding_context.GetModelCommunicator()) {
    // Put output to `reduce_buffer_tensors` to ensure that the input for custom reduce sum is
    // always in `reduce_buffer_tensors`.
    STATUS_CHECK_RETURN(attn_o_projs_->Forward(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0]));
  } else {
    STATUS_CHECK_RETURN(attn_o_projs_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));
    std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  }

  return Status();
}

}  // namespace ksana_llm
