/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/modules/attention/common_attention.h"

namespace ksana_llm {

template <typename T>
CommonAttention<T>::CommonAttention(int layer_idx, bool is_neox, bool use_qk_norm,
                                    LayerCreationContext<T>& creation_context,
                                    ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  attn_o_projs_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.o_proj.weight", creation_context,
                                              model_creation_config.attn_config.model_config.quant_config.backend);

  if (use_qk_norm) {
    query_layernorm_weight_ =
        creation_context.base_weight->GetModelWeights(layer_prefix + ".self_attn.query_layernorm.weight");
    key_layernorm_weight_ =
        creation_context.base_weight->GetModelWeights(layer_prefix + ".self_attn.key_layernorm.weight");
  }

  model_creation_config.attn_config.idx = layer_idx - creation_context.pipeline_config.lower_layer_idx;
  if (layer_idx >= model_creation_config.attn_config.model_config.num_layer) {
    model_creation_config.attn_config.idx = creation_context.pipeline_config.upper_layer_idx -
                                            creation_context.pipeline_config.lower_layer_idx + layer_idx -
                                            model_creation_config.attn_config.model_config.num_layer + 1;
  }
  flash_attentions_ = std::make_shared<FlashAttention<T>>(is_neox, creation_context, model_creation_config.attn_config);
  paged_attentions_ = std::make_shared<PagedAttention<T>>(is_neox, creation_context, model_creation_config.attn_config);
}

template <typename T>
Status CommonAttention<T>::Forward(std::vector<Tensor>& hidden_buffer_0_, std::vector<Tensor>& reduce_buffer_,
                                   const bool is_multi_token_forward, ForwardingContext<T>& forwarding_context_) {
  CREATE_BUFFER_SCOPE(hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_1_);
  auto& shared_buffer_ = reduce_buffer_;
  auto& paged_buffer_ = reduce_buffer_;

  // MMHA Flash/Paged Attention
  if (!forwarding_context_.model_input_->is_cudagraph_capture_request && layer_idx_ == 0) {
    // only need sync in the first layer
    StreamWaitEvent(forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_],
                    forwarding_context_.model_input_->kvcache_offset_event);
    StreamWaitEvent(forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_],
                    forwarding_context_.model_input_->rotary_embedding_event);
  }
  if (forwarding_context_.model_input_->multi_token_request_num) {
    flash_attentions_->Forward(hidden_buffer_0_, forwarding_context_.model_input_, hidden_buffer_1_, shared_buffer_,
                               forwarding_context_.attn_ctx_, query_layernorm_weight_, key_layernorm_weight_);
    if (forwarding_context_.model_input_->single_token_request_num) {
      std::swap(hidden_buffer_1_, hidden_buffer_0_);
    }
  }

  if (forwarding_context_.model_input_->single_token_request_num) {
    paged_attentions_->Forward(hidden_buffer_0_, forwarding_context_.model_input_, hidden_buffer_1_, paged_buffer_,
                               forwarding_context_.attn_ctx_, query_layernorm_weight_, key_layernorm_weight_);
  }

  // Attn o_proj MatMul
  if (forwarding_context_.model_communicator_) {
    // Put output to `reduce_buffer_` to ensure that the input for custom reduce sum is
    // always in `reduce_buffer_`.
    STATUS_CHECK_RETURN(attn_o_projs_->Forward(hidden_buffer_0_, reduce_buffer_));
  } else {
    STATUS_CHECK_RETURN(attn_o_projs_->Forward(hidden_buffer_0_, hidden_buffer_1_));
    std::swap(hidden_buffer_1_, hidden_buffer_0_);
  }

  return Status();
}

template class CommonAttention<float>;
template class CommonAttention<float16>;
#ifdef ENABLE_BFLOAT16
template class CommonAttention<bfloat16>;
#endif

}  // namespace ksana_llm
