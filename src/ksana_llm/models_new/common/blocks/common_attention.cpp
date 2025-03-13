/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models_new/common/blocks/common_attention.h"

namespace ksana_llm {

template <typename T>
CommonAttention<T>::CommonAttention(int layer_idx, bool qkv_add_bais, bool is_neox,
                                    LayerCreationContext<T>& creation_context,
                                    ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx), add_qkv_bais_(qkv_add_bais) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  attn_qkv_projs_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.query_key_value.weight", creation_context);
  attn_o_projs_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.o_proj.weight", creation_context);

  if (add_qkv_bais_) {
    qkv_bais_ = creation_context.base_weight->GetModelWeights(layer_prefix + ".self_attn.query_key_value.bias");
  }
  adds_ = std::make_shared<Add<T>>(creation_context);
  silu_muls_ = std::make_shared<SiluMul<T>>(creation_context);

  model_creation_config.attn_config.idx = layer_idx - creation_context.pipeline_config.lower_layer_idx;
  flash_attentions_ = std::make_shared<FlashAttention<T>>(is_neox, creation_context, model_creation_config.attn_config);
  paged_attentions_ = std::make_shared<PagedAttention<T>>(is_neox, creation_context, model_creation_config.attn_config);

#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layer_ = std::make_shared<SetTorchStreamLayer<T>>();
  set_torch_stream_layer_->Init({}, creation_context.context, creation_context.rank);
#endif
}

template <typename T>
Status CommonAttention<T>::Forward(const std::vector<Tensor>& attention_input, const bool is_multi_token_forward,
                                   ForwardingContext<T>& forwarding_context_) {
// #ifdef ENABLE_VLLM_FLASH_ATTN_2
//   std::vector<Tensor> empty_tensors;
//   set_torch_stream_layer_->Forward(empty_tensors, empty_tensors);
// #endif
  // Attn proj MatMul
  STATUS_CHECK_RETURN(attn_qkv_projs_->Forward(attention_input, forwarding_context_.f_buffers_.hidden_buffer_1_));

  if (add_qkv_bais_) {
    STATUS_CHECK_RETURN(adds_->Forward(forwarding_context_.f_buffers_.hidden_buffer_1_[0], qkv_bais_,
                                       forwarding_context_.f_buffers_.hidden_buffer_1_));
  }

  std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);

  // MMHA Flash/Paged Attention
  if (!forwarding_context_.model_input_->is_cudagraph_capture_request && layer_idx_ == 0) {
    // only need sync in the first layer
    StreamWaitEvent(forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_],
                    forwarding_context_.model_input_->kvcache_offset_event);
    StreamWaitEvent(forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_],
                    forwarding_context_.model_input_->rotary_embedding_event);
  }
  if (forwarding_context_.model_input_->multi_token_request_num) {
    FlashAttentionForward(forwarding_context_);
    if (forwarding_context_.model_input_->single_token_request_num) {
      std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);
    }
  }

  if (forwarding_context_.model_input_->single_token_request_num) {
    PagedAttentionForward(forwarding_context_);
  }

  // Attn o_proj MatMul
  CommonAttnOut(forwarding_context_);

// #ifdef ENABLE_VLLM_FLASH_ATTN_2
//   set_torch_stream_layer_->Clear();
// #endif
  return Status();
}

template <typename T>
Status CommonAttention<T>::FlashAttentionForward(ForwardingContext<T>& forwarding_context_) {
  return flash_attentions_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_, forwarding_context_.model_input_,
                                    forwarding_context_.f_buffers_.hidden_buffer_1_,
                                    forwarding_context_.f_buffers_.shared_buffer_, forwarding_context_.attn_ctx_);
}

template <typename T>
Status CommonAttention<T>::PagedAttentionForward(ForwardingContext<T>& forwarding_context_) {
  return paged_attentions_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_, forwarding_context_.model_input_,
                                    forwarding_context_.f_buffers_.hidden_buffer_1_,
                                    forwarding_context_.f_buffers_.paged_buffer_,
                                    forwarding_context_.attn_ctx_);
}

template <typename T>
Status CommonAttention<T>::CommonAttnOut(ForwardingContext<T>& forwarding_context_) {
  if (forwarding_context_.model_communicator_) {
    // Put output to `forwarding_context_.f_buffers_.reduce_buffer_` to ensure that the input for custom reduce sum is
    // always in `forwarding_context_.f_buffers_.reduce_buffer_`.

    STATUS_CHECK_RETURN(attn_o_projs_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_,
                                               forwarding_context_.f_buffers_.reduce_buffer_));

  } else {
    STATUS_CHECK_RETURN(attn_o_projs_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_,
                                               forwarding_context_.f_buffers_.hidden_buffer_1_));
    std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);
  }
  return Status();
}

template class CommonAttention<float>;
template class CommonAttention<float16>;
#ifdef ENABLE_BFLOAT16
template class CommonAttention<bfloat16>;
#endif

}  // namespace ksana_llm
