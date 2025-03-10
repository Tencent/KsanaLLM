/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/layers_pt/paged_attention.h"
#include "ksana_llm/layers/paged_attention_layer.h"

namespace ksana_llm {

template <typename T>
PagedAttention<T>::PagedAttention(bool is_neox, const LayerCreationContext<T>& creation_context,
                                  const AttentionCreationConfig& attn_config)
    : is_cudagraph_enabled_(attn_config.is_cudagraph_enabled) {
  paged_attention_layer_ = CreateAttentionLayer<T, PagedAttentionLayer>(attn_config.data_type);
  std::vector<std::any> attention_param;
  attention_param.push_back(attn_config.model_config.layernorm_eps);  // for q k layernorm
  attention_param.push_back(attn_config.model_config.use_qk_norm);
  attention_param.push_back(attn_config.idx);
  attention_param.push_back(attn_config.layer_num_on_node);
  attention_param.push_back(attn_config.max_position_embeddings);
  attention_param.push_back(attn_config.head_num_per_tp);
  attention_param.push_back(attn_config.num_kv_heads_per_tp);
  attention_param.push_back(attn_config.size_per_head);
  attention_param.push_back(attn_config.stride_size);
  attention_param.push_back(attn_config.tensor_para_size);
  attention_param.push_back(attn_config.data_type);
  attention_param.push_back(
      attn_config.model_config.k_scales[attn_config.idx + creation_context.pipeline_config.lower_layer_idx]);
  attention_param.push_back(
      attn_config.model_config.v_scales[attn_config.idx + creation_context.pipeline_config.lower_layer_idx]);
  attention_param.push_back(attn_config.rotary_embedding);
  attention_param.push_back(attn_config.rope_theta);
  attention_param.push_back(attn_config.qk_rope_head_dim);
  attention_param.push_back(attn_config.qk_nope_head_dim);
  attention_param.push_back(attn_config.q_lora_rank);
  attention_param.push_back(attn_config.kv_lora_rank);
  attention_param.push_back(attn_config.v_head_dim);
  attention_param.push_back(is_neox);
  attention_param.push_back(attn_config.position_encoding);
  attention_param.push_back(attn_config.cos_sin_cache_ptr);
  attention_param.push_back(attn_config.model_config.rope_scaling_factor_config);
  attention_param.push_back(attn_config.max_batch_size);
  std::vector<std::any> paged_attention_param = attention_param;
  // NOTE(karlluo): bool for is_multi_token_forward

  paged_attention_param.push_back(false);
  paged_attention_layer_->Init(paged_attention_param, creation_context.context, creation_context.rank);
}

template <typename T>
PagedAttention<T>::~PagedAttention() {}

template <typename T>
Status PagedAttention<T>::Forward(std::vector<Tensor>& hidden_buffer_0_, std::shared_ptr<ModelInput>& model_input_,
                                  std::vector<Tensor>& hidden_buffer_1_, std::vector<Tensor>& paged_buffer_,
                                  std::vector<Tensor>& cuda_graph_input_,
                                  const AttentionForwardContext& forward_context) {
#ifdef ENABLE_CUDA
  if (is_cudagraph_enabled_ && model_input_->is_cudagraph_batchsize_matched) {
    STATUS_CHECK_RETURN(paged_attention_layer_->Forward(
        {
            hidden_buffer_0_[0], model_input_->input_length_int32_tensor, model_input_->kv_list,
            model_input_->kv_cache_offset_tensor, model_input_->rotary_embedding_pos,
            model_input_->rotary_embedding_mask, model_input_->kv_cache_buffer, forward_context.forward_shape,
            paged_buffer_[0],                       /* workspace */
            forward_context.query_layernorm_weight, /* for use_qk_norm */
            forward_context.key_layernorm_weight,   /* for use_qk_norm */
        },
        cuda_graph_input_));
  } else {
    STATUS_CHECK_RETURN(paged_attention_layer_->Forward(
        {hidden_buffer_0_[0], model_input_->input_length_int32_tensor, model_input_->kv_list,
         model_input_->kv_cache_offset_tensor, model_input_->rotary_embedding_pos, model_input_->rotary_embedding_mask,
         model_input_->kv_cache_buffer, forward_context.forward_shape, paged_buffer_[0], /* workspace */
         forward_context.query_layernorm_weight,                                         /* for use_qk_norm */
         forward_context.key_layernorm_weight                                            /* for use_qk_norm */
#  ifdef ENABLE_FLASH_ATTN_WITH_CACHE
         ,
         model_input_->layer_kv_cache_ptr_tensor, model_input_->single_token_request_block_table
#  endif
        },
        hidden_buffer_1_));
    std::swap(hidden_buffer_1_, hidden_buffer_0_);
  }
#elif defined(ENABLE_ACL)
  // inference on NPU with ATB
  STATUS_CHECK_RETURN(paged_attention_layer_->Forward(
      {hidden_buffer_0_[0], model_input_->rotary_embedding_pos, model_input_->layers_slot_mapping,
       model_input_->layers_block_table, model_input_->k_cache_blocks_base, model_input_->v_cache_blocks_base,
       model_input_->seq_len_host, forward_context.forward_shape, model_input_->atb_attention_attr},
      hidden_buffer_1_));
  std::swap(hidden_buffer_1_, hidden_buffer_0_);
#endif
  return Status();
}

template class PagedAttention<float>;
template class PagedAttention<float16>;
#ifdef ENABLE_BFLOAT16
template class PagedAttention<bfloat16>;
#endif

}  // namespace ksana_llm
