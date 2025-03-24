/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/layers_pt/flash_mla_attention.h"
#include "ksana_llm/layers/flash_mla_attention_layer.h"
#include "ksana_llm/utils/singleton.h"

namespace ksana_llm {

template <typename T>
FlashMlaAttention<T>::FlashMlaAttention(bool is_neox, const LayerCreationContext<T>& creation_context,
                                        const AttentionCreationConfig& attn_config)
    : context_(creation_context.context), rank_(creation_context.rank) {
  uint32_t qk_rope_head_dim = attn_config.model_config.mla_config.qk_rope_head_dim;
  uint32_t qk_nope_head_dim = attn_config.model_config.mla_config.qk_nope_head_dim;
  uint32_t q_lora_rank = attn_config.model_config.mla_config.q_lora_rank;
  uint32_t kv_lora_rank = attn_config.model_config.mla_config.kv_lora_rank;
  uint32_t v_head_dim = attn_config.model_config.mla_config.v_head_dim;

  int layer_idx = attn_config.idx + creation_context.pipeline_config.lower_layer_idx;
  flash_mla_attention_layer_ =
      CreateAttentionLayer<T, FlashMlaAttentionLayer>(attn_config.data_type);
  // NOTE(karlluo): acsends's image g++ is 9.4.0, it do not support convert
  // from ‘<brace-enclosed initializer list>’ to ‘std::vector<std::any>’ so
  // we use push back to make it work.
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
  attention_param.push_back(attn_config.model_config.k_scales[layer_idx]);
  attention_param.push_back(attn_config.model_config.v_scales[layer_idx]);
  attention_param.push_back(attn_config.rotary_embedding);
  attention_param.push_back(attn_config.rope_theta);
  // new add for mla
  attention_param.push_back(qk_rope_head_dim);
  attention_param.push_back(qk_nope_head_dim);
  attention_param.push_back(q_lora_rank);
  attention_param.push_back(kv_lora_rank);
  attention_param.push_back(v_head_dim);
  // end new add for mla
  attention_param.push_back(is_neox);
  attention_param.push_back(attn_config.position_encoding);
  attention_param.push_back(attn_config.cos_sin_cache_ptr);
  attention_param.push_back(attn_config.model_config.rope_scaling_factor_config);
  attention_param.push_back(attn_config.max_batch_size);
  std::vector<std::any> flash_attention_param = attention_param;
  // NOTE(karlluo): bool for
  // is_multi_token_forward
  flash_attention_param.push_back(true);
  flash_attention_param.push_back(attn_config.model_input->mrotary_section_tensor.template GetPtr<const int>());

  flash_mla_attention_layer_->Init(flash_attention_param, context_, rank_);

  flash_mla_attention_layer_->SetWorkSpaceBuffer(creation_context.matmul_layer_factory->GetWorkspaceBuffer());

  kv_b_nope_proj_weight_ = creation_context.base_weight->GetModelWeights(
      fmt::format("model.layers.{}.self_attn.kv_b_nope_proj.weight", layer_idx));
  v_head_proj_weight_ = creation_context.base_weight->GetModelWeights(
      fmt::format("model.layers.{}.self_attn.v_head_proj.weight", layer_idx));
  attn_o_proj_weight_ =
      creation_context.base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.o_proj.weight", layer_idx));
}

template <typename T>
Status FlashMlaAttention<T>::Forward(std::vector<Tensor>& hidden_buffer_0_, std::shared_ptr<ModelInput>& model_input_,
                                     std::vector<Tensor>& hidden_buffer_1_, const AttentionForwardContext& attn_ctx_,
                                     Tensor prefill_q_buffer_, Tensor q_rope_buffer_, Tensor kv_buffer_,
                                     Tensor k_rope_buffer_, Tensor prefix_q_buffer_, Tensor prefix_k_buffer_,
                                     Tensor prefix_v_buffer_, Tensor prefix_o_buffer_, Tensor prefix_kv_buffer_,
                                     Tensor prefix_k_up_buffer_, Tensor prefix_v_up_buffer_) {
  Tensor query_layernorm_weight, key_layernorm_weight;  // qk_norm not supported, use dummy tensor
  STATUS_CHECK_RETURN(flash_mla_attention_layer_->Forward({hidden_buffer_0_[0],
                                                           model_input_->input_offset_uint64_tensor,
                                                           model_input_->kv_list,
                                                           model_input_->input_prefix_uint64_tensor,
                                                           model_input_->kv_cache_offset_tensor,
                                                           model_input_->rotary_embedding_pos,
                                                           model_input_->rotary_embedding_mask,
                                                           model_input_->flexible_rotary_embedding_pos,
                                                           model_input_->flexible_rotary_embedding_mask,
                                                           model_input_->dst_flexible_kv_cache_tensor,
                                                           model_input_->src_flexible_kv_cache_tensor,
                                                           model_input_->dst_flexible_token_idx_tensor,
                                                           model_input_->src_flexible_token_idx_tensor,
                                                           model_input_->flexible_offset_uint64_tensor,
                                                           attn_ctx_.forward_shape,
                                                           query_layernorm_weight, /* for use_qk_norm */
                                                           key_layernorm_weight,   /* for use_qk_norm */
                                                           attn_ctx_.flag_tensor
#ifdef ENABLE_FLASH_ATTN_WITH_CACHE
                                                           ,
                                                           model_input_->layer_kv_cache_ptr_tensor,
                                                           model_input_->multi_token_request_block_table,
                                                           model_input_->input_without_prefix_uint64_tensor
#endif
                                                           ,
                                                           prefill_q_buffer_,
                                                           q_rope_buffer_,
                                                           kv_buffer_,
                                                           k_rope_buffer_,
                                                           kv_b_nope_proj_weight_,
                                                           v_head_proj_weight_,
                                                           attn_o_proj_weight_,
                                                           prefix_q_buffer_,
                                                           prefix_k_buffer_,
                                                           prefix_v_buffer_,
                                                           prefix_o_buffer_,
                                                           prefix_kv_buffer_,
                                                           prefix_k_up_buffer_,
                                                           prefix_v_up_buffer_},
                                                          hidden_buffer_1_));
  return Status();
}

template class FlashMlaAttention<float>;
template class FlashMlaAttention<float16>;
#ifdef ENABLE_BFLOAT16
template class FlashMlaAttention<bfloat16>;
#endif

}  // namespace ksana_llm
