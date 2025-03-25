/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/modules/basic/paged_mla_attention.h"
#include "ksana_llm/layers/paged_mla_attention_layer.h"

namespace ksana_llm {

template <typename T>
PagedMlaAttention<T>::PagedMlaAttention(bool is_neox, bool enable_compressed_kv,
                                        const LayerCreationContext<T>& creation_context,
                                        const AttentionCreationConfig& attn_config) {
  uint32_t qk_rope_head_dim = attn_config.model_config.mla_config.qk_rope_head_dim;
  uint32_t qk_nope_head_dim = attn_config.model_config.mla_config.qk_nope_head_dim;
  uint32_t q_lora_rank = attn_config.model_config.mla_config.q_lora_rank;
  uint32_t kv_lora_rank = attn_config.model_config.mla_config.kv_lora_rank;
  uint32_t v_head_dim = attn_config.model_config.mla_config.v_head_dim;

  int layer_idx = attn_config.idx + creation_context.pipeline_config.lower_layer_idx;

  paged_mla_attention_layer_ = CreateAttentionLayer<T, PagedMlaAttentionLayer>(GetBlockManager()->GetDtype());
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
  std::vector<std::any> paged_attention_param = attention_param;

  paged_attention_param.push_back(false);
  paged_mla_attention_layer_->Init(paged_attention_param, creation_context.context, creation_context.rank);
  paged_mla_attention_layer_->SetWorkSpaceBuffer(creation_context.matmul_layer_factory->GetWorkspaceBuffer());

  kv_b_nope_proj_weight_ = creation_context.base_weight->GetModelWeights(
      fmt::format("model.layers.{}.self_attn.kv_b_nope_proj.weight", layer_idx));
  v_head_proj_weight_ = creation_context.base_weight->GetModelWeights(
      fmt::format("model.layers.{}.self_attn.v_head_proj.weight", layer_idx));
  attn_o_proj_weight_ =
      creation_context.base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.o_proj.weight", layer_idx));

  if (enable_compressed_kv) {
    attn_w_q_uk_weight_ = creation_context.base_weight->GetModelWeights(
        fmt::format("model.layers.{}.self_attn.w_q_uk.weight", layer_idx));
    attn_w_uv_o_weight_ = creation_context.base_weight->GetModelWeights(
        fmt::format("model.layers.{}.self_attn.w_uv_o.weight", layer_idx));
  }
}

template <typename T>
Status PagedMlaAttention<T>::Forward(std::vector<Tensor>& hidden_buffer_0_, std::shared_ptr<ModelInput>& model_input_,
                                     std::vector<Tensor>& hidden_buffer_1_, const AttentionForwardContext& attn_ctx_,
                                     Tensor paged_buffer_, Tensor decode_q_buffer_, Tensor q_rope_buffer_,
                                     Tensor kv_buffer_, Tensor k_rope_buffer_) {
  Tensor query_layernorm_weight, key_layernorm_weight;  // qk_norm not supported, use dummy tensor
  STATUS_CHECK_RETURN(paged_mla_attention_layer_->Forward({hidden_buffer_0_[0],
                                                           model_input_->input_length_int32_tensor,
                                                           model_input_->kv_list,
                                                           model_input_->kv_cache_offset_tensor,
                                                           model_input_->rotary_embedding_pos,
                                                           model_input_->rotary_embedding_mask,
                                                           model_input_->kv_cache_buffer,
                                                           attn_ctx_.forward_shape,
                                                           paged_buffer_,          /* workspace */
                                                           query_layernorm_weight, /* for use_qk_norm */
                                                           key_layernorm_weight    /* for use_qk_norm */
#ifdef ENABLE_FLASH_ATTN_WITH_CACHE
                                                           ,
                                                           model_input_->layer_kv_cache_ptr_tensor,
                                                           model_input_->single_token_request_block_table
#endif
                                                           ,
                                                           decode_q_buffer_,
                                                           q_rope_buffer_,
                                                           kv_buffer_,
                                                           k_rope_buffer_,
                                                           kv_b_nope_proj_weight_,
                                                           v_head_proj_weight_,
                                                           attn_o_proj_weight_,
                                                           attn_w_q_uk_weight_,
                                                           attn_w_uv_o_weight_,
                                                           model_input_->tile_scheduler_metadata_tensor,
                                                           model_input_->num_splits_tensor},
                                                          hidden_buffer_1_));
  return Status();
}

template class PagedMlaAttention<float>;
template class PagedMlaAttention<float16>;
#ifdef ENABLE_BFLOAT16
template class PagedMlaAttention<bfloat16>;
#endif

}  // namespace ksana_llm
