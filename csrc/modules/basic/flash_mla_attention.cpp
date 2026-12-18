/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/flash_mla_attention.h"

#ifdef ENABLE_KUNLUN
#  include "cache_manager/cache_layout/glm5_int8_kv.h"
#endif
#include "layers/flash_mla_attention_layer.h"
#include "layers/flash_sparse_mla_attention_layer.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"

namespace ksana_llm {

FlashMlaAttention::FlashMlaAttention(const size_t layer_idx, bool is_neox, const LayerCreationContext& creation_context,
                                     const AttentionCreationConfig& attn_config) {
  flash_mla_attention_layer_ = std::make_shared<FlashMlaAttentionLayer>();
  KLLM_CHECK_WITH_INFO(attn_config.layer_info.mla != nullptr, "FlashMlaAttention requires a non-null mla config");
  if (attn_config.layer_info.dsa != nullptr) {
    flash_sparse_mla_attention_layer_ = std::make_shared<FlashSparseMlaAttentionLayer>();
  }

  uint32_t qk_rope_head_dim = attn_config.layer_info.mla->qk_rope_head_dim;
  uint32_t qk_nope_head_dim = attn_config.layer_info.mla->qk_nope_head_dim;
  uint32_t q_lora_rank = attn_config.layer_info.mla->q_lora_rank;
  uint32_t kv_lora_rank = attn_config.layer_info.mla->kv_lora_rank;
  uint32_t v_head_dim = attn_config.layer_info.mla->v_head_dim;

  // NOTE(karlluo): acsends's image g++ is 9.4.0, it do not support convert
  // from '<brace-enclosed initializer list>' to 'std::vector<std::any>' so
  // we use push back to make it work.
  std::vector<std::any> attention_param;
  attention_param.push_back(attn_config.layer_info.quant_method);             // for quant method
  attention_param.push_back(attn_config.layer_info.base_cfg->layernorm_eps);  // for q k layernorm
  attention_param.push_back(attn_config.layer_info.base_cfg->use_qk_norm);
  attention_param.push_back(attn_config.idx);
  attention_param.push_back(attn_config.layer_info.layer_num_on_node);
  attention_param.push_back(attn_config.layer_info.base_cfg->max_position_embeddings);
  attention_param.push_back(attn_config.layer_info.head_num_per_tp);
  attention_param.push_back(attn_config.layer_info.num_kv_heads_per_tp);
  attention_param.push_back(attn_config.layer_info.base_cfg->size_per_head);
  attention_param.push_back(attn_config.layer_info.stride_size);
  attention_param.push_back(attn_config.layer_info.tensor_para_size);
  attention_param.push_back(attn_config.layer_info.kv_cache_dtype);
  attention_param.push_back(attn_config.layer_info.k_scales_ptr[layer_idx]);
  attention_param.push_back(attn_config.layer_info.v_scales_ptr[layer_idx]);
  attention_param.push_back(attn_config.layer_info.base_cfg->rotary_embedding);
  attention_param.push_back(attn_config.layer_info.base_cfg->rope_theta);
  // new add for mla
  attention_param.push_back(qk_rope_head_dim);
  attention_param.push_back(qk_nope_head_dim);
  attention_param.push_back(q_lora_rank);
  attention_param.push_back(kv_lora_rank);
  attention_param.push_back(v_head_dim);
  // end new add for mla
  attention_param.push_back(is_neox);
  attention_param.push_back(attn_config.layer_info.position_encoding);
  attention_param.push_back(attn_config.layer_info.cos_sin_cache_ptr);
  attention_param.push_back(attn_config.layer_info.base_cfg->rope_scaling_factor_config);
  attention_param.push_back(attn_config.layer_info.max_batch_size);
  // add for applying temperature tuning
  attention_param.push_back(attn_config.layer_info.attn_temperature_tuning);
  attention_param.push_back(attn_config.layer_info.attn_scale);
  attention_param.push_back(attn_config.layer_info.floor_scale);
  // end for applying temperature tuning
  std::vector<std::any> flash_attention_param = attention_param;
  // NOTE(karlluo): bool for
  // is_multi_token_forward
  flash_attention_param.push_back(true);
  flash_attention_param.push_back(attn_config.layer_info.mrope_section_ptr);
  flash_attention_param.push_back(attn_config.layer_info.base_cfg->enable_qk_pre_norm_before_rotary_pos);

  flash_mla_attention_layer_->Init(flash_attention_param, creation_context.runtime_config, creation_context.context,
                                   creation_context.rank);
  flash_mla_attention_layer_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(flash_mla_attention_layer_->GetWorkspaceSize()));
  if (flash_sparse_mla_attention_layer_) {
    flash_sparse_mla_attention_layer_->Init(flash_attention_param, creation_context.runtime_config,
                                            creation_context.context, creation_context.rank);
    flash_sparse_mla_attention_layer_->SetWorkspaceBuffer(
        creation_context.workspace_mgr->GetWorkspace(flash_sparse_mla_attention_layer_->GetWorkspaceSize()));
  }

  // Initialize proj module
  kv_b_nope_proj_ = std::make_shared<Linear>(fmt::format("model.layers.{}.self_attn.kv_b_nope_proj.weight", layer_idx),
                                             creation_context, attn_config.layer_info.quant_backend);
  // `kv_b_nope_proj_` and `v_head_proj_` have the same input and share the quantization results
  // We skip the quantization in `v_head_proj_`
  v_head_proj_ = std::make_shared<Linear>(fmt::format("model.layers.{}.self_attn.v_head_proj.weight", layer_idx),
                                          creation_context, attn_config.layer_info.quant_backend,
                                          /*skip_quant*/ true);

  kv_b_nope_proj_weight_ = creation_context.base_weight->GetModelWeights(
      fmt::format("model.layers.{}.self_attn.kv_b_nope_proj.weight", layer_idx));
  v_head_proj_weight_ = creation_context.base_weight->GetModelWeights(
      fmt::format("model.layers.{}.self_attn.v_head_proj.weight", layer_idx));

#ifdef ENABLE_KUNLUN
  // Kunlun optimization: use a combined weight that concatenates kv_b_nope_proj and v_head_proj
  // so that a single matmul produces kv [tokens, heads, qk_nope_head_dim + v_head_dim]
  // which is the exact input format for dpsk_prefill_rotary_embedding
  kv_b_proj_combined_ =
      std::make_shared<Linear>(fmt::format("model.layers.{}.self_attn.kv_b_combined_proj.weight", layer_idx),
                               creation_context, attn_config.layer_info.quant_backend);
  kv_b_proj_combined_weight_ = creation_context.base_weight->GetModelWeights(
      fmt::format("model.layers.{}.self_attn.kv_b_combined_proj.weight", layer_idx));
  kv_b_proj_output_dim_ = attn_config.layer_info.head_num_per_tp * (qk_nope_head_dim + v_head_dim);
#endif
}

Status FlashMlaAttention::Forward(const std::shared_ptr<ModelInput>& model_input,
                                  const AttentionForwardContext& attn_ctx, std::vector<Tensor>& k_buffer,
                                  std::vector<Tensor>& v_buffer, Tensor& context_q_nope_rope_tensor,
                                  Tensor& context_q_nope_tensor, Tensor& context_q_rope_tensor,
                                  Tensor& kv_buffer_tensor, Tensor& k_rope_buffer_tensor, Tensor& indices_tensor,
                                  std::vector<Tensor>& output_tensors, std::shared_ptr<CpCommunicator> cp_communicator,
                                  Tensor& cp_full_kv_buffer, Tensor& cp_full_k_rope_buffer,
                                  Tensor& cp_full_k_nope_buffer, Tensor& cp_full_v_buffer) {
  auto& flash_mla = *model_input->flash_meta->GetMLA();
  auto& standard_shared = *model_input->shared_attention_meta->GetStandard();
  auto& mla_shared = *model_input->shared_attention_meta->GetMLA();
  if (indices_tensor.GetElementNumber() > 0) {
    FlashSparseMlaAttentionInputs sparse_inputs;
    sparse_inputs.rotary_embedding_pos = &model_input->flash_meta->rotary_embedding_pos;
    sparse_inputs.rotary_embedding_mask = &model_input->flash_meta->rotary_embedding_mask;
    sparse_inputs.q_pe = &context_q_rope_tensor;
    sparse_inputs.k_pe = &k_rope_buffer_tensor;
    sparse_inputs.q_nope = &context_q_nope_tensor;
    sparse_inputs.q = &k_buffer[0];
    sparse_inputs.compressed_kv = &kv_buffer_tensor;
    sparse_inputs.kv_list = &model_input->flash_meta->kv_list;
    sparse_inputs.prefix_offsets = &model_input->dp_input_prefix_uint64_tensor;
    sparse_inputs.seqlens_without_prefix = &model_input->dp_prefill_q_offset_uint64_tensor;
#ifdef ENABLE_KUNLUN
    const std::vector<size_t> qlod_shape{model_input->flash_meta->dp_reqs.size() + 1};
    Tensor qlod_host = model_input->dp_prefill_q_offset_int32_host_tensor.GetView(qlod_shape);
    Tensor qlod_device = model_input->dp_prefill_q_offset_int32_tensor.GetView(qlod_shape);
    sparse_inputs.qlod_host = &qlod_host;
    sparse_inputs.qlod_device = &qlod_device;
    sparse_inputs.prefix_host = &model_input->dp_input_prefix_int32_host_tensor;
    sparse_inputs.block_table_host =
        model_input->flash_meta->block_table_host.empty() ? nullptr : model_input->flash_meta->block_table_host.data();
    sparse_inputs.block_table_host_count = model_input->flash_meta->block_table_host.size();
#endif
    sparse_inputs.cache_offset = &model_input->flash_meta->kv_cache_offset;
    sparse_inputs.layer_kv_cache = &standard_shared.layer_kv_cache_ptr;
    sparse_inputs.block_table = &model_input->flash_meta->block_table;
    sparse_inputs.tile_scheduler_metadata = &flash_mla.tile_scheduler_metadata;
    sparse_inputs.num_splits = &flash_mla.num_splits;
    sparse_inputs.indices = &indices_tensor;
#ifdef ENABLE_KUNLUN
    sparse_inputs.indices_folded = Glm5Int8KvEnabled() && model_input->flash_meta->GetKpool() != nullptr &&
                                   indices_tensor.shape.size() >= 2 && indices_tensor.shape[1] >= 2052 &&
                                   (indices_tensor.shape[1] & 1) == 0;
#endif
    STATUS_CHECK_RETURN(flash_sparse_mla_attention_layer_->Forward(sparse_inputs, &output_tensors[0]));
#ifdef ENABLE_CUDA
    // shape[2] is the CUDA flash_mla/DSA "meta initialized" flag. On Kunlun,
    // PrepareFlashMla is a no-op and this tensor has an empty shape — writing
    // shape[2] segfaults after the first sparse prefill returns.
    flash_mla.tile_scheduler_metadata.shape[2] = 1;
#endif
    return Status();
  } else {
    // When prefix cache hits, the following proj must be applied after fetching the prefix from kv cache
#ifdef ENABLE_KUNLUN
    // Kunlun: always execute kv_b_proj_combined for new tokens here (regardless of prefix hit).
    // Prefix tokens' kv_b_proj will be done inside the layer after gather_cache.
    //
    // Unified buffer placement (both prefix and no-prefix): kv_b_proj output → output_tensors
    // (hidden_buffer_0). The layer's Step1 then reads kv from hidden_buffer_0 and writes new_k to
    // reduce_buffer (v_buffer) / new_v to hidden_buffer_1's front half (k_buffer) — the k/v output
    // targets are swapped so hb1's back half stays free for the attention outputs. o_new/o_prefix
    // live in hidden_buffer_1 (front/back halves), all xbf16 casts run in-place, and the final
    // merge output goes back to hidden_buffer_0. See flash_mla_attention_layer.cpp header.
    output_tensors[0].shape = {output_tensors[0].shape[0], kv_b_proj_output_dim_};
    STATUS_CHECK_RETURN(kv_b_proj_combined_->Forward(kv_buffer_tensor, output_tensors));
#else
    const size_t dp_total_prefix_tokens = attn_ctx.forward_shape.shape[11];
    if (dp_total_prefix_tokens == 0 || cp_communicator != nullptr) {
      Tensor* nope_latent_src = &kv_buffer_tensor;
      if (cp_communicator != nullptr) {
        // PCP: kv_buffer_tensor only holds this rank's local zigzag-chunk latent. The absorb
        // projections below must see every token's latent (they are per-head weight-absorbed K/V,
        // needed for the full-sequence attention that runs after this), not just this rank's share.
        // Gathering the raw compressed latent here (rather than gathering the two absorbed outputs
        // separately) is both correct -- the projection is a per-token linear map, so it commutes
        // with row/token selection -- and cheaper: kv_lora_rank is narrower than either absorbed
        // output. cp_full_kv_buffer's shape is set by the gather itself (GatherFirstDimLayer derives
        // it from token_reverse_index's length).
        STATUS_CHECK_RETURN(cp_communicator->AllGatherKv(kv_buffer_tensor, cp_full_kv_buffer,
                                                         model_input->flash_meta->token_reverse_index,
                                                         model_input->flash_meta->cp_max_rank_tokens));
        nope_latent_src = &cp_full_kv_buffer;
      }
      // The quantized result of kv_buffer is stored in the workspace_buffer shared across layers,
      // and immediately required by v_head_proj, so no layer operations can be inserted between them
      if (cp_communicator != nullptr) {
        std::vector<Tensor> cp_k_nope_dst = {cp_full_k_nope_buffer};
        std::vector<Tensor> cp_v_dst = {cp_full_v_buffer};
        STATUS_CHECK_RETURN(kv_b_nope_proj_->Forward(*nope_latent_src, cp_k_nope_dst));
        STATUS_CHECK_RETURN(v_head_proj_->Forward(*nope_latent_src, cp_v_dst));
        cp_full_k_nope_buffer.shape = cp_k_nope_dst[0].shape;
        cp_full_v_buffer.shape = cp_v_dst[0].shape;
      } else {
        STATUS_CHECK_RETURN(kv_b_nope_proj_->Forward(*nope_latent_src, output_tensors));
        STATUS_CHECK_RETURN(v_head_proj_->Forward(*nope_latent_src, v_buffer));
      }
    }
#endif

    FlashMlaAttentionInputs mla_inputs{
        .dp_input_offset = &model_input->dp_input_offset_uint64_tensor,
        .dp_input_offset_host = &model_input->dp_input_offset_uint64_host,
        .kv_list = &model_input->flash_meta->kv_list,
        .dp_input_prefix = &model_input->dp_input_prefix_uint64_tensor,
        .dp_prefill_q_offset = &model_input->dp_prefill_q_offset_uint64_tensor,
        .dp_prefill_q_offset_host = &model_input->dp_prefill_q_offset_uint64_host,
        .chunk_kv_batch_starts_host = &mla_shared.chunk_kv_batch_starts_host,
        .chunk_kv_cu_extend_lens = &mla_shared.chunk_kv_cu_extend_lens_tensor,
        .chunk_kv_cu_seq_lens = &mla_shared.chunk_kv_cu_seq_lens_tensor,
        .kv_cache_offset = &model_input->flash_meta->kv_cache_offset,
        .rotary_embedding_pos = &model_input->flash_meta->rotary_embedding_pos,
        .rotary_embedding_mask = &model_input->flash_meta->rotary_embedding_mask,
        .dp_src_flexible_rotary_embedding_pos = &standard_shared.dp_src_flexible_rotary_embedding_pos,
        .dp_dst_flexible_rotary_embedding_pos = &standard_shared.dp_dst_flexible_rotary_embedding_pos,
        .dp_flexible_rotary_embedding_mask = &standard_shared.dp_flexible_rotary_embedding_mask,
        .dp_dst_flexible_kv_cache = &standard_shared.dp_dst_flexible_kv_cache_tensor,
        .dp_src_flexible_kv_cache = &standard_shared.dp_src_flexible_kv_cache_tensor,
        .dp_dst_flexible_token_idx = &standard_shared.dp_dst_flexible_token_idx_tensor,
        .dp_src_flexible_token_idx = &standard_shared.dp_src_flexible_token_idx_tensor,
        .dp_flexible_offset_uint64 = &standard_shared.dp_flexible_offset_uint64_tensor,
        .forward_shape = &attn_ctx.forward_shape,
        .q_nope_rope = &context_q_nope_rope_tensor,
        .kv_buffer = &kv_buffer_tensor,
        .k_rope_buffer = &k_rope_buffer_tensor,
        .kv_b_nope_proj_weight = &kv_b_nope_proj_weight_,
        .v_head_proj_weight = &v_head_proj_weight_,
        .k_buffer = &k_buffer[0],
        .v_buffer = &v_buffer[0],
        .cp_communicator = cp_communicator.get(),
        .token_reverse_index = &model_input->flash_meta->token_reverse_index,
        .cp_full_kv_buffer = &cp_full_kv_buffer,
        .cp_full_k_rope_buffer = &cp_full_k_rope_buffer,
        .cp_full_k_nope_buffer = &cp_full_k_nope_buffer,
        .cp_full_v_buffer = &cp_full_v_buffer,
        .cp_max_rank_tokens = model_input->flash_meta->cp_max_rank_tokens,
        .cp_slots = &model_input->flash_meta->slots,
        .cp_slot_q_offsets = &model_input->flash_meta->slot_q_offsets,
        .cp_slot_kv_offsets = &model_input->flash_meta->slot_kv_offsets,
#ifdef ENABLE_KUNLUN
        .dp_input_offset_int32 = &model_input->dp_input_offset_int32_tensor,
        .dp_prefill_q_offset_int32 = &model_input->dp_prefill_q_offset_int32_tensor,
        .layer_kv_cache = &standard_shared.layer_kv_cache_ptr,
        .block_table = &model_input->flash_meta->block_table,
        .prefix_kv_buffer = &kv_buffer_tensor,
        .qlod_host_tensor = &model_input->dp_prefill_q_offset_int32_host_tensor,
        .kvlod_host_tensor = &model_input->dp_input_offset_int32_host_tensor,
        .layers_slot_mapping = &model_input->layers_slot_mapping,
        .atb_attention_attr = &model_input->atb_attention_attr,
        .prefix_kvlod_host_tensor = &model_input->dp_input_prefix_int32_host_tensor,
        .prefix_kvlod_dev_tensor = &model_input->dp_input_prefix_int32_tensor,
        .kv_b_proj_combined_weight = &kv_b_proj_combined_weight_,
        .chunk_kv_max_q_host = &mla_shared.chunk_kv_max_q_host,
        .chunk_kv_max_prefix_host = &mla_shared.chunk_kv_max_prefix_host,
#endif
    };
    return flash_mla_attention_layer_->Forward(mla_inputs, &output_tensors[0]);
  }
}

}  // namespace ksana_llm
