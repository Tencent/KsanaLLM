/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/paged_mla_attention.h"

#include "layers/attention_layer.h"
#include "layers/paged_mla_attention_layer.h"
#include "layers/paged_sparse_mla_attention_layer.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#ifdef ENABLE_KUNLUN
#  include "models/base/attention_meta/kpool_attention_meta.h"
#endif

namespace ksana_llm {

PagedMlaAttention::PagedMlaAttention(const size_t layer_idx, bool is_neox, const LayerCreationContext& creation_context,
                                     const AttentionCreationConfig& attn_config) {
  KLLM_CHECK_WITH_INFO(attn_config.layer_info.mla != nullptr, "PagedMlaAttention requires a non-null mla config");
  if (attn_config.layer_info.dsa != nullptr) {
    paged_sparse_mla_layer_ = std::make_shared<PagedSparseMlaAttentionLayer>();
  } else {
    paged_mla_layer_ = std::make_shared<PagedMlaAttentionLayer>();
  }

  const uint32_t qk_rope_head_dim = attn_config.layer_info.mla->qk_rope_head_dim;
  const uint32_t qk_nope_head_dim = attn_config.layer_info.mla->qk_nope_head_dim;
  const uint32_t q_lora_rank = attn_config.layer_info.mla->q_lora_rank;
  const uint32_t kv_lora_rank = attn_config.layer_info.mla->kv_lora_rank;
  const uint32_t v_head_dim = attn_config.layer_info.mla->v_head_dim;

  // NOTE(karlluo): acsends's image g++ is 9.4.0, it do not support convert
  // from ‘<brace-enclosed initializer list>’ to ‘std::vector<std::any>’ so
  // we use push back to make it work.
  std::vector<std::any> attention_param;
  attention_param.push_back(attn_config.layer_info.quant_method);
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
  std::vector<std::any> paged_attention_param = attention_param;
  // bool for is_multi_token_forward
  paged_attention_param.push_back(false);
  // aligned with flash attention
  paged_attention_param.push_back(nullptr);
  paged_attention_param.push_back(attn_config.layer_info.base_cfg->enable_qk_pre_norm_before_rotary_pos);

  auto& active_layer = paged_sparse_mla_layer_ ? static_cast<AttentionLayer&>(*paged_sparse_mla_layer_)
                                               : static_cast<AttentionLayer&>(*paged_mla_layer_);
  active_layer.Init(paged_attention_param, creation_context.runtime_config, creation_context.context,
                    creation_context.rank);
  active_layer.SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(active_layer.GetWorkspaceSize()));
}

Status PagedMlaAttention::Forward(const std::shared_ptr<ModelInput>& model_input, PagedAttentionMeta& page_meta,
                                  const AttentionForwardContext& attn_ctx, std::vector<Tensor>& hidden_buffer_tensors_1,
                                  Tensor& decode_q_buffer_tensor, Tensor& q_rope_buffer_tensor,
                                  Tensor& kv_buffer_tensor, Tensor& k_rope_buffer_tensor, Tensor& indices_tensor,
                                  std::vector<Tensor>& output_tensors, DcpCommunicator* dcp_communicator) {
  auto& page_mla = *page_meta.GetMLA();
  auto& standard_shared = *model_input->shared_attention_meta->GetStandard();
  if (indices_tensor.GetElementNumber() > 0) {
    PagedSparseMlaAttentionInputs inputs;
    inputs.rotary_embedding_pos = &page_meta.rotary_embedding_pos;
    inputs.rotary_embedding_mask = &page_meta.rotary_embedding_mask;
    inputs.q_pe = &q_rope_buffer_tensor;
    inputs.k_pe = &k_rope_buffer_tensor;
    inputs.q_nope = &decode_q_buffer_tensor;
    inputs.q = &hidden_buffer_tensors_1[0];
    inputs.compressed_kv = &kv_buffer_tensor;
    inputs.kv_list = &page_meta.kv_list;
    inputs.kv_seq_len = &page_meta.input_length;
    inputs.cache_offset = &page_meta.kv_cache_offset;
    inputs.layer_kv_cache = &standard_shared.layer_kv_cache_ptr;
    inputs.block_table = &page_meta.block_table;
    inputs.tile_scheduler_metadata = &page_mla.tile_scheduler_metadata;
    inputs.num_splits = &page_mla.num_splits;
    inputs.indices = &indices_tensor;
    inputs.kv_len_host = page_meta.input_length_host.empty() ? nullptr : page_meta.input_length_host.data();
    inputs.kv_len_host_count = page_meta.input_length_host.size();
    inputs.block_table_host = page_meta.block_table_host.empty() ? nullptr : page_meta.block_table_host.data();
    inputs.block_table_host_count = page_meta.block_table_host.size();
#ifdef ENABLE_KUNLUN
    inputs.q_seq_len = page_meta.q_seq_len;
    auto* kpool = page_meta.GetKpool();
    if (kpool != nullptr && kpool->kunlun_sparse_decode.max_seq_len > 0) {
      inputs.kunlun_decode_meta = &kpool->kunlun_sparse_decode;
    }
#endif
    inputs.dcp_size = model_input->dcp_size_;
    inputs.dcp_rank = model_input->dcp_rank_;
    inputs.dcp_write_row_indices = &page_meta.dcp_write_row_indices;
    inputs.dcp_write_cache_offset = &page_meta.dcp_write_cache_offset;
    inputs.dcp_write_input_length = &page_meta.dcp_write_input_length;
    inputs.dcp_communicator = dcp_communicator;
    // DCP runs its attention pass at the whole group's head count, which needs a scheduler table
    // generated for that head count -- see MLASharedAttentionMeta::dcp_tile_scheduler_metadata,
    // which already generates this for the DSA (sparse) case too.
    inputs.dcp_tile_scheduler_metadata = &page_mla.dcp_tile_scheduler_metadata;
    STATUS_CHECK_RETURN(paged_sparse_mla_layer_->Forward(inputs, &output_tensors[0]));
  } else {
    PagedMlaAttentionInputs inputs;
    inputs.hidden_buffer_1 = &hidden_buffer_tensors_1[0];
    inputs.kv_seq_len = &page_meta.input_length;
    inputs.kv_list = &page_meta.kv_list;
    inputs.cache_offset = &page_meta.kv_cache_offset;
    inputs.rotary_embedding_pos = &page_meta.rotary_embedding_pos;
    inputs.rotary_embedding_mask = &page_meta.rotary_embedding_mask;
    inputs.layer_kv_cache = &standard_shared.layer_kv_cache_ptr;
    inputs.block_table = &page_meta.block_table;
    inputs.q_nope = &decode_q_buffer_tensor;
    inputs.q_pe = &q_rope_buffer_tensor;
    inputs.compressed_kv = &kv_buffer_tensor;
    inputs.k_pe = &k_rope_buffer_tensor;
    inputs.tile_scheduler_metadata = &page_mla.tile_scheduler_metadata;
    inputs.num_splits = &page_mla.num_splits;
    inputs.dcp_size = model_input->dcp_size_;
    inputs.dcp_rank = model_input->dcp_rank_;
    inputs.dcp_write_row_indices = &page_meta.dcp_write_row_indices;
    inputs.dcp_write_cache_offset = &page_meta.dcp_write_cache_offset;
    inputs.dcp_write_input_length = &page_meta.dcp_write_input_length;
    inputs.dcp_communicator = dcp_communicator;
    // DCP runs its attention pass at the whole group's head count, which needs a scheduler table
    // generated for that head count -- see MLASharedAttentionMeta::dcp_tile_scheduler_metadata.
    inputs.dcp_tile_scheduler_metadata = &page_mla.dcp_tile_scheduler_metadata;
#ifdef ENABLE_KUNLUN
    inputs.k_cache_blocks_base = &model_input->k_cache_blocks_base;
    inputs.layers_slot_mapping = &model_input->layers_slot_mapping;
    inputs.layers_block_table = &model_input->layers_block_table;
    inputs.atb_attention_attr = &model_input->atb_attention_attr;
    inputs.context_len_host = &model_input->context_len_host;
    inputs.context_len_device = &model_input->context_len_device;
    inputs.valid_batch_host = &model_input->valid_batch_host;
    inputs.valid_batch_device = &model_input->valid_batch_device;
    inputs.forward_shape = &attn_ctx.forward_shape;
#endif
    STATUS_CHECK_RETURN(paged_mla_layer_->Forward(inputs, &output_tensors[0]));
  }
#ifdef ENABLE_CUDA
  // shape[2] is the CUDA flash_mla/DSA "meta initialized" flag (see PrepareFlashMla in
  // mla_attention_meta_builder.cpp and the sched_meta_initialized reads in the nvidia
  // sparse/dsv4 layers). On Kunlun/Ascend, PrepareFlashMla and MLASharedAttentionMeta::Init
  // are CUDA-only no-ops, so tile_scheduler_metadata is a default Tensor with an EMPTY shape
  // vector — writing shape[2] here dereferences null and segfaults all ranks on the first
  // decode. The Kunlun layer ignores this tensor entirely ((void)tile_scheduler_metadata).
  page_mla.tile_scheduler_metadata.shape[2] = 1;
  if (model_input->dcp_size_ > 1 && page_mla.dcp_tile_scheduler_metadata.shape.size() > 2) {
    page_mla.dcp_tile_scheduler_metadata.shape[2] = 1;
  }
#endif
  return Status();
}

}  // namespace ksana_llm
