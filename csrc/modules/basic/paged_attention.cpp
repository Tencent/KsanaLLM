/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/paged_attention.h"
#include <algorithm>
#ifdef ENABLE_DCU
#  include "device/hygon/graph/graph_executor.h"
#  include "kernels/hygon/flash_attn_hygon_wrapper.h"
#endif
#include "layers/paged_attention_layer.h"
#include "models/base/attention_meta/attention_meta_builder.h"

namespace ksana_llm {

PagedAttention::PagedAttention(bool is_neox, const LayerCreationContext& creation_context,
                               const AttentionCreationConfig& attn_config) {
  output_hidden_units_ =
      static_cast<size_t>(attn_config.layer_info.head_num_per_tp) * attn_config.layer_info.base_cfg->size_per_head;
  use_draft_kv_pool_ = attn_config.use_draft_kv_pool;
#ifdef ENABLE_DCU
  const auto& model_type = attn_config.layer_info.base_cfg->type;
  const auto quant_method = attn_config.layer_info.quant_method;
  use_qwen_paged_fa_ = (model_type == "qwen3_5_moe" || model_type == "qwen3_5_moe_text") &&
                       (quant_method == QUANT_NONE || quant_method == QUANT_W8A8_DCU);
  // Draft quantization only changes the linear projections. Their outputs,
  // Q/K RMSNorm, RoPE and the KV cache remain BF16, so the native DFlash
  // paged-attention path is valid for both BF16 and W8A8 draft checkpoints.
  use_dflash_paged_fa_ = model_type == "dflash2" && (quant_method == QUANT_NONE || quant_method == QUANT_W8A8_DCU);
#endif
  paged_attention_layer_ = std::make_shared<PagedAttentionLayer>();

  const int scale_idx = attn_config.idx + creation_context.pipeline_config.lower_layer_idx;
  KLLM_CHECK_WITH_INFO(scale_idx >= 0 && attn_config.layer_info.k_scales_ptr != nullptr &&
                           attn_config.layer_info.v_scales_ptr != nullptr &&
                           static_cast<size_t>(scale_idx) <
                               std::min(attn_config.layer_info.k_scales_size, attn_config.layer_info.v_scales_size),
                       fmt::format("PagedAttention scale index {} is invalid for K/V scale sizes {}/{}.", scale_idx,
                                   attn_config.layer_info.k_scales_size, attn_config.layer_info.v_scales_size));

  uint32_t zero = 0;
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
  attention_param.push_back(attn_config.layer_info.k_scales_ptr[scale_idx]);
  attention_param.push_back(attn_config.layer_info.v_scales_ptr[scale_idx]);
  attention_param.push_back(attn_config.layer_info.base_cfg->rotary_embedding);
  attention_param.push_back(attn_config.layer_info.base_cfg->rope_theta);
  // new add for mla
  attention_param.push_back(zero);
  attention_param.push_back(zero);
  attention_param.push_back(zero);
  attention_param.push_back(zero);
  attention_param.push_back(zero);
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
  // NOTE(karlluo): bool for is_multi_token_forward
  paged_attention_param.push_back(false);
  // aligned with flash attention
  paged_attention_param.push_back(nullptr);
  paged_attention_param.push_back(attn_config.layer_info.base_cfg->enable_qk_pre_norm_before_rotary_pos);
  paged_attention_param.push_back(attn_config.sliding_window);
  paged_attention_param.push_back(attn_config.is_causal);
  STATUS_CHECK_FAILURE(paged_attention_layer_->Init(paged_attention_param, creation_context.runtime_config,
                                                    creation_context.context, creation_context.rank));
#ifdef ENABLE_DCU
  if (use_qwen_paged_fa_ && attn_config.layer_info.base_cfg->weight_data_type == TYPE_BF16 &&
      attn_config.layer_info.base_cfg->size_per_head == 256 &&
      creation_context.runtime_config.attn_backend_config.block_token_num == 64 &&
      ((attn_config.layer_info.head_num_per_tp == 8 && attn_config.layer_info.num_kv_heads_per_tp == 1) ||
       (attn_config.layer_info.head_num_per_tp == 16 && attn_config.layer_info.num_kv_heads_per_tp == 2))) {
    const bool ready = PrewarmDasPagedAttention(
        attn_config.layer_info.head_num_per_tp, attn_config.layer_info.num_kv_heads_per_tp,
        attn_config.layer_info.base_cfg->size_per_head,
        attn_config.layer_info.kv_cache_dtype == TYPE_FP8_E5M2 ? HygonKvCacheDtype::kFp8E5M2
                                                               : HygonKvCacheDtype::kActivation,
        creation_context.rank, creation_context.context->device->GetPrimaryComputeStream().Get());
    KLLM_LOG_INFO << "Qwen BF16 Hygon decode attention: "
                  << (ready ? "paged_attention" : "hg_prefix_decode_varlen_fwd (fallback)");
  }
#endif
  // FlashInfer workspaces will be initialized when SetWorkspaceBuffer is called.
  // Kunlun workspace layout: [Q | K | V | context_len (int32)].
  // context_len array = max_batch * sizeof(int32_t) must be explicitly included, or the
  // MemcpyAsync in paged_attention_layer.cpp writes past the workspace end (OOB write).
  //
  // Element size must track the model's actual dtype (see flash_attention.cpp for the
  // same reasoning): the workspace is written as T* in ForwardT, so hard-coding
  // sizeof(uint16_t) undersizes it for fp32.
#ifdef ENABLE_KUNLUN
  size_t paged_ws_size = static_cast<size_t>(attn_config.layer_info.max_batch_size) *
                         (static_cast<size_t>(attn_config.layer_info.stride_size) *
                              GetTypeSize(attn_config.layer_info.base_cfg->weight_data_type) +
                          sizeof(int32_t));
  paged_ws_size = std::max(paged_ws_size, static_cast<size_t>(8 * 1024 * 1024));
#else
  size_t paged_ws_size = std::max(static_cast<size_t>(8 * 1024 * 1024),
                                  static_cast<size_t>(attn_config.layer_info.max_batch_size) *
                                      static_cast<size_t>(attn_config.layer_info.stride_size) * sizeof(uint16_t));
#endif
  if (use_draft_kv_pool_ && attn_config.layer_info.kv_cache_dtype == TYPE_FP8_E4M3) {
    const size_t q_bytes = creation_context.runtime_config.max_step_token_num *
                           static_cast<size_t>(attn_config.layer_info.head_num_per_tp) *
                           attn_config.layer_info.base_cfg->size_per_head * GetTypeSize(TYPE_FP8_E4M3);
    paged_ws_size = std::max(paged_ws_size, q_bytes);
  }
  paged_attention_layer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(paged_ws_size));
}

PagedAttention::~PagedAttention() {}

Status PagedAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::shared_ptr<ModelInput>& model_input,
                               std::vector<Tensor>& hidden_buffer_tensors_1, std::vector<Tensor>& paged_buffer_tensors,
                               Tensor& kv_cache_buffer_tensor, const AttentionForwardContext& forward_context,
                               Tensor query_layernorm_weight, Tensor key_layernorm_weight) {
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  // `page_metas` holds one bucket per distinct q_seq_len (MTP verify mixes drafted decodes with
  // fresh ones), and the paged decode kernels require a uniform q_seq_len per call, so each bucket
  // is dispatched separately. Buckets are contiguous in the token layout and ordered by descending
  // q_seq_len (ReorderInferRequests sorts the requests, AttentionMetaCreator::BuildAttentionMetas
  // opens a new bucket whenever q_seq_len drops), so `bucket_offset_tokens` walks the decode region
  // of the buffers in order. Same pattern as the MLA path (multihead_latent_attention.cpp).
  size_t bucket_offset_tokens = 0;
  const bool multi_bucket = model_input->page_metas.size() > 1;
  for (auto& page_meta : model_input->page_metas) {
    auto& input_meta = *page_meta;
    PagedAttentionInputs inputs;
    inputs.query = &hidden_buffer_tensors_0[0];
    inputs.context_lens = &input_meta.input_length;
    inputs.kv_list = use_draft_kv_pool_ ? &input_meta.eagle3_draft_kv_list : &input_meta.kv_list;
    inputs.cache_offset = &input_meta.kv_cache_offset;
    inputs.rotary_embedding_pos = &input_meta.rotary_embedding_pos;
    inputs.rotary_embedding_mask = &input_meta.rotary_embedding_mask;
    inputs.workspace = &kv_cache_buffer_tensor;
    inputs.forward_shape = &forward_context.forward_shape;
    inputs.qkv_workspace = &paged_buffer_tensors[0];
    inputs.query_layernorm_weight = &query_layernorm_weight;
    inputs.key_layernorm_weight = &key_layernorm_weight;
    auto* standard_meta = model_input->shared_attention_meta->GetStandard();
    inputs.layer_kv_cache_ptr =
        use_draft_kv_pool_ ? &standard_meta->eagle3_draft_layer_kv_cache_ptr : &standard_meta->layer_kv_cache_ptr;
    inputs.block_table = use_draft_kv_pool_ ? &input_meta.eagle3_draft_block_table : &input_meta.block_table;
    inputs.allow_paged_fa3 = use_draft_kv_pool_;
#  ifdef ENABLE_DCU
    inputs.use_qwen_paged_fa = use_qwen_paged_fa_;
    // FULL graph warmup is active but not yet capturing. Allow that eager pass
    // to initialize lazy paged-attention state before requiring graph safety.
    inputs.require_graph_safe_attention = GraphCaptureContext::IsCapturing();
#  endif
    if (multi_bucket) {
      // The buckets must exactly tile the decode region: ModelInput::ParseFromRequests sums
      // dp_decode_tokens over the same kPage requests that BuildAttentionMetas distributes into
      // page_metas, so the running offset can never pass it unless that pairing breaks.
      KLLM_CHECK_WITH_INFO(
          bucket_offset_tokens + input_meta.total_dp_input_ids_len <= model_input->dp_decode_tokens,
          fmt::format("paged attention bucket overruns the decode region: offset={}, bucket={}, dp_decode_tokens={}",
                      bucket_offset_tokens, input_meta.total_dp_input_ids_len, model_input->dp_decode_tokens));
      inputs.bucket_batch_size = static_cast<int>(input_meta.dp_reqs.size());
      inputs.bucket_token_num = static_cast<int>(input_meta.total_dp_input_ids_len);
      inputs.bucket_offset_tokens = static_cast<int>(bucket_offset_tokens);
    }
#  ifdef ENABLE_DCU
    inputs.use_dflash_paged_fa = use_dflash_paged_fa_;
#  endif
    STATUS_CHECK_RETURN(paged_attention_layer_->Forward(inputs, hidden_buffer_tensors_1));
    bucket_offset_tokens += input_meta.total_dp_input_ids_len;
  }
  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
#elif defined(ENABLE_ACL)
  // The CUDA path above dispatches every q_seq_len bucket; ATB only consumes one. Taking
  // `back()` alone would silently drop the other buckets' tokens, so refuse instead of
  // returning a wrong result. Single-bucket decode (no MTP verify) is unaffected.
  if (model_input->page_metas.size() > 1) {
    return Status(RET_NOT_IMPLEMENTED, "multi-bucket paged attention is not supported on ACL");
  }
  // normal page attention only has one input
  // It must be placed at the end of `page_metas`, since they are sorted in descending order by token number
  auto& input_meta = *model_input->page_metas.back();
  {
    PagedAttentionInputs inputs;
    inputs.qkv_tensor = &hidden_buffer_tensors_0[0];
    inputs.rotary_embedding_pos = &input_meta.rotary_embedding_pos;
    inputs.layers_slot_mapping = &model_input->layers_slot_mapping;
    inputs.layers_block_table = &model_input->layers_block_table;
    inputs.k_cache_blocks_base = &model_input->k_cache_blocks_base;
    inputs.v_cache_blocks_base = &model_input->v_cache_blocks_base;
    inputs.context_len_host = &model_input->context_len_host;
    inputs.forward_shape = &forward_context.forward_shape;
    inputs.atb_attention_attr = &model_input->atb_attention_attr;
    // inference on NPU with ATB
    STATUS_CHECK_RETURN(paged_attention_layer_->Forward(inputs, hidden_buffer_tensors_1));
  }
  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
#elif defined(ENABLE_KUNLUN)
  // Single bucket only, same as the ACL branch above: the XPU kernel consumes one q_seq_len.
  if (model_input->page_metas.size() > 1) {
    return Status(RET_NOT_IMPLEMENTED, "multi-bucket paged attention is not supported on Kunlun XPU");
  }
  // It must be placed at the end of `page_metas`, since they are sorted in descending order by token number
  auto& input_meta = *model_input->page_metas.back();
  {
    // inference on Kunlun XPU — same tensor protocol as Ascend/ATB + optional QK-Norm weights
    KLLM_LOG_DEBUG << "PagedAttention::Forward (XPU) input_shape0=" << hidden_buffer_tensors_0[0].shape[0]
                   << " forward_shape0=" << forward_context.forward_shape.shape[0];
    PagedAttentionInputs inputs;
    inputs.qkv_tensor = &hidden_buffer_tensors_0[0];
    inputs.rotary_embedding_pos = &input_meta.rotary_embedding_pos;
    // EAGLE3 draft: route to the draft pool ATB tensors (page-id slot/table values + draft k/v base).
    inputs.layers_slot_mapping =
        use_draft_kv_pool_ ? &model_input->draft_layers_slot_mapping : &model_input->layers_slot_mapping;
    inputs.layers_block_table =
        use_draft_kv_pool_ ? &model_input->draft_layers_block_table : &model_input->layers_block_table;
    inputs.k_cache_blocks_base =
        use_draft_kv_pool_ ? &model_input->draft_k_cache_blocks_base : &model_input->k_cache_blocks_base;
    inputs.v_cache_blocks_base =
        use_draft_kv_pool_ ? &model_input->draft_v_cache_blocks_base : &model_input->v_cache_blocks_base;
    inputs.context_len_device = &model_input->context_len_device;
    inputs.forward_shape = &forward_context.forward_shape;
    inputs.atb_attention_attr = &model_input->atb_attention_attr;
    inputs.query_layernorm_weight = &query_layernorm_weight;
    inputs.key_layernorm_weight = &key_layernorm_weight;
    STATUS_CHECK_RETURN(paged_attention_layer_->Forward(inputs, hidden_buffer_tensors_1));
  }
  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
#endif
  return Status();
}

}  // namespace ksana_llm
