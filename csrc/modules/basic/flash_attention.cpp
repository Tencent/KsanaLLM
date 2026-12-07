/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/flash_attention.h"
#include <algorithm>
#ifdef ENABLE_DCU
#  include "device/hygon/graph/graph_executor.h"
#  include "kernels/hygon/flash_attn_hygon_wrapper.h"
#endif
#include "layers/flash_attention_layer.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "utils/singleton.h"

namespace ksana_llm {

FlashAttention::FlashAttention(bool is_neox, const LayerCreationContext& creation_context,
                               const AttentionCreationConfig& attn_config)
    : reuse_prefix_caching_(attn_config.layer_info.reuse_prefix_caching),
      context_(creation_context.context),
      rank_(creation_context.rank),
      enable_blocked_multi_token_forwarding_kv_(
          creation_context.runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv) {
  use_draft_kv_pool_ = attn_config.use_draft_kv_pool;
#ifdef ENABLE_DCU
  use_qwen_paged_fa_ =
      attn_config.layer_info.base_cfg->gdn != nullptr && attn_config.layer_info.base_cfg->moe != nullptr;
#endif
  uint32_t zero = 0;
  flash_attention_layer_ = std::make_shared<FlashAttentionLayer>();

  const int scale_idx = attn_config.idx + creation_context.pipeline_config.lower_layer_idx;
  KLLM_CHECK_WITH_INFO(scale_idx >= 0 && attn_config.layer_info.k_scales_ptr != nullptr &&
                           attn_config.layer_info.v_scales_ptr != nullptr &&
                           static_cast<size_t>(scale_idx) <
                               std::min(attn_config.layer_info.k_scales_size, attn_config.layer_info.v_scales_size),
                       fmt::format("FlashAttention scale index {} is invalid for K/V scale sizes {}/{}.", scale_idx,
                                   attn_config.layer_info.k_scales_size, attn_config.layer_info.v_scales_size));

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
  std::vector<std::any> flash_attention_param = attention_param;
  flash_attention_param.push_back(true);
  if (attn_config.layer_info.base_cfg->rope_scaling_factor_config.type == "mrope") {
    flash_attention_param.push_back(attn_config.layer_info.mrope_section_ptr);
    use_mrotary_ = true;
  } else if (attn_config.layer_info.base_cfg->rope_scaling_factor_config.type == "xdrope") {
    flash_attention_param.push_back(attn_config.layer_info.xdrope_section_ptr);
    use_xdrotary_ = true;
  } else {
    flash_attention_param.push_back(nullptr);
  }
  flash_attention_param.push_back(attn_config.layer_info.base_cfg->enable_qk_pre_norm_before_rotary_pos);
  flash_attention_param.push_back(attn_config.sliding_window);
  flash_attention_param.push_back(attn_config.is_causal);
  STATUS_CHECK_FAILURE(
      flash_attention_layer_->Init(flash_attention_param, creation_context.runtime_config, context_, rank_));
#ifdef ENABLE_DCU
  if (use_qwen_paged_fa_ && attn_config.layer_info.base_cfg->weight_data_type == TYPE_BF16 &&
      attn_config.layer_info.base_cfg->size_per_head == 256 &&
      creation_context.runtime_config.attn_backend_config.block_token_num == 64 &&
      ((attn_config.layer_info.head_num_per_tp == 8 && attn_config.layer_info.num_kv_heads_per_tp == 1) ||
       (attn_config.layer_info.head_num_per_tp == 16 && attn_config.layer_info.num_kv_heads_per_tp == 2))) {
    KLLM_LOG_INFO << "Qwen BF16 Hygon paged prefill attention: "
                  << (HasDasPagedKvContiguous() ? "pagedkv_to_contiguouskv+mha_varlen_fwd" : "legacy fallback");
  }
#endif
  // Workspace sizing for Kunlun: Q + K + V contiguous buffers.
  // Must be sized by max_step_token_num (total tokens in one forward step), NOT max_batch_size
  // (number of concurrent requests).  Using max_batch_size causes workspace overflow when
  // max_token_len or max_step_tokens is increased, leading to Q/K/V buffer overrun and garbled output.
  //
  // Element size must track the model's actual dtype: the workspace is written as T*
  // (T = SCALAR_T from DISPATCH_BY_DTYPE_AND_KVTYPE) inside ForwardT.  Hard-coding
  // sizeof(uint16_t) undersizes the buffer for fp32 and would silently overrun.
  size_t flash_ws_size;
#ifdef ENABLE_KUNLUN
  flash_ws_size = static_cast<size_t>(creation_context.runtime_config.max_step_token_num) *
                  static_cast<size_t>(attn_config.layer_info.stride_size) *
                  GetTypeSize(attn_config.layer_info.base_cfg->weight_data_type);
#else
  flash_ws_size = static_cast<size_t>(attn_config.layer_info.max_batch_size) *
                  static_cast<size_t>(attn_config.layer_info.stride_size) * sizeof(uint16_t);
#endif
  // Ensure at least 8MB for safety (covers max_step_tokens * stride * fp16).
  flash_ws_size = std::max(flash_ws_size, static_cast<size_t>(8 * 1024 * 1024));
  if (use_draft_kv_pool_ && attn_config.layer_info.kv_cache_dtype == TYPE_FP8_E4M3) {
    const size_t q_bytes = creation_context.runtime_config.max_step_token_num *
                           static_cast<size_t>(attn_config.layer_info.head_num_per_tp) *
                           attn_config.layer_info.base_cfg->size_per_head * GetTypeSize(TYPE_FP8_E4M3);
    flash_ws_size = std::max(flash_ws_size, q_bytes);
  }
  flash_attention_layer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(flash_ws_size));
}

FlashAttention::~FlashAttention() {}

Status FlashAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::shared_ptr<ModelInput>& model_input,
                               std::vector<Tensor>& hidden_buffer_tensors_1, std::vector<Tensor>& shared_buffer_tensors,
                               const AttentionForwardContext& forward_context, Tensor query_layernorm_weight,
                               Tensor key_layernorm_weight) {
#ifndef ENABLE_KUNLUN
  if (reuse_prefix_caching_ && !enable_blocked_multi_token_forwarding_kv_) {
    AddAttentionPrefixCache(hidden_buffer_tensors_0, model_input, hidden_buffer_tensors_1, shared_buffer_tensors);
  }
#endif

#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  auto* typed_flash_layer = static_cast<FlashAttentionLayer*>(flash_attention_layer_.get());
  const auto& fs = forward_context.forward_shape;
#  ifdef ENABLE_DCU
  const Tensor& rotary_pos = model_input->flash_meta->rotary_embedding_pos;
#  else
  const Tensor& rotary_pos = use_mrotary_ ? model_input->dp_mrotary_embedding_pos
                                          : (use_xdrotary_ ? model_input->dp_xdrotary_embedding_pos
                                                           : model_input->flash_meta->rotary_embedding_pos);
#  endif
  const auto* std_meta = model_input->shared_attention_meta->GetStandard();
  FlashAttentionLayer::CudaForwardParams params;
  params.qkv = &hidden_buffer_tensors_0[0];
  params.token_offset = &model_input->dp_input_offset_uint64_tensor;
  params.kv_list =
      use_draft_kv_pool_ ? &model_input->flash_meta->eagle3_draft_kv_list : &model_input->flash_meta->kv_list;
  params.prefix_offset = &model_input->dp_input_prefix_uint64_tensor;
  params.kv_cache_offset = &model_input->flash_meta->kv_cache_offset;
  params.rotary_embedding_pos = &rotary_pos;
  params.rotary_embedding_mask = &model_input->flash_meta->rotary_embedding_mask;
  params.src_flexible_rotary_embedding_pos = &std_meta->dp_src_flexible_rotary_embedding_pos;
  params.flexible_rotary_embedding_mask = &std_meta->dp_flexible_rotary_embedding_mask;
  params.dst_flexible_kv_cache = &std_meta->dp_dst_flexible_kv_cache_tensor;
  params.src_flexible_kv_cache = &std_meta->dp_src_flexible_kv_cache_tensor;
  params.dst_flexible_token_idx = &std_meta->dp_dst_flexible_token_idx_tensor;
  params.src_flexible_token_idx = &std_meta->dp_src_flexible_token_idx_tensor;
  params.flexible_offset_uint64 = &std_meta->dp_flexible_offset_uint64_tensor;
  params.layer_block_num = static_cast<int>(fs.shape[2]);
  // shape[12] (dp_decode_tokens) is the decode-stage token count; shape[3] is the decode request
  // count. Under MTP each decode request carries more than one token, and shape[12] is also the
  // dp-scoped value that matches qkv->shape[0].
  params.decode_token_num = static_cast<int>(fs.shape[12]);
  params.max_forwarding_tokens = static_cast<int>(fs.shape[6]);
  params.batch_size = static_cast<int>(fs.shape[7]);
  params.max_tokens = static_cast<int>(fs.shape[8]);
  params.query_layernorm_weight = &query_layernorm_weight;
  params.key_layernorm_weight = &key_layernorm_weight;
  params.use_cache = forward_context.flag_tensor.GetPtr<bool>()[0];
  params.kv_cache_base_ptr =
      use_draft_kv_pool_ ? &std_meta->eagle3_draft_layer_kv_cache_ptr : &std_meta->layer_kv_cache_ptr;
  params.block_table =
      use_draft_kv_pool_ ? &model_input->flash_meta->eagle3_draft_block_table : &model_input->flash_meta->block_table;
  params.input_without_prefix_offset = &model_input->dp_prefill_q_offset_uint64_tensor;
  params.allow_paged_fa3 = use_draft_kv_pool_;
#  ifdef ENABLE_DCU
  params.precomputed_dense_cu_seqlens = model_input->use_precomputed_dense_cu_seqlens && !params.use_cache
                                            ? &model_input->graph_dp_prefill_cu_seqlens_int32_tensor
                                            : nullptr;
  params.use_qwen_paged_fa = use_qwen_paged_fa_;
  params.total_k_tokens =
      model_input->dp_input_offset_uint64_host.GetPtr<size_t>()[model_input->dp_multi_token_request_num];
  params.require_graph_safe_attention = GraphCaptureContext::IsCapturing();
  params.has_cached_prefix =
      std::any_of(model_input->flash_meta->dp_reqs.begin(), model_input->flash_meta->dp_reqs.end(),
                  [](const auto* req) { return req->prefix_cache_len > 0 || req->kv_cached_token_num > 0; });
#  endif
  STATUS_CHECK_RETURN(typed_flash_layer->Forward(params, &hidden_buffer_tensors_1[0]));
#elif defined(ENABLE_ACL)
  auto* typed_flash_layer = static_cast<FlashAttentionLayer*>(flash_attention_layer_.get());
  const auto& fs = forward_context.forward_shape;
  FlashAttentionLayer::AclForwardParams params;
  params.qkv = &hidden_buffer_tensors_0[0];
  params.rotary_embedding_pos = &model_input->flash_meta->rotary_embedding_pos;
  params.layers_slot_mapping = &model_input->layers_slot_mapping;
  params.k_cache_blocks_base = &model_input->k_cache_blocks_base;
  params.v_cache_blocks_base = &model_input->v_cache_blocks_base;
  params.context_len_host = &model_input->context_len_host;
  params.batch_size = static_cast<int>(fs.shape[0]);
  params.max_tokens = static_cast<int>(fs.shape[1]);
  params.layer_block_num = static_cast<int>(fs.shape[2]);
  params.atb_attention_attr = &model_input->atb_attention_attr;
  STATUS_CHECK_RETURN(typed_flash_layer->Forward(params, &hidden_buffer_tensors_1[0]));
#elif defined(ENABLE_KUNLUN)
  // inference on Kunlun XPU — same tensor protocol as Ascend/ATB + QK Norm weights
  auto* typed_flash_layer = static_cast<FlashAttentionLayer*>(flash_attention_layer_.get());
  const auto& fs = forward_context.forward_shape;
  FlashAttentionLayer::KunlunForwardParams params;
  params.qkv = &hidden_buffer_tensors_0[0];
  params.rotary_embedding_pos = &model_input->flash_meta->rotary_embedding_pos;
  // EAGLE3 draft: route to the draft pool ATB tensors (page-id slot values + draft k/v base);
  params.layers_slot_mapping =
      use_draft_kv_pool_ ? &model_input->draft_layers_slot_mapping : &model_input->layers_slot_mapping;
  params.k_cache_blocks_base =
      use_draft_kv_pool_ ? &model_input->draft_k_cache_blocks_base : &model_input->k_cache_blocks_base;
  params.v_cache_blocks_base =
      use_draft_kv_pool_ ? &model_input->draft_v_cache_blocks_base : &model_input->v_cache_blocks_base;
  params.batch_size = static_cast<int>(fs.shape[7]);
  params.max_tokens = static_cast<int>(fs.shape[8]);
  params.layer_block_num = static_cast<int>(fs.shape[2]);
  params.single_token_request_num = static_cast<int>(fs.shape[9]);
  params.decode_token_num = static_cast<int>(fs.shape[12]);
  // xfa max_seq hints (flash dp group), precomputed in model_input — replaces the layer's per-forward
  // HOST lod 逐差分. shape[14]=dp_multi_token_request_max_new_tokens (max q_len), shape[8]=
  // dp_multi_token_request_max_tokens (max total_len). Non-extend aliases kvlod≡qlod so max_seq_kv==
  // max_seq_q==max q_len; target and draft extend use the full prefix+new length (= max total_len).
  params.max_seq_q = static_cast<int>(fs.shape[14]);
  params.atb_attention_attr = &model_input->atb_attention_attr;
  params.query_layernorm_weight = &query_layernorm_weight;
  params.key_layernorm_weight = &key_layernorm_weight;
  params.qlod = &model_input->dp_prefill_q_offset_int32_host_tensor;
  params.qlod_device = &model_input->dp_prefill_q_offset_int32_tensor;
  // Extend uses suffix-only Q/K/V with full KV offsets. Draft and target pools have independent
  // block tables; plain prefill leaves these null and aliases kvlod to qlod.
  if (use_draft_kv_pool_) {
    params.kvlod = &model_input->dp_input_offset_int32_host_tensor;
    params.kvlod_device = &model_input->dp_input_offset_int32_tensor;
    params.block_table = &model_input->draft_layers_block_table;
    params.max_blocks_per_seq = model_input->atb_attention_attr.GetPtr<uint64_t>()[1];
  } else if (model_input->flash_max_blocks_per_seq_ > 0) {
    params.kvlod = &model_input->dp_input_offset_int32_host_tensor;
    params.kvlod_device = &model_input->dp_input_offset_int32_tensor;
    params.block_table = &model_input->layers_flash_block_table;
    params.max_blocks_per_seq = model_input->flash_max_blocks_per_seq_;
  }
  params.max_seq_kv = params.block_table != nullptr ? static_cast<int>(fs.shape[8]) : params.max_seq_q;
  params.use_cache = forward_context.flag_tensor.GetPtr<bool>()[0];
  STATUS_CHECK_RETURN(typed_flash_layer->Forward(params, &hidden_buffer_tensors_1[0]));
#endif
  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);

#ifndef ENABLE_KUNLUN
  if (reuse_prefix_caching_ && !enable_blocked_multi_token_forwarding_kv_) {
    RemoveAttentionPrefixCache(hidden_buffer_tensors_0, model_input, hidden_buffer_tensors_1, shared_buffer_tensors);
  }
#endif

  return Status();
}

Status FlashAttention::AddAttentionPrefixCache(std::vector<Tensor>& hidden_buffer_tensors_0,
                                               std::shared_ptr<ModelInput>& model_input,
                                               std::vector<Tensor>& hidden_buffer_tensors_1,
                                               std::vector<Tensor>& shared_buffer_tensors) {
  // The input shape for Flash Attention must match the actual token_num, which includes the lengths of both prefix and
  // speculative tokens
  // The mmha_prefix_input reserves space for all tokens. Here, the tokens from mmha_origin_input are copied to their
  // corresponding positions in mmha_prefix_input. For the remaining tokens in mmha_prefix_input, their key-value (KV)
  // pairs will be copied from the KV cache during Flash Attention, while the query (Q) can remain unused.
  const auto& mmha_origin_input = hidden_buffer_tensors_0[0];  // [token_num_without_prefix, hidden]
  auto& mmha_prefix_input = hidden_buffer_tensors_1[0];        // [token_num_with_prefix, hidden]
  size_t total_token_num = 0;                                  // 包含prefix、speculate的实际token总数
  const size_t dtype_size = GetTypeSize(mmha_origin_input.dtype);
  const size_t size_per_token = mmha_origin_input.shape[1] * dtype_size;
  for (size_t idx = 0; idx < model_input->dp_batch_size; ++idx) {
    // The single token is located in the latter half; copy it all at once and then exit.
    // This check must precede the prefix_length calculation (dp_input_prefix_list_uint64[idx+1])
    // because the prefix list only contains entries for multi-token requests.
    if (idx >= model_input->dp_multi_token_request_num && model_input->dp_single_token_request_num > 0) {
      const size_t input_offset = model_input->dp_input_offset_uint64_host.GetPtr<size_t>()[idx];
      const size_t prefix_offset = model_input->dp_input_prefix_list_uint64[idx];
      const size_t src_offset = (input_offset - prefix_offset) * size_per_token;
      const size_t remaining_bytes = mmha_origin_input.GetTotalBytes() - src_offset;
      MemcpyAsync(shared_buffer_tensors[0].template GetPtr<void>(),
                  static_cast<char*>(mmha_origin_input.template GetPtr<void>()) + src_offset, remaining_bytes,
                  MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
      shared_buffer_tensors[0].shape = {remaining_bytes / dtype_size / model_input->dp_single_token_request_num,
                                        model_input->dp_single_token_request_num};
      total_token_num += model_input->dp_single_token_request_num;
      break;
    }
    const size_t input_offset = model_input->dp_input_offset_uint64_host.GetPtr<size_t>()[idx];
    const size_t prefix_offset = model_input->dp_input_prefix_list_uint64[idx];
    const size_t src_offset = (input_offset - prefix_offset) * size_per_token;
    const size_t input_length = model_input->dp_input_offset_uint64_host.GetPtr<size_t>()[idx + 1] - input_offset;
    const size_t prefix_length = model_input->dp_input_prefix_list_uint64[idx + 1] - prefix_offset;
    const size_t copy_size = (input_length - prefix_length) * size_per_token;
    const size_t dst_offset = (input_offset + prefix_length) * size_per_token;
    // Copy multi tokens
    MemcpyAsync(static_cast<char*>(mmha_prefix_input.template GetPtr<void>()) + dst_offset,
                static_cast<char*>(mmha_origin_input.template GetPtr<void>()) + src_offset, copy_size,
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
    total_token_num += input_length;
  }
  mmha_prefix_input.shape = {total_token_num, mmha_origin_input.shape[1]};
  mmha_prefix_input.dtype = mmha_origin_input.dtype;
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  return Status();
}

Status FlashAttention::RemoveAttentionPrefixCache(std::vector<Tensor>& hidden_buffer_tensors_0,
                                                  std::shared_ptr<ModelInput>& model_input,
                                                  std::vector<Tensor>& hidden_buffer_tensors_1,
                                                  std::vector<Tensor>& shared_buffer_tensors) {
  // After the completion of MMHA inference, copy the data from the MMHA output results,
  // excluding the Prefix Cache section, and continue with the subsequent inference.
  auto& mmha_prefix_output = hidden_buffer_tensors_0[0];
  auto& mmha_output = hidden_buffer_tensors_1[0];
  auto attention_input_shape = hidden_buffer_tensors_1[0].shape;
  size_t total_token_num_without_prefix = 0;
  size_t dst_offset = 0;
  size_t src_offset = 0;
  size_t dtype_size = GetTypeSize(mmha_prefix_output.dtype);
  size_t size_per_token = mmha_prefix_output.shape[1] * dtype_size;
  for (size_t idx = 0; idx < model_input->dp_multi_token_request_num; ++idx) {
    size_t prefix_length =
        model_input->dp_input_prefix_list_uint64[idx + 1] - model_input->dp_input_prefix_list_uint64[idx];
    size_t input_length = model_input->dp_input_offset_uint64_host.GetPtr<size_t>()[idx + 1] -
                          model_input->dp_input_offset_uint64_host.GetPtr<size_t>()[idx];
    src_offset += prefix_length * size_per_token;
    size_t copy_size = size_per_token * (input_length - prefix_length);

    MemcpyAsync(static_cast<char*>(mmha_output.template GetPtr<void>()) + dst_offset,
                static_cast<char*>(mmha_prefix_output.template GetPtr<void>()) + src_offset, copy_size,
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
    src_offset += copy_size;
    dst_offset += copy_size;
    total_token_num_without_prefix += input_length - prefix_length;
  }
  mmha_output.shape = {total_token_num_without_prefix, mmha_prefix_output.shape[1]};
  mmha_output.dtype = mmha_prefix_output.dtype;
  if (model_input->dp_single_token_request_num > 0) {
    MemcpyAsync(static_cast<char*>(hidden_buffer_tensors_0[0].template GetPtr<void>()) +
                    shared_buffer_tensors[0].GetTotalBytes() / model_input->dp_single_token_request_num *
                        total_token_num_without_prefix,
                shared_buffer_tensors[0].template GetPtr<void>(), shared_buffer_tensors[0].GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
    hidden_buffer_tensors_0[0].shape = {total_token_num_without_prefix + model_input->dp_single_token_request_num,
                                        attention_input_shape[1]};
  }
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  return Status();
}

}  // namespace ksana_llm
