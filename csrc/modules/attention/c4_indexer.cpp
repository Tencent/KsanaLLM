/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/c4_indexer.h"

#ifdef ENABLE_CUDA
#  include <cuda_bf16.h>
#endif
#include <fmt/core.h>

#include <algorithm>
#include <atomic>
#include <cmath>

#include "layers/flash_sparse_mla_indexer_layer.h"
#include "layers/paged_sparse_mla_indexer_layer.h"
#include "layers/topk_layer.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/base/attention_meta/c4_indexer_attention_meta.h"
#include "models/base/attention_meta/c4_indexer_shared_attention_meta.h"
#include "profiler/profile_event.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

C4Indexer::C4Indexer(int layer_idx, const LayerCreationContext& creation_context,
                     const ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  const auto& attn_config = model_creation_config.attn_config;
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
  const auto& runtime_config = creation_context.runtime_config;

  KLLM_CHECK_WITH_INFO(layer_idx >= 0 && layer_idx < static_cast<int>(base_cfg->dsv4_attn->compress_ratios.size()),
                       "layer_idx out of bounds for compress_ratios array");
  const uint32_t compress_ratio = base_cfg->dsv4_attn->compress_ratios[layer_idx];
  KLLM_CHECK_WITH_INFO(compress_ratio == 4, "C4Indexer requires compress_ratio == 4");

  // Initialize dimensions from model config
  KLLM_CHECK_WITH_INFO(base_cfg->dsa != nullptr, "C4Indexer requires dsa != nullptr");
  n_heads_ = base_cfg->dsa->index_n_heads;
  head_dim_ = base_cfg->dsa->index_head_dim;
  index_topk_ = base_cfg->dsa->index_topk;

  // block_size refers to the number of tokens in one block
  block_size_ = runtime_config.attn_backend_config.block_token_num;

  const std::string layer_prefix = fmt::format("model.layers.{}.self_attn.indexer", layer_idx);
  const auto& linear_compute_backend = model_creation_config.attn_config.layer_info.quant_backend;

  // Initialize linear layers
  wq_b_ = std::make_unique<Linear>(layer_prefix + ".wq_b.weight", creation_context, linear_compute_backend);

  weights_proj_ =
      std::make_unique<Linear>(layer_prefix + ".weights_proj.weight", creation_context, linear_compute_backend);

  // Internal compressor with is_in_indexer=true, compress_ratio=4
  compressor_ =
      std::make_unique<Compressor>(layer_idx_, /*is_in_indexer=*/true, creation_context, model_creation_config);

  // Initialize flash and paged indexer layers
  flash_sparse_mla_indexer_layer_ = std::make_unique<FlashSparseMlaIndexerLayer>();
  paged_sparse_mla_indexer_layer_ = std::make_unique<PagedSparseMlaIndexerLayer>();

  std::vector<std::any> indexer_param;
  indexer_param.push_back(static_cast<int>(n_heads_));                                            // n_heads
  indexer_param.push_back(static_cast<int>(head_dim_));                                           // head_dim
  indexer_param.push_back(static_cast<int>(attn_config.layer_info.dsv4_attn->qk_rope_head_dim));  // rope_head_dim
  indexer_param.push_back(static_cast<int>(index_topk_));                                         // index_topk
  indexer_param.push_back(static_cast<int>(block_size_));             // block_size (kv block size)
  indexer_param.push_back(128);                                       // quant_block_size (quantization block size)
  indexer_param.push_back(attn_config.layer_info.position_encoding);  // rotary_embedding type
  indexer_param.push_back(attn_config.compress_rope_theta);           // rope_theta
  indexer_param.push_back(attn_config.layer_info.compress_cos_sin_cache_ptr);                   // cos/sin cache
  indexer_param.push_back(attn_config.layer_info.base_cfg->rope_scaling_factor_config);         // rope scaling
  indexer_param.push_back(static_cast<int>(attn_config.layer_info.max_batch_size));             // max_batch_size
  indexer_param.push_back(base_cfg->max_position_embeddings);                                   // max_seq_len
  indexer_param.push_back(attn_config.idx);                                                     // local_layer_idx
  indexer_param.push_back(static_cast<int>(attn_config.layer_info.layer_num_on_node));          // layer_num_on_node
  indexer_param.push_back(base_cfg->dsa->indexer_rope_interleave);                              // rope_interleave
  indexer_param.push_back(base_cfg->quant ? base_cfg->quant->scale_fmt : std::string("none"));  // scale_fmt
  indexer_param.push_back(compress_ratio);                                                      // compress_ratio
  indexer_param.push_back(0);                                                                   // hierarchical_mode
  indexer_param.push_back(0u);  // hierarchical_topk_blocks
  indexer_param.push_back(0u);  // hierarchical_block_size
  flash_sparse_mla_indexer_layer_->Init(indexer_param, creation_context.runtime_config, creation_context.context,
                                        creation_context.rank);
  flash_sparse_mla_indexer_layer_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(flash_sparse_mla_indexer_layer_->GetWorkspaceSize()));

  indexer_param.push_back(
      static_cast<int>(attn_config.layer_info.max_decode_tokens_per_req));  // max_decode_tokens_per_req
  // dcp_size: wire the real value so PagedSparseMlaIndexerLayer correctly handles DCP.
  dcp_size_ = static_cast<int>(attn_config.layer_info.dcp_size);
  indexer_param.push_back(dcp_size_);
  paged_sparse_mla_indexer_layer_->Init(indexer_param, creation_context.runtime_config, creation_context.context,
                                        creation_context.rank);
  paged_sparse_mla_indexer_layer_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(paged_sparse_mla_indexer_layer_->GetWorkspaceSize()));
}

// ─────────────────────────────────────────────────────────────────────────────
// Forward
// ─────────────────────────────────────────────────────────────────────────────

Status C4Indexer::Forward(const Tensor& x, const Tensor& qr, const Tensor& workspace,
                          std::vector<Tensor>& q_indexer_tensors, Tensor& topk_indices,
                          ForwardingContext& forwarding_context, Tensor* dcp_raw_topk_indices,
                          Tensor* dcp_local_topk_scores, Tensor* dcp_global_topk_positions,
                          std::shared_ptr<DcpCommunicator> dcp_communicator, const Tensor* cp_local_x,
                          const Tensor* cp_local_qr) {
  const int rank = forwarding_context.GetCurrentRank();
  PROFILE_EVENT_SCOPE(c4_indexer_forward, "c4_indexer_forward", rank);

  // x.shape = [total_tokens, hidden_dim] -- the FULL-sequence K-side width (compressor's input).
  // cp_local_x (when non-null) carries THIS rank's zigzag-local Q-side width instead.
  const size_t total_tokens = x.shape[0];
  const size_t local_tokens = (cp_local_x != nullptr) ? cp_local_x->shape[0] : total_tokens;
  // Used to locate unused workspace buffers
  // Assume the given workspace is sufficient since n_heads and head_dim in indexer is small
  size_t workspace_offset = 0;

  // Step 1: Key compression via compressor (wkv_gate projection + compress)
  Tensor kv_compressed_output = workspace.GetView({total_tokens, head_dim_}, workspace_offset);
  workspace_offset += kv_compressed_output.GetElementNumber();
  STATUS_CHECK_RETURN(compressor_->Forward(x, workspace, kv_compressed_output, forwarding_context));

  // Step 2: Compute weights = weights_proj(x)
  // Input: x [local_tokens, hidden_dim], Output: weight [local_tokens, n_heads] FP32
  const Tensor& weights_input = (cp_local_x != nullptr) ? *cp_local_x : x;
  std::vector<Tensor> weights_tensors{workspace.GetView({local_tokens, n_heads_}, workspace_offset)};
  weights_tensors[0].dtype = DataType::TYPE_FP32;  // output as fp32
  workspace_offset += weights_tensors[0].GetElementNumber() * /*for fp32*/ 2;
  STATUS_CHECK_RETURN(weights_proj_->Forward(weights_input, weights_tensors));

  // Step 3: Query projection q = wq_b(qr)
  // Input: qr [local_tokens, q_lora_rank], Output: q [local_tokens, n_heads * head_dim]
  const Tensor& qr_input = (cp_local_qr != nullptr) ? *cp_local_qr : qr;
  STATUS_CHECK_RETURN(wq_b_->Forward(qr_input, q_indexer_tensors));

  // Step 4: Process flash and paged attention separately for top-k token selection
  // Workspace for FP8 quantization of Q: the fp8 payload followed immediately by its per-token
  // fp32 dequant scales. Both regions are carved out of ONE view here because the indexer layers
  // derive q_scale_ptr as `q_fp8_ptr + q_fp8_bytes` rather than receiving a separate pointer, so a
  // view covering only the fp8 payload leaves the scale writes landing on whatever the workspace
  // holds next.
  const size_t quant_fp8_bytes = local_tokens * n_heads_ * head_dim_;
  const size_t quant_scale_bytes = local_tokens * n_heads_ * sizeof(float);
  const size_t workspace_elem_bytes = workspace.GetDTypeSize();
  const size_t quant_workspace_elems =
      (quant_fp8_bytes + workspace_elem_bytes - 1) / workspace_elem_bytes + quant_scale_bytes / workspace_elem_bytes;
  Tensor quant_workspace = workspace.GetView({quant_workspace_elems}, workspace_offset);
  auto& attn_ctx = forwarding_context.GetAttentionForwardContext();
  const auto& model_input = forwarding_context.GetModelInput();

  auto& c4_shared_indexer =
      static_cast<C4IndexerSharedAttentionMeta&>(*model_input->shared_attention_meta->GetIndexer());
  auto& flash_c4_indexer = static_cast<C4IndexerAttentionMeta&>(*model_input->flash_meta->GetIndexer());

  const size_t dp_context_tokens = c4_shared_indexer.dp_context_tokens;
  const size_t dp_context_kv_tokens = c4_shared_indexer.dp_context_kv_tokens;
  const size_t dp_decode_tokens = c4_shared_indexer.dp_decode_tokens;
  const size_t q_stride = n_heads_ * head_dim_;
  const size_t k_stride = head_dim_;

  if (dp_context_tokens > 0) {
    // Flash attention for prefill tokens (first dp_context_tokens)
    Tensor context_q_indexer = q_indexer_tensors[0].GetView({dp_context_tokens, q_stride});
    Tensor context_k_indexer = kv_compressed_output.GetView({dp_context_kv_tokens, k_stride});
    Tensor context_weights = weights_tensors[0].GetView({dp_context_tokens, n_heads_});

    // C4Indexer uses compress_ratio=4; k_norm branch (compress_ratio==1) is inactive.
    FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams flash_params{
        .q = &context_q_indexer,
        .k = &context_k_indexer,
        .k_norm_weight = nullptr,
        .k_norm_bias = nullptr,
        .k_norm_eps = 0.0f,
        .weights = &context_weights,
        .quant_workspace = &quant_workspace,
        .rotary_embedding_pos = &model_input->flash_meta->rotary_embedding_pos,
        .seq_len_offset = &flash_c4_indexer.compressed_seq_len_offset_tensor,
        .block_table = &model_input->flash_meta->block_table,
        .cu_seq_len_end = &flash_c4_indexer.cu_seq_len_end_tensor,
        .cu_seq_len_k_start = &flash_c4_indexer.cu_seq_len_k_start_tensor,
        .cu_seq_len_k_end = &flash_c4_indexer.cu_seq_len_k_end_tensor,
        .batch_indices = &flash_c4_indexer.batch_indices_tensor,
        .layer_kv_cache_ptr = &model_input->shared_attention_meta->GetDSA()->layer_indexer_kv_cache_ptr,
        .chunk_token_starts_host = &c4_shared_indexer.chunk_token_starts_host,
        .chunk_kv_token_ranges_host = &c4_shared_indexer.chunk_kv_token_ranges_host,
        .chunk_max_compressed_kv_lens_host = &c4_shared_indexer.chunk_max_compressed_kv_lens_host,
        .batch_size = static_cast<int>(attn_ctx.forward_shape.shape[7]),
        .total_prefix_tokens = static_cast<int>(attn_ctx.forward_shape.shape[11]),
    };
    Tensor context_output = topk_indices.GetView({dp_context_tokens, index_topk_});
    Tensor flash_raw_topk;
    Tensor flash_local_scores;
    if (dcp_size_ > 1 && dcp_raw_topk_indices != nullptr) {
      flash_raw_topk = dcp_raw_topk_indices->GetView({dp_context_tokens, dcp_raw_topk_indices->shape[1]}, 0);
      flash_local_scores = dcp_local_topk_scores->GetView({dp_context_tokens, dcp_local_topk_scores->shape[1]}, 0);
      flash_params.out_raw_topk_indices = &flash_raw_topk;
      flash_params.out_local_topk_scores = &flash_local_scores;
    }
    auto* flash_typed = static_cast<FlashSparseMlaIndexerLayer*>(flash_sparse_mla_indexer_layer_.get());
    STATUS_CHECK_RETURN(flash_typed->Forward(flash_params, &context_output));

    if (dcp_size_ > 1 && dcp_global_topk_positions != nullptr) {
      Tensor flash_global =
          dcp_global_topk_positions->GetView({dp_context_tokens, dcp_global_topk_positions->shape[1]}, 0);
      STATUS_CHECK_RETURN(dcp_communicator->MergeDcpTopK(flash_raw_topk, flash_local_scores, flash_global,
                                                         dp_context_tokens, index_topk_));
    }
  }

  if (dp_decode_tokens > 0) {
    // Paged attention for decode tokens (after dp_context_tokens)
    // Process page_dual and page_single sequentially, since requests are sorted by token_num in descending order
    size_t skip_tokens = dp_context_tokens;
    size_t skip_kv_tokens = dp_context_kv_tokens;
    for (size_t i = 0; i < model_input->page_metas.size(); ++i) {
      auto& page_c4_indexer = static_cast<C4IndexerAttentionMeta&>(*model_input->page_metas[i]->GetIndexer());
      const size_t current_tokens = page_c4_indexer.total_dp_input_ids_len;
      const size_t current_kv_tokens = page_c4_indexer.total_dp_compressed_input_ids_len;
      KLLM_LOG_DEBUG << "page_metas[" << i << "]: max_compressed_seq_len=" << page_c4_indexer.max_compressed_seq_len;

      Tensor current_q_indexer = q_indexer_tensors[0].GetView({current_tokens, q_stride}, skip_tokens * q_stride);
      Tensor current_k_indexer = kv_compressed_output.GetView({current_kv_tokens, k_stride}, skip_kv_tokens * k_stride);
      Tensor current_weights = weights_tensors[0].GetView({current_tokens, n_heads_}, skip_tokens * n_heads_);

      auto& page_dsa = *model_input->page_metas[i]->GetDSA();
      PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams paged_params{
          .q = &current_q_indexer,
          .k = &current_k_indexer,
          .k_norm_weight = nullptr,
          .k_norm_bias = nullptr,
          .k_norm_eps = 0.0f,
          .weights = &current_weights,
          .quant_workspace = &quant_workspace,
          .rotary_embedding_pos = &model_input->page_metas[i]->rotary_embedding_pos,
          .block_table = &model_input->page_metas[i]->block_table,
          .expanded_block_table = &page_dsa.expanded_block_table,
          .cu_seq_len_end = &page_c4_indexer.cu_seq_len_end_tensor,
          .layer_kv_cache_ptr = &model_input->shared_attention_meta->GetDSA()->layer_indexer_kv_cache_ptr,
          .schedule_meta = &page_dsa.paged_schedule_meta,
          .max_compressed_seq_len = static_cast<int64_t>(page_c4_indexer.max_compressed_seq_len),
          .sched_meta_initialized =
              (page_dsa.paged_schedule_meta.shape.size() > 2 && page_dsa.paged_schedule_meta.shape[2] != 0),
      };
      Tensor current_output = topk_indices.GetView({current_tokens, index_topk_}, skip_tokens * index_topk_);
      Tensor current_raw_topk;
      Tensor current_local_scores;
      if (dcp_size_ > 1 && dcp_raw_topk_indices != nullptr) {
        current_raw_topk = dcp_raw_topk_indices->GetView({current_tokens, dcp_raw_topk_indices->shape[1]},
                                                         skip_tokens * dcp_raw_topk_indices->shape[1]);
        current_local_scores = dcp_local_topk_scores->GetView({current_tokens, dcp_local_topk_scores->shape[1]},
                                                              skip_tokens * dcp_local_topk_scores->shape[1]);
        paged_params.out_raw_topk_indices = &current_raw_topk;
        paged_params.out_local_topk_scores = &current_local_scores;
      }
      auto* paged_typed = static_cast<PagedSparseMlaIndexerLayer*>(paged_sparse_mla_indexer_layer_.get());
      STATUS_CHECK_RETURN(paged_typed->Forward(paged_params, &current_output));
      page_dsa.paged_schedule_meta.shape[2] = 1;

      if (dcp_size_ > 1 && dcp_global_topk_positions != nullptr) {
        Tensor current_global = dcp_global_topk_positions->GetView(
            {current_tokens, dcp_global_topk_positions->shape[1]}, skip_tokens * dcp_global_topk_positions->shape[1]);
        STATUS_CHECK_RETURN(dcp_communicator->MergeDcpTopK(current_raw_topk, current_local_scores, current_global,
                                                           current_tokens, index_topk_));
      }

      skip_tokens += current_tokens;
      skip_kv_tokens += current_kv_tokens;
    }
  }

  // Correctly set the output shape
  topk_indices.shape = {local_tokens, index_topk_};

  KLLM_LOG_DEBUG << fmt::format("C4Indexer Forward completed: layer={}", layer_idx_);

  return Status();
}

}  // namespace ksana_llm
