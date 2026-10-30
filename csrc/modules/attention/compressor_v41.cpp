/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/compressor_v41.h"

#include <fmt/core.h>

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "profiler/profile_event.h"

namespace ksana_llm {

CompressorV41::CompressorV41(int layer_idx, const LayerCreationContext& creation_context,
                             const ModelCreationConfig& model_creation_config)
    : local_layer_idx_(creation_context.pipeline_config.ComputeLocalLayerIdx(
          layer_idx, static_cast<int>(model_creation_config.attn_config.layer_info.base_cfg->num_layer))),
      compress_ratio_(model_creation_config.attn_config.layer_info.base_cfg->dsv4_attn->compress_ratios[layer_idx]),
      head_dim_(model_creation_config.attn_config.layer_info.base_cfg->size_per_head),
      compressor_dtype_(creation_context.runtime_config.compressor_config.state_dtype) {
  const auto& attn_config = model_creation_config.attn_config;
  const auto* base_cfg = creation_context.base_cfg;
  const auto& runtime_config = creation_context.runtime_config;

  const std::string layer_prefix = fmt::format("model.layers.{}.self_attn.compressor", layer_idx);
  const auto& linear_compute_backend = attn_config.layer_info.quant_backend;

  // ── Weights ──────────────────────────────────────────────────────────────────
  // ratio 1: wkv [hidden_size → head_dim] (no gate half)
  // ratio 2: wkv_gate [hidden_size → 2 * head_dim], row layout | kv | score |
  if (compress_ratio_ == 1) {
    proj_ = std::make_unique<Linear>(layer_prefix + ".wkv.weight", creation_context, linear_compute_backend);
  } else {
    proj_ = std::make_unique<Linear>(layer_prefix + ".wkv_gate.weight", creation_context, linear_compute_backend);
  }

  // norm weight tensor (passed directly to CompressorLayer::Forward as input)
  norm_weight_ = creation_context.base_weight->GetModelWeights(layer_prefix + ".norm.weight");

  // ── CastLayer initialisation (bf16 → fp32 for kv_score_input) ──────────
  // Only create the cast layer when the compressor uses FP32 internally.
  if (compress_ratio_ == 2 && compressor_dtype_ == TYPE_FP32) {
    cast_layer_ = std::make_unique<CastLayer>();
    cast_layer_->Init({}, runtime_config, creation_context.context, creation_context.rank);
  }

  // ── CompressorLayer initialisation ───────────────────────────────────────────
  compressor_layer_ = std::make_unique<CompressorLayer>();

  std::vector<std::any> params;
  params.push_back(compress_ratio_);                                                       // compress_ratio
  params.push_back(1);                                                                     // n_heads (unused)
  params.push_back(static_cast<int>(head_dim_));                                           // head_dim
  params.push_back(static_cast<int>(base_cfg->dsv4_attn->qk_rope_head_dim));               // rope_head_dim
  params.push_back(model_creation_config.layernorm_config.layernorm_eps);                  // rms_norm_eps
  params.push_back(local_layer_idx_);                                                      // local_layer_idx
  params.push_back(attn_config.layer_info.position_encoding);                              // position_encoding
  params.push_back(attn_config.compress_rope_theta);                                       // compress_rope_theta
  params.push_back(attn_config.layer_info.compress_cos_sin_cache_ptr);                     // freqs_cis
  params.push_back(static_cast<void*>(nullptr));                                           // indexer_freqs_cis
  params.push_back(base_cfg->rope_scaling_factor_config);                                  // rope_scaling
  params.push_back(attn_config.layer_info.base_cfg->max_position_embeddings);              // max_position_embeddings
  params.push_back(static_cast<int>(runtime_config.attn_backend_config.block_token_num));  // block_token_num
  params.push_back(static_cast<int64_t>(runtime_config.attn_backend_config.block_size));   // page_stride
  params.push_back(attn_config.layer_info.kv_cache_dtype);                                 // kv_cache_dtype (extra)
  params.push_back(compressor_dtype_);                                                     // compressor_dtype

  compressor_layer_->Init(params, runtime_config, creation_context.context, creation_context.rank);
}

// ─────────────────────────────────────────────────────────────────────────────
// Forward: linear projection + compress
// ─────────────────────────────────────────────────────────────────────────────

Status CompressorV41::Forward(const Tensor& x, const Tensor& workspace, Tensor& kv_compressed_output,
                              ForwardingContext& forwarding_context) {
  const int rank = forwarding_context.GetCurrentRank();
  PROFILE_EVENT_SCOPE(compressor_v41_forward, "compressor_v41_forward", rank);

  // x.shape = [total_tokens, hidden_dim]
  const size_t total_tokens = x.shape[0];
  // Used to locate unused workspace buffers
  size_t workspace_offset = 0;

  // Retrieve DSV4.1-specific per-batch compressor data from the attention info hierarchy.
  const auto& model_input = forwarding_context.GetModelInput();
  CompressorV41SharedAttentionMeta& v41_shared =
      static_cast<DeepSeekV41SharedAttentionMeta&>(*model_input->shared_attention_meta).compressor_v41;

  Tensor& layer_kv_cache_ptr = model_input->shared_attention_meta->GetStandard()->layer_kv_cache_ptr;

  if (compress_ratio_ == 1) {
    // ── ratio 1 ───────────────────────────────────────────────────────────────

    // Step 1: proj_out = wkv_proj_(x)
    // Input: x [T, hidden_dim], Output: proj_out [T, head_dim]
    Tensor proj_out = workspace.GetView({total_tokens, head_dim_}, workspace_offset);
    STATUS_CHECK_RETURN(proj_->Forward(x, proj_out));

    // Step 2: kv_compressed_output = C1(proj_out)
    // RMSNorm + latent publish + RoPE tail + compressed-KV store.
    STATUS_CHECK_RETURN(compressor_layer_->ForwardC1(&proj_out, &norm_weight_,
#ifdef ENABLE_KUNLUN
                                                     &v41_shared.positions_i64_tensor,
#else
                                                     &v41_shared.positions_tensor,
#endif
                                                     &layer_kv_cache_ptr,
#ifdef ENABLE_KUNLUN
                                                     &v41_shared.c1_out_loc_i64_tensor,
#else
                                                     &v41_shared.c1_out_loc_tensor,
#endif
                                                     &kv_compressed_output));
  } else {
    // ── ratio 2 ───────────────────────────────────────────────────────────────
    auto& dsv41_flash_meta = static_cast<DeepSeekV41FlashAttentionMeta&>(*model_input->flash_meta);
    CompressorV41AttentionMeta& flash_compressor = dsv41_flash_meta.compressor_v41;

    // The single-token decode page_meta (q_seq_len == 1). page_metas are
    // decode-descending, so the last bucket carries the smallest q_seq_len.
    DeepSeekV41PagedAttentionMeta* dsv41_paged_ptr = nullptr;
    if (!model_input->page_metas.empty()) {
      auto* last_paged = static_cast<DeepSeekV41PagedAttentionMeta*>(model_input->page_metas.back().get());
      if (last_paged->q_seq_len == 1) {
        dsv41_paged_ptr = last_paged;
      }
    }
    // Use the compressor's own token counts rather than model_input->dp_context/decode_tokens.
    // flash_tokens = prefill + MTP decode (all !IsPaged reqs); paged_tokens = std decode (IsPaged reqs).
    const size_t flash_tokens = flash_compressor.dp_tokens;
    const size_t paged_tokens = dsv41_paged_ptr ? dsv41_paged_ptr->compressor_v41.dp_tokens : 0;

    // Step 1: kv_score = wkv_gate_proj_(x)
    // Input: x [T, hidden_dim], Output: kv_score [T, 2 * head_dim]
    Tensor kv_score_input = workspace.GetView({total_tokens, 2 * head_dim_}, workspace_offset);
    workspace_offset += kv_score_input.GetElementNumber();
    STATUS_CHECK_RETURN(proj_->Forward(x, kv_score_input));

    // Step 2: Convert the projection to the compressor dtype.
    if (compressor_dtype_ == TYPE_FP32) {
      Tensor fp32_cast_output =
          workspace.GetView({kv_score_input.GetElementNumber() * 2 /*for bf16 to fp32*/}, workspace_offset);
      STATUS_CHECK_RETURN(cast_layer_->Forward(&kv_score_input, 0, 1, 1, &fp32_cast_output));
      kv_score_input = fp32_cast_output;
      kv_score_input.shape = {total_tokens, 2 * head_dim_};
    }

    // Step 3: kv_compressed_output = compress_layer_(kv_score_input)
    // Input: kv_score_input [T, 2 * head_dim] (FP32 or BF16), Output: kv_compressed_output [T, head_dim]
    if (flash_tokens > 0) {
#ifdef ENABLE_KUNLUN
      compressor_layer_->SetKunlunRequestGeometry(
          &flash_compressor.query_start_loc_tensor, &flash_compressor.token_to_req_tensor,
          static_cast<int64_t>(v41_shared.state_ring_buffer.shape[0]));
#endif
      Tensor context_kv_score_input = kv_score_input.GetView({flash_tokens, kv_score_input.shape[1]});
      Tensor context_output = kv_compressed_output.GetView({flash_tokens, head_dim_});
      // ForwardC2Prefill publishes the pooled latent, then rotates and stores a separate KV output.
      STATUS_CHECK_RETURN(compressor_layer_->ForwardC2Prefill(
          &context_kv_score_input,
#ifdef ENABLE_KUNLUN
          &flash_compressor.positions_i64_tensor, &flash_compressor.state_slot_i64_tensor,
#else
          &flash_compressor.positions_tensor, &flash_compressor.indices_tensor,
#endif
          &v41_shared.layer_c2_state_ptr_tensor, v41_shared.c2_slot_num, &norm_weight_, &layer_kv_cache_ptr,
#ifdef ENABLE_KUNLUN
          &flash_compressor.c2_out_loc_i64_tensor,
#else
          &flash_compressor.c2_out_loc_tensor,
#endif
          &context_output));
    }

    if (paged_tokens > 0) {
      CompressorV41AttentionMeta& paged_compressor = dsv41_paged_ptr->compressor_v41;
#ifdef ENABLE_KUNLUN
      compressor_layer_->SetKunlunRequestGeometry(
          &paged_compressor.query_start_loc_tensor, &paged_compressor.token_to_req_tensor,
          static_cast<int64_t>(v41_shared.state_ring_buffer.shape[0]));
#endif
      Tensor decode_kv_score_input =
          kv_score_input.GetView({paged_tokens, kv_score_input.shape[1]}, flash_tokens * kv_score_input.shape[1]);
      Tensor decode_output = kv_compressed_output.GetView({paged_tokens, head_dim_}, flash_tokens * head_dim_);
      // ForwardC2Decode uses the same latent, RoPE and cache-store sequence as prefill.
      STATUS_CHECK_RETURN(compressor_layer_->ForwardC2Decode(
          &decode_kv_score_input,
#ifdef ENABLE_KUNLUN
          &paged_compressor.positions_i64_tensor, &paged_compressor.state_slot_i64_tensor,
#else
          &paged_compressor.positions_tensor, &paged_compressor.indices_tensor,
#endif
          &v41_shared.layer_c2_state_ptr_tensor, v41_shared.c2_slot_num, &norm_weight_, &layer_kv_cache_ptr,
#ifdef ENABLE_KUNLUN
          &paged_compressor.c2_out_loc_i64_tensor,
#else
          &paged_compressor.c2_out_loc_tensor,
#endif
          &decode_output));
    }
  }

  // Correctly set the output shape
  kv_compressed_output.shape = {total_tokens, head_dim_};  // Uncompressed tokens remain in place

  return Status();
}

}  // namespace ksana_llm
