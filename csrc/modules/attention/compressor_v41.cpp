/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/compressor_v41.h"

#include <fmt/core.h>

#include <algorithm>

#include "models/communicator/cp_communicator.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "profiler/profile_event.h"
#include "utils/logger.h"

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
                              ForwardingContext& forwarding_context, const Tensor* projected_input) {
  const int rank = forwarding_context.GetCurrentRank();
  PROFILE_EVENT_SCOPE(compressor_v41_forward, "compressor_v41_forward", rank);

  // x.shape = [total_tokens, hidden_dim]
  const size_t total_tokens = x.shape[0];
  // Used to locate unused workspace buffers
  size_t workspace_offset = 0;

  // Retrieve DSV4.1-specific per-batch compressor data from the attention info hierarchy.
  const auto& model_input = forwarding_context.GetModelInput();
  auto& compressor =
      static_cast<DeepSeekV41SharedAttentionMeta&>(*model_input->shared_attention_meta).shared_compressor_v41;
  const auto& batch = compressor.batch;

  Tensor& layer_kv_cache_ptr = model_input->shared_attention_meta->GetStandard()->layer_kv_cache_ptr;

  if (compress_ratio_ == 1) {
    // ── ratio 1 ───────────────────────────────────────────────────────────────

    // Step 1: proj_out = wkv_proj_(x)
    // Input: x [T, hidden_dim], Output: proj_out [T, head_dim]
    Tensor proj_out =
        projected_input ? *projected_input : workspace.GetView({total_tokens, head_dim_}, workspace_offset);
    if (!projected_input) {
      STATUS_CHECK_RETURN(proj_->Forward(x, proj_out));
    }

    // Step 2: kv_compressed_output = C1(proj_out)
    // RMSNorm + latent publish + RoPE tail + compressed-KV store.
    STATUS_CHECK_RETURN(compressor_layer_->ForwardC1(&proj_out, &norm_weight_, &batch.positions_tensor,
                                                     &layer_kv_cache_ptr, &batch.c1_out_loc_tensor,
                                                     &kv_compressed_output));
  } else {
    // ── ratio 2 ───────────────────────────────────────────────────────────────
    // Step 1: kv_score = wkv_gate_proj_(x)
    // Input: x [T, hidden_dim], Output: kv_score [T, 2 * head_dim]
    Tensor kv_score_input =
        projected_input ? *projected_input : workspace.GetView({total_tokens, 2 * head_dim_}, workspace_offset);
    workspace_offset += kv_score_input.GetElementNumber();
    if (!projected_input) {
      STATUS_CHECK_RETURN(proj_->Forward(x, kv_score_input));
    }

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
#ifdef ENABLE_KUNLUN
    STATUS_CHECK_RETURN(compressor_layer_->ForwardC2Decode(&kv_score_input, &norm_weight_, &layer_kv_cache_ptr,
                                                           batch, &kv_compressed_output));
#else
    auto compress = [&](const CompressorBatchMeta& meta) -> Status {
      if (meta.token_num == 0) return Status();
      KLLM_CHECK_WITH_INFO(meta.prepared, "V4.1 compressor metadata was not prepared");
      Tensor scores = kv_score_input.GetView({meta.token_num, kv_score_input.shape[1]},
                                             meta.token_offset * kv_score_input.shape[1]);
      Tensor output = kv_compressed_output.GetView({meta.token_num, head_dim_}, meta.token_offset * head_dim_);
      if (meta.type == CompressorBatchMeta::Type::kDecode) {
        return compressor_layer_->ForwardC2Decode(&scores, &meta.positions_tensor, &meta.indices_tensor,
                                                  &meta.layer_state_ptr_tensor, meta.ring_size, &norm_weight_,
                                                  &layer_kv_cache_ptr, &meta.c2_out_loc_tensor, &output);
      }
      return compressor_layer_->ForwardC2Prefill(&scores, &meta.positions_tensor, &meta.indices_tensor,
                                                 &meta.layer_state_ptr_tensor, meta.ring_size, &norm_weight_,
                                                 &layer_kv_cache_ptr, &meta.c2_out_loc_tensor, &output);
    };
    STATUS_CHECK_RETURN(compress(compressor.prefill));
    STATUS_CHECK_RETURN(compress(compressor.decode));
#endif
  }

  // Correctly set the output shape
  kv_compressed_output.shape = {total_tokens, head_dim_};  // Uncompressed tokens remain in place

  return Status();
}

#ifdef ENABLE_KUNLUN
Status CompressorV41::ForwardPcp(const Tensor& projected, const Tensor& projection_scratch, const Tensor& workspace,
                                 Tensor& compressed, CpCommunicator& communicator,
                                 ForwardingContext& forwarding_context) {
  return ForwardPcpImpl(projected, projection_scratch, workspace, compressed, communicator, forwarding_context, false);
}

Status CompressorV41::ForwardPcpPrepared(const Tensor& full_projection, const Tensor& workspace, Tensor& compressed,
                                         CpCommunicator& communicator, ForwardingContext& context) {
  return ForwardPcpImpl(full_projection, /* unused projection_scratch */ full_projection, workspace, compressed,
                        communicator, context, true);
}

Status CompressorV41::ForwardPcpImpl(const Tensor& projected, const Tensor& projection_scratch, const Tensor& workspace,
                                     Tensor& compressed, CpCommunicator& communicator,
                                     ForwardingContext& forwarding_context, bool prepared) {
  PROFILE_EVENT_SCOPE(compressor_v41_forward, "compressor_v41_pcp_forward", forwarding_context.GetCurrentRank());
  const auto& input = forwarding_context.GetModelInput();
  const auto& flash = input->GetFlashMeta();
  auto& shared = static_cast<DeepSeekV41SharedAttentionMeta&>(input->GetSharedAttentionMeta());
  const auto& meta = shared.shared_compressor_v41.batch;
  const Tensor& cache = shared.GetStandard()->layer_kv_cache_ptr;
  const size_t full_prefill = flash.token_reverse_index.shape[0];
  const size_t full_rows = full_prefill + input->dp_decode_tokens;
  const size_t width = head_dim_;
  // Read the allocation capacity before the reshape below: the C2 AllGatherHidden writes
  // cp_size * pcp_padded_rows rows (padding tail past full_rows is stale, but decoded rows are
  // rewritten by pool(decode) after the gather -- keep that ordering).
  const size_t compressed_capacity_rows = compressed.GetElementNumber() / width;
  compressed.shape = {full_rows, width};
  compressed.dtype = TYPE_BF16;

  auto gather_prefill = [&](const Tensor& local, Tensor& full) {
    return communicator.AllGatherKvWithLocalTail(local, full, flash.token_reverse_index, flash.cp_max_rank_tokens,
                                                 input->dp_context_tokens);
  };
  if (prepared) KLLM_CHECK(projected.shape[0] == full_rows);
  if (compress_ratio_ == 1) {
    if (prepared) {
      // C1 normalization and SP gather have already written the latent into the compressed buffer.
      KLLM_CHECK(projected.GetPtr<void>() == compressed.GetPtr<void>());
      return compressor_layer_->StoreCompressed(compressed, meta.positions_tensor, cache, meta.c1_out_loc_tensor);
    }
    Tensor local_latent = workspace.GetView({projected.shape[0], width});
    STATUS_CHECK_RETURN(compressor_layer_->NormalizeC1(projected, norm_weight_, local_latent));
    STATUS_CHECK_RETURN(gather_prefill(local_latent, compressed));
    return compressor_layer_->StoreCompressed(compressed, meta.positions_tensor, cache, meta.c1_out_loc_tensor);
  }

  // Pool complete pairs on contiguous shards of the narrow projection. The metadata includes
  // the previous in-step row when needed, while the ring supplies a previous-step row.
  KLLM_CHECK(meta.pcp_padded_rows > 0 && meta.token_num == full_rows);
  Tensor full_projection = prepared ? projected : projection_scratch.GetView({full_rows, 2 * width});
  if (!prepared) STATUS_CHECK_RETURN(gather_prefill(projected, full_projection));

  const auto& prefill = meta.pcp_prefill;
  const auto& decode = meta.pcp_decode;
  // local_latent inherits the workspace dtype and is gathered into the BF16 compressed output.
  KLLM_CHECK_WITH_INFO(workspace.dtype == TYPE_BF16,
                       "CompressorV41 PCP scratch workspace must be BF16 to match the compressed output");
  const size_t cast_elements = compressor_dtype_ == TYPE_FP32 ? std::max(prefill.count, decode.count) * 2 * width *
                                                                    sizeof(float) / workspace.GetDTypeSize()
                                                              : 0;
  auto pool = [&](const C2PcpRange& range, Tensor& latent) -> Status {
    if (range.count == 0) return Status();
    const Tensor input = full_projection.GetView({range.count, 2 * width}, range.begin * 2 * width);
    Tensor scores = input;
    if (compressor_dtype_ == TYPE_FP32) {
      scores = workspace.GetView({cast_elements});
      STATUS_CHECK_RETURN(cast_layer_->Forward(&input, 0, 1, 1, &scores));
    }
    return compressor_layer_->PoolC2(scores, norm_weight_, meta, latent, &range);
  };
  Tensor local_latent = workspace.GetView({prefill.count, width}, cast_elements);
  STATUS_CHECK_RETURN(pool(prefill, local_latent));
  Tensor owned = local_latent.GetView({meta.pcp_owned_rows, width}, (meta.pcp_owned_begin - prefill.begin) * width);
  Tensor gathered = compressed;
  const size_t gather_rows = static_cast<size_t>(input->cp_size_) * meta.pcp_padded_rows;
  KLLM_CHECK_WITH_INFO(gather_rows <= compressed_capacity_rows,
                       fmt::format("C2 PCP gather writes {} rows, buffer holds {} (full_rows={})", gather_rows,
                                   compressed_capacity_rows, full_rows));
  STATUS_CHECK_RETURN(communicator.AllGatherHidden(owned, gathered, meta.pcp_padded_rows));
  STATUS_CHECK_RETURN(compressor_layer_->RestorePcpC2State(full_projection, meta));

  if (decode.count > 0) {
    Tensor decode_latent = compressed.GetView({decode.count, width}, decode.begin * width);
    STATUS_CHECK_RETURN(pool(decode, decode_latent));
  }
  return compressor_layer_->StoreCompressed(compressed, meta.positions_tensor, cache, meta.c2_out_loc_tensor);
}
#endif

}  // namespace ksana_llm
