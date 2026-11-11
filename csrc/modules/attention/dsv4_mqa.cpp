/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/dsv4_mqa.h"

#include <fmt/core.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "device/device_utils.h"
#include "layers/flash_dsv4_attention_layer.h"
#include "layers/paged_dsv4_attention_layer.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "pd_v2/prefill/pd_v2_layer_event_tracker.h"
#include "profiler/profile_event.h"
#include "utils/indexer_skip_config.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {

namespace {
}  // namespace

// ─────────────────────────────────────────────────────────────────────────────
// Constructor
// ─────────────────────────────────────────────────────────────────────────────
Dsv4Mqa::Dsv4Mqa(int layer_idx, bool is_neox, LayerCreationContext& creation_context,
                 ModelCreationConfig& model_creation_config, Dsv4AttnBuffer& dsv4_attn_buffer)
    : dsv4_attn_buffer_(dsv4_attn_buffer) {
  layer_idx_ = layer_idx;
  const std::string attn_prefix = fmt::format("model.layers.{}.self_attn", layer_idx);

  const auto* base_cfg = creation_context.base_cfg;
  KLLM_CHECK_WITH_INFO(base_cfg->dsv4_attn != nullptr, "Dsv4Mqa requires a non-null dsv4_attn config");
  KLLM_CHECK_WITH_INFO(base_cfg->quant != nullptr, "Dsv4Mqa requires a non-null quant config");
  const auto& dsv4_attn_config = *base_cfg->dsv4_attn;
  const auto& linear_backend = base_cfg->quant->backend;
  const float layernorm_eps = model_creation_config.layernorm_config.layernorm_eps;

  auto& attn_config = model_creation_config.attn_config;
  // attn_config.idx must be set first
  attn_config.idx = creation_context.pipeline_config.ComputeLocalLayerIdx(
      layer_idx, static_cast<int>(model_creation_config.attn_config.layer_info.base_cfg->num_layer));

  // layer_info.tensor_para_size is GlobalContext::GetAttentionWeightShardSize() (= tp/(dp*cp), set in
  // layer_creation_context.cpp), the same width the weight loader shards attention weights on -- see
  // multihead_latent_attention.cpp for the same derivation. This module's own head/group split must
  // use that width or its buffers and the kernel's head count would describe a different shard than
  // what was actually loaded. Under PCP it is the full head set (CP consumes the token dimension,
  // leaving no rank for a head shard); with CP disabled it equals tp/dp, so the non-CP path is
  // unchanged.
  atp_size_ = attn_config.layer_info.tensor_para_size;
  // Mirrors DeepSeekV4DecoderLayer::dp_grouping_active_: compact layout / all_gather merge only hold
  // for add-card (dcp<=1 && cp>1 && decode_grouping==1); other configs keep the full-batch layout.
  dp_grouping_active_ = (attn_config.layer_info.cp_size > 1 && attn_config.layer_info.dcp_size <= 1 &&
                         creation_context.runtime_config.parallel_basic_config.decode_grouping == 1);

  // ── Dimension fields ────────────────────────────────────────────────────────
  // head_dim = qk_nope_head_dim + qk_rope_head_dim (== v_head_dim for MQA)
  head_dim_ = base_cfg->size_per_head;
  q_lora_rank_ = dsv4_attn_config.q_lora_rank;
  o_lora_rank_ = dsv4_attn_config.o_lora_rank;
  KLLM_CHECK_WITH_INFO(base_cfg->head_num % atp_size_ == 0, "head_num must be divisible by atp_size");
  n_local_heads_ = base_cfg->head_num / atp_size_;
  KLLM_CHECK_WITH_INFO(dsv4_attn_config.o_groups % atp_size_ == 0, "o_groups must be divisible by atp_size");
  o_local_groups_ = dsv4_attn_config.o_groups / atp_size_;
  cp_size_ = model_creation_config.attn_config.layer_info.cp_size;
  cp_rank_ = model_creation_config.attn_config.layer_info.cp_rank;
  dcp_size_ = model_creation_config.attn_config.layer_info.dcp_size;
  dcp_rank_ = model_creation_config.attn_config.layer_info.dcp_rank;

  // ── compress_ratio ───────────────────────────────────────────────────────────
  KLLM_CHECK_WITH_INFO(layer_idx >= 0 && layer_idx < static_cast<int>(dsv4_attn_config.compress_ratios.size()),
                       "layer_idx out of bounds for compress_ratios array");
  compress_ratio_ = dsv4_attn_config.compress_ratios[layer_idx];
  kv_cache_dtype_ = attn_config.layer_info.kv_cache_dtype;
  KLLM_CHECK_WITH_INFO(compress_ratio_ == 0 || compress_ratio_ == 4 || compress_ratio_ == 128,
                       "Dsv4Attn requires compress_ratio in {0, 4, 128}");

  // ── Q path weights ───────────────────────────────────────────────────────────
  // wqkv_a: [hidden_size → q_lora_rank + head_dim]
  wqkv_a_proj_ = std::make_unique<Linear>(attn_prefix + ".wqkv_a.weight", creation_context, linear_backend);

  // Parallel q_norm + kv_norm: strided RMSNorm
  qkv_a_norm_ =
      std::make_unique<Layernorm>(attn_prefix + ".q_norm.weight", attn_prefix + ".kv_norm.weight", layernorm_eps,
                                  creation_context, static_cast<int32_t>(q_lora_rank_ + head_dim_));

  // wq_b: [q_lora_rank → n_heads * head_dim], TP column-parallel
  wq_b_proj_ = std::make_unique<Linear>(attn_prefix + ".wq_b.weight", creation_context, linear_backend);

  // ── DSV4 Attention layers ─────────────────────────────────────────────────────
  // Initialize flash (prefill) and paged (decode) DSV4 attention layers
  // following the same pattern as FlashMlaAttention/PagedMlaAttention.
  std::vector<std::any> attention_param;
  attention_param.push_back(attn_config.layer_info.quant_method);                       // quant method
  attention_param.push_back(attn_config.layer_info.base_cfg->layernorm_eps);            // layernorm eps
  attention_param.push_back(attn_config.layer_info.base_cfg->use_qk_norm);              // use_qk_norm
  attention_param.push_back(attn_config.idx);                                           // local layer idx
  attention_param.push_back(attn_config.layer_info.layer_num_on_node);                  // layer_num_on_node
  attention_param.push_back(attn_config.layer_info.base_cfg->max_position_embeddings);  // max_position_embeddings
  // The kernel's num_heads (this parameter) must equal the width the Q buffers are actually laid out
  // with, i.e. n_local_heads_ -- the fused write kernel strides by num_heads_q per token when
  // addressing Q, so any mismatch walks off into neighbouring tokens' data for every row past the
  // first. n_local_heads_ and the weight loader's shard width both derive from
  // attn_config.layer_info.tensor_para_size, so they agree by construction (see the atp_size comment
  // above).
  attention_param.push_back(static_cast<int>(n_local_heads_));                // head_num_per_tp
  attention_param.push_back(attn_config.layer_info.num_kv_heads_per_tp);      // num_kv_heads_per_tp
  attention_param.push_back(attn_config.layer_info.base_cfg->size_per_head);  // size_per_head
  attention_param.push_back(
      attn_config.layer_info.stride_size);  // stride_size (head_num + num_kv_heads * 2) * size_per_head
  attention_param.push_back(attn_config.layer_info.tensor_para_size);            // tensor_para_size
  attention_param.push_back(attn_config.layer_info.kv_cache_dtype);              // kv_cache_dtype
  attention_param.push_back(attn_config.layer_info.k_scales_ptr[layer_idx]);     // k_scale
  attention_param.push_back(attn_config.layer_info.v_scales_ptr[layer_idx]);     // v_scale
  attention_param.push_back(attn_config.layer_info.base_cfg->rotary_embedding);  // rotary_embedding
  attention_param.push_back(compress_ratio_ > 0 ? attn_config.compress_rope_theta
                                                : attn_config.layer_info.base_cfg->rope_theta);  // rope_theta
  // MLA params
  attention_param.push_back(static_cast<uint32_t>(dsv4_attn_config.qk_rope_head_dim));  // qk_rope_head_dim
  attention_param.push_back(
      static_cast<uint32_t>(base_cfg->size_per_head - dsv4_attn_config.qk_rope_head_dim));  // qk_nope_head_dim
  attention_param.push_back(static_cast<uint32_t>(dsv4_attn_config.q_lora_rank));           // q_lora_rank
  attention_param.push_back(static_cast<uint32_t>(0));                        // kv_lora_rank (N/A for MQA)
  attention_param.push_back(static_cast<uint32_t>(base_cfg->size_per_head));  // v_head_dim
  // End MLA params
  attention_param.push_back(is_neox);                                   // is_neox
  attention_param.push_back(attn_config.layer_info.position_encoding);  // position_encoding
  attention_param.push_back(compress_ratio_ > 0 ? attn_config.layer_info.compress_cos_sin_cache_ptr
                                                : attn_config.layer_info.cos_sin_cache_ptr);  // cos_sin_cache
  if (compress_ratio_ > 0) {
    attention_param.push_back(attn_config.layer_info.base_cfg->rope_scaling_factor_config);  // rope_scaling (yarn)
  } else {
    attention_param.push_back(
        RoPEScalingFactor{.use_deepseek_rope = true});  // rope_scaling (default, with deepseek rope kernel)
  }
  attention_param.push_back(attn_config.layer_info.max_batch_size);  // max_batch_size
  // Temperature tuning
  attention_param.push_back(attn_config.layer_info.attn_temperature_tuning);  // attn_temperature_tuning
  attention_param.push_back(attn_config.layer_info.attn_scale);               // attn_scale
  attention_param.push_back(attn_config.layer_info.floor_scale);              // floor_scale

  // Flash attention (prefill)
  std::vector<std::any> flash_attention_param = attention_param;
  flash_attention_param.push_back(true);  // is_multi_token
  flash_attention_param.push_back(attn_config.layer_info.mrope_section_ptr);
  flash_attention_param.push_back(attn_config.layer_info.base_cfg->enable_qk_pre_norm_before_rotary_pos);
  flash_attention_param.push_back(compress_ratio_);  // dsv4 specific (append last)

  flash_dsv4_attention_layer_ = std::make_unique<FlashDsv4AttentionLayer>();
  flash_dsv4_attention_layer_->Init(flash_attention_param, creation_context.runtime_config, creation_context.context,
                                    creation_context.rank);
  flash_dsv4_attention_layer_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(flash_dsv4_attention_layer_->GetWorkspaceSize()));

  // Paged attention (decode)
  std::vector<std::any> paged_attention_param = attention_param;
  paged_attention_param.push_back(false);    // is_multi_token
  paged_attention_param.push_back(nullptr);  // mrope_section_ptr
  paged_attention_param.push_back(attn_config.layer_info.base_cfg->enable_qk_pre_norm_before_rotary_pos);
  paged_attention_param.push_back(compress_ratio_);  // dsv4 specific (append last)

  paged_dsv4_attention_layer_ = std::make_unique<PagedDsv4AttentionLayer>();
  paged_dsv4_attention_layer_->Init(paged_attention_param, creation_context.runtime_config, creation_context.context,
                                    creation_context.rank);
  paged_dsv4_attention_layer_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(paged_dsv4_attention_layer_->GetWorkspaceSize()));

  // ── Attention sink weight ─────────────────────────────────────────────────────
  attn_sink_weight_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".attn_sink");

  // ── Output path weights ──────────────────────────────────────────────────────
  // wo_a: group-wise Bmm, weight shape [n_local_groups, o_lora_rank, head_dim * n_local_heads / n_local_groups]
  wo_a_bmm_ = std::make_unique<Bmm>(attn_prefix + ".wo_a.weight", creation_context, linear_backend);

  // wo_b: [n_groups * o_lora_rank → hidden_size], TP row-parallel
  wo_b_proj_ = std::make_unique<Linear>(attn_prefix + ".wo_b.weight", creation_context, linear_backend);

  // ── Compressor / C4Indexer (production modules from modules/attention/) ──────
  if (compress_ratio_ > 0) {
    compressor_ =
        std::make_unique<Compressor>(layer_idx_, /*is_in_indexer=*/false, creation_context, model_creation_config);
  }
  if (compress_ratio_ == 4) {
    const std::unordered_set<int> indexer_skip_layers = GetIndexerSkipLayers(
        attn_config.layer_info.base_cfg->num_layer, attn_config.layer_info.base_cfg->num_nextn_predict_layers,
        attn_config.layer_info.dsa->index_skip_topk_offset, attn_config.layer_info.dsa->index_topk_freq,
        attn_config.layer_info.dsa->index_share_for_mtp_iteration, attn_config.layer_info.dsv4_compress_ratios_ptr);
    if (!indexer_skip_layers.count(layer_idx_)) {
      c4_indexer_ = std::make_unique<C4Indexer>(layer_idx_, creation_context, model_creation_config);
    }
  }

  // Save the finalised local layer index (attn_config.idx is fully resolved by now).
  local_layer_idx_ = attn_config.idx;
}

Status Dsv4Mqa::CreateBuffers(BufferManager* buffer_mgr, const AttentionCreationConfig& attn_config,
                              const RuntimeConfig& runtime_config, Dsv4AttnBuffer& dsv4_attn_buffer) {
  const DataType weight_type = attn_config.layer_info.base_cfg->weight_data_type;
  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t head_dim = attn_config.layer_info.base_cfg->size_per_head;
  const size_t index_n_heads = attn_config.layer_info.dsa->index_n_heads;
  const size_t index_head_dim = attn_config.layer_info.dsa->index_head_dim;

  // PCP only (see Dsv4AttnBuffer::cp_full_x_buffer's comment); zero-sized otherwise.
  //
  // per_rank_max_tokens: the scheduler (schedule_config_parser.cpp) sizes max_step_token_num with
  // no knowledge of attn_cp_size -- it is the GLOBAL per-step token budget, not a per-rank one.
  // CpCoordinator::PartitionZigzag (cp_coordinator.cpp) then splits that budget close to evenly
  // across cp_size ranks, so each rank's real worst-case local token count is max_token_num /
  // cp_size, not max_token_num itself. The "+ 2 * max_batch_size" term covers PartitionZigzag's
  // per-request rounding slack: each request's low/high zigzag chunk can each round up by at most
  // one token for a given rank, and a step's batch can hold up to max_batch_size requests, so the
  // worst-case rank can accumulate up to 2 * max_batch_size tokens above the exact average. Sizing
  // cp_full_tokens/cp_local_* off plain max_token_num (as before) silently assumed every rank
  // could independently reach the FULL step budget -- wasting up to cp_size-fold more memory than
  // needed on cp_full_tokens, and unconditionally paying the cp_local_* cost even with cp_size <= 1.
  const size_t cp_size = attn_config.layer_info.cp_size;
  const size_t hidden_units = attn_config.layer_info.base_cfg->hidden_units;
  const size_t per_rank_max_tokens =
      cp_size > 1 ? DivRoundUp<size_t>(max_token_num, cp_size) + 2 * static_cast<size_t>(runtime_config.max_batch_size)
                 : max_token_num;
  const size_t cp_full_tokens = cp_size > 1 ? cp_size * per_rank_max_tokens : 0;
  // This rank's own row count after ScatterToLocal -- zero-sized when cp_size <= 1, matching
  // cp_full_tokens above (the cp_local_* buffers below were previously allocated unconditionally).
  const size_t cp_local_tokens = cp_size > 1 ? per_rank_max_tokens : 0;

  // kv_compressed_output_buffer/cp_full_kv_compressed_buffer (and q_indexer_buffer/
  // cp_full_q_indexer_buffer just below) are mutually exclusive within any single Forward() call:
  // Forward's compressor_/c4_indexer_ sections each branch on the same `cp_active` bool (cp_size > 1
  // *and* this step has prefill work) and write ONLY the cp_full_* view when active, ONLY the plain
  // view otherwise -- so even on a model with cp_size > 1, a pure-decode step still uses the plain
  // view (cp_full_tokens would otherwise sit idle that step) while a step with prefill uses the
  // cp_full_* view (the plain view sits idle). Both call sites (compressor.cpp, c4_indexer.cpp)
  // reshape the tensor they're given via GetView at the actual per-call token count rather than
  // relying on the shape recorded here, so one capacity-sized allocation safely backs both logical
  // views -- the narrower one is simply never read past its own bound.
  const size_t kv_compressed_capacity = std::max(max_token_num, cp_full_tokens) * head_dim;
  TensorBuffer* kv_compressed_shared_buffer = buffer_mgr->CreateBufferTensor(
      "dsv4_attn_buffer.kv_compressed_output_buffer", {kv_compressed_capacity}, weight_type);
  dsv4_attn_buffer.kv_compressed_output_buffer = kv_compressed_shared_buffer;
  dsv4_attn_buffer.cp_full_kv_compressed_buffer = kv_compressed_shared_buffer;

  const size_t q_indexer_capacity = std::max(max_token_num, cp_full_tokens) * index_n_heads * index_head_dim;
  TensorBuffer* q_indexer_shared_buffer =
      buffer_mgr->CreateBufferTensor("dsv4_attn_buffer.q_indexer_buffer", {q_indexer_capacity}, weight_type);
  dsv4_attn_buffer.q_indexer_buffer = q_indexer_shared_buffer;
  dsv4_attn_buffer.cp_full_q_indexer_buffer = q_indexer_shared_buffer;

  dsv4_attn_buffer.cp_full_x_buffer =
      buffer_mgr->CreateBufferTensor("dsv4_attn_buffer.cp_full_x_buffer", {cp_full_tokens * hidden_units}, weight_type);
  dsv4_attn_buffer.cp_full_q_a_buffer = buffer_mgr->CreateBufferTensor(
      "dsv4_attn_buffer.cp_full_q_a_buffer", {cp_full_tokens * attn_config.layer_info.base_cfg->dsv4_attn->q_lora_rank},
      weight_type);
  dsv4_attn_buffer.cp_full_topk_indices_buffer =
      buffer_mgr->CreateBufferTensor("dsv4_attn_buffer.cp_full_topk_indices_buffer",
                                     {cp_full_tokens * attn_config.layer_info.dsa->index_topk}, TYPE_INT32);
  // c4_indexer_/compressor_ carve their workspace out of this shared buffer (C4Indexer::Forward,
  // Compressor::Forward). Sizing it off hidden_units under-counts: the compressor's kv_score_input
  // plus its same-size fp32 scratch reach 6*coff*size_per_head elements/token (coff<=2 for c4, so
  // 12*head_dim = 6144), and the indexer reaches index_head_dim + index_n_heads*(index_head_dim/2+4)
  // = 4480. Overflow here on a long-prefill CP step pushes the indexer's q_scale_ptr past the buffer
  // into host memory (getDeviceFromPtr c10::Error). Take the max of both.
  const size_t cp_full_workspace_per_token =
      std::max(12 * head_dim, index_head_dim + index_n_heads * (index_head_dim / 2 + 4));
  dsv4_attn_buffer.cp_full_workspace_buffer = buffer_mgr->CreateBufferTensor(
      "dsv4_attn_buffer.cp_full_workspace_buffer", {cp_full_tokens * cp_full_workspace_per_token}, weight_type);

  // Same width the module's own Q buffers use (see Dsv4Mqa's constructor comment on atp_size).
  const size_t n_local_heads = attn_config.layer_info.head_num_per_tp;
  constexpr size_t kMinNumHeads = 64;  // matches FlashDsv4AttentionLayer's expanded-Q width
  dsv4_attn_buffer.cp_full_kv_a_buffer =
      buffer_mgr->CreateBufferTensor("dsv4_attn_buffer.cp_full_kv_a_buffer", {cp_full_tokens * head_dim}, weight_type);
  dsv4_attn_buffer.cp_full_q_buffer = buffer_mgr->CreateBufferTensor(
      "dsv4_attn_buffer.cp_full_q_buffer", {cp_full_tokens * n_local_heads * head_dim}, weight_type);
  dsv4_attn_buffer.cp_full_rotary_pos_buffer =
      buffer_mgr->CreateBufferTensor("dsv4_attn_buffer.cp_full_rotary_pos_buffer", {cp_full_tokens}, TYPE_INT64);
  dsv4_attn_buffer.cp_full_expanded_q_buffer = buffer_mgr->CreateBufferTensor(
      "dsv4_attn_buffer.cp_full_expanded_q_buffer", {cp_full_tokens * kMinNumHeads * head_dim}, weight_type);
  dsv4_attn_buffer.cp_local_expanded_q_buffer = buffer_mgr->CreateBufferTensor(
      "dsv4_attn_buffer.cp_local_expanded_q_buffer", {cp_local_tokens * kMinNumHeads * head_dim}, weight_type);

  // Sized the same way MqaSharedAttentionMeta sizes swa_block_indices_tensor/c128_block_indices_tensor
  // (see MqaSharedAttentionMeta::kSwaSize and the aligned_c128_max computed per-step in
  // deepseek_v4_mqa_builder.cpp): kSwaSize columns for SWA, index_topk columns for C4, and for C128
  // the true worst-case aligned_c128_max = RoundUp(max_seq_len / kC128Ratio, kTopkBlockSize) --
  // a function of the model's max sequence length, NOT of max_step_token_num. The previous
  // max_token_num-wide column sizing both wasted memory whenever max_step_token_num greatly
  // exceeded max_seq_len / kC128Ratio, and -- with no bounds checking in Tensor::GetView -- could
  // silently under-allocate (write past this buffer into whatever memory follows it) whenever
  // max_step_token_num fell below max_seq_len / kC128Ratio, e.g. under chunked prefill where a
  // single long request's aligned_c128_max can exceed one chunk's max_step_token_num.
  constexpr size_t kSwaSize = 128;  // MqaSharedAttentionMeta::kSwaSize
  const size_t aligned_c128_max_worst = RoundUp<size_t>(
      runtime_config.max_seq_len / MqaSharedAttentionMeta::kC128Ratio, MqaSharedAttentionMeta::kTopkBlockSize);
  const size_t index_topk = attn_config.layer_info.dsa->index_topk;
  const size_t swa_bytes = cp_local_tokens * kSwaSize * GetTypeSize(TYPE_INT32);
  const size_t c128_bytes = cp_local_tokens * aligned_c128_max_worst * GetTypeSize(TYPE_INT32);
  const size_t c4_bytes = cp_local_tokens * index_topk * GetTypeSize(TYPE_INT32);
  if (cp_size > 1) {
    // These 4 buffers' combined worst-case footprint (sum of the 4 byte widths below, computed as
    // local_token_count*column_width -- see each field's comment in the header for its column
    // width) must stay within cp_full_expanded_q_buffer's existing capacity (cp_full_tokens *
    // kMinNumHeads * head_dim, from just above) -- at the parameter ranges this model family
    // operates in (per_rank_max_tokens a few thousand to a few ten-thousand tokens, kMinNumHeads=64
    // vs. the 4 buffers' much narrower column widths of a few hundred to low thousands), the
    // kMinNumHeads*head_dim-wide cp_full_expanded_q_buffer capacity is always the larger side of
    // that comparison by at least an order of magnitude -- CreateAliasedBufferTensor's own
    // KLLM_CHECK_WITH_INFO is the actual enforcement if a future parameter change ever violated it.
    dsv4_attn_buffer.cp_local_swa_block_indices_buffer = buffer_mgr->CreateAliasedBufferTensor(
        "dsv4_attn_buffer.cp_local_swa_block_indices_buffer", {cp_local_tokens * kSwaSize}, TYPE_INT32,
        dsv4_attn_buffer.cp_full_expanded_q_buffer, /*byte_offset=*/0);
    dsv4_attn_buffer.cp_local_c128_block_indices_buffer = buffer_mgr->CreateAliasedBufferTensor(
        "dsv4_attn_buffer.cp_local_c128_block_indices_buffer", {cp_local_tokens * aligned_c128_max_worst}, TYPE_INT32,
        dsv4_attn_buffer.cp_full_expanded_q_buffer, /*byte_offset=*/swa_bytes);
    dsv4_attn_buffer.cp_local_c4_topk_indices_buffer = buffer_mgr->CreateAliasedBufferTensor(
        "dsv4_attn_buffer.cp_local_c4_topk_indices_buffer", {cp_local_tokens * index_topk}, TYPE_INT32,
        dsv4_attn_buffer.cp_full_expanded_q_buffer, /*byte_offset=*/swa_bytes + c128_bytes);
    dsv4_attn_buffer.cp_local_rotary_pos_buffer = buffer_mgr->CreateAliasedBufferTensor(
        "dsv4_attn_buffer.cp_local_rotary_pos_buffer", {cp_local_tokens}, TYPE_INT64,
        dsv4_attn_buffer.cp_full_expanded_q_buffer, /*byte_offset=*/swa_bytes + c128_bytes + c4_bytes);
  } else {
    // cp_size <= 1: cp_full_expanded_q_buffer itself is zero-sized (see cp_full_tokens above), so
    // there is nothing to alias into -- fall back to ordinary (zero-sized, since cp_local_tokens is
    // also 0 here) ownership, matching every other cp_local_*/cp_full_* buffer's convention.
    dsv4_attn_buffer.cp_local_swa_block_indices_buffer = buffer_mgr->CreateBufferTensor(
        "dsv4_attn_buffer.cp_local_swa_block_indices_buffer", {cp_local_tokens * kSwaSize}, TYPE_INT32);
    dsv4_attn_buffer.cp_local_c128_block_indices_buffer = buffer_mgr->CreateBufferTensor(
        "dsv4_attn_buffer.cp_local_c128_block_indices_buffer", {cp_local_tokens * aligned_c128_max_worst}, TYPE_INT32);
    dsv4_attn_buffer.cp_local_c4_topk_indices_buffer = buffer_mgr->CreateBufferTensor(
        "dsv4_attn_buffer.cp_local_c4_topk_indices_buffer", {cp_local_tokens * index_topk}, TYPE_INT32);
    dsv4_attn_buffer.cp_local_rotary_pos_buffer =
        buffer_mgr->CreateBufferTensor("dsv4_attn_buffer.cp_local_rotary_pos_buffer", {cp_local_tokens}, TYPE_INT64);
  }

  // Decoder-layer scatter/gather dance scratch (see Dsv4AttnBuffer's comment). Despite the
  // "cp_local_" name, this is NOT per-rank-sized: DeepSeekV4DecoderLayer::Forward stashes the
  // FULL (un-sharded) trunk hidden state here -- hidden_buffer_tensors_0 still carries every
  // token on every rank at the point this buffer is written (see that function's "trunk carries
  // the full sequence on every rank" comment) -- BEFORE narrowing model_input->dp_context_tokens
  // down to this rank's zigzag-local count for the mqa_->Forward call. Using cp_local_tokens
  // (per-rank-sized) here previously under-allocated this buffer and corrupted device memory via
  // MemcpyAsync whenever a single request's token count exceeded cp_local_tokens. Zero-sized
  // when cp_size <= 1, same as the buffers above, but otherwise sized like the trunk-scope
  // max_token_num, not the per-rank cp_local_tokens.
  const size_t cp_trunk_tokens = cp_size > 1 ? max_token_num : 0;
  dsv4_attn_buffer.cp_local_hidden_buffer = buffer_mgr->CreateBufferTensor(
      "dsv4_attn_buffer.cp_local_hidden_buffer", {cp_trunk_tokens * hidden_units}, weight_type);
  dsv4_attn_buffer.cp_local_residual_buffer = buffer_mgr->CreateBufferTensor(
      "dsv4_attn_buffer.cp_local_residual_buffer", {cp_trunk_tokens * hidden_units}, weight_type);
  dsv4_attn_buffer.cp_full_attn_output_buffer = buffer_mgr->CreateBufferTensor(
      "dsv4_attn_buffer.cp_full_attn_output_buffer", {cp_full_tokens * hidden_units}, weight_type);

  // DCP+DSpark two-phase split group scratch (see Dsv4AttnBuffer::dspark_group_expanded_q_buffer's
  // doc comment). Reused sequentially across groups, so sized for one group's worst case: the
  // largest a request's own split count (dcp_mtp_token_index range) can be, i.e. the same draft-
  // token-count bound GetKVCacheOffsetCapacity already uses for the analogous per-request verify
  // bucket. Zero when MTP/EAGLE3/DSpark are all disabled, matching the other DCP-only buffers above.
  const size_t max_dspark_group_size = GetDecodeTokenNumThreshold();
  dsv4_attn_buffer.dspark_group_expanded_q_buffer = buffer_mgr->CreateBufferTensor(
      "dsv4_attn_buffer.dspark_group_expanded_q_buffer", {max_dspark_group_size * kMinNumHeads * head_dim},
      weight_type);

  return Status();
}

Status Dsv4Mqa::Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                        ForwardingContext& forwarding_context, std::shared_ptr<CpCommunicator> cp_communicator,
                        std::shared_ptr<DcpCommunicator> dcp_communicator, bool cp_collective_active) {
  const int rank = forwarding_context.GetCurrentRank();
  const auto& x_tensors = hidden_buffer_tensors_0;  // [T, hidden_size]
  const size_t total_tokens = x_tensors[0].shape[0];
  const size_t hidden_units = x_tensors[0].shape[1];

  PROFILE_EVENT_SCOPE(dsv4_mqa_forward, fmt::format("dsv4_mqa_layer_seq_{}_hidden_units_{}", total_tokens, head_dim_),
                      rank);

  const auto& model_input = forwarding_context.GetModelInput();
  auto& mqa_shared = *model_input->shared_attention_meta->GetMqa();

  // ADP: tokens in the unified batch are laid out contiguously by attention-DP group, and this
  // rank only computes its own group's range [dp_token_offset, dp_token_offset + dp_total).
  // (Aligns with V3 MLA: "Only take tokens assigned to the current dp group".) The
  // attention-output AllReduce spans the full TP group, so rows outside the own range must
  // contribute zeros to reduce_buffer.
  //
  // cp_collective_active is decided once for the whole batch by the caller; do NOT re-derive it
  // from dp_context_tokens, which DeepSeekV4DecoderLayer::Forward has already narrowed to this
  // rank's own zigzag-local count -- a rank holding zero local tokens would otherwise compute
  // cp_active == false and skip the collectives its CP-group peers are blocked in.
  const bool cp_active = cp_size_ > 1 && cp_communicator != nullptr && cp_collective_active;
  const size_t attn_dp_group_id = model_input->attn_dp_group_id_;
  // Compact layout only under add-card decode grouping (the post-attention merge is an all_gather +
  // de-pad and needs each rank's local rows compact); otherwise keep the full-batch absolute group
  // offset so the node-wide AllReduce composes each row from exactly the owning group's contribution.
  // The offset semantics flip with the grouping flag: add-card's attn_dp_group_offsets_ holds
  // DECODE-only counts, whereas the non add-card full-batch offsets_ below counts every row
  // (prefill + decode).
  size_t dp_token_offset = 0;
  if (!dp_grouping_active_) {
    KLLM_CHECK_WITH_INFO(attn_dp_group_id < model_input->attn_dp_group_offsets_.size(),
                         fmt::format("attn dp group {} out of range (offsets size {})", attn_dp_group_id,
                                     model_input->attn_dp_group_offsets_.size()));
    dp_token_offset = static_cast<size_t>(model_input->attn_dp_group_offsets_[attn_dp_group_id]);
  }
  const size_t dp_context_tokens = model_input->dp_context_tokens;
  const size_t dp_decode_tokens = model_input->dp_decode_tokens;

  const size_t dp_total_tokens = dp_context_tokens + dp_decode_tokens;

  // Only the full-batch (non add-card) layout needs the rows outside this group's range zeroed so
  // the node-wide AllReduce composes each row from exactly the owning group's contribution.
  const bool need_zero_padding =
      !dp_grouping_active_ && forwarding_context.GetModelCommunicator() != nullptr &&
      (dp_token_offset > 0 || dp_total_tokens < total_tokens);

  // Idle rank (no own-group tokens in this batch): skip all attention computation, contributing an
  // empty (0-row) local slice to the post-attention all_gather. (wo_a/wo_b on the raw input would
  // otherwise inject garbage.)
  if (dp_total_tokens == 0) {
    if (forwarding_context.GetModelCommunicator()) {
      if (dp_grouping_active_) {
        // Compact layout: contribute an empty local slice to the post-attention all_gather.
        reduce_buffer_tensors[0].shape = {0, hidden_units};
      } else {
        // Full-batch layout: zero the whole reduce buffer so the node-wide AllReduce composes each
        // row from exactly the owning group's contribution.
        reduce_buffer_tensors[0].shape = {total_tokens, hidden_units};
        MemsetAsync(reduce_buffer_tensors[0].GetPtr<void>(), 0, reduce_buffer_tensors[0].GetTotalBytes(),
                    forwarding_context.GetContext()->device->GetPrimaryComputeStream());
      }
      reduce_buffer_tensors[0].dtype = x_tensors[0].dtype;
    }
    if (cp_active) {
      // This rank's zigzag share of THIS cp_comm group's sequence is empty, but the cp_comm group
      // itself is shared with a peer rank (same ATTN_TP position, different cp_rank -- see
      // ComputeCpGroupTopology's cp_color grouping) that may hold a non-empty share and will issue
      // these same 3 AllGatherKv collectives; NCCL requires every rank in the group to join every
      // call it makes, so this rank must make the identical 3 calls with an empty (0-row) local
      // contribution purely to stay in lockstep -- skipping them here is what left this rank's
      // cp_comm peer waiting forever (see dsv4_mqa.h's cp_collective_active doc comment for the
      // analogous attn_tp_comm hazard this mirrors). The gathered result is discarded: this rank has
      // no attention work to do this step regardless of what the gather returns.
      auto& flash_meta_idle = *model_input->flash_meta;
      CREATE_BUFFER_SCOPE(cp_full_x_tensors_idle, dsv4_attn_buffer_.cp_full_x_buffer);
      CREATE_BUFFER_SCOPE(cp_full_q_a_tensors_idle, dsv4_attn_buffer_.cp_full_q_a_buffer);
      CREATE_BUFFER_SCOPE(cp_full_kv_a_tensors_idle, dsv4_attn_buffer_.cp_full_kv_a_buffer);
      Tensor empty_x = x_tensors[0].GetView({0, hidden_units}, 0);
      Tensor empty_q_a = x_tensors[0].GetView({0, static_cast<size_t>(q_lora_rank_)}, 0);
      Tensor empty_kv_a = x_tensors[0].GetView({0, static_cast<size_t>(head_dim_)}, 0);
      STATUS_CHECK_RETURN(cp_communicator->AllGatherKv(empty_x, cp_full_x_tensors_idle[0],
                                                       flash_meta_idle.token_reverse_index,
                                                       flash_meta_idle.cp_max_rank_tokens));
      STATUS_CHECK_RETURN(cp_communicator->AllGatherKv(empty_q_a, cp_full_q_a_tensors_idle[0],
                                                       flash_meta_idle.token_reverse_index,
                                                       flash_meta_idle.cp_max_rank_tokens));
      STATUS_CHECK_RETURN(cp_communicator->AllGatherKv(empty_kv_a, cp_full_kv_a_tensors_idle[0],
                                                       flash_meta_idle.token_reverse_index,
                                                       flash_meta_idle.cp_max_rank_tokens));
    }
    return Status();
  }

  // View of this group's token rows within the unified-batch input.
  Tensor dp_x = hidden_buffer_tensors_0[0].GetView({dp_total_tokens, hidden_units}, dp_token_offset * hidden_units);

  // ── Step 1: Q path + KV path ──────────────────────────────────────────
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);

  // ── Fused wqkv_a path ───────────────────────────────────────────────────
  // wqkv_a: [T_dp, hidden_size] → [T_dp, q_lora_rank + head_dim] (in hidden_buffer_tensors_1)
  std::vector<Tensor>& qkv_a_tensors = hidden_buffer_tensors_1;
  STATUS_CHECK_RETURN(wqkv_a_proj_->Forward(dp_x, qkv_a_tensors[0]));

  // Parallel RMSNorm: reads strided q_a and kv_a from wqkv_a output, writes contiguous
  //   q_a_input:  ptr = base,               shape = {T_dp, q_lora_rank}, stride = q_lora_rank + head_dim
  //   kv_a_input: ptr = base + q_lora_rank, shape = {T_dp, head_dim},    stride = q_lora_rank + head_dim
  // Place normed q_a/kv_a in reduce_buffer_tensors
  std::vector<Tensor> q_a_tensors{
      reduce_buffer_tensors[0].GetView({dp_total_tokens, static_cast<size_t>(q_lora_rank_)})};
  Tensor kv_a_tensor{reduce_buffer_tensors[0].GetView({dp_total_tokens, static_cast<size_t>(head_dim_)},
                                                      q_a_tensors[0].GetElementNumber())};
  STATUS_CHECK_RETURN(qkv_a_norm_->ForwardParallel(
      qkv_a_tensors[0].GetView({dp_total_tokens, static_cast<size_t>(q_lora_rank_)}),
      qkv_a_tensors[0].GetView({dp_total_tokens, static_cast<size_t>(head_dim_)}, q_lora_rank_), q_a_tensors[0],
      kv_a_tensor));

  // Now hidden_buffer_tensors_1 is free

  // ── PCP (prefill context parallelism) ────────────────────────────────────
  // model_input->dp_context_tokens was already narrowed to this rank's local zigzag prefill count by
  // DeepSeekV4DecoderLayer::Forward (mirrors DeepSeekV3DecoderLayer::Forward's scatter-before/
  // gather-after dance), so dp_x/q_a_tensors/kv_a_tensor above are already LOCAL. compressor_/
  // c4_indexer_ need the FULL sequence (their pooling/indexer windows span every new token this CP
  // group produced this step, not just this rank's own zigzag share), so reconstruct it here before
  // they run. dp_decode_tokens (if any) is untouched by CP and stays out of every gather below.
  //
  // The cp_full_* CREATE_BUFFER_SCOPEs are declared here (function scope, not inside the `if
  // (cp_active)` block below) so full_dp_x/full_q_a/full_kv_a/full_rotary_pos stay valid through the
  // c4_indexer_/compressor_/wq_b_proj_/attention calls further down -- TensorBufferScope's destructor
  // only flips an in_use_ bookkeeping flag (the underlying device memory is unaffected), but ending
  // the scope before those later reads would still violate this buffer's intended acquire/release
  // discipline for any future concurrent user.
  // cp_active was already computed above (before the idle-rank early return, which needs it too).
  auto& flash_meta = *model_input->flash_meta;
  CREATE_BUFFER_SCOPE(cp_full_x_tensors, dsv4_attn_buffer_.cp_full_x_buffer);
  CREATE_BUFFER_SCOPE(cp_full_q_a_tensors, dsv4_attn_buffer_.cp_full_q_a_buffer);
  CREATE_BUFFER_SCOPE(cp_full_kv_a_tensors, dsv4_attn_buffer_.cp_full_kv_a_buffer);
  CREATE_BUFFER_SCOPE(cp_full_rotary_pos_tensors, dsv4_attn_buffer_.cp_full_rotary_pos_buffer);
  // Hoisted here (rather than inside their originating if-blocks below) for the same reason: their
  // outputs (full_topk_indices, full_q) are read again later by RunDsv4AttentionCP.
  CREATE_BUFFER_SCOPE(cp_full_topk_tensors, dsv4_attn_buffer_.cp_full_topk_indices_buffer);
  CREATE_BUFFER_SCOPE(cp_full_q_tensors, dsv4_attn_buffer_.cp_full_q_buffer);
  Tensor full_dp_x = dp_x;
  Tensor full_q_a = q_a_tensors[0];
  Tensor full_kv_a = kv_a_tensor;
  Tensor full_rotary_pos;
  // c4_indexer_'s own CP-active input: defaults to the non-extended full_dp_x/full_q_a (matching
  // what it would get in the non-cp_active branch) but gets widened below to also cover this
  // rank's own decode rows when dp_decode_tokens > 0 (see that block's comment).
  Tensor c4_indexer_x_input = full_dp_x;
  Tensor c4_indexer_q_a_input = full_q_a;
  size_t full_context_tokens = dp_context_tokens;
  if (cp_active) {
    Tensor dp_x_prefill_local = dp_x.GetView({dp_context_tokens, hidden_units}, 0);
    Tensor q_a_prefill_local = q_a_tensors[0].GetView({dp_context_tokens, static_cast<size_t>(q_lora_rank_)}, 0);
    Tensor kv_a_prefill_local = kv_a_tensor.GetView({dp_context_tokens, static_cast<size_t>(head_dim_)}, 0);
    STATUS_CHECK_RETURN(cp_communicator->AllGatherKv(dp_x_prefill_local, cp_full_x_tensors[0],
                                                     flash_meta.token_reverse_index, flash_meta.cp_max_rank_tokens));
    STATUS_CHECK_RETURN(cp_communicator->AllGatherKv(q_a_prefill_local, cp_full_q_a_tensors[0],
                                                     flash_meta.token_reverse_index, flash_meta.cp_max_rank_tokens));
    STATUS_CHECK_RETURN(cp_communicator->AllGatherKv(kv_a_prefill_local, cp_full_kv_a_tensors[0],
                                                     flash_meta.token_reverse_index, flash_meta.cp_max_rank_tokens));
    full_context_tokens = cp_full_x_tensors[0].shape[0];
    full_dp_x = cp_full_x_tensors[0];
    full_q_a = cp_full_q_a_tensors[0];
    full_kv_a = cp_full_kv_a_tensors[0];

    // c4_indexer_/compressor_ below unconditionally also need this rank's own decode rows (both
    // slice their input at an offset keyed by the request-major token count and read
    // dp_decode_tokens more rows past it -- see compressor.cpp's flash_tokens/paged_tokens split,
    // and C4Indexer::Forward's identical total_tokens-wide processing), but full_dp_x/full_q_a only
    // hold the CP-gathered PREFILL rows: AllGatherKv above was built from dp_x's prefill-only slice,
    // and decode bypasses CP entirely (cp_active_this_step's own dp_context_tokens-only gate).
    // Append decode's own (already-correct, local) rows right after the prefill-gathered ones into
    // DEDICATED views (NOT full_dp_x/full_q_a themselves -- wq_b_proj_ further below still needs
    // full_q_a's original prefill-only row count to match full_q_view's) so both modules'
    // token_count+paged_tokens-wide reads land on real data instead of whatever uninitialized/stale
    // bytes follow full_context_tokens in the shared cp_full_x_buffer/cp_full_q_a_buffer scratch --
    // this is the root cause of "decode is correct in isolation but diverges whenever a
    // concurrently-prefilling CP request shares its step" (memory §9.0-§11.0).
    c4_indexer_x_input = full_dp_x;
    c4_indexer_q_a_input = full_q_a;
    if (dp_decode_tokens > 0) {
      Tensor decode_x_src = dp_x.GetView({dp_decode_tokens, hidden_units}, dp_context_tokens * hidden_units);
      c4_indexer_x_input = cp_full_x_tensors[0].GetView({full_context_tokens + dp_decode_tokens, hidden_units}, 0);
      Tensor decode_x_dst =
          c4_indexer_x_input.GetView({dp_decode_tokens, hidden_units}, full_context_tokens * hidden_units);
      MemcpyAsync(decode_x_dst.GetPtr<void>(), decode_x_src.GetPtr<void>(), decode_x_src.GetTotalBytes(),
                  MEMCPY_DEVICE_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());

      Tensor decode_q_a_src =
          q_a_tensors[0].GetView({dp_decode_tokens, static_cast<size_t>(q_lora_rank_)},
                                 dp_context_tokens * static_cast<size_t>(q_lora_rank_));
      c4_indexer_q_a_input = cp_full_q_a_tensors[0].GetView(
          {full_context_tokens + dp_decode_tokens, static_cast<size_t>(q_lora_rank_)}, 0);
      Tensor decode_q_a_dst =
          c4_indexer_q_a_input.GetView({dp_decode_tokens, static_cast<size_t>(q_lora_rank_)},
                                       full_context_tokens * static_cast<size_t>(q_lora_rank_));
      MemcpyAsync(decode_q_a_dst.GetPtr<void>(), decode_q_a_src.GetPtr<void>(), decode_q_a_src.GetTotalBytes(),
                  MEMCPY_DEVICE_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    }

    // Full-sequence rotary positions for FlashDsv4AttentionLayer::ForwardWriteOnly's fused RoPE --
    // built directly from dp_reqs on the host (mirrors the non-CP iota
    // StandardFlashAttentionMetaBuilder::PrepareFlashRotary already computes for this same model
    // family) rather than gathered via NCCL: CpCommunicator::AllGatherKv/AllGatherHidden are
    // hardcoded to the model's float inter_data_type_, not rotary_embedding_pos's int64 dtype.
    std::vector<int64_t> rotary_pos_host(full_context_tokens);
    size_t idx = 0;
    for (const auto* req : flash_meta.dp_reqs) {
      const size_t extend_len = req->GetInputIdsLength();
      const size_t seq_len = req->forwarding_tokens->size();
      const size_t prefix_len = seq_len - extend_len;
      for (size_t p = prefix_len; p < seq_len; ++p) {
        rotary_pos_host[idx++] = static_cast<int64_t>(p);
      }
    }
    full_rotary_pos = cp_full_rotary_pos_tensors[0].GetView({full_context_tokens}, 0);
    // Use the primary compute stream (not GetH2DStream()) -- ForwardWriteOnly's fused RoPE kernel
    // reads full_rotary_pos on the compute stream right after this, with no explicit cross-stream
    // sync between them (unlike attention_meta_builder.cpp's H2D uploads, which are always followed
    // by an explicit StreamSynchronize(GetH2DStream()) before any consumer runs). Copying on the same
    // stream the consumer uses guarantees ordering without a separate sync call.
    MemcpyAsync(full_rotary_pos.GetPtr<void>(), rotary_pos_host.data(), idx * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                forwarding_context.GetContext()->device->GetPrimaryComputeStream());
  }

  // ── C4 Indexer (compress_ratio == 4) ─────────────────────────────────────
  // Left default-constructed (empty) unless compress_ratio_ == 4 && cp_active. Computed here
  // (regardless of whether c4_indexer_ is non-null for THIS layer) so an indexer-skip layer (see
  // GetIndexerSkipLayers) still gets a validly-shaped view onto whatever the most recent real
  // indexer layer already wrote into the shared cp_full_topk_indices_buffer this step, mirroring the
  // non-CP path's direct reuse of the persistent mqa_shared.c4_block_indices_tensor below. Column
  // count comes from that same CP-invariant shared tensor, not cp_full_topk_tensors[0].shape[1] --
  // the latter is only set correctly after an AllGatherKv/GatherFirstDimLayer write touches it, which
  // may not have happened yet the first time this flat BufferManager-allocated buffer is used.
  Tensor full_topk_indices;
  auto& topk_indices_tensor = mqa_shared.c4_block_indices_tensor;
  if (cp_active && compress_ratio_ == 4) {
    // CP-local mode: topk_indices rows shrink to this rank's local tokens (dp_total_tokens) instead
    // of the full group width; the K side (attended history) is still global.
    const size_t topk_rows = CpLocalIndexerEnabled()
                                 ? dp_total_tokens
                                 : full_context_tokens + (dp_decode_tokens > 0 ? dp_decode_tokens : 0);
    full_topk_indices = cp_full_topk_tensors[0].GetView({topk_rows, topk_indices_tensor.shape[1]}, 0);
  }
  if (c4_indexer_) {
    if (cp_active) {
      // Full-sequence output: this rank's local rows are selected out of it (ScatterToLocal) in
      // RunDsv4AttentionCP right before the attention-read phase.
      CREATE_BUFFER_SCOPE(cp_full_q_indexer_tensors, dsv4_attn_buffer_.cp_full_q_indexer_buffer);
      CREATE_BUFFER_SCOPE(cp_full_workspace_tensors, dsv4_attn_buffer_.cp_full_workspace_buffer);
      STATUS_CHECK_RETURN(c4_indexer_->Forward(
          c4_indexer_x_input, c4_indexer_q_a_input, /*workspace*/ cp_full_workspace_tensors[0],
          cp_full_q_indexer_tensors, full_topk_indices, forwarding_context,
          /*dcp_raw_topk_indices=*/nullptr, /*dcp_local_topk_scores=*/nullptr,
          /*dcp_global_topk_positions=*/nullptr, /*dcp_communicator=*/nullptr,
          CpLocalIndexerEnabled() ? &dp_x : nullptr, CpLocalIndexerEnabled() ? &q_a_tensors[0] : nullptr));
      // full_topk_indices' decode rows (appended past full_context_tokens, see
      // c4_indexer_x_input/c4_indexer_q_a_input's comment) are this rank's OWN decode retrieval
      // indices, freshly computed above -- but RunDsv4Attention<PagedDsv4AttentionLayer>'s decode
      // call (unconditional, outside this cp_active branch) reads them from
      // mqa_shared.c4_block_indices_tensor at offset dp_context_tokens (the LOCAL combined-buffer
      // row the decode token actually lives at), not from this temporary cp_full_topk_tensors
      // buffer. Without this copy that read falls on whatever topk_indices_tensor held before this
      // step -- stale state from an earlier step or a different request sharing the same row --
      // which is the second half of the "decode diverges only when sharing its step with a
      // concurrently-prefilling CP request" bug (compressor.cpp's own value was already fixed
      // above; this is C4Indexer's parallel miss, see memory §11.0).
      if (dp_decode_tokens > 0) {
        // decode rows sit at full_context_tokens in the full-seq tensor, but at dp_context_tokens in
        // CP-local mode (where full_topk_indices rows are this rank's local [prefill + decode]).
        const size_t decode_src_offset = CpLocalIndexerEnabled() ? dp_context_tokens : full_context_tokens;
        Tensor decode_topk_src =
            full_topk_indices.GetView({dp_decode_tokens, topk_indices_tensor.shape[1]},
                                      decode_src_offset * topk_indices_tensor.shape[1]);
        Tensor decode_topk_dst =
            topk_indices_tensor.GetView({dp_decode_tokens, topk_indices_tensor.shape[1]},
                                        dp_context_tokens * topk_indices_tensor.shape[1]);
        MemcpyAsync(decode_topk_dst.GetPtr<void>(), decode_topk_src.GetPtr<void>(), decode_topk_src.GetTotalBytes(),
                    MEMCPY_DEVICE_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());
      }
    } else {
      // Pass x [T_dp, hidden_size] and q_a [T_dp, q_lora_rank] (after normed) to c4_indexer.
      // Use hidden_buffer_tensors_1[0] as workspace for c4_indexer intermediates.
      // Output kv_compressed_output_tensor [T_dp, head_dim] and topk_indices [T_dp, index_topk] stored in
      // pre-allocated buffer.
      CREATE_BUFFER_SCOPE(q_indexer_tensors, dsv4_attn_buffer_.q_indexer_buffer);
      STATUS_CHECK_RETURN(c4_indexer_->Forward(
          dp_x, q_a_tensors[0],
          /*workspace*/ hidden_buffer_tensors_1[0], q_indexer_tensors, topk_indices_tensor, forwarding_context,
          /*dcp_raw_topk_indices=*/dcp_communicator != nullptr ? &mqa_shared.dcp_raw_topk_indices_tensor : nullptr,
          /*dcp_local_topk_scores=*/dcp_communicator != nullptr ? &mqa_shared.dcp_local_topk_scores_tensor : nullptr,
          /*dcp_global_topk_positions=*/
          dcp_communicator != nullptr ? &mqa_shared.dcp_global_topk_positions_tensor : nullptr, dcp_communicator));
    }
  }

  // ── Compressor (compress_ratio != 0) ─────────────────────────────────────
  if (compressor_) {
    if (cp_active) {
      CREATE_BUFFER_SCOPE(cp_full_kv_compressed_tensors, dsv4_attn_buffer_.cp_full_kv_compressed_buffer);
      CREATE_BUFFER_SCOPE(cp_full_workspace_tensors, dsv4_attn_buffer_.cp_full_workspace_buffer);
      // Compressor::Forward unconditionally also processes this rank's own decode rows (it slices
      // its input at offset flash_compressor.dp_tokens for paged_compressor->dp_tokens more rows --
      // see compressor.cpp's flash_tokens/paged_tokens split), but full_dp_x only holds the
      // CP-gathered PREFILL rows: AllGatherKv above was built from dp_x's prefill-only slice, and
      // decode bypasses CP entirely (cp_active_this_step's own dp_context_tokens-only gate). Without
      // appending decode's rows here, the compressor's paged_tokens read falls past full_dp_x's
      // valid range into whatever uninitialized/stale bytes follow it in the shared cp_full_x_buffer
      // scratch, so it compresses garbage and persists that into the decode request's long-range
      // KV cache -- every subsequent attention step that retrieves it then attends over garbage.
      // This is the root cause of "decode is correct in isolation but diverges whenever a
      // concurrently-prefilling CP request shares its step" (see memory §9.0 for the full repro).
      Tensor compressor_x_input = full_dp_x;
      if (dp_decode_tokens > 0) {
        Tensor decode_x_src = dp_x.GetView({dp_decode_tokens, hidden_units}, dp_context_tokens * hidden_units);
        compressor_x_input = cp_full_x_tensors[0].GetView({full_context_tokens + dp_decode_tokens, hidden_units}, 0);
        Tensor decode_x_dst =
            compressor_x_input.GetView({dp_decode_tokens, hidden_units}, full_context_tokens * hidden_units);
        MemcpyAsync(decode_x_dst.GetPtr<void>(), decode_x_src.GetPtr<void>(), decode_x_src.GetTotalBytes(),
                    MEMCPY_DEVICE_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());
      }
      STATUS_CHECK_RETURN(compressor_->Forward(compressor_x_input, /*workspace*/ cp_full_workspace_tensors[0],
                                               cp_full_kv_compressed_tensors[0], forwarding_context));
    } else {
      // Pass x [T_dp, hidden_size] to compressor.
      // Use hidden_buffer_tensors_1[0] as workspace for compressor intermediates.
      // Output kv_compressed_output_tensor [T_dp, head_dim] stored in pre-allocated buffer.
      //
      // Scoped to this branch only (unlike the hoisted cp_full_* buffers above, which stay open
      // across the whole Forward() call) because kv_compressed_output_buffer shares its physical
      // allocation with cp_full_kv_compressed_buffer (see Dsv4Mqa::CreateBuffers) -- opening this
      // scope unconditionally before the cp_active branch, as an earlier version did, held the
      // SAME underlying TensorBuffer's in_use_ lock through the cp_active branch too, where
      // cp_full_kv_compressed_buffer's own scope then collided with it ("already in use").
      CREATE_BUFFER_SCOPE(kv_compressed_output_tensors, dsv4_attn_buffer_.kv_compressed_output_buffer);
      STATUS_CHECK_RETURN(compressor_->Forward(dp_x, /*workspace*/ hidden_buffer_tensors_1[0],
                                               kv_compressed_output_tensors[0], forwarding_context));
    }
  }


  // Now hidden_buffer_tensors_0 and hidden_buffer_tensors_1 are free

  // ── wq_b: q_lora → Q ─────────────────────────────────────────────────────
  // wq_b: [T, q_lora_rank] → [T, n_local_heads * head_dim] (in hidden_buffer_tensors_1)
  std::vector<Tensor>& q_tensors = hidden_buffer_tensors_1;
  if (!cp_active) {
    STATUS_CHECK_RETURN(wq_b_proj_->Forward(q_a_tensors[0], q_tensors[0]));
  } else {
    // Under PCP this rank's own PREFILL rows are attended by RunDsv4AttentionCP from full_q (below),
    // so computing their Q locally would be a per-layer GEMM thrown away entirely. Only the decode
    // rows of q_tensors[0] are ever read (the paged branch further down offsets into it by
    // dp_context_tokens), so compute exactly that slice -- at its usual offset, keeping that
    // indexing valid. The shape must still be declared full-width regardless: the decode branch's
    // GetView at the dp_context_tokens offset is bounds-checked against it, and the prefill rows it
    // leaves untouched are never read on this path.
    q_tensors[0].shape = {dp_total_tokens, n_local_heads_ * head_dim_};
    if (dp_decode_tokens > 0) {
      Tensor q_a_decode = q_a_tensors[0].GetView({dp_decode_tokens, static_cast<size_t>(q_lora_rank_)},
                                                 static_cast<size_t>(dp_context_tokens) * q_lora_rank_);
      Tensor q_decode = q_tensors[0].GetView({dp_decode_tokens, n_local_heads_ * head_dim_},
                                             static_cast<size_t>(dp_context_tokens) * n_local_heads_ * head_dim_);
      STATUS_CHECK_RETURN(wq_b_proj_->Forward(q_a_decode, q_decode));
    }
  }

  // Now hidden_buffer_tensors_0 is free

  // PCP: ForwardWriteOnly's fused kernel needs Q and KV at the same (full-sequence) token_num --
  // see FlashDsv4AttentionLayer::ForwardWriteOnly's doc comment -- so widen Q the same way, running
  // wq_b_proj_ again on the gathered full_q_a. (This recomputes Q for tokens whose attention output
  // is discarded after RunDsv4AttentionCP's ScatterToLocal, but wq_b_proj_ is a cheap per-token
  // linear map and the fused write kernel's token_num coupling leaves no cheaper alternative without
  // new CUDA kernel work.)
  Tensor full_q;
  if (cp_active) {
    Tensor full_q_view = cp_full_q_tensors[0].GetView({full_context_tokens, n_local_heads_ * head_dim_}, 0);
    STATUS_CHECK_RETURN(wq_b_proj_->Forward(full_q_a, full_q_view));
    full_q = full_q_view;
  }

  // ── Step 2: DSV4 MQA attention ─────────────────────────────────────────────
  // DSV4 attention layers handle RoPE, KV cache store, and sparse MQA internally.
  // Attention output is written in-place at this group's absolute row range of the unified
  // batch buffer; q/kv are group-local (dense from row 0 of the slice).
  Tensor attn_output = hidden_buffer_tensors_0[0].GetView({dp_total_tokens, n_local_heads_ * head_dim_},
                                                          dp_token_offset * n_local_heads_ * head_dim_);
  const size_t q_stride = n_local_heads_ * head_dim_;
  const size_t kv_stride = head_dim_;

  // cp_active forces this branch even when dp_context_tokens == 0: a rank whose zigzag share is
  // empty still has to join the CP collectives (ScatterToLocal/AllGatherKv) its peers block in.
  // Its local row count is 0, so the per-token work below degenerates harmlessly.
  if (dp_context_tokens > 0 || cp_active) {
    auto& flash_mqa = static_cast<DeepSeekV4FlashAttentionMeta&>(*model_input->flash_meta).mqa;

    if (cp_active) {
      // PCP only shards the prefill sub-range and forbids non-contiguous SWA's pool/buffer pre-post
      // copy dance from mattering here (see the plan file's Part D open questions) -- the write
      // phase inside RunDsv4AttentionCP writes directly into the real SWA pool via
      // layer_swa_kv_cache_ptr_tensor, exactly like the non-CP has_non_contiguous_swa == false case.
      STATUS_CHECK_RETURN(RunDsv4AttentionCP(
          cp_communicator, flash_meta, flash_mqa, full_q, full_kv_a, full_rotary_pos, full_topk_indices, attn_output,
          model_input->shared_attention_meta->GetStandard()->layer_kv_cache_ptr,
          mqa_shared.layer_swa_kv_cache_ptr_tensor, full_context_tokens, dp_context_tokens, forwarding_context));
    } else if (flash_mqa.has_non_contiguous_swa) {
      // Compute the byte offset of this layer's KV data within each pool block.
      // After InitSwaBasePointersIfNeeded: real_layer_ptrs[li] = pool_base + layer_offset.
      const void* swa_pool_base = model_input->flash_meta->dp_reqs[0]->swa_block_base_addr;
      void** real_layer_ptrs = mqa_shared.layer_swa_kv_cache_ptr_tensor.GetPtr<void*>() + 2;
      const size_t layer_offset =
          reinterpret_cast<size_t>(real_layer_ptrs[local_layer_idx_]) - reinterpret_cast<size_t>(swa_pool_base);
      const size_t per_layer = static_cast<size_t>(mqa_shared.per_layer_swa_block_size);

      auto& compute_stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
      // Pre-copy: pool (layer portion) → buffer  (src_offset = layer's byte offset in pool block)
      if (!flash_mqa.swa_pre_copy_src_host.empty()) {
        BatchMemoryD2D(flash_mqa.swa_pre_copy_src_tensor, flash_mqa.swa_pre_copy_dst_tensor, layer_offset,
                       /*dst_offset*/ 0, per_layer, compute_stream);
      }

      STATUS_CHECK_RETURN(RunDsv4Attention<FlashDsv4AttentionLayer>(
          flash_dsv4_attention_layer_.get(), *model_input->flash_meta, flash_mqa, q_tensors[0], kv_a_tensor,
          attn_output, topk_indices_tensor, model_input->shared_attention_meta->GetStandard()->layer_kv_cache_ptr,
          mqa_shared.layer_swa_cache_buffer_ptr_tensor, dp_context_tokens,
          /*token_offset*/ 0, q_stride, kv_stride, dcp_communicator, dcp_rank_,
          &mqa_shared.dcp_global_topk_positions_tensor));

      // Post-copy: buffer → pool (layer portion)  (dst_offset = layer's byte offset in pool block)
      if (!flash_mqa.swa_post_copy_src_host.empty()) {
        BatchMemoryD2D(flash_mqa.swa_post_copy_src_tensor, flash_mqa.swa_post_copy_dst_tensor,
                       /*src_offset*/ 0, layer_offset, per_layer, compute_stream);
      }
    } else {
      STATUS_CHECK_RETURN(RunDsv4Attention<FlashDsv4AttentionLayer>(
          flash_dsv4_attention_layer_.get(), *model_input->flash_meta, flash_mqa, q_tensors[0], kv_a_tensor,
          attn_output, topk_indices_tensor, model_input->shared_attention_meta->GetStandard()->layer_kv_cache_ptr,
          mqa_shared.layer_swa_kv_cache_ptr_tensor, dp_context_tokens,
          /*token_offset*/ 0, q_stride, kv_stride, dcp_communicator, dcp_rank_,
          &mqa_shared.dcp_global_topk_positions_tensor));
    }
  }

  if (dp_decode_tokens > 0) {
    size_t skip_tokens = dp_context_tokens;
    // DSpark's noncausal contract (every split position of a request must see the SAME, complete
    // window) only applies to a kDSpark forward pass -- causal MTP (kNextN/kMain) splits keep the
    // per-meta write-then-attend-immediately order below, which already gives split k exactly the
    // causal "positions <= k" window it needs (see memory
    // project_cp_pcp_verification_checklist.md §56.0). model_input->run_mode is the only signal
    // available here: DeepSeekV4DSparkLayer::Forward reuses the SAME decoder layer (and so the
    // SAME Dsv4Mqa instance) as the main kMain forward for dspark_target_layer_ids layers, without
    // threading run_mode through its own Forward() call.
    const bool is_dspark_pass = (model_input->run_mode == RunMode::kDSpark);

    size_t i = 0;
    while (i < model_input->page_metas.size()) {
      auto& first_meta = *model_input->page_metas[i];

      // A DCP+DSpark split group: a contiguous run of page_metas for the SAME request, each one
      // split position (dcp_mtp_token_index >= 0; see AttentionMetaCreator::BuildAttentionMetas).
      size_t group_end = i + 1;
      if (is_dspark_pass && first_meta.dcp_mtp_token_index >= 0) {
        while (group_end < model_input->page_metas.size()) {
          auto& next_meta = *model_input->page_metas[group_end];
          if (next_meta.dcp_mtp_token_index < 0 || next_meta.dp_reqs.front() != first_meta.dp_reqs.front()) {
            break;
          }
          ++group_end;
        }
      }

      if (group_end == i + 1) {
        // Fast path: ordinary decode, or a causal-MTP split -- unchanged single-phase call.
        auto& paged_mqa = static_cast<DeepSeekV4PagedAttentionMeta&>(first_meta).mqa;
        const size_t current_tokens = first_meta.total_dp_input_ids_len;

        if (paged_mqa.has_non_contiguous_swa) {
          // Mirror the flash has_non_contiguous_swa branch above: the kernel must read/write the
          // buffer (addressed by GetSwaBufferTokenPos' buffer-slot numbering, which PrepareOutLoc /
          // PrepareBlockIndicesAndTopkLengths already produced into this meta's out_loc / block
          // indices), not the pool -- passing the pool pointer here while out_loc holds buffer slot
          // numbers made the kernel read/write essentially random pool bytes (same slot number,
          // wrong physical space), which is exactly why output was correct on some calls and
          // garbage on others: whatever request happened to size the buffer determined how far off
          // the (mis-sized) pool access landed.
          const void* swa_pool_base = first_meta.dp_reqs[0]->swa_block_base_addr;
          void** real_layer_ptrs = mqa_shared.layer_swa_kv_cache_ptr_tensor.GetPtr<void*>() + 2;
          const size_t layer_offset =
              reinterpret_cast<size_t>(real_layer_ptrs[local_layer_idx_]) - reinterpret_cast<size_t>(swa_pool_base);
          const size_t per_layer = static_cast<size_t>(mqa_shared.per_layer_swa_block_size);
          auto& compute_stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();

          if (!paged_mqa.swa_pre_copy_src_host.empty()) {
            BatchMemoryD2D(paged_mqa.swa_pre_copy_src_tensor, paged_mqa.swa_pre_copy_dst_tensor, layer_offset,
                           /*dst_offset*/ 0, per_layer, compute_stream);
          }

          STATUS_CHECK_RETURN(RunDsv4Attention<PagedDsv4AttentionLayer>(
              paged_dsv4_attention_layer_.get(), first_meta, paged_mqa, q_tensors[0], kv_a_tensor, attn_output,
              topk_indices_tensor, model_input->shared_attention_meta->GetStandard()->layer_kv_cache_ptr,
              mqa_shared.layer_swa_cache_buffer_ptr_tensor, current_tokens, skip_tokens, q_stride, kv_stride,
              dcp_communicator, dcp_rank_, &mqa_shared.dcp_global_topk_positions_tensor));

          if (!paged_mqa.swa_post_copy_src_host.empty()) {
            BatchMemoryD2D(paged_mqa.swa_post_copy_src_tensor, paged_mqa.swa_post_copy_dst_tensor,
                           /*src_offset*/ 0, layer_offset, per_layer, compute_stream);
          }
        } else {
          STATUS_CHECK_RETURN(RunDsv4Attention<PagedDsv4AttentionLayer>(
              paged_dsv4_attention_layer_.get(), first_meta, paged_mqa, q_tensors[0], kv_a_tensor, attn_output,
              topk_indices_tensor, model_input->shared_attention_meta->GetStandard()->layer_kv_cache_ptr,
              mqa_shared.layer_swa_kv_cache_ptr_tensor, current_tokens, skip_tokens, q_stride, kv_stride,
              dcp_communicator, dcp_rank_, &mqa_shared.dcp_global_topk_positions_tensor));
        }

        skip_tokens += current_tokens;
        i = group_end;
        continue;
      }

      // Two-phase path: a DSpark noncausal split group of (group_end - i) members, exactly one
      // request each. See RunDsv4AttentionDSparkGroup's doc comment.
      STATUS_CHECK_RETURN(RunDsv4AttentionDSparkGroup(
          *model_input, i, group_end, mqa_shared, q_tensors[0], kv_a_tensor, attn_output, topk_indices_tensor,
          model_input->shared_attention_meta->GetStandard()->layer_kv_cache_ptr, skip_tokens, q_stride, kv_stride,
          dcp_communicator, dcp_rank_, forwarding_context));
      for (size_t j = i; j < group_end; ++j) {
        skip_tokens += model_input->page_metas[j]->total_dp_input_ids_len;
      }
      i = group_end;
    }
  }

  // pd_v2 Prefill: per-layer KV-write hook. DSv4 attention runs through this
  // Dsv4Mqa module (FlashDsv4AttentionLayer), NOT flash_mla_attention_layer, so
  // the PdV2 layer-progress hook must be replicated here. Without it the tracker
  // never observes any layer completing → the final-layer barrier never fires →
  // KV is never RDMA-written back and the barrier is never reported → the engine
  // side PdV2PrefillCompletion never gets barrier_done → SendPrefillComplete is
  // never sent → the Decode peer hangs forever in preprocessing. IsActive()
  // gates this to Prefill-role executors that wired the PdV2 tracker; it is a
  // no-op on Decode / non-pd_v2 processes. The PdV2 dispatcher's OnLayerComplete
  // gates on the NODE-LOCAL layer count (resolved_config_.num_layers), so the hook
  // must report the node-local index — NOT the global layer_idx_. On the entry
  // stage (lower_layer_idx=0) local == global so this is a no-op there, but on a PP
  // worker stage the global index (e.g. 2) is >= the node-local count and would be
  // silently dropped by OnLayerComplete, so its KV/compressor state would never be
  // dispatched and the kv-done barrier would never fire (matches flash_mla, which
  // reports its layer's node-local layer_index_).
  auto pd_v2_tracker = Singleton<pd_v2::PdV2LayerEventTracker>::GetInstance();
  if (pd_v2_tracker->IsActive()) {
    pd_v2_tracker->RecordLayerProgress(rank, local_layer_idx_,
                                       forwarding_context.GetContext()->device->GetPrimaryComputeStream());
  }

  // Reshape for group-wise Bmm: [T_dp, n_local_heads * head_dim] → [T_dp, n_local_groups, d_per_group]
  const size_t d_per_group = n_local_heads_ * head_dim_ / o_local_groups_;
  attn_output.shape = {dp_total_tokens, o_local_groups_, d_per_group};

  // Now hidden_buffer_tensors_1 and reduce_buffer_tensors are free

  // ── Step 3: Output path ─────────────────────────────────────────────────────
  // wo_a Bmm: [T_dp, n_local_groups, d_per_group] × [n_local_groups, d_per_group, o_lora_rank]
  //         → [T_dp, n_local_groups, o_lora_rank]
  STATUS_CHECK_RETURN(wo_a_bmm_->Forward(attn_output, hidden_buffer_tensors_1[0]));

  // Flatten for wo_b: [T_dp, n_local_groups * o_lora_rank]
  hidden_buffer_tensors_1[0].shape = {dp_total_tokens, o_local_groups_ * o_lora_rank_};

  // wo_b: [T_dp, n_local_groups * o_lora_rank] → [T_dp, hidden_size]
  // TP mode: write this group's partial output into its own compact row range [0, dp_total_tokens)
  // of the reduce buffer. No zero-padding: the cross-group merge is now an all_gather + de-pad, not
  // an all_reduce over a full-batch layout, so rows outside the own range no longer need to be zero.
  if (atp_size_ == 1) {
    // attn_tp=1 (KLLM_PCP_OPT_ATTN_TP1): wo_b output is complete (no head shard to merge), so write
    // it straight into this rank's own compact dp-token range of the hidden buffer. Same compact
    // offset as the TP path below; no zero-padding or AllReduce.
    Tensor dp_hidden_out =
        hidden_buffer_tensors_0[0].GetView({dp_total_tokens, hidden_units}, dp_token_offset * hidden_units);
    STATUS_CHECK_RETURN(wo_b_proj_->Forward(hidden_buffer_tensors_1[0], dp_hidden_out));
  } else if (forwarding_context.GetModelCommunicator()) {
    if (dp_grouping_active_) {
      // Compact layout: write into the compact [0, dp_total_tokens) range; the all_gather + de-pad
      // merge handles the cross-group composition.
      reduce_buffer_tensors[0].shape = {dp_total_tokens, hidden_units};
    } else {
      // Full-batch layout: write at the absolute group offset; rows outside the range are zeroed so
      // the node-wide AllReduce composes each row from exactly the owning group's contribution.
      reduce_buffer_tensors[0].shape = {total_tokens, hidden_units};
      if (need_zero_padding) {
        MemsetAsync(reduce_buffer_tensors[0].GetPtr<void>(), 0, reduce_buffer_tensors[0].GetTotalBytes(),
                    forwarding_context.GetContext()->device->GetPrimaryComputeStream());
      }
    }
    reduce_buffer_tensors[0].dtype = x_tensors[0].dtype;
    Tensor dp_reduce_out =
        reduce_buffer_tensors[0].GetView({dp_total_tokens, hidden_units}, dp_token_offset * hidden_units);
    STATUS_CHECK_RETURN(wo_b_proj_->Forward(hidden_buffer_tensors_1[0], dp_reduce_out));
  } else {
    STATUS_CHECK_RETURN(wo_b_proj_->Forward(hidden_buffer_tensors_1[0], hidden_buffer_tensors_0[0]));
  }

  return Status();
}

template <typename LayerT>
Status Dsv4Mqa::RunDsv4Attention(LayerT* attention_layer, StandardAttentionMeta& model_input_info,
                                 MqaAttentionMeta& mqa_input_info, Tensor& q_tensor, Tensor& kv_tensor,
                                 Tensor& attn_output, Tensor& topk_indices_tensor, Tensor& layer_kv_cache_ptr,
                                 Tensor& layer_swa_kv_cache_ptr_tensor, size_t token_count, size_t token_offset,
                                 size_t q_stride, size_t kv_stride, std::shared_ptr<DcpCommunicator> dcp_communicator,
                                 int dcp_rank, Tensor* dcp_global_topk_positions) {
  Tensor current_q = q_tensor.GetView({token_count, q_stride}, token_offset * q_stride);
  Tensor current_kv = kv_tensor.GetView({token_count, kv_stride}, token_offset * kv_stride);
  Tensor current_output = attn_output.GetView({token_count, q_stride}, token_offset * q_stride);

  auto& model_mla = *model_input_info.GetMLA();
  Tensor& tile_sched_meta = compress_ratio_ == 0   ? model_mla.tile_scheduler_metadata
                            : compress_ratio_ == 4 ? mqa_input_info.c4_tile_scheduler_metadata
                                                   : mqa_input_info.c128_tile_scheduler_metadata;
  Tensor& num_splits = compress_ratio_ == 0   ? model_mla.num_splits
                       : compress_ratio_ == 4 ? mqa_input_info.c4_num_splits
                                              : mqa_input_info.c128_num_splits;

  // Declare here so lifetime spans past the if-blocks below
  Tensor c4_extra_indices_view;
  Tensor c4_dcp_global_positions_view;

  Dsv4AttentionInputs inputs;
  inputs.rotary_embedding_pos = &model_input_info.rotary_embedding_pos;
  inputs.q = &current_q;
  inputs.kv = &current_kv;
  inputs.layer_swa_kv_cache = &layer_swa_kv_cache_ptr_tensor;
  inputs.tile_scheduler_metadata = &tile_sched_meta;
  inputs.num_splits = &num_splits;
  inputs.attn_sink = &attn_sink_weight_;
  inputs.raw_out_loc = &mqa_input_info.raw_out_loc_tensor;
  inputs.swa_indices = &mqa_input_info.swa_block_indices_tensor;
  if (compress_ratio_ > 0) {
    inputs.layer_extra_kv_cache = &layer_kv_cache_ptr;
    if (compress_ratio_ == 4) {
      c4_extra_indices_view = topk_indices_tensor.GetView({token_count, topk_indices_tensor.shape[1]},
                                                          token_offset * topk_indices_tensor.shape[1]);
      inputs.extra_indices = &c4_extra_indices_view;
    } else {  // compress_ratio_ == 128
      inputs.extra_indices = &mqa_input_info.c128_block_indices_tensor;
      inputs.extra_topk_length = &mqa_input_info.c128_topk_lengths_tensor;
      // C128: the kernel emitted GLOBAL LOGICAL chunk ids (one per column) into a separate tensor,
      // so the DCP filter can drop chunks owned by other ranks and localize the rest.
      if (mqa_input_info.c128_global_positions_tensor.GetElementNumber() > 0) {
        inputs.dcp_extra_global_positions = &mqa_input_info.c128_global_positions_tensor;
      }
    }
  }
  if (dcp_communicator != nullptr) {
    inputs.dcp_communicator = dcp_communicator.get();
    inputs.dcp_rank = dcp_rank;
    // Both compressed-KV read paths localize their global positions through the same per-request
    // block table of the main KV pool (see InvokeFilterDcpTopKToLocalSlots).
    inputs.extra_block_table = &model_input_info.block_table;
    // Flash-only indirection (see Dsv4AttentionInputs::dcp_batch_indices); empty/unpopulated on
    // the paged (decode) path, where PagedDsv4AttentionLayer never reads this field.
    inputs.dcp_batch_indices = &model_input_info.dcp_batch_indices;
    // C4: reuse the cross-rank merge output slice for this request group.
    if (compress_ratio_ == 4 && dcp_global_topk_positions != nullptr &&
        dcp_global_topk_positions->GetElementNumber() > 0) {
      c4_dcp_global_positions_view = dcp_global_topk_positions->GetView(
          {token_count, dcp_global_topk_positions->shape[1]}, token_offset * dcp_global_topk_positions->shape[1]);
      inputs.dcp_extra_global_positions = &c4_dcp_global_positions_view;
    }
  }
  STATUS_CHECK_RETURN(attention_layer->Forward(inputs, &current_output));
  tile_sched_meta.shape[2] = 1;  // Mark tile_scheduler_metadata as initialized

  return Status();
}

// Explicit template instantiations
template Status Dsv4Mqa::RunDsv4Attention<FlashDsv4AttentionLayer>(FlashDsv4AttentionLayer*, StandardAttentionMeta&,
                                                                   MqaAttentionMeta&, Tensor&, Tensor&, Tensor&,
                                                                   Tensor&, Tensor&, Tensor&, size_t, size_t, size_t,
                                                                   size_t, std::shared_ptr<DcpCommunicator>, int,
                                                                   Tensor*);
template Status Dsv4Mqa::RunDsv4Attention<PagedDsv4AttentionLayer>(PagedDsv4AttentionLayer*, StandardAttentionMeta&,
                                                                   MqaAttentionMeta&, Tensor&, Tensor&, Tensor&,
                                                                   Tensor&, Tensor&, Tensor&, size_t, size_t, size_t,
                                                                   size_t, std::shared_ptr<DcpCommunicator>, int,
                                                                   Tensor*);

Status Dsv4Mqa::RunDsv4AttentionDSparkGroup(ModelInput& model_input, size_t group_start, size_t group_end,
                                            MqaSharedAttentionMeta& mqa_shared, Tensor& q_tensor, Tensor& kv_tensor,
                                            Tensor& attn_output, Tensor& topk_indices_tensor,
                                            Tensor& layer_kv_cache_ptr, size_t group_token_offset, size_t q_stride,
                                            size_t kv_stride, std::shared_ptr<DcpCommunicator> dcp_communicator,
                                            int dcp_rank, ForwardingContext& forwarding_context) {
  constexpr size_t kMinNumHeads = 64;  // matches FlashDsv4AttentionLayer's expanded-Q width
  const size_t group_size = group_end - group_start;

  CREATE_BUFFER_SCOPE(group_expanded_q_tensors, dsv4_attn_buffer_.dspark_group_expanded_q_buffer);
  Tensor group_expanded_q = group_expanded_q_tensors[0].GetView({group_size, kMinNumHeads * head_dim_}, 0);

  // has_non_contiguous_swa is identical (true) across every member of the group -- DCP (the only
  // way a group this large ever forms) always forces it (DetectNonContiguousSwa). Only the
  // group's first member carries a non-empty pre/post-copy list; PrepareMqaPaged's
  // swa_buffer_split_cache_* caching reserves the shared SWA buffer region and queues the D2D
  // copies ONCE per group (k=0), covering every member's shared window -- see its doc comment.
  auto& first_mqa = static_cast<DeepSeekV4PagedAttentionMeta&>(*model_input.page_metas[group_start]).mqa;
  const void* swa_pool_base = model_input.page_metas[group_start]->dp_reqs[0]->swa_block_base_addr;
  void** real_layer_ptrs = mqa_shared.layer_swa_kv_cache_ptr_tensor.GetPtr<void*>() + 2;
  const size_t layer_offset =
      reinterpret_cast<size_t>(real_layer_ptrs[local_layer_idx_]) - reinterpret_cast<size_t>(swa_pool_base);
  const size_t per_layer = static_cast<size_t>(mqa_shared.per_layer_swa_block_size);
  auto& compute_stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();

  if (!first_mqa.swa_pre_copy_src_host.empty()) {
    BatchMemoryD2D(first_mqa.swa_pre_copy_src_tensor, first_mqa.swa_pre_copy_dst_tensor, layer_offset,
                   /*dst_offset*/ 0, per_layer, compute_stream);
  }

  // Phase A: write every member's KV first -- no collective, no attend (see
  // PagedDsv4AttentionLayer::ForwardWriteOnly's doc comment).
  size_t token_offset = group_token_offset;
  for (size_t j = group_start; j < group_end; ++j) {
    auto& meta_j = *model_input.page_metas[j];
    auto& mqa_j = static_cast<DeepSeekV4PagedAttentionMeta&>(meta_j).mqa;
    const size_t tokens_j = meta_j.total_dp_input_ids_len;

    Tensor current_q = q_tensor.GetView({tokens_j, q_stride}, token_offset * q_stride);
    Tensor current_kv = kv_tensor.GetView({tokens_j, kv_stride}, token_offset * kv_stride);
    Tensor member_expanded_q = group_expanded_q.GetView({tokens_j, kMinNumHeads * head_dim_},
                                                        (j - group_start) * kMinNumHeads * head_dim_);

    Dsv4AttentionInputs write_inputs;
    write_inputs.rotary_embedding_pos = &meta_j.rotary_embedding_pos;
    write_inputs.q = &current_q;
    write_inputs.kv = &current_kv;
    write_inputs.layer_swa_kv_cache = &mqa_shared.layer_swa_cache_buffer_ptr_tensor;
    write_inputs.raw_out_loc = &mqa_j.raw_out_loc_tensor;
    STATUS_CHECK_RETURN(paged_dsv4_attention_layer_->ForwardWriteOnly(write_inputs, &member_expanded_q));

    token_offset += tokens_j;
  }

  // Phase B: attend every member, now that the whole group's KV is visible to all of them.
  token_offset = group_token_offset;
  for (size_t j = group_start; j < group_end; ++j) {
    auto& meta_j = *model_input.page_metas[j];
    auto& mqa_j = static_cast<DeepSeekV4PagedAttentionMeta&>(meta_j).mqa;
    const size_t tokens_j = meta_j.total_dp_input_ids_len;

    Tensor current_output = attn_output.GetView({tokens_j, q_stride}, token_offset * q_stride);
    Tensor member_expanded_q = group_expanded_q.GetView({tokens_j, kMinNumHeads * head_dim_},
                                                        (j - group_start) * kMinNumHeads * head_dim_);

    // Declared here so lifetime spans the ForwardAttendOnly call below.
    Tensor c4_extra_indices_view;
    Tensor c4_dcp_global_positions_view;

    Dsv4AttentionInputs attend_inputs;
    attend_inputs.rotary_embedding_pos = &meta_j.rotary_embedding_pos;
    attend_inputs.layer_swa_kv_cache = &mqa_shared.layer_swa_cache_buffer_ptr_tensor;
    attend_inputs.attn_sink = &attn_sink_weight_;
    attend_inputs.swa_indices = &mqa_j.swa_block_indices_tensor;
    if (compress_ratio_ > 0) {
      attend_inputs.layer_extra_kv_cache = &layer_kv_cache_ptr;
      if (compress_ratio_ == 4) {
        c4_extra_indices_view = topk_indices_tensor.GetView({tokens_j, topk_indices_tensor.shape[1]},
                                                            token_offset * topk_indices_tensor.shape[1]);
        attend_inputs.extra_indices = &c4_extra_indices_view;
      } else {  // compress_ratio_ == 128
        attend_inputs.extra_indices = &mqa_j.c128_block_indices_tensor;
        attend_inputs.extra_topk_length = &mqa_j.c128_topk_lengths_tensor;
        if (mqa_j.c128_global_positions_tensor.GetElementNumber() > 0) {
          attend_inputs.dcp_extra_global_positions = &mqa_j.c128_global_positions_tensor;
        }
      }
    }
    attend_inputs.dcp_communicator = dcp_communicator.get();
    attend_inputs.dcp_rank = dcp_rank;
    attend_inputs.extra_block_table = &meta_j.block_table;
    if (compress_ratio_ == 4 && mqa_shared.dcp_global_topk_positions_tensor.GetElementNumber() > 0) {
      c4_dcp_global_positions_view = mqa_shared.dcp_global_topk_positions_tensor.GetView(
          {tokens_j, mqa_shared.dcp_global_topk_positions_tensor.shape[1]},
          token_offset * mqa_shared.dcp_global_topk_positions_tensor.shape[1]);
      attend_inputs.dcp_extra_global_positions = &c4_dcp_global_positions_view;
    }

    STATUS_CHECK_RETURN(
        paged_dsv4_attention_layer_->ForwardAttendOnly(attend_inputs, member_expanded_q, &current_output));

    token_offset += tokens_j;
  }

  // Post-copy after every write in the group has landed (buffer -> pool, "new tokens written this
  // step" -- see MqaAttentionMeta::swa_post_copy_src_host's doc comment). Doing this once per
  // group, after the LAST member's write, also fixes a latent gap the pre-fix single-phase loop
  // had: there, post-copy ran right after the group's first (cache-owning) member's own combined
  // write+attend call, before any later member in the group had written its KV, so the pool never
  // received those later writes at all.
  if (!first_mqa.swa_post_copy_src_host.empty()) {
    BatchMemoryD2D(first_mqa.swa_post_copy_src_tensor, first_mqa.swa_post_copy_dst_tensor,
                   /*src_offset*/ 0, layer_offset, per_layer, compute_stream);
  }

  return Status();
}

Status Dsv4Mqa::RunDsv4AttentionCP(std::shared_ptr<CpCommunicator> cp_communicator, FlashAttentionMeta& flash_meta,
                                   MqaAttentionMeta& mqa_meta, Tensor& full_q, Tensor& full_kv, Tensor& full_rotary_pos,
                                   Tensor& full_topk_indices, Tensor& attn_output, Tensor& layer_kv_cache_ptr,
                                   Tensor& layer_swa_kv_cache_ptr_tensor, size_t full_token_count,
                                   size_t local_token_count, ForwardingContext& forwarding_context) {
  constexpr size_t kMinNumHeads = 64;  // matches FlashDsv4AttentionLayer's expanded-Q width

  // Expanded-Q geometry, keyed off the KV cache format exactly as FlashDsv4AttentionLayer's
  // write/attend pair is: kFp8DsMla expands Q to kMinNumHeads of the model's inter dtype, while
  // kFp8E4M3 emits DENSE fp8 at the true n_local_heads_ width. The views below must carry that exact
  // width AND element size, because CpCommunicator::ScatterToLocal derives its per-row byte stride
  // from the source tensor's own GetTotalBytes()/rows -- a bf16-typed 64-head view over an fp8
  // n_local_heads-wide buffer makes it copy the wrong bytes for every selected row, which is why
  // CUDA PCP produced garbage on an fp8_e4m3 KV cache while fp8_ds_mla was fine. The underlying
  // TensorBuffers stay sized for the kFp8DsMla worst case, so the fp8 layout always fits.
  const bool q_is_dense_fp8 = (kv_cache_dtype_ == DataType::TYPE_FP8_E4M3);
  const size_t expanded_q_cols = q_is_dense_fp8 ? n_local_heads_ * head_dim_ : kMinNumHeads * head_dim_;

  // ── Phase 1: write -- run over the CP group's whole gathered new-token set, writing this rank's
  // own physical SWA/extra pool with every new token's KV (PCP replicates the full pool on every
  // rank; see FlashDsv4AttentionLayer::ForwardWriteOnly's doc comment). ──
  CREATE_BUFFER_SCOPE(cp_full_expanded_q_tensors, dsv4_attn_buffer_.cp_full_expanded_q_buffer);
  const DataType expanded_q_dtype = q_is_dense_fp8 ? DataType::TYPE_FP8_E4M3 : cp_full_expanded_q_tensors[0].dtype;
  Tensor full_expanded_q = cp_full_expanded_q_tensors[0].GetView({full_token_count, expanded_q_cols}, 0);
  full_expanded_q.dtype = expanded_q_dtype;

  Dsv4AttentionInputs write_inputs;
  write_inputs.rotary_embedding_pos = &full_rotary_pos;
  write_inputs.q = &full_q;
  write_inputs.kv = &full_kv;
  write_inputs.layer_swa_kv_cache = &layer_swa_kv_cache_ptr_tensor;
  write_inputs.raw_out_loc = &mqa_meta.raw_out_loc_tensor;
  STATUS_CHECK_RETURN(flash_dsv4_attention_layer_->ForwardWriteOnly(write_inputs, &full_expanded_q));

  // A rank whose zigzag share is empty has nothing to attend; the write phase above is the only
  // collective-relevant work it owes the group. Skipping here also keeps the 0-row tensors below
  // from reaching the sparse-decode kernel, which has no empty-batch path.
  if (local_token_count == 0) {
    return Status();
  }

  // ── Select this rank's own rows out of the full-sequence outputs before the (expensive) attend
  // phase, which must only cover this rank's local Q rows. ──
  CREATE_BUFFER_SCOPE(cp_local_expanded_q_tensors, dsv4_attn_buffer_.cp_local_expanded_q_buffer);
  Tensor local_expanded_q = cp_local_expanded_q_tensors[0].GetView({local_token_count, expanded_q_cols}, 0);
  local_expanded_q.dtype = expanded_q_dtype;
  STATUS_CHECK_RETURN(
      cp_communicator->ScatterToLocal(full_expanded_q, local_expanded_q, flash_meta.local_abs_positions_dev));

  CREATE_BUFFER_SCOPE(cp_local_swa_tensors, dsv4_attn_buffer_.cp_local_swa_block_indices_buffer);
  Tensor local_swa_indices =
      cp_local_swa_tensors[0].GetView({local_token_count, mqa_meta.swa_block_indices_tensor.shape[1]}, 0);
  STATUS_CHECK_RETURN(cp_communicator->ScatterToLocal(mqa_meta.swa_block_indices_tensor, local_swa_indices,
                                                      flash_meta.local_abs_positions_dev));

  // This rank's own rows of full_rotary_pos (PER-REQUEST-RELATIVE positions -- see
  // Dsv4AttnBuffer::cp_local_rotary_pos_buffer's comment for why this must NOT be
  // flash_meta.rotary_embedding_pos, which is GLOBAL batch-concatenated instead).
  CREATE_BUFFER_SCOPE(cp_local_rotary_pos_tensors, dsv4_attn_buffer_.cp_local_rotary_pos_buffer);
  Tensor local_rotary_pos = cp_local_rotary_pos_tensors[0].GetView({local_token_count}, 0);
  STATUS_CHECK_RETURN(
      cp_communicator->ScatterToLocal(full_rotary_pos, local_rotary_pos, flash_meta.local_abs_positions_dev));

  // Declared here so lifetime spans past the if-blocks below.
  Tensor local_c128_indices;
  Tensor local_c4_topk_indices;

  // ── Phase 2: attend -- only this rank's own local Q rows, against the (now fully-written) SWA/
  // extra pool. ──
  auto& model_mla = *flash_meta.GetMLA();
  Tensor& tile_sched_meta = compress_ratio_ == 0   ? model_mla.tile_scheduler_metadata
                            : compress_ratio_ == 4 ? mqa_meta.c4_tile_scheduler_metadata
                                                   : mqa_meta.c128_tile_scheduler_metadata;
  Tensor& num_splits = compress_ratio_ == 0   ? model_mla.num_splits
                       : compress_ratio_ == 4 ? mqa_meta.c4_num_splits
                                              : mqa_meta.c128_num_splits;

  Dsv4AttentionInputs attend_inputs;
  // LOCAL, PER-REQUEST-RELATIVE rotary positions (see Dsv4AttnBuffer::cp_local_rotary_pos_buffer's
  // comment). Deliberately NOT flash_meta.rotary_embedding_pos -- that shared-infrastructure field
  // is GLOBAL batch-concatenated (built from local_abs_positions), which only matches this row's
  // true intra-request position when it belongs to the first request in the step's batch.
  attend_inputs.rotary_embedding_pos = &local_rotary_pos;
  attend_inputs.layer_swa_kv_cache = &layer_swa_kv_cache_ptr_tensor;
  attend_inputs.tile_scheduler_metadata = &tile_sched_meta;
  attend_inputs.num_splits = &num_splits;
  attend_inputs.attn_sink = &attn_sink_weight_;
  attend_inputs.swa_indices = &local_swa_indices;
  if (compress_ratio_ > 0) {
    attend_inputs.layer_extra_kv_cache = &layer_kv_cache_ptr;
    if (compress_ratio_ == 4) {
      if (CpLocalIndexerEnabled()) {
        // CP-local mode: full_topk_indices is already this rank's local rows [local prefill + decode,
        // index_topk] in local_abs_positions order. The attend phase only covers the local prefill
        // rows (decode's own topk is consumed by the paged branch separately), so slice to exactly
        // that prefix instead of ScatterToLocal-ing out of a full-sequence tensor.
        local_c4_topk_indices = full_topk_indices.GetView({local_token_count, full_topk_indices.shape[1]}, 0);
        attend_inputs.extra_indices = &local_c4_topk_indices;
      } else {
        CREATE_BUFFER_SCOPE(cp_local_c4_tensors, dsv4_attn_buffer_.cp_local_c4_topk_indices_buffer);
        local_c4_topk_indices = cp_local_c4_tensors[0].GetView({local_token_count, full_topk_indices.shape[1]}, 0);
        STATUS_CHECK_RETURN(cp_communicator->ScatterToLocal(full_topk_indices, local_c4_topk_indices,
                                                            flash_meta.local_abs_positions_dev));
        attend_inputs.extra_indices = &local_c4_topk_indices;
      }
    } else {  // compress_ratio_ == 128
      CREATE_BUFFER_SCOPE(cp_local_c128_tensors, dsv4_attn_buffer_.cp_local_c128_block_indices_buffer);
      local_c128_indices =
          cp_local_c128_tensors[0].GetView({local_token_count, mqa_meta.c128_block_indices_tensor.shape[1]}, 0);
      STATUS_CHECK_RETURN(cp_communicator->ScatterToLocal(mqa_meta.c128_block_indices_tensor, local_c128_indices,
                                                          flash_meta.local_abs_positions_dev));
      attend_inputs.extra_indices = &local_c128_indices;
      // c128_topk_lengths_tensor is per-request (batch_size rows), not per-token -- identical on
      // every rank regardless of CP, no ScatterToLocal needed.
      attend_inputs.extra_topk_length = &mqa_meta.c128_topk_lengths_tensor;
    }
  }
  STATUS_CHECK_RETURN(flash_dsv4_attention_layer_->ForwardAttendOnly(attend_inputs, local_expanded_q, &attn_output));
  tile_sched_meta.shape[2] = 1;  // Mark tile_scheduler_metadata as initialized

  return Status();
}

}  // namespace ksana_llm
