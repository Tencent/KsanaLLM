/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "modules/attention/dsv41_mqa.h"

#include <fmt/core.h>

#include <algorithm>
#include <string>

#include "configure/environment.h"
#include "device/device_utils.h"
#include "layers/dsv4_attention_workspace.h"
#ifdef ENABLE_KUNLUN
#  include "layers/kunlun/dsv4_indexer_shard_meta.h"
#elif defined(ENABLE_CUDA)
// NCCLParam's CP/ATTN_TP sub-communicators are NVIDIA-only (Hygon's RCCL NCCLParam has none), so the
// header must not leak into a DCU build, where cuda_runtime.h does not exist.
#  include "device/nvidia/nccl_utils.h"
#  include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta.h"
#endif
#include "models/communicator/sp_communicator.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "pd_v2/prefill/pd_v2_layer_event_tracker.h"
#include "profiler/profile_event.h"
#include "utils/indexer_skip_config.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"
#ifdef ENABLE_KUNLUN
#  include "device/kunlun/bkcl_utils.h"
#  include "device/kunlun/kunlun_device_context_impl.h"
#endif

namespace ksana_llm {

// ─────────────────────────────────────────────────────────────────────────────
// Constructor
// ─────────────────────────────────────────────────────────────────────────────

Dsv41Mqa::Dsv41Mqa(int layer_idx, bool is_neox, LayerCreationContext& creation_context,
                   ModelCreationConfig& model_creation_config, Dsv41AttnBuffer& dsv41_attn_buffer)
    : dsv41_attn_buffer_(dsv41_attn_buffer) {
  const std::string attn_prefix = fmt::format("model.layers.{}.self_attn", layer_idx);

  const auto* base_cfg = creation_context.base_cfg;
  KLLM_CHECK_WITH_INFO(base_cfg->dsv4_attn != nullptr, "Dsv41Mqa requires a non-null dsv4_attn config");
  KLLM_CHECK_WITH_INFO(base_cfg->dsv41_attn != nullptr, "Dsv41Mqa requires a non-null dsv41_attn config");
  KLLM_CHECK_WITH_INFO(base_cfg->quant != nullptr, "Dsv41Mqa requires a non-null quant config");
  const auto& dsv4_attn_config = *base_cfg->dsv4_attn;
  const auto& linear_backend = base_cfg->quant->backend;
  const float layernorm_eps = model_creation_config.layernorm_config.layernorm_eps;
  // Must be the CP-aware attention weight shard size (layer_info.tensor_para_size, see
  // LayerCreationContext), not the plain attn_tensor_parallel_size: wo_a/wo_b are sharded by the
  // weight loader with GetAttentionWeightShardSize(), and under CP that is tp/cp, not tp. Mirrors
  // Dsv4Mqa's constructor.
  const size_t atp_size = model_creation_config.attn_config.layer_info.tensor_para_size;

  auto& attn_config = model_creation_config.attn_config;
  // attn_config.idx must be set first
  attn_config.idx = creation_context.pipeline_config.ComputeLocalLayerIdx(
      layer_idx, static_cast<int>(model_creation_config.attn_config.layer_info.base_cfg->num_layer));
  local_layer_idx_ = attn_config.idx;
  pd_v2_progress_from_inject_ = layer_idx >= static_cast<int>(base_cfg->num_layer) && base_cfg->dspark != nullptr &&
                                base_cfg->dspark->dspark_block_size > 0;

  // ── Dimension fields ────────────────────────────────────────────────────────
  // head_dim = qk_nope_head_dim + qk_rope_head_dim (== v_head_dim for MQA)
  head_dim_ = base_cfg->size_per_head;
  q_lora_rank_ = dsv4_attn_config.q_lora_rank;
  o_lora_rank_ = dsv4_attn_config.o_lora_rank;
  KLLM_CHECK_WITH_INFO(base_cfg->head_num % atp_size == 0, "head_num must be divisible by atp_size");
  n_local_heads_ = base_cfg->head_num / atp_size;
  KLLM_CHECK_WITH_INFO(dsv4_attn_config.o_groups % atp_size == 0, "o_groups must be divisible by atp_size");
  o_local_groups_ = dsv4_attn_config.o_groups / atp_size;

  // ── compress_ratio ───────────────────────────────────────────────────────────
  KLLM_CHECK_WITH_INFO(layer_idx >= 0 && layer_idx < static_cast<int>(dsv4_attn_config.compress_ratios.size()),
                       "layer_idx out of bounds for compress_ratios array");
  compress_ratio_ = dsv4_attn_config.compress_ratios[layer_idx];
  kv_cache_dtype_ = attn_config.layer_info.kv_cache_dtype;
  KLLM_CHECK_WITH_INFO(compress_ratio_ == 0 || compress_ratio_ == 1 || compress_ratio_ == 2,
                       "Dsv41Mqa requires compress_ratio in {0, 1, 2}");

  // ── CP topology (model-wide, identical for every layer) ────────────────────
  cp_size_ = attn_config.layer_info.cp_size;
  cp_rank_ = attn_config.layer_info.cp_rank;
  // True on the last KV-source layer of the checkpoint: the layer whose C1 top-k the decoder SWA bounded
  // replay consumes after switching back to the packed sequence (both backends publish it there).
  pcp_tail_boundary_ = base_cfg->dsv41_attn != nullptr && base_cfg->dsv41_attn->LateLayerStart() > 0 &&
                       static_cast<uint32_t>(layer_idx + 1) == base_cfg->dsv41_attn->LateLayerStart();
#ifdef ENABLE_CUDA
  // CUDA-only: what this enables reduces the decode rows over NCCLParam's cp_comm, which only the
  // NVIDIA device extension publishes, so Hygon keeps the full-weight decode path.
  // PCP decode TP: prefill keeps the full weight geometry (every CP rank owns a token shard and runs
  // every head on it), but the decode rows are the same requests on every peer, so each peer only
  // needs 1/cp_size of the heads and output groups. Add-card decode DP grouping deliberately routes
  // different requests to the peers and keeps the full-weight path.
  if (cp_size_ > 1 && !creation_context.runtime_config.parallel_basic_config.IsAddCardDpGrouping()) {
    decode_tp_size_ = static_cast<size_t>(cp_size_);
    KLLM_CHECK_WITH_INFO(n_local_heads_ % decode_tp_size_ == 0 && o_local_groups_ % decode_tp_size_ == 0,
                         fmt::format("decode TP needs both the {} local heads and the {} output groups to split over "
                                     "cp_size {}",
                                     n_local_heads_, o_local_groups_, decode_tp_size_));
    // The decode ranks reduce their wo_b partial products over exactly this communicator, which the
    // engine initializes before any model is created.
    const auto& cp_comm = creation_context.context->device->ext->GetNCCLParam().cp_comm;
    KLLM_CHECK_WITH_INFO(cp_comm.comm != nullptr && cp_comm.world_size == cp_size_,
                         fmt::format("decode TP needs an initialized cp_comm of size {}, got world_size {} (comm {})",
                                     cp_size_, cp_comm.world_size, cp_comm.comm != nullptr ? "set" : "null"));
  }
#endif

#ifdef ENABLE_KUNLUN
  // CP peers must own the same decode requests for head-shard reduction. Add-card
  // decode DP grouping deliberately routes different requests, so retain its old path.
  const auto& parallel = creation_context.runtime_config.parallel_basic_config;
  if (cp_size_ > 1 && !parallel.IsAddCardDpGrouping()) {
    pcp_sp_topology_supported_ = parallel.IsPcpTp4Topology() && static_cast<size_t>(cp_size_) == parallel.attn_cp_size;
    decode_tp_size_ = cp_size_;
    KLLM_CHECK_WITH_INFO(n_local_heads_ % decode_tp_size_ == 0 && o_local_groups_ % decode_tp_size_ == 0,
                         "Decode heads and output groups must divide CP size");
    // The CP group topology is fixed once InitDeviceCommunication has run (always before layer
    // construction), so validate the BKCL CP communicator once here.
    // PCP-to-SP token-shard gathers require all CP peers to reconstruct contiguous shards from
    // the rank-local zigzag rows.
    const auto& cp_comm = creation_context.context->device->ext->GetBKCLParam().cp_comm;
    KLLM_CHECK_WITH_INFO(cp_comm.comm != nullptr && cp_comm.world_size == cp_size_,
                         fmt::format("Decode CP head-shard allreduce requires an initialized cp_comm with "
                                     "world_size == cp_size == {}, but got world_size {} and a {} communicator",
                                     cp_size_, cp_comm.world_size, cp_comm.comm ? "valid" : "null"));
  }
#endif

  // ── Q path weights ───────────────────────────────────────────────────────────
  // wqkv_a: [hidden_size → q_lora_rank + head_dim]
  wqkv_a_proj_ = std::make_unique<Linear>(attn_prefix + ".wqkv_a.weight", creation_context, linear_backend);

  // Parallel q_norm + kv_norm: strided RMSNorm
  qkv_a_norm_ =
      std::make_unique<Layernorm>(attn_prefix + ".q_norm.weight", attn_prefix + ".kv_norm.weight", layernorm_eps,
                                  creation_context, static_cast<int32_t>(q_lora_rank_ + head_dim_));

  // ── DSV4 Attention layers (reused for V4.1; Init accepts compress_ratio 0/1/2) ─
  std::vector<std::any> attention_param;
  attention_param.push_back(attn_config.layer_info.quant_method);                       // quant method
  attention_param.push_back(layernorm_eps);                                             // layernorm eps
  attention_param.push_back(attn_config.layer_info.base_cfg->use_qk_norm);              // use_qk_norm
  attention_param.push_back(attn_config.idx);                                           // local layer idx
  attention_param.push_back(attn_config.layer_info.layer_num_on_node);                  // layer_num_on_node
  attention_param.push_back(attn_config.layer_info.base_cfg->max_position_embeddings);  // max_position_embeddings
  attention_param.push_back(attn_config.layer_info.head_num_per_tp);                    // head_num_per_tp
  attention_param.push_back(attn_config.layer_info.num_kv_heads_per_tp);                // num_kv_heads_per_tp
  attention_param.push_back(attn_config.layer_info.base_cfg->size_per_head);            // size_per_head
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

  // Flash attention (prefill): the PCP write/attend pair on Kunlun, the full pair on CUDA.
  std::vector<std::any> flash_attention_param = attention_param;
  flash_attention_param.push_back(true);  // is_multi_token
  flash_attention_param.push_back(attn_config.layer_info.mrope_section_ptr);
  flash_attention_param.push_back(attn_config.layer_info.base_cfg->enable_qk_pre_norm_before_rotary_pos);
#if defined(HAS_SM120) || defined(HAS_SM120A)
  const size_t dspark_block_size = base_cfg->dspark ? base_cfg->dspark->dspark_block_size : 0;
  const Dsv4AttentionCapacity attention_capacity = Dsv4AttentionCapacity::Create(
      creation_context.runtime_config.max_step_token_num, creation_context.runtime_config.max_seq_len,
      dsv4_attn_config.sliding_window, dspark_block_size, base_cfg->dsa->index_topk, compress_ratio_);
  flash_attention_param.push_back(attention_capacity);
#endif
  flash_attention_param.push_back(compress_ratio_);  // dsv4 specific (append last)

  flash_dsv4_attention_layer_ = std::make_unique<FlashDsv4AttentionLayer>();
  flash_dsv4_attention_layer_->Init(flash_attention_param, creation_context.runtime_config, creation_context.context,
                                    creation_context.rank);
#ifndef ENABLE_KUNLUN
  flash_dsv4_attention_layer_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(flash_dsv4_attention_layer_->GetWorkspaceSize()));
#endif

  // Paged attention (decode)
  std::vector<std::any> paged_attention_param = attention_param;
  paged_attention_param.push_back(false);    // is_multi_token
  paged_attention_param.push_back(nullptr);  // mrope_section_ptr
  paged_attention_param.push_back(attn_config.layer_info.base_cfg->enable_qk_pre_norm_before_rotary_pos);
#if defined(HAS_SM120) || defined(HAS_SM120A)
  paged_attention_param.push_back(attention_capacity);
#endif
  paged_attention_param.push_back(compress_ratio_);  // dsv4 specific (append last)

#ifdef ENABLE_KUNLUN
  if (decode_tp_size_ > 1) {
    // Prefill keeps the CP weight geometry; decode shards that geometry over CP peers.
    constexpr size_t kPagedParamNumHeadsIdx = 6;
    constexpr size_t kPagedParamTpSizeIdx = 10;
    paged_attention_param[kPagedParamNumHeadsIdx] = static_cast<int>(n_local_heads_ / decode_tp_size_);
    paged_attention_param[kPagedParamTpSizeIdx] = atp_size * decode_tp_size_;
    auto decode_flash_param = flash_attention_param;
    decode_flash_param[6] = static_cast<int>(n_local_heads_ / decode_tp_size_);
    decode_flash_param[10] = atp_size * decode_tp_size_;
    decode_flash_attention_layer_ = std::make_unique<FlashDsv4AttentionLayer>();
    KLLM_CHECK(
        decode_flash_attention_layer_
            ->Init(decode_flash_param, creation_context.runtime_config, creation_context.context, creation_context.rank)
            .OK());
  }
#else  // ENABLE_KUNLUN
  if (decode_tp_size_ > 1) {
    // Flash attention only ever runs prefill here (every head on this rank's token shard); the paged
    // layer only ever runs decode, on this peer's share of the heads, so the two geometries differ
    // and must be set before the layers read their parameters.
    paged_attention_param[6] = static_cast<int>(n_local_heads_ / decode_tp_size_);
    paged_attention_param[10] = atp_size * decode_tp_size_;
  }
#endif

  paged_dsv4_attention_layer_ = std::make_unique<PagedDsv4AttentionLayer>();
  paged_dsv4_attention_layer_->Init(paged_attention_param, creation_context.runtime_config, creation_context.context,
                                    creation_context.rank);
  paged_dsv4_attention_layer_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(paged_dsv4_attention_layer_->GetWorkspaceSize()));

  // ── Attention sink weight ────────────────────────────────────────────────────
  attn_sink_weight_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".attn_sink");

  // ── Output path weights ──────────────────────────────────────────────────────
  // wo_a: group-wise Bmm, weight shape [n_local_groups, o_lora_rank, head_dim * n_local_heads / n_local_groups]
  wo_a_bmm_ = std::make_unique<Bmm>(attn_prefix + ".wo_a.weight", creation_context, linear_backend);

  // wo_b: [n_groups * o_lora_rank → hidden_size], TP row-parallel
  wo_b_proj_ = std::make_unique<Linear>(attn_prefix + ".wo_b.weight", creation_context, linear_backend);

#ifdef ENABLE_KUNLUN
  if (decode_tp_size_ > 1) {
    decode_wo_a_bmm_ = std::make_unique<Bmm>(attn_prefix + ".wo_a.decode_tp.weight", creation_context, linear_backend);
    decode_wo_b_proj_ =
        std::make_unique<Linear>(attn_prefix + ".wo_b.decode_tp.weight", creation_context, linear_backend);
    decode_attn_sink_weight_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".attn_sink.decode_tp");
  }
#endif

  // ── Device-to-device copies on the PCP path ──
  copy_layer_ = std::make_unique<CopyLayer>();
  copy_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);

  // ── Compressor / SparseMlaIndexer (V4.1 CSA2 modules, ratio 1/2 layers only) ──
  if (compress_ratio_ == 1 || compress_ratio_ == 2) {
    if (base_cfg->dsv41_attn->IsKvSourceLayer(static_cast<uint32_t>(layer_idx))) {
      compressor_v41_ = std::make_unique<CompressorV41>(layer_idx, creation_context, model_creation_config);
    }
    const auto indexer_skip_layers = GetIndexerSkipLayers(
        attn_config.layer_info.base_cfg->num_layer, attn_config.layer_info.base_cfg->num_nextn_predict_layers,
        attn_config.layer_info.dsa->index_skip_topk_offset, attn_config.layer_info.dsa->index_topk_freq,
        attn_config.layer_info.dsa->index_share_for_mtp_iteration, attn_config.layer_info.dsv4_compress_ratios_ptr);
    if (base_cfg->dsv41_attn->IsIndexSourceLayer(static_cast<uint32_t>(layer_idx)) &&
        !indexer_skip_layers.count(layer_idx)) {
#if defined(ENABLE_KUNLUN) || defined(ENABLE_CUDA)
      // Both Q projections consume q_a; native/mixed checkpoints keep independent projections.
      const Tensor main_q_weight = creation_context.base_weight->GetModelWeights(attn_prefix + ".wq_b.weight");
      const Tensor index_q_weight = creation_context.base_weight->GetModelWeights(attn_prefix + ".indexer.wq_b.weight");
#  ifdef ENABLE_KUNLUN
      constexpr DataType q_quant_dtype = TYPE_INT8;
#  else
      constexpr DataType q_quant_dtype = TYPE_FP8_E4M3;
#  endif
      reuse_q_quant_ = main_q_weight.dtype == q_quant_dtype && index_q_weight.dtype == q_quant_dtype &&
                       (creation_context.runtime_config.inter_data_type == TYPE_BF16 ||
                        creation_context.runtime_config.inter_data_type == TYPE_FP16);
#  ifdef ENABLE_CUDA
      // CUDA shares blockwise FP8 only; PCP Q projections use different row ranges.
      reuse_q_quant_ =
          reuse_q_quant_ && cp_size_ == 1 && base_cfg->quant && base_cfg->quant->method == QUANT_BLOCK_FP8_E4M3;
#  endif
      if (reuse_q_quant_) {
        KLLM_CHECK_WITH_INFO(main_q_weight.shape.at(1) == q_lora_rank_ && index_q_weight.shape.at(1) == q_lora_rank_,
                             "DSV4.1 Q projections must both consume q_lora_rank columns");
        if (!dsv41_attn_buffer_.q_quant_workspace_mgr) {
          dsv41_attn_buffer_.q_quant_workspace_mgr = std::make_shared<LayerWorkspaceManager>(creation_context.rank);
        }
      }
#endif
      sparse_mla_indexer_ =
          std::make_unique<SparseMlaIndexer>(layer_idx, creation_context, model_creation_config,
                                             reuse_q_quant_ ? dsv41_attn_buffer_.q_quant_workspace_mgr : nullptr);
    }
  }

  // Forward quantizes Q once before either projection. Only these two Q projections share this
  // workspace, so the indexer's intervening K/top-k kernels cannot overwrite the quantized rows or scales.
  // Kunlun passes the same Q rows to both GEMMs, including full prefill + local decode under CP.
  LayerCreationContext query_creation_context = creation_context;
  if (reuse_q_quant_) query_creation_context.workspace_mgr = dsv41_attn_buffer_.q_quant_workspace_mgr;
  wq_b_proj_ = std::make_unique<Linear>(attn_prefix + ".wq_b.weight", query_creation_context, linear_backend,
                                        /*skip_quant=*/reuse_q_quant_);
#ifdef ENABLE_KUNLUN
  if (decode_tp_size_ > 1) {
    // N differs, but K/max_m and the activation-scale layout are identical.
    decode_wq_b_proj_ = std::make_unique<Linear>(attn_prefix + ".wq_b.decode_tp.weight", query_creation_context,
                                                 linear_backend, /*skip_quant=*/reuse_q_quant_);
    // Production Kunlun PCP is restricted to QUANT_W4A8_KLX by the weight loader.
    // Keep native BF16 test fixtures safe: the decode weight aliases the full
    // weight, so neither projection may independently rewrite it to xbf16.
    wq_b_proj_->DisableFastBfp16Fc();
    decode_wq_b_proj_->DisableFastBfp16Fc();
  }
#else  // ENABLE_KUNLUN
  if (decode_tp_size_ > 1) {
    // The V4.1 loader published these views/slices next to the full weights after post-processing
    // (see CreateDsv41DecodeTpWeights). q_a is shared with wq_b, so the decode projection reuses the
    // same input quantization.
    decode_wq_b_proj_ = std::make_unique<Linear>(attn_prefix + ".wq_b.decode_tp.weight", query_creation_context,
                                                 linear_backend, /*skip_quant=*/reuse_q_quant_);
    decode_wo_a_bmm_ = std::make_unique<Bmm>(attn_prefix + ".wo_a.decode_tp.weight", creation_context, linear_backend);
    decode_wo_b_proj_ =
        std::make_unique<Linear>(attn_prefix + ".wo_b.decode_tp.weight", creation_context, linear_backend);
    decode_attn_sink_weight_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".attn_sink.decode_tp");
    KLLM_CHECK_WITH_INFO(
        decode_attn_sink_weight_.GetElementNumber() > 0,
        fmt::format("decode TP is enabled but {} has no attention sink shard", attn_prefix + ".attn_sink.decode_tp"));
  }
#endif
}

Status Dsv41Mqa::CreateBuffers(BufferManager* buffer_mgr, const AttentionCreationConfig& attn_config,
                               const RuntimeConfig& runtime_config, Dsv41AttnBuffer& dsv41_attn_buffer) {
  const DataType weight_type = attn_config.layer_info.base_cfg->weight_data_type;
  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t head_dim = attn_config.layer_info.base_cfg->size_per_head;
  const size_t index_topk = attn_config.layer_info.dsa->index_topk;
  const size_t hidden_units = attn_config.layer_info.base_cfg->hidden_units;

  // PCP sizing: identical formulas to Dsv4Mqa::CreateBuffers (see that function's comment for the
  // per_rank_max_tokens zigzag-slack derivation -- max_step_token_num is the GLOBAL budget, so a
  // rank's worst case is budget/cp_size + PartitionZigzag's 2*max_batch_size rounding slack).
  // The attend phase also runs this rank's decode rows (attend_rows = local + decode, decode rows are on every rank),
  // so the local scratch reserves max_batch_size * decode_token_num_threshold more rows.
  const size_t cp_size = attn_config.layer_info.cp_size;
  const size_t decode_budget_per_rank =
      static_cast<size_t>(runtime_config.max_batch_size) * GetDecodeTokenNumThreshold();
  const size_t per_rank_max_tokens = cp_size > 1 ? DivRoundUp<size_t>(max_token_num, cp_size) +
                                                       2 * static_cast<size_t>(runtime_config.max_batch_size) +
                                                       decode_budget_per_rank
                                                 : max_token_num;
  const size_t cp_full_tokens = cp_size > 1 ? cp_size * per_rank_max_tokens : 0;
  const size_t cp_local_tokens = cp_size > 1 ? per_rank_max_tokens : 0;

  // One allocation sized for the PCP full-sequence width too: under PCP the compressor runs at
  // cp_full_tokens width and its full-width output rides this same buffer (see Forward's
  // compressor section).
  dsv41_attn_buffer.kv_compressed_capacity_rows = std::max(max_token_num, cp_full_tokens);
  const size_t kv_compressed_capacity = dsv41_attn_buffer.kv_compressed_capacity_rows * head_dim;
  dsv41_attn_buffer.kv_compressed_output_buffer = buffer_mgr->CreateBufferTensor(
      "dsv41_attn_buffer.kv_compressed_output_buffer", {kv_compressed_capacity}, weight_type);

  // 2-D [rows, index_topk]: consumers read shape[1] as the top-k width (flat 1-D made it 0).
  size_t topk_capacity = std::max(max_token_num, cp_full_tokens);
#ifdef ENABLE_KUNLUN
  // A shifted decode view can gather up to TP-1 extra rows beyond the step's last real row.
  if (Dsv4IndexerShardMeta::SupportsSharding(runtime_config)) {
    topk_capacity += runtime_config.parallel_basic_config.tensor_parallel_size - 1;
  }
#endif
  dsv41_attn_buffer.topk_indices_buffer =
      buffer_mgr->CreateBufferTensor("dsv41_attn_buffer.topk_indices_buffer", {topk_capacity, index_topk}, TYPE_INT32);

  // SparseMlaIndexer's Q scratch (see Dsv41AttnBuffer::q_indexer_buffer). index_n_heads is NOT
  // TP-sharded -- SparseMlaIndexer reads it straight from dsa->index_n_heads -- so size by the full head count.
  // Row count: PCP runs the indexer on this rank's own rows (cp_local_tokens), but the late-layer tail
  // replay runs it without CP over up to total_tail_tokens rows, so max_step_token_num remains the bound.
  const size_t index_n_heads = attn_config.layer_info.dsa->index_n_heads;
  const size_t index_head_dim = attn_config.layer_info.dsa->index_head_dim;
  const size_t index_q_rows = max_token_num;
  dsv41_attn_buffer.q_indexer_buffer = buffer_mgr->CreateBufferTensor(
      "dsv41_attn_buffer.q_indexer_buffer", {index_q_rows * index_n_heads * index_head_dim}, weight_type);

  // CP scratch is allocated UNCONDITIONALLY (zero-sized when cp_size <= 1) so the Forward paths'
  // CREATE_BUFFER_SCOPEs never see a null TensorBuffer -- same discipline as Dsv4Mqa::CreateBuffers.
  {
    const size_t n_local_heads = attn_config.layer_info.head_num_per_tp;
#ifdef ENABLE_KUNLUN
    const size_t full_q_a_width = 2 * head_dim;
    const size_t q_tokens = cp_local_tokens;
    const size_t expanded_q_tokens = 0;
    const size_t projected_tokens = cp_local_tokens;
#else
    const size_t q_lora_rank = attn_config.layer_info.base_cfg->dsv4_attn->q_lora_rank;
    const size_t full_q_a_width = q_lora_rank;
    // PCP shards the whole input path: the Q/KV projection, the compressor projection and the indexer
    // all run on this rank's own rows, so Q is sized rank-local and the compressor's full-sequence
    // projection (gathered narrow fields) rides cp_full_q_a_buffer -- its widest need, the ratio-2
    // wkv_gate output, still fits the q_lora_rank width.
    const size_t q_tokens = cp_local_tokens;
    const size_t expanded_q_tokens = 0;
    // cp_full_workspace_buffer holds, per full-sequence row: the gathered Q/KV A block, the rank-local
    // compressor projection binding, and the rank-local FP32 indexer weights (two bf16 elements each).
    const size_t compressor_width = 2 * head_dim;  // V4.1 ratio-2 wkv_gate is the widest projection
    // + 16 elements of slack for the field binder's per-field 64-byte RoundUp.
    const size_t projected_row_width = q_lora_rank + head_dim + compressor_width + 2 * index_n_heads + 16;
    const size_t projected_tokens = cp_full_tokens;
    // cp_full_x_buffer is only the compressor/indexer scratch now (the gathered hidden states are gone):
    // the indexer needs latent rows x head_dim plus its rank-local quant scratch, and an FP32-state
    // compressor casts 2 * head_dim floats per full-sequence row. 4 * head_dim per row covers both.
    const size_t workspace_row_width = 4 * head_dim;
#endif
    constexpr size_t kMinNumHeads = 64;  // FlashDsv4AttentionLayer's expanded-Q width
#ifdef ENABLE_KUNLUN
    const size_t workspace_row_width = hidden_units;  // Kunlun keeps the gathered hidden states
    // BindInputBuffer packs the rank-local qkv (q_lora_rank + head_dim), the compressor projection
    // (compress_ratio * head_dim, widest at ratio 2) and the indexer's FP32 weights (index_n_heads at
    // two bf16 elements each) into this storage, rounding every field up to 64 bytes: +16 elements of
    // slack covers that rounding.
    const size_t projected_row_width =
        attn_config.layer_info.base_cfg->dsv4_attn->q_lora_rank + head_dim + 2 * head_dim + 2 * index_n_heads + 16;
#endif
    dsv41_attn_buffer.cp_full_x_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_full_x_buffer", {cp_full_tokens * workspace_row_width}, weight_type);
    dsv41_attn_buffer.cp_full_q_a_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_full_q_a_buffer", {cp_full_tokens * full_q_a_width}, weight_type);
    dsv41_attn_buffer.cp_full_kv_a_buffer = buffer_mgr->CreateBufferTensor("dsv41_attn_buffer.cp_full_kv_a_buffer",
                                                                           {cp_full_tokens * head_dim}, weight_type);
    dsv41_attn_buffer.cp_full_rotary_pos_buffer =
        buffer_mgr->CreateBufferTensor("dsv41_attn_buffer.cp_full_rotary_pos_buffer", {cp_full_tokens}, TYPE_INT64);
    dsv41_attn_buffer.cp_full_q_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_full_q_buffer", {q_tokens * n_local_heads * head_dim}, weight_type);
    dsv41_attn_buffer.cp_full_workspace_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_full_workspace_buffer", {projected_tokens * projected_row_width + 256}, weight_type);
    dsv41_attn_buffer.cp_full_expanded_q_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_full_expanded_q_buffer", {expanded_q_tokens * kMinNumHeads * head_dim}, weight_type);
#ifdef ENABLE_KUNLUN
    dsv41_attn_buffer.cp_local_expanded_q_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_local_expanded_q_buffer",
        {std::min(cp_local_tokens, expanded_q_tokens) * kMinNumHeads * head_dim}, weight_type);
#else
    // QNorm+RoPE output for this rank's rows. Element size follows the format the fused kernel
    // writes: dense fp8 at the layer's head width for kFp8E4M3, bf16 expanded to the 64-head FlashMLA
    // width otherwise -- so this is 1 byte/element on the fp8_e4m3 KV configs and half the old
    // full-sequence bf16 scratch on every other one.
    const DataType expanded_q_type =
        attn_config.layer_info.kv_cache_dtype == TYPE_FP8_E4M3 ? TYPE_FP8_E4M3 : weight_type;
    dsv41_attn_buffer.cp_local_expanded_q_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_local_expanded_q_buffer", {cp_local_tokens * kMinNumHeads * head_dim}, expanded_q_type);
    // wq_b's rank-local input: the gathered q_a scattered back into zigzag order, plus this rank's
    // decode rows. ~5 MiB on the production geometry.
    dsv41_attn_buffer.cp_local_q_a_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_local_q_a_buffer", {cp_local_tokens * full_q_a_width}, weight_type);
#endif
#ifdef ENABLE_CUDA
    const auto* dspark = attn_config.layer_info.base_cfg->dspark;
    const size_t dspark_block_size = dspark ? dspark->dspark_block_size : 0;
    const size_t swa_width_capacity = Dsv4SwaIndicesWidth(kDsv41SwaSize, dspark_block_size);
#else
    const size_t swa_width_capacity = kDsv41SwaSize;
#endif
    dsv41_attn_buffer.cp_local_swa_block_indices_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_local_swa_block_indices_buffer", {cp_local_tokens * swa_width_capacity}, TYPE_INT32);
#ifdef ENABLE_KUNLUN
    dsv41_attn_buffer.cp_local_topk_indices_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_local_topk_indices_buffer", {cp_local_tokens, index_topk}, TYPE_INT32);
#else
    // Own allocations on every backend now: their previous alias target (cp_full_expanded_q_buffer)
    // is zero-sized on CUDA, and each is only a few MiB (index_topk int32 rows / one int64 per row).
    dsv41_attn_buffer.cp_local_topk_indices_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_local_topk_indices_buffer", {cp_local_tokens, index_topk}, TYPE_INT32);
    dsv41_attn_buffer.cp_local_rotary_pos_buffer =
        buffer_mgr->CreateBufferTensor("dsv41_attn_buffer.cp_local_rotary_pos_buffer", {cp_local_tokens}, TYPE_INT64);
#endif
    // Retain trunk-sized capacity: local prefill can coexist with every decode
    // row. Kunlun uses it for narrow local input/output and the main allocation
    // for wide Q-head output; CUDA retains its full hidden stash.
    const size_t cp_trunk_tokens = cp_size > 1 ? max_token_num : 0;
    // Trunk-sized row count at the widest pitch a row can need: DecoderLayer runs the CP attention
    // block on this buffer as its compact workspace, and the block writes the attention output there
    // in place at the Q row pitch (n_local_heads_ * head_dim_, wider than hidden_units).
    const size_t cp_compact_row_width = std::max(hidden_units, n_local_heads * head_dim);
    dsv41_attn_buffer.cp_local_hidden_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_local_hidden_buffer", {cp_trunk_tokens * cp_compact_row_width}, weight_type);
    dsv41_attn_buffer.cp_full_attn_output_buffer = buffer_mgr->CreateBufferTensor(
        "dsv41_attn_buffer.cp_full_attn_output_buffer", {cp_full_tokens * hidden_units}, weight_type);
  }

  return Status();
}

Dsv41InputBuffer Dsv41Mqa::BindInputBuffer(size_t rows, DataType row_dtype, const Tensor& storage, size_t token_num,
                                           ForwardingContext& ctx) const {
  Dsv41InputBuffer projected;
  size_t offset = 0;
  auto bind = [&](Tensor& field, DataType dtype, size_t width) {
    offset = RoundUp(offset, size_t{64});
    const size_t bytes = token_num * width * GetTypeSize(dtype);
    KLLM_CHECK(width > 0 && offset + bytes <= storage.GetTotalBytes());
    field = Tensor(LOCATION_DEVICE, dtype, {rows, width}, storage.GetPtr<uint8_t>() + offset);
    offset += bytes;
  };

  bind(projected.qkv, row_dtype, q_lora_rank_ + head_dim_);
  if (compressor_v41_) {
    bind(projected.compressor, row_dtype, compress_ratio_ * head_dim_);
  }
  if (sparse_mla_indexer_) {
    const auto& dsa = *ctx.GetForwardingBuffers()->base_cfg->dsa;
    bind(projected.index_weights, TYPE_FP32, dsa.index_n_heads);
  }
  return projected;
}

Status Dsv41Mqa::ProjectInputs(const Tensor& x, const Tensor& qkv_x, Dsv41InputBuffer& projected) {
  // Every field is projected over x's rows. Under PCP the bindings are laid out over the CP group's
  // full-sequence row count (so the gathered Q/KV block written at offset 0 of the same storage can
  // never overlap them) while only this rank's rows are computed, so each output view is narrowed to
  // the rows the projection actually writes; otherwise the downstream consumer would take its token
  // count from a full-width shape and read stale rows.
  const size_t rows = x.shape[0];
  auto narrow_in_place = [rows](Tensor& field) {
    if (field.GetElementNumber() > 0 && field.shape[0] != rows) {
      field = field.GetView({rows, field.shape[1]});
    }
  };
  narrow_in_place(projected.compressor);
  narrow_in_place(projected.index_weights);
  if (rows == 0) {
    // A CP rank can own none of a short request's prefill rows (zigzag splits per request), and the
    // decode rows can be empty on an idle group too. Skip the GEMMs -- cuBLAS rejects a zero-row
    // launch (CUBLAS_STATUS_EXECUTION_FAILED) -- and leave every field at its narrowed 0-row shape,
    // which all consumers already treat as "nothing to do".
    KLLM_LOG_DEBUG << "Dsv41Mqa::ProjectInputs: no rows in this shard, skipping the projections";
    return Status();
  }
  if (projected.qkv.GetElementNumber() > 0) {
    STATUS_CHECK_RETURN(wqkv_a_proj_->Forward(qkv_x, projected.qkv));
  }
  if (projected.compressor.GetElementNumber() > 0) {
    STATUS_CHECK_RETURN(compressor_v41_->Project(x, projected.compressor));
  }
  if (projected.index_weights.GetElementNumber() > 0) {
    STATUS_CHECK_RETURN(sparse_mla_indexer_->ProjectWeights(x, projected.index_weights));
  }
  return Status();
}

bool Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(int cp_size, int attn_tp_world_size, size_t attn_dp_group_size,
                                                     size_t dp_tokens, size_t hidden_units, size_t q_stride) {
  // 1) Only the CP path stages the attention output through reduce_buffer_tensors, and only CP creates
  //    the ATTN_TP sub-communicator, so without CP there is nothing to bypass.
  if (cp_size <= 1) return false;
  // 2) The ATTN_TP sub-communicator must hold this rank alone; otherwise the collective is a real
  //    reduction over other ranks' attention shards that Forward cannot perform locally.
  if (attn_tp_world_size != 1) return false;
  // 3) A single attention-DP group covering the whole batch: the reduce buffer's row space is then
  //    exactly this rank's own output rows (dp_token_offset == 0, dp_total_tokens == total_tokens), so
  //    writing at row 0 of hidden_buffer_tensors_0 reproduces the copy byte for byte. With more groups
  //    a group's rows are only a sub-range of the batch and the rows owned by the other groups still
  //    have to be zeroed before the outer all-reduce sums them.
  if (attn_dp_group_size != 1) return false;
  // 4) An empty group has no output to place; keep the historical shape bookkeeping on that edge.
  if (dp_tokens == 0) return false;
  // 5) In-place safety. The output row overwrites storage that holds this rank's attn_output at the
  //    wider q_stride row pitch, so the widest trunk row must fit inside one attention row: in a Mixed
  //    step ProjectDecodeTpOutput writes prefill * hidden_units bytes at row 0 of the same buffer whose
  //    prefill rows occupy prefill * q_stride, and the decode rows follow at prefill * hidden_units.
  //    Without this invariant the prefill output would spill into the decode region of attn_output
  //    before the decode wo_a has read it.
  return hidden_units <= q_stride;
}

bool Dsv41Mqa::CanBypassSingleRankAttnTpAllReduce(ForwardingContext& forwarding_context) const {
#ifdef ENABLE_KUNLUN
  // Kunlun's BKCL path already reduces to a memcpy inside BkclAllReduceSumLayer, and
  // ForwardKunlunPcp produces its own output layout, so the CUDA-side in-place bypass does not apply.
  (void)forwarding_context;
  return false;
#elif defined(ENABLE_CUDA)
  auto& context = forwarding_context.GetContext();
  // Without a communicator the decoder runs no all-reduce at all and Forward already writes into
  // hidden_buffer_tensors_0, so there is nothing to skip; the remaining lookups need the device ext.
  if (context == nullptr || context->device == nullptr || context->device->ext == nullptr) return false;
  if (!forwarding_context.GetModelCommunicator()) return false;
  auto& model_input = forwarding_context.GetModelInput();
  if (model_input == nullptr) return false;
  const auto* buffers = forwarding_context.GetForwardingBuffers();
  if (buffers == nullptr || buffers->base_cfg == nullptr) return false;
  // The single-group condition already pins the offset to 0; check it anyway because the row-0 write
  // below is only valid at offset 0 (GetAttnDpGroupOffset also range-checks the group id).
  if (model_input->attn_dp_group_size_ != 1 || model_input->GetAttnDpGroupOffset() != 0) return false;
  const auto& attn_tp_comm = context->device->ext->GetNCCLParam().attn_tp_comm;
  return CanBypassSingleRankAttnTpAllReduceFor(cp_size_, attn_tp_comm.world_size, model_input->attn_dp_group_size_,
                                               model_input->dp_context_tokens + model_input->dp_decode_tokens,
                                               buffers->base_cfg->hidden_units, n_local_heads_ * head_dim_);
#else
  // Hygon (RCCL) publishes no CP/ATTN_TP sub-communicator, so the single-rank condition cannot be
  // proven there; keep the plain reduction, which is always correct.
  (void)forwarding_context;
  return false;
#endif
}

// ─────────────────────────────────────────────────────────────────────────────
// Forward
// ─────────────────────────────────────────────────────────────────────────────

Status Dsv41Mqa::Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                         ForwardingContext& forwarding_context, std::shared_ptr<CpCommunicator> cp_communicator,
                         bool cp_collective_active, SpCommunicator* sp_communicator) {
  return ForwardImpl(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context, std::move(cp_communicator),
                     cp_collective_active, sp_communicator, nullptr);
}

#ifdef ENABLE_KUNLUN
bool Dsv41Mqa::SupportsPcpSp() const {
  return pcp_sp_topology_supported_ && (!sparse_mla_indexer_ || sparse_mla_indexer_->IndexKpool() <= 1);
}

Status Dsv41Mqa::ForwardWithPcpSp(std::vector<Tensor>& hidden, std::vector<Tensor>& reduce, ForwardingContext& ctx,
                                  std::shared_ptr<CpCommunicator> cp, SpCommunicator& sp) {
  auto& input = *ctx.GetModelInput();
  const size_t full_prefill = input.GetFlashMeta().token_reverse_index.shape[0];
  if (!cp || !SupportsPcpSp() || !sp.IsActive() || ctx.IsGraphCapturing() || input.IsLateLayerTailActive() ||
      sp.Rows() != full_prefill + input.dp_decode_tokens || full_prefill != input.dp_context_tokens) {
    return Status(RET_INVALID_ARGUMENT, "PCP-SP requires an eligible full-order mixed token domain");
  }
  struct ContextGuard {
    ModelInput& input;
    size_t full_prefill;
    ~ContextGuard() { input.dp_context_tokens = full_prefill; }
  } guard{input, full_prefill};
  input.dp_context_tokens = input.GetFlashMeta().local_abs_positions.size();
  // Shape-only input: prepared PCP never reads the stale wide hidden storage.
  std::vector<Tensor> local{hidden[0].GetView({input.dp_context_tokens + input.dp_decode_tokens, hidden[0].shape[1]})};
  return ForwardImpl(local, reduce, ctx, std::move(cp), true, &sp, &hidden[0], true);
}

Status Dsv41Mqa::ForwardWithPcpScratch(std::vector<Tensor>& hidden, std::vector<Tensor>& reduce,
                                       ForwardingContext& context, std::shared_ptr<CpCommunicator> cp,
                                       const Tensor& attention_scratch) {
  if (!cp || cp_size_ <= 1) return Status(RET_INVALID_ARGUMENT, "CP scratch forwarding requires an active CP group");
  return ForwardImpl(hidden, reduce, context, std::move(cp), true, nullptr, &attention_scratch);
}
#endif

Status Dsv41Mqa::ForwardImpl(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                             ForwardingContext& forwarding_context, std::shared_ptr<CpCommunicator> cp_communicator,
                             bool cp_collective_active, SpCommunicator* sp_communicator,
                             const Tensor* attention_scratch, bool pcp_sp_prepared) {
  const int rank = forwarding_context.GetCurrentRank();
  const auto& x_tensors = hidden_buffer_tensors_0;  // [T, hidden_size]
  const size_t total_tokens = x_tensors[0].shape[0];
  const size_t hidden_units = x_tensors[0].shape[1];

  PROFILE_EVENT_SCOPE(dsv41_mqa_forward, fmt::format("dsv41_mqa_layer_seq_{}_hidden_units_{}", total_tokens, head_dim_),
                      rank);

  const auto& model_input = forwarding_context.GetModelInput();

  // PCP: cp_collective_active is decided by the caller (DeepSeekV41DecoderLayer::Forward) from
  // dp_context_tokens > 0; an idle rank must still join the collectives its CP-group peers block
  // in, so it cannot be derived here from this rank's own token count alone (mirrors Dsv4Mqa).
  const bool cp_active = cp_size_ > 1 && cp_communicator != nullptr && cp_collective_active;
#ifdef ENABLE_KUNLUN
  const bool sp_active = sp_communicator && sp_communicator->IsActive();
  KLLM_CHECK_WITH_INFO(!(sp_active && cp_active) || (pcp_sp_prepared && SupportsPcpSp()),
                       fmt::format("Invalid PCP+SP state: sp_active={}, cp_active={}, pcp_sp_prepared={}, "
                                   "SupportsPcpSp()={}",
                                   sp_active, cp_active, pcp_sp_prepared, SupportsPcpSp()));
#endif

  // ADP: tokens in the unified batch are laid out contiguously by attention-DP group, and this
  // rank only computes its own group's range [dp_token_offset, dp_token_offset + dp_total).
  // The attention-output AllReduce spans the full TP group, so rows outside the own range must
  // contribute zeros to reduce_buffer.
  const size_t dp_token_offset = !cp_active ? model_input->GetAttnDpGroupOffset() : 0;
  const size_t dp_context_tokens = model_input->dp_context_tokens;
  const size_t dp_decode_tokens = model_input->dp_decode_tokens;
  const size_t dp_total_tokens = dp_context_tokens + dp_decode_tokens;
  const bool need_zero_padding =
      forwarding_context.GetModelCommunicator() != nullptr && (dp_token_offset > 0 || dp_total_tokens < total_tokens);

  // An empty decode group has no work. Empty prefill shards must still gather the
  // full input and populate their replicated KV caches for subsequent routed decode.
  if (dp_total_tokens == 0 && !cp_active) {
    if (forwarding_context.GetModelCommunicator()) {
      reduce_buffer_tensors[0].shape = {total_tokens, hidden_units};
      reduce_buffer_tensors[0].dtype = x_tensors[0].dtype;
      MemsetAsync(reduce_buffer_tensors[0].GetPtr<void>(), 0, reduce_buffer_tensors[0].GetTotalBytes(),
                  forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    }
    return Status();
  }

  // Under PCP (tp == cp, attn_tp == 1) the decoder's trailing ATTN_TP all-reduce is a plain D2D copy
  // of the rows this module just produced; produce them in place instead and let the decoder skip the
  // collective. The decoder calls the same helper before its all-reduce so the two always agree.
  const bool bypass_attn_tp_all_reduce = CanBypassSingleRankAttnTpAllReduce(forwarding_context);

  // View of this group's token rows within the unified-batch input.
  Tensor dp_x = hidden_buffer_tensors_0[0].GetView({dp_total_tokens, hidden_units}, dp_token_offset * hidden_units);

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  const size_t q_stride = n_local_heads_ * head_dim_;
  const size_t kv_stride = head_dim_;
  const Tensor& output_storage = attention_scratch ? *attention_scratch : hidden_buffer_tensors_0[0];
  Tensor attn_output = output_storage.GetView({dp_total_tokens, q_stride}, dp_token_offset * q_stride);
  auto& shared_meta = model_input->GetSharedAttentionMeta();

  // PCP scratch that outlives a single stage: `local_q_a` is wq_b's rank-local input, read by both the
  // indexer's Q projection and the main wq_b (cp_full_q_a_buffer is reused for the gathered compressor
  // projection in between); `local_topk_indices` holds this rank's own top-k rows (its prefill rows
  // followed by the decode rows), which the attention stages read directly instead of re-selecting them
  // out of a full-sequence result.
  Tensor local_q_a;
  Tensor local_topk_indices;
#ifndef ENABLE_KUNLUN
  CREATE_BUFFER_SCOPE(cp_local_q_a_tensors, dsv41_attn_buffer_.cp_local_q_a_buffer);
#endif
  // Bound once for the whole step: the shared cp_active block below reads this rank-local top-k view,
  // and Kunlun's ForwardKunlunPcp publishes into the same (unconditionally allocated) buffer. That view
  // is handed down to ForwardKunlunPcp, which must not re-acquire the buffer ("... is in use").
  CREATE_BUFFER_SCOPE(cp_local_topk_tensors, dsv41_attn_buffer_.cp_local_topk_indices_buffer);

#ifdef ENABLE_KUNLUN
  if (cp_active) {
    Dsv41PcpSpInputs prepared;
    if (pcp_sp_prepared) {
      // Use the immutable construction-time capacity, not a prior step's logical shape.
      const auto& capacity = forwarding_context.GetForwardingBuffers()->buffers_shape_map.at("hidden_buffer_1");
      Tensor storage = hidden_buffer_tensors_1[0].GetView(capacity);
      STATUS_CHECK_RETURN(PreparePcpSpInputs(*sp_communicator, *cp_communicator, storage, reduce_buffer_tensors[0],
                                             forwarding_context, prepared));
    }
    STATUS_CHECK_RETURN(ForwardKunlunPcp(*cp_communicator, dp_x, reduce_buffer_tensors[0], attn_output,
                                         forwarding_context, pcp_sp_prepared ? &prepared : nullptr,
                                         cp_local_topk_tensors[0]));
  } else {
#endif
    CREATE_BUFFER_SCOPE(cp_full_x_tensors, dsv41_attn_buffer_.cp_full_x_buffer);
    CREATE_BUFFER_SCOPE(cp_full_q_a_tensors, dsv41_attn_buffer_.cp_full_q_a_buffer);
    CREATE_BUFFER_SCOPE(cp_full_kv_a_tensors, dsv41_attn_buffer_.cp_full_kv_a_buffer);
    CREATE_BUFFER_SCOPE(cp_full_rotary_pos_tensors, dsv41_attn_buffer_.cp_full_rotary_pos_buffer);
    CREATE_BUFFER_SCOPE(cp_full_q_tensors, dsv41_attn_buffer_.cp_full_q_buffer);
    CREATE_BUFFER_SCOPE(cp_full_workspace_tensors, dsv41_attn_buffer_.cp_full_workspace_buffer);
    auto& flash_meta = model_input->GetFlashMeta();
    size_t full_context_tokens = dp_context_tokens;
    Tensor full_rotary_pos;
    Tensor full_topk_indices;
    Tensor projection_x = dp_x;
    if (cp_active) {
      // PCP shards the whole attention input path: the Q/KV projection, the compressor's projection and
      // the indexer all run on this rank's own rows, so the CP group's gathered hidden states are never
      // materialized (they were only ever read by those three consumers). Only the KV latent, the
      // compressor's pooled latent and the indexer's K are still published full-width, because they are
      // replicated state rather than per-row compute.
      full_context_tokens = flash_meta.token_reverse_index.shape[0];

      // Stage-3 PCP: the model uploads this step's full-sequence positions once and every CP layer
      // reads the same device tensor (all of them view the model-wide CP scratch). Keep the per-layer
      // build as the fallback for a graph capture, the runtime switch, or a caller driving this module
      // on its own (unit tests) -- the two paths write identical bytes.
      const Tensor* step_rotary_pos = ModelInput::PcpMixedStage3Enabled() ? model_input->GetCpFullRotaryPos() : nullptr;
      if (step_rotary_pos != nullptr && step_rotary_pos->shape[0] == full_context_tokens &&
          step_rotary_pos->GetPtr<void>(false) == cp_full_rotary_pos_tensors[0].GetPtr<void>(false)) {
        full_rotary_pos = *step_rotary_pos;
      } else {
        // Full-sequence rotary positions, host-built from dp_reqs (CpCommunicator's gathers are typed
        // to the model's inter dtype, not int64 -- same reasoning as Dsv4Mqa's identical block).
        std::vector<int64_t> rotary_pos_host(full_context_tokens, 0);
        const size_t filled = ModelInput::BuildCpFullRotaryPosHost(flash_meta.dp_reqs, rotary_pos_host);
        KLLM_CHECK_WITH_INFO(
            filled == full_context_tokens,
            fmt::format("Dsv41Mqa BuildCpFullRotaryPosHost filled {} rows, expected {}", filled, full_context_tokens));
        full_rotary_pos = cp_full_rotary_pos_tensors[0].GetView({full_context_tokens}, 0);
        if (filled > 0) {
          MemcpyAsync(full_rotary_pos.GetPtr<void>(), rotary_pos_host.data(), filled * sizeof(int64_t),
                      MEMCPY_HOST_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());
        }
      }
    }
#ifdef ENABLE_KUNLUN
    if (sp_active) {
      projection_x = sp_communicator->OutputBuffer(hidden_units).GetView({sp_communicator->ValidRows(), hidden_units});
    }
#endif

    // Bind at allocation capacity without changing hidden1's logical shape. Under PCP the binding is
    // still laid out over the full-sequence row count so the gathered Q/KV block written at offset 0
    // below can never overlap the compressor/indexer projection fields that follow it; those fields are
    // then filled with this rank's own rows only (see ProjectInputs' row count). SP instead projects this
    // rank's valid rows only (GatherInputs packs those into the full TP row space afterwards), so the
    // binding and every projection must follow ValidRows() -- the !205 SP contract.
#ifdef ENABLE_KUNLUN
    const Tensor& projection_input = sp_active ? projection_x : dp_x;
#else
  const Tensor& projection_input = dp_x;
#endif
    auto projected = BindInputBuffer(
        cp_active ? full_context_tokens + dp_decode_tokens : projection_input.shape[0],
        cp_active ? projection_x.dtype : projection_input.dtype,
        cp_active ? cp_full_workspace_tensors[0]
                  : hidden_buffer_tensors_1[0].GetView(
                        forwarding_context.GetForwardingBuffers()->buffers_shape_map.at("hidden_buffer_1")),
        // token_num is the per-field RESERVATION (stride) and must stay at the full row count even when
        // only ValidRows() rows are projected: GatherInputs expands each field in place to Rows() rows.
        cp_active ? full_context_tokens + dp_decode_tokens : dp_total_tokens, forwarding_context);
    if (cp_active) {
      // Keep the local GEMM row count: full-row Q/KV projection changes backend rounding.
      projected.qkv =
          hidden_buffer_tensors_1[0].GetView({dp_total_tokens, static_cast<size_t>(q_lora_rank_ + head_dim_)});
    }
    STATUS_CHECK_RETURN(ProjectInputs(projection_input, projection_input, projected));
    if (cp_active) {
      const size_t width = q_lora_rank_ + head_dim_;
      Tensor local_prefill = projected.qkv.GetView({dp_context_tokens, width});
      Tensor full_qkv = cp_full_workspace_tensors[0].GetView({full_context_tokens + dp_decode_tokens, width});
      STATUS_CHECK_RETURN(cp_communicator->AllGatherKv(local_prefill, full_qkv, flash_meta.token_reverse_index,
                                                       flash_meta.cp_max_rank_tokens));
      if (dp_decode_tokens > 0) {
        Tensor decode_src = projected.qkv.GetView({dp_decode_tokens, width}, dp_context_tokens * width);
        Tensor decode_dst = full_qkv.GetView({dp_decode_tokens, width}, full_context_tokens * width);
        STATUS_CHECK_RETURN(copy_layer_->Forward(&decode_src, &decode_dst));
      }
      projected.qkv = full_qkv.GetView({full_context_tokens + dp_decode_tokens, width});
    }
    const size_t input_rows = projected.qkv.shape[0];
    size_t q_storage_rows = input_rows;
#ifdef ENABLE_KUNLUN
    if (sp_active) q_storage_rows = sp_communicator->Rows();
#endif
    Tensor q_a_tensor = cp_active ? cp_full_q_a_tensors[0].GetView({input_rows, static_cast<size_t>(q_lora_rank_)})
                                  : reduce_buffer_tensors[0].GetView({input_rows, static_cast<size_t>(q_lora_rank_)});
    // SP gathers both normalized fields in place. Reserve the full Q row range
    // before KV, so expanding Q cannot overwrite the gathered KV output.
    Tensor kv_a_tensor = cp_active ? cp_full_kv_a_tensors[0].GetView({input_rows, static_cast<size_t>(head_dim_)})
                                   : reduce_buffer_tensors[0].GetView({input_rows, static_cast<size_t>(head_dim_)},
                                                                      q_storage_rows * q_lora_rank_);
    if (input_rows > 0) {
      STATUS_CHECK_RETURN(qkv_a_norm_->ForwardParallel(
          projected.qkv.GetView({input_rows, static_cast<size_t>(q_lora_rank_)}),
          projected.qkv.GetView({input_rows, static_cast<size_t>(head_dim_)}, q_lora_rank_), q_a_tensor, kv_a_tensor));
    }
#if defined(ENABLE_KUNLUN) || defined(ENABLE_CUDA)
    Tensor q_a_scales;
    if (reuse_q_quant_) {
      Tensor quantized_q;
      STATUS_CHECK_RETURN(wq_b_proj_->QuantizeInput(q_a_tensor, quantized_q, q_a_scales));
#  ifdef ENABLE_KUNLUN
      q_a_tensor = quantized_q;
#  endif
    }
#endif
#ifdef ENABLE_KUNLUN
    if (sp_active) {
      // Gather local Q and its scales back into the shared quantization workspace.
      std::vector<Tensor*> fields{&q_a_tensor};
      if (reuse_q_quant_) fields.push_back(&q_a_scales);
      fields.push_back(&kv_a_tensor);
      if (compressor_v41_) fields.push_back(&projected.compressor);
      if (sparse_mla_indexer_) fields.push_back(&projected.index_weights);
      STATUS_CHECK_RETURN(sp_communicator->GatherInputs(fields));
    }
#endif
    Tensor indexer_q_a_input = q_a_tensor;
    Tensor full_kv_a = kv_a_tensor;
#ifndef ENABLE_KUNLUN
    if (cp_active) {
      // CUDA writes prefill through PCP and attends decode through the local paged path.
      full_kv_a = kv_a_tensor.GetView({full_context_tokens, static_cast<size_t>(head_dim_)});
      kv_a_tensor = reduce_buffer_tensors[0].GetView({dp_total_tokens, static_cast<size_t>(head_dim_)});
      if (dp_decode_tokens > 0) {
        Tensor decode_src = cp_full_kv_a_tensors[0].GetView({dp_decode_tokens, static_cast<size_t>(head_dim_)},
                                                            full_context_tokens * head_dim_);
        Tensor decode_dst =
            kv_a_tensor.GetView({dp_decode_tokens, static_cast<size_t>(head_dim_)}, dp_context_tokens * head_dim_);
        STATUS_CHECK_RETURN(copy_layer_->Forward(&decode_src, &decode_dst));
      }

      // wq_b's input in this rank's zigzag row order: pull the gathered prefill rows back out, then append this
      // rank's decode rows right after them. cp_full_q_a_buffer is released here (it is reused for the gathered
      // compressor projection below), so this has to happen now rather than in the wq_b stage.
      local_q_a = cp_local_q_a_tensors[0].GetView({dp_total_tokens, static_cast<size_t>(q_lora_rank_)});
      if (dp_context_tokens > 0) {
        Tensor gathered_prefill_q_a = q_a_tensor.GetView({full_context_tokens, static_cast<size_t>(q_lora_rank_)});
        Tensor local_prefill_q_a = local_q_a.GetView({dp_context_tokens, static_cast<size_t>(q_lora_rank_)});
        STATUS_CHECK_RETURN(cp_communicator->ScatterToLocal(gathered_prefill_q_a, local_prefill_q_a,
                                                            flash_meta.local_abs_positions_dev));
      }
      if (dp_decode_tokens > 0) {
        Tensor decode_src = q_a_tensor.GetView({dp_decode_tokens, static_cast<size_t>(q_lora_rank_)},
                                               full_context_tokens * static_cast<size_t>(q_lora_rank_));
        Tensor decode_dst = local_q_a.GetView({dp_decode_tokens, static_cast<size_t>(q_lora_rank_)},
                                              dp_context_tokens * static_cast<size_t>(q_lora_rank_));
        STATUS_CHECK_RETURN(copy_layer_->Forward(&decode_src, &decode_dst));
      }
      indexer_q_a_input = local_q_a;
    }
#endif
    // All reads of x are complete. Its storage can now serve the downstream workspaces.

    // ── Compressor V4.1 (ratio 1/2, kv-source layers) ───────────────────────
    // Output kv_compressed_output_tensor [T, head_dim]: the pre-RoPE latent published by
    // C1 (ratio 1) / C2 (ratio 2), consumed by the indexer's wk and the attention core.
    // Under PCP the compressor runs at full-sequence width (its pooling spans every new token of the
    // CP group); the plain buffer's allocation already covers cp_full_tokens (CreateBuffers), so the
    // full-width view rides the same TensorBuffer.
    CREATE_BUFFER_SCOPE(kv_compressed_output_tensors, dsv41_attn_buffer_.kv_compressed_output_buffer);
    Tensor& kv_compressed_output_tensor = kv_compressed_output_tensors[0];
    KLLM_CHECK_WITH_INFO(!model_input->IsLateLayerTailActive() || !compressor_v41_,
                         "Late layers must not write new compressed KV");
    if (compressor_v41_) {
      // PCP: the projection ran on this rank's own rows, but the gated pooling still spans every new token
      // of the CP group (its pairs cross rank boundaries, and the C2 state ring plus the compressed-KV store
      // are replicated), so the narrow projection is gathered back into sequence order first. Same pooling
      // and store math as a full-width projection, 1/cp_size of the projection GEMM.
      Tensor compressor_projection = projected.compressor;
      if (cp_active) {
        const size_t projection_width = static_cast<size_t>(compress_ratio_) * head_dim_;
        Tensor full_projection =
            cp_full_q_a_tensors[0].GetView({full_context_tokens + dp_decode_tokens, projection_width});
        STATUS_CHECK_RETURN(cp_communicator->AllGatherKvWithLocalTail(
            projected.compressor, full_projection, flash_meta.token_reverse_index, flash_meta.cp_max_rank_tokens,
            dp_context_tokens));
        compressor_projection = full_projection;
      }
      Tensor& compressor_workspace = cp_active ? cp_full_x_tensors[0] : hidden_buffer_tensors_0[0];
      Tensor& compressor_out = kv_compressed_output_tensor;
      // No shape pre-set: CompressorV41::Forward derives total_tokens from its INPUT (x.shape[0]) and
      // writes the output shape itself on the way out, so anything stamped here is overwritten. The
      // pre-set was also a mutation of the buffer's persistent tensor (TensorBufferScope hands out a
      // reference), which would have outlived this layer had the callee not fixed it up. Under PCP that
      // row count must be the FULL-sequence one, hence the gathered projection for both arguments.
      STATUS_CHECK_RETURN(compressor_v41_->Forward(compressor_projection, /*workspace*/ compressor_workspace,
                                                   compressor_out, forwarding_context, &compressor_projection));
    }

    // ── Indexer (index-source layers) ────────────────────────────────────────
    // PCP: the indexer runs on THIS rank's rows (prefill + decode), scored against the CP group's full
    // compressed KV through the CP-localized meta pair; its top-k therefore lands in local_topk_indices.
    CREATE_BUFFER_SCOPE(topk_indices_tensors, dsv41_attn_buffer_.topk_indices_buffer);
    Tensor& topk_indices_tensor =
        model_input->GetAttentionTopkOverride() ? *model_input->GetAttentionTopkOverride() : topk_indices_tensors[0];
    if (cp_active) {
      local_topk_indices = cp_local_topk_tensors[0].GetView({dp_total_tokens, cp_local_topk_tensors[0].shape[1]});
      // The late-layer tail switch (the first late layer, which runs without CP) rebuilds its indexer from the
      // GLOBAL packed row space: [gathered prefill rows in sequence-major order, decode rows]. Its row count
      // is fixed for the whole step, so keep checking it here.
      const auto& cp_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(*model_input->shared_attention_meta);
      if (cp_shared.late_layer_tail && cp_shared.late_layer_tail->prepared) {
        KLLM_CHECK_WITH_INFO(
            static_cast<size_t>(cp_shared.late_layer_tail->local_full_tokens) == full_context_tokens + dp_decode_tokens,
            fmt::format("Tail row count mismatch: tail.local_full_tokens={} vs cp rows={}",
                        cp_shared.late_layer_tail->local_full_tokens, full_context_tokens + dp_decode_tokens));
      }
    }
    if (sparse_mla_indexer_) {
      // On kv-source layers the indexer's wk consumes the compressor's published latent;
      // a pure index-source layer has no fresh latent, so wk is skipped.
      const Tensor* latent = compressor_v41_ ? &kv_compressed_output_tensor : nullptr;
      Tensor& indexer_out = cp_active ? local_topk_indices : topk_indices_tensor;
      Tensor& indexer_workspace = cp_active ? cp_full_x_tensors[0] : hidden_buffer_tensors_0[0];
      // Under PCP the indexer reads the CP-localized meta, whose own rotary_embedding_pos already holds this
      // rank's zigzag rows (PrepareFlashRotary's cp_size > 1 branch), so no full-sequence positions are
      // needed. SP is the exception: GatherInputs expanded the projected fields in place to the full TP row
      // space, so the indexer's own projections must read the full-row x (!205's indexer_x_input contract),
      // otherwise the q rows disagree with the indexer meta's token_num.
#ifdef ENABLE_KUNLUN
      const Tensor& indexer_x_input = sp_active ? dp_x : projection_x;
#else
    const Tensor& indexer_x_input = projection_x;
#endif
      const Tensor* indexer_cp_rotary = nullptr;
      // Dedicated Q scratch so the indexer does not clobber its x input (see SparseMlaIndexer::Forward's
      // q_indexer_out contract and Dsv4Mqa's q_indexer_buffer).
      CREATE_BUFFER_SCOPE(q_indexer_tensors, dsv41_attn_buffer_.q_indexer_buffer);
      STATUS_CHECK_RETURN(sparse_mla_indexer_->Forward(indexer_x_input, indexer_q_a_input,
                                                       /*workspace*/ indexer_workspace,
                                                       /*context_use_dsa=*/true, indexer_out, forwarding_context,
                                                       latent, indexer_cp_rotary, &q_indexer_tensors[0],
                                                       &projected.index_weights, /*pcp_local=*/cp_active));
      static_cast<DeepSeekV41SharedAttentionMeta&>(model_input->GetSharedAttentionMeta()).published_topk_ratio =
          static_cast<int>(compress_ratio_);

      // Late-layer tail: publish the global packed layout this one boundary layer is the sole producer of.
      auto& cp_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(model_input->GetSharedAttentionMeta());
      if (cp_active && pcp_tail_boundary_ && cp_shared.late_layer_tail && cp_shared.late_layer_tail->prepared &&
          cp_shared.late_layer_tail->layout.total_tail_tokens > 0) {
        KLLM_CHECK_WITH_INFO(compress_ratio_ == 1,
                             fmt::format("tail boundary local layer {} must publish a C1 top-k (ratio={})",
                                         local_layer_idx_, compress_ratio_));
        KLLM_CHECK(static_cast<size_t>(cp_shared.late_layer_tail->local_full_tokens) ==
                   full_context_tokens + dp_decode_tokens);
        Tensor full_topk =
            topk_indices_tensor.GetView({full_context_tokens + dp_decode_tokens, topk_indices_tensor.shape[1]}, 0);
        STATUS_CHECK_RETURN(
            cp_communicator->AllGatherKvWithLocalTail(local_topk_indices, full_topk, flash_meta.token_reverse_index,
                                                      flash_meta.cp_max_rank_tokens, dp_context_tokens));
        // The hierarchical candidate table is row-indexed too: the rank-local run keeps this rank's rows in
        // [0, dp_total_tokens) and the tail replay gathers them by global packed row. On a mixed step the
        // decode rows sit directly behind this rank's prefill rows in the same tensor, while the prefill
        // scatter writes [0, full_context_tokens) -- i.e. straight over them -- so stage the (replicated)
        // decode rows in the indexer's now-idle Q scratch and put them back after the collective.
        auto& candidates = model_input->GetSharedAttentionMeta().GetDSA()->hierarchical_candidate_blocks;
        if (candidates.GetPtr<void>() != nullptr && candidates.shape.size() == 2) {
          const size_t candidate_width = candidates.shape[1];
          Tensor local_prefill_candidates = candidates.GetView({dp_context_tokens, candidate_width}, 0);
          Tensor full_prefill_candidates = candidates.GetView({full_context_tokens, candidate_width}, 0);
          Tensor staged_decode_candidates;
          if (dp_decode_tokens > 0) {
            Tensor decode_src =
                candidates.GetView({dp_decode_tokens, candidate_width}, dp_context_tokens * candidate_width);
            const size_t decode_bytes = decode_src.GetTotalBytes();
            KLLM_CHECK_WITH_INFO(decode_bytes <= q_indexer_tensors[0].GetTotalBytes(),
                                 "q_indexer_buffer is too small to stage the decode hierarchical candidates");
            staged_decode_candidates = Tensor(MemoryLocation::LOCATION_DEVICE, candidates.dtype,
                                              {dp_decode_tokens, candidate_width}, q_indexer_tensors[0].GetPtr<void>());
            MemcpyAsync(staged_decode_candidates.GetPtr<void>(), decode_src.GetPtr<void>(), decode_bytes,
                        MEMCPY_DEVICE_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());
          }
          STATUS_CHECK_RETURN(cp_communicator->AllGatherKv(local_prefill_candidates, full_prefill_candidates,
                                                           flash_meta.token_reverse_index,
                                                           flash_meta.cp_max_rank_tokens));
          if (dp_decode_tokens > 0) {
            Tensor decode_dst =
                candidates.GetView({dp_decode_tokens, candidate_width}, full_context_tokens * candidate_width);
            MemcpyAsync(decode_dst.GetPtr<void>(), staged_decode_candidates.GetPtr<void>(),
                        staged_decode_candidates.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                        forwarding_context.GetContext()->device->GetPrimaryComputeStream());
          }
        }
      }
    }

    // Now hidden_buffer_tensors_0 and hidden_buffer_tensors_1 are free

    // ── wq_b: q_lora → Q ─────────────────────────────────────────────────────
    std::vector<Tensor>& q_tensors = hidden_buffer_tensors_1;
    // The Q rows this Forward consumes. Non-CP keeps them in hidden_buffer_tensors_1 (Linear::Forward
    // stamps the shape); PCP materializes only this rank's own rows in the dedicated Q buffer, because
    // both consumers -- the fused QNorm+RoPE kernel in RunDsv4AttentionCP and the paged decode path --
    // read nothing else. Running wq_b over the gathered full sequence (4x the GEMM on CP4) and
    // storing its 568 MiB result was pure redundancy.
    Tensor local_q;
    if (!cp_active) {
#ifdef ENABLE_KUNLUN
      if (decode_tp_size_ > 1 && dp_decode_tokens > 0) {
        STATUS_CHECK_RETURN(ProjectQueries(q_a_tensor, q_tensors[0], dp_context_tokens, dp_decode_tokens));
      } else {
        STATUS_CHECK_RETURN(wq_b_proj_->Forward(q_a_tensor, q_tensors[0]));
      }
      local_q = q_tensors[0];
#else
    local_q = q_tensors[0];
    // Decode TP packs the decode rows at a narrower stride, so Q cannot be a single GEMM over the
    // whole batch; the helper keeps the plain single GEMM whenever there is nothing to split.
    STATUS_CHECK_RETURN(ProjectQueriesByPhase(q_a_tensor, local_q, dp_context_tokens, dp_decode_tokens));
#endif
    } else {
#ifndef ENABLE_KUNLUN
      local_q = cp_full_q_tensors[0].GetView({dp_total_tokens, q_stride});
      // local_q_a was materialized right after the a-norm (zigzag prefill rows plus this rank's decode
      // rows); it is also the indexer's Q input, so it is shared rather than rebuilt here.
      STATUS_CHECK_RETURN(ProjectQueriesByPhase(local_q_a, local_q, dp_context_tokens, dp_decode_tokens));
#endif
    }

    // Now hidden_buffer_tensors_0 is free

#ifdef ENABLE_KUNLUN
    auto& mqa_meta = static_cast<DeepSeekV41SharedAttentionMeta&>(shared_meta).mqa_v41.batch;
    if (decode_tp_size_ > 1 && dp_decode_tokens > 0) {
      auto attend_range = [&](size_t rows, size_t offset, bool decode) -> Status {
        if (rows == 0) return Status();
        const size_t width = decode ? q_stride / decode_tp_size_ : q_stride;
        Tensor q = q_tensors[0].GetView({rows, width}, offset * q_stride);
        Tensor kv = kv_a_tensor.GetView({rows, kv_stride}, offset * kv_stride);
        Tensor out = attn_output.GetView({rows, width}, offset * q_stride);
        Tensor topk =
            topk_indices_tensor.GetView({rows, topk_indices_tensor.shape[1]}, offset * topk_indices_tensor.shape[1]);
        Dsv4AttentionInputs inputs;
        inputs.q = &q;
        inputs.kv = &kv;
        inputs.attn_sink = decode ? &decode_attn_sink_weight_ : &attn_sink_weight_;
        inputs.mqa_meta = &mqa_meta;
        if (compress_ratio_ > 0) inputs.extra_indices = &topk;
        return decode ? paged_dsv4_attention_layer_->ForwardRows(inputs, &out, offset)
                      : flash_dsv4_attention_layer_->Forward(inputs, &out);
      };
      STATUS_CHECK_RETURN(attend_range(dp_context_tokens, 0, false));
      STATUS_CHECK_RETURN(attend_range(dp_decode_tokens, dp_context_tokens, true));
    } else {
      // CP disabled, or no decode rows: retain the existing projection/attention path.
      auto* layer = decode_tp_size_ > 1 ? flash_dsv4_attention_layer_.get() : nullptr;
      if (layer) {
        STATUS_CHECK_RETURN(RunDsv4Attention(layer, mqa_meta, q_tensors[0], kv_a_tensor, attn_output,
                                             topk_indices_tensor, dp_total_tokens, 0, 0, q_stride, kv_stride));
      } else {
        STATUS_CHECK_RETURN(RunDsv4Attention(paged_dsv4_attention_layer_.get(), mqa_meta, q_tensors[0], kv_a_tensor,
                                             attn_output, topk_indices_tensor, dp_total_tokens, 0, 0, q_stride,
                                             kv_stride, &shared_meta.GetStandard()->layer_kv_cache_ptr));
      }
    }
  }
#else
  Tensor& layer_kv_cache_ptr = shared_meta.GetStandard()->layer_kv_cache_ptr;
  MqaV41SharedAttentionMeta& mqa_v41_shared = *shared_meta.GetMqaV41();

  // cp_active forces this branch even when this rank's zigzag share is empty (dp_context_tokens
  // == 0): the rank still joins the CP collectives inside RunDsv4AttentionCP (ScatterToLocal/
  // AllGatherKv) its peers block in.
  if (dp_context_tokens > 0 || cp_active) {
    auto& flash_mqa_v41 = mqa_v41_shared.prefill;
    if (cp_active) {
      Tensor local_q_prefill = local_q.GetView({dp_context_tokens, q_stride});
      // The indexer already produced this rank's own top-k rows, so the attend phase reads them directly
      // (no ScatterToLocal of a full-sequence result) and the decode rows sit right after the prefill rows.
      Tensor local_topk_prefill = local_topk_indices.GetView({dp_context_tokens, local_topk_indices.shape[1]});
      STATUS_CHECK_RETURN(RunDsv4AttentionCP(cp_communicator, flash_meta, flash_mqa_v41, local_q_prefill, full_kv_a,
                                             full_rotary_pos, local_topk_prefill, attn_output, layer_kv_cache_ptr,
                                             mqa_v41_shared.layer_swa_kv_cache_ptr_tensor, full_context_tokens,
                                             dp_context_tokens, forwarding_context));
    } else {
      STATUS_CHECK_RETURN(RunDsv4Attention(flash_dsv4_attention_layer_.get(), flash_mqa_v41, q_tensors[0], kv_a_tensor,
                                           attn_output, topk_indices_tensor, dp_context_tokens,
                                           /*q_elem_offset*/ 0, /*topk_offset*/ 0, q_stride, kv_stride,
                                           &layer_kv_cache_ptr, &mqa_v41_shared.layer_swa_kv_cache_ptr_tensor));
    }
  }

  if (dp_decode_tokens > 0) {
    // q/kv/output/top-k are all in this rank's local layout: the indexer produced the decode rows right
    // after this rank's prefill rows, so one offset drives both. (Before the indexer was localized its
    // top-k rows came after the full gathered prefill set and the two offsets differed.)
    //
    // Decode TP narrows the decode rows to this peer's head count, so their element offset is
    // prefill_rows * q_stride + decode_row * decode_stride while the KV rows stay densely packed at
    // the prefill+decode row index. q_elem_offset and kv_elem_offset therefore advance independently.
    const size_t decode_stride = decode_tp_size_ > 1 ? q_stride / decode_tp_size_ : q_stride;
    const Tensor* decode_sink = decode_tp_size_ > 1 ? &decode_attn_sink_weight_ : nullptr;
    // Upstream merged the varlen decode batches: one layer-owned decode meta covers every decode row,
    // with this rank's prefill rows directly in front of them in the local layout.
    auto& decode = mqa_v41_shared.decode;
    KLLM_CHECK_WITH_INFO(decode.prepared && decode.token_num == dp_decode_tokens,
                         "V4.1 decode MQA metadata was not prepared");
    Tensor& decode_topk_tensor = cp_active ? local_topk_indices : topk_indices_tensor;
    STATUS_CHECK_RETURN(RunDsv4Attention(paged_dsv4_attention_layer_.get(), decode, local_q, kv_a_tensor, attn_output,
                                         decode_topk_tensor, dp_decode_tokens, dp_context_tokens * q_stride,
                                         dp_context_tokens, decode_stride, kv_stride, &layer_kv_cache_ptr,
                                         &mqa_v41_shared.layer_swa_kv_cache_ptr_tensor, dp_context_tokens * kv_stride,
                                         decode_sink));
  }
#endif

  // pd_v2 Prefill: per-layer KV-write hook, same contract as Dsv4Mqa. V4.1 attention runs
  // through this module instead of flash_mla_attention_layer, so without it the dispatcher
  // never sees a layer complete and no KV / SWA / compressor state is sent to Decode.
  // Reports the node-local index (the dispatcher gates on the node-local layer count).
  //
  // DSpark stages are skipped here: this module only runs for them in the draft forward,
  // which starts after the next batch may already have opened its tracker epoch, so the
  // event could land in the wrong epoch. Their prompt rows are written by the main
  // forward's InjectKVForward, which reports them instead.
  //
  // Reported BEFORE the empty-shard early return below: a CP rank with no local output rows
  // still ran the attention above (KV is replicated on every CP rank), and the dispatcher
  // waits for every node-local layer, so a rank that skipped the report would stall the
  // whole batch's transfer.
  auto pd_v2_tracker = Singleton<pd_v2::PdV2LayerEventTracker>::GetInstance();
  if (!pd_v2_progress_from_inject_ && pd_v2_tracker->IsActive()) {
    pd_v2_tracker->RecordLayerProgress(rank, local_layer_idx_,
                                       forwarding_context.GetContext()->device->GetPrimaryComputeStream());
  }

  if (dp_total_tokens == 0) {
    KLLM_CHECK_WITH_INFO(total_tokens == 0, "Empty CP attention shards must have no local output rows");
    reduce_buffer_tensors[0].shape = {total_tokens, hidden_units};
    reduce_buffer_tensors[0].dtype = x_tensors[0].dtype;
    return Status();
  }

  // Zero every row the outer TP all-reduce must not pick up from this attention-DP group. The reduce
  // buffer is shared with the q_a/kv_a scratch and is not guaranteed to hold zeros there.
  // Defined for both backends: the shared PCP output path below uses it too.
  auto zero_pad_outside_group = [&]() {
    if (!need_zero_padding) {
      return;
    }
    auto& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
    const size_t row_bytes = hidden_units * reduce_buffer_tensors[0].GetDTypeSize();
    if (dp_token_offset > 0) {
      MemsetAsync(reduce_buffer_tensors[0].GetPtr<void>(), 0, dp_token_offset * row_bytes, stream);
    }
    const size_t tail_offset = dp_token_offset + dp_total_tokens;
    if (tail_offset < total_tokens) {
      MemsetAsync(reduce_buffer_tensors[0].GetPtr<uint8_t>() + tail_offset * row_bytes, 0,
                  (total_tokens - tail_offset) * row_bytes, stream);
    }
  };

#ifdef ENABLE_KUNLUN
  if (decode_tp_size_ > 1 && dp_decode_tokens > 0) {
    return ProjectDecodeTpOutput(attn_output, hidden_buffer_tensors_1[0], reduce_buffer_tensors[0], total_tokens,
                                 dp_token_offset, dp_context_tokens, dp_decode_tokens, forwarding_context,
                                 /*reduce_decode_heads=*/!sp_active || cp_active);
  }
#else   // ENABLE_KUNLUN
  if (decode_tp_size_ > 1 && dp_decode_tokens > 0) {
    // Decode TP: the full-group prefill rows and the narrowed decode rows need separate wo_a/wo_b
    // passes, and the decode wo_b only holds this peer's input-channel shard.
    KLLM_CHECK_WITH_INFO(dp_token_offset == 0, "decode TP requires the attention rows to start at row 0");
    const bool has_comm = forwarding_context.GetModelCommunicator() != nullptr;
    Tensor decode_tp_out;
    if (has_comm && !bypass_attn_tp_all_reduce) {
      reduce_buffer_tensors[0].shape = {total_tokens, hidden_units};
      reduce_buffer_tensors[0].dtype = x_tensors[0].dtype;
      decode_tp_out = reduce_buffer_tensors[0].GetView({dp_total_tokens, hidden_units}, 0);
    } else {
      // No outer all-reduce to feed (no communicator, or the single-rank ATTN_TP bypass above): the
      // CP-group sum of the decode rows lands where the decoder reads this block's output.
      decode_tp_out = hidden_buffer_tensors_0[0].GetView({dp_total_tokens, hidden_units}, 0);
    }
    STATUS_CHECK_RETURN(ProjectDecodeTpOutput(attn_output, hidden_buffer_tensors_1[0], decode_tp_out, dp_context_tokens,
                                              dp_decode_tokens, forwarding_context));
    // The bypass implies dp_token_offset == 0 and a full-batch group, so zero_pad_outside_group is a
    // no-op there; skip it entirely to keep the intent explicit.
    if (!bypass_attn_tp_all_reduce) {
      zero_pad_outside_group();
    }
    return Status();
  }
#endif  // ENABLE_KUNLUN

  // Reshape for group-wise Bmm: [T_dp, n_local_heads * head_dim] → [T_dp, n_local_groups, d_per_group]
  const size_t d_per_group = q_stride / o_local_groups_;
  attn_output.shape = {dp_total_tokens, o_local_groups_, d_per_group};

  // Now hidden_buffer_tensors_1 and reduce_buffer_tensors are free

  // ── Step 3: Output path ─────────────────────────────────────────────────────
  // wo_a Bmm: [T_dp, n_local_groups, d_per_group] × [n_local_groups, d_per_group, o_lora_rank]
  //         → [T_dp, n_local_groups, o_lora_rank]
  // hidden_buffer_tensors_1 still carries the decoder's hidden-width view: on the non-CP path wq_b
  // had stamped it to the Q width, but PCP no longer stages Q there, so size it for the Bmm itself.
  // q_stride == n_local_heads * head_dim is the widest attention row (>= n_local_groups * o_lora_rank).
  const auto& hidden_buf_shape = forwarding_context.GetForwardingBuffers()->buffers_shape_map.at("hidden_buffer_1");
  size_t hidden_buf_elems = 1;
  for (const size_t dim : hidden_buf_shape) {
    hidden_buf_elems *= dim;
  }
  KLLM_CHECK_WITH_INFO(hidden_buf_elems >= dp_total_tokens * q_stride,
                       fmt::format("hidden_buffer_1 holds {} elements, needs {} ({} rows x {} cols)", hidden_buf_elems,
                                   dp_total_tokens * q_stride, dp_total_tokens, q_stride));
  hidden_buffer_tensors_1[0].shape = {dp_total_tokens, q_stride};
  STATUS_CHECK_RETURN(wo_a_bmm_->Forward(attn_output, hidden_buffer_tensors_1[0]));

  // Flatten for wo_b: [T_dp, n_local_groups * o_lora_rank]
  hidden_buffer_tensors_1[0].shape = {dp_total_tokens, o_local_groups_ * o_lora_rank_};

  // wo_b: [T_dp, n_local_groups * o_lora_rank] → [T_dp, hidden_size]
  // TP mode: write this group's partial output into its absolute row range of the full-batch
  // reduce buffer; rows outside the range were zeroed so the full-TP AllReduce composes each
  // row from exactly the owning group's contribution.
  if (forwarding_context.GetModelCommunicator() && !bypass_attn_tp_all_reduce) {
    reduce_buffer_tensors[0].shape = {total_tokens, hidden_units};
    reduce_buffer_tensors[0].dtype = x_tensors[0].dtype;
    Tensor dp_reduce_out =
        reduce_buffer_tensors[0].GetView({dp_total_tokens, hidden_units}, dp_token_offset * hidden_units);
    STATUS_CHECK_RETURN(wo_b_proj_->Forward(hidden_buffer_tensors_1[0], dp_reduce_out));
    // Keep only this attention-DP group's rows in the AllReduce input, right before AllReduce.
    zero_pad_outside_group();
  } else {
    // Either there is no outer all-reduce, or the single-rank ATTN_TP bypass above already made it a
    // no-op copy: write the block's output where the decoder reads it. Safe in place because the
    // bypass guarantees dp_token_offset == 0, dp_total_tokens == total_tokens and
    // hidden_units <= q_stride, and attn_output (a q_stride-wide view of this same buffer) has already
    // been consumed by wo_a.
    STATUS_CHECK_RETURN(wo_b_proj_->Forward(hidden_buffer_tensors_1[0], hidden_buffer_tensors_0[0]));
  }

  return Status();
}

template <typename LayerT>
Status Dsv41Mqa::RunDsv4Attention(LayerT* attention_layer, Dsv41MqaBatchMeta& mqa_input_info, Tensor& q_tensor,
                                  Tensor& kv_tensor, Tensor& attn_output, Tensor& topk_indices_tensor,
                                  size_t token_count, size_t q_elem_offset, size_t topk_offset, size_t q_stride,
                                  size_t kv_stride, Tensor* layer_kv_cache_ptr, Tensor* layer_swa_kv_cache_ptr_tensor,
                                  size_t kv_elem_offset, const Tensor* attn_sink) {
  const size_t kv_offset = kv_elem_offset == kKvOffsetFollowsQuery ? q_elem_offset : kv_elem_offset;
  Tensor current_q = q_tensor.GetView({token_count, q_stride}, q_elem_offset);
  Tensor current_kv = kv_tensor.GetView({token_count, kv_stride}, kv_offset);
  Tensor current_output = attn_output.GetView({token_count, q_stride}, q_elem_offset);

  Dsv4AttentionInputs inputs;
  inputs.q = &current_q;
  inputs.kv = &current_kv;
  inputs.attn_sink = attn_sink != nullptr ? attn_sink : &attn_sink_weight_;
#ifdef ENABLE_KUNLUN
  inputs.mqa_meta = &mqa_input_info;
#else
  Tensor& tile_sched_meta = compress_ratio_ == 0   ? mqa_input_info.c0_tile_scheduler_metadata
                            : compress_ratio_ == 1 ? mqa_input_info.c1_tile_scheduler_metadata
                                                   : mqa_input_info.c2_tile_scheduler_metadata;
  Tensor& num_splits = compress_ratio_ == 0   ? mqa_input_info.c0_num_splits
                       : compress_ratio_ == 1 ? mqa_input_info.c1_num_splits
                                              : mqa_input_info.c2_num_splits;

  inputs.rotary_embedding_pos = &mqa_input_info.positions_tensor;
  inputs.layer_swa_kv_cache = layer_swa_kv_cache_ptr_tensor;
  inputs.tile_scheduler_metadata = &tile_sched_meta;
  inputs.num_splits = &num_splits;
  inputs.raw_out_loc = &mqa_input_info.raw_out_loc_tensor;
  inputs.swa_indices = &mqa_input_info.window_indices_tensor;
#  if defined(HAS_SM120) || defined(HAS_SM120A)
  if (mqa_input_info.sm120_swa_indices_tensor.template GetPtr<void>(false) != nullptr) {
    inputs.prepared_swa_indices = &mqa_input_info.sm120_swa_indices_tensor;
    inputs.prepared_swa_lengths = &mqa_input_info.sm120_swa_lengths_tensor;
  }
#  endif
#endif
  Tensor topk_indices_view;
  if (compress_ratio_ > 0) {
#ifndef ENABLE_KUNLUN
    inputs.layer_extra_kv_cache = layer_kv_cache_ptr;
#endif
    topk_indices_view = topk_indices_tensor.GetView({token_count, topk_indices_tensor.shape[1]},
                                                    topk_offset * topk_indices_tensor.shape[1]);
    inputs.extra_indices = &topk_indices_view;
  }
  STATUS_CHECK_RETURN(attention_layer->Forward(inputs, &current_output));
#ifndef ENABLE_KUNLUN
  if (tile_sched_meta.shape.size() > 2) {
    tile_sched_meta.shape[2] = 1;  // Mark tile_scheduler_metadata as initialized
  }
#endif

  return Status();
}

#ifndef ENABLE_KUNLUN

Status Dsv41Mqa::ProjectQueriesByPhase(const Tensor& q_a, Tensor& q, size_t prefill, size_t decode) {
  const size_t q_stride = n_local_heads_ * head_dim_;
  if (decode_tp_size_ <= 1 || decode == 0) {
    q.shape = {prefill + decode, q_stride};
    if (prefill + decode == 0) {
      return Status();
    }
    return wq_b_proj_->Forward(q_a, q);
  }

  KLLM_CHECK_WITH_INFO(decode_wq_b_proj_ != nullptr, "decode TP needs the wq_b.decode_tp projection");
  const size_t decode_stride = q_stride / decode_tp_size_;
  if (prefill > 0) {
    Tensor prefill_in = q_a.GetView({prefill, static_cast<size_t>(q_lora_rank_)}, 0);
    Tensor prefill_out = q.GetView({prefill, q_stride}, 0);
    STATUS_CHECK_RETURN(wq_b_proj_->Forward(prefill_in, prefill_out));
  }
  // The decode rows follow the prefill rows at their own width; the same convention is used for
  // attn_output, so only the KV rows keep their dense row index (see Forward's decode loop).
  Tensor decode_in =
      q_a.GetView({decode, static_cast<size_t>(q_lora_rank_)}, prefill * static_cast<size_t>(q_lora_rank_));
  Tensor decode_out = q.GetView({decode, decode_stride}, prefill * q_stride);
  return decode_wq_b_proj_->Forward(decode_in, decode_out);
}

Status Dsv41Mqa::ProjectDecodeTpOutput(Tensor& attention, Tensor& workspace, Tensor& target, size_t prefill,
                                       size_t decode, ForwardingContext& forwarding_context) {
  const size_t hidden = forwarding_context.GetForwardingBuffers()->base_cfg->hidden_units;
  const size_t q_stride = n_local_heads_ * head_dim_;
  // A group's input width is head_dim * n_local_heads / o_local_groups, which the decode geometry
  // preserves because both the heads and the groups shrink by decode_tp_size.
  const size_t group_width = q_stride / o_local_groups_;
  const size_t decode_groups = o_local_groups_ / decode_tp_size_;

  auto project = [&](size_t rows, size_t elem_offset, size_t row_offset, bool is_decode) -> Status {
    if (rows == 0) {
      return Status();
    }
    const size_t groups = is_decode ? decode_groups : o_local_groups_;
    Tensor input = attention.GetView({rows, groups, group_width}, elem_offset);
    // Both phases reuse the same workspace; the prefill wo_b completes before the decode wo_a.
    Tensor intermediate = workspace.GetView({rows, groups * o_lora_rank_});
    STATUS_CHECK_RETURN((is_decode ? decode_wo_a_bmm_.get() : wo_a_bmm_.get())->Forward(input, intermediate));
    intermediate.shape = {rows, groups * o_lora_rank_};
    Tensor out = target.GetView({rows, hidden}, row_offset * hidden);
    STATUS_CHECK_RETURN((is_decode ? decode_wo_b_proj_.get() : wo_b_proj_.get())->Forward(intermediate, out));
    if (is_decode) {
#  ifdef ENABLE_CUDA
      // Sum only the decode rows across the CP peers: their prefill shards hold different sequences,
      // so a collective over the whole buffer would mix unrelated tokens. The decoder's existing
      // ATTN_TP reduction then combines the orthogonal head shards.
      const auto& cp_comm = forwarding_context.GetContext()->device->ext->GetNCCLParam().cp_comm;
      KLLM_CHECK_WITH_INFO(cp_comm.comm != nullptr && cp_comm.world_size == static_cast<int>(decode_tp_size_),
                           fmt::format("decode TP all-reduce needs an initialized cp_comm of size {}, got {}",
                                       decode_tp_size_, cp_comm.world_size));
      auto& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
      // Route through the model communicator: when cp_comm matches the node TP topology (attn_tp == 1)
      // it borrows the TRT reduction for this sum (~9.7 us vs ~15.7 us per call) and issues it inline
      // on the compute stream, so no cross-stream event pair is needed either. It falls back to a
      // plain in-place ncclAllReduce on the same stream for every other topology.
      auto model_comm = forwarding_context.GetModelCommunicator();
      if (model_comm != nullptr) {
        STATUS_CHECK_RETURN(model_comm->ReduceCpSum(out, cp_comm, stream));
      } else {
        NCCL_CHECK(ncclAllReduce(out.GetPtr<void>(), out.GetPtr<void>(), out.GetElementNumber(),
                                 GetNcclDataType(out.dtype), ncclSum, cp_comm.comm, stream.Get()));
      }
#  else
      // decode_tp_size_ stays 1 outside CUDA (see the constructor), so this branch is unreachable
      // there; fail loudly rather than publish a partial sum if that ever changes.
      KLLM_CHECK_WITH_INFO(false, "decode TP output reduction requires the NVIDIA cp_comm");
#  endif
    }
    return Status();
  };

  STATUS_CHECK_RETURN(project(prefill, 0, 0, false));
  return project(decode, prefill * q_stride, prefill, true);
}

#endif  // !ENABLE_KUNLUN

#ifdef ENABLE_KUNLUN

Status Dsv41Mqa::ProjectQueries(const Tensor& q_a, const Tensor& q, size_t prefill, size_t decode) {
  const size_t full_width = n_local_heads_ * head_dim_;
  // Local view only: the decode rows below are packed at full_width / decode_tp_size_, so the
  // {prefill + decode, full_width} row-major shape misdescribes their stride.
  Tensor q_full = q.GetView({prefill + decode, full_width});
  // Routed decode DP groups keep the original mixed-batch GEMM geometry.
  if (decode_tp_size_ == 1) return prefill + decode > 0 ? wq_b_proj_->Forward(q_a, q_full) : Status();
  if (prefill > 0) {
    Tensor input = q_a.GetView({prefill, q_lora_rank_});
    Tensor output = q_full.GetView({prefill, full_width});
    STATUS_CHECK_RETURN(wq_b_proj_->Forward(input, output));
  }
  if (decode > 0) {
    Tensor input = q_a.GetView({decode, q_lora_rank_}, prefill * q_lora_rank_);
    Tensor output = q_full.GetView({decode, full_width / decode_tp_size_}, prefill * full_width);
    auto* linear = decode_tp_size_ > 1 ? decode_wq_b_proj_.get() : wq_b_proj_.get();
    STATUS_CHECK_RETURN(linear->Forward(input, output));
  }
  return Status();
}

Status Dsv41Mqa::ProjectDecodeTpOutput(Tensor& attention, Tensor& workspace, Tensor& reduce, size_t total_rows,
                                       size_t token_offset, size_t prefill, size_t decode, ForwardingContext& context) {
  return ProjectDecodeTpOutput(attention, workspace, reduce, total_rows, token_offset, prefill, decode, context,
                               /*reduce_decode_heads=*/true);
}

Status Dsv41Mqa::ProjectDecodeTpOutput(Tensor& attention, Tensor& workspace, Tensor& reduce, size_t total_rows,
                                       size_t token_offset, size_t prefill, size_t decode, ForwardingContext& context,
                                       bool reduce_decode_heads) {
  const size_t hidden = context.GetForwardingBuffers()->base_cfg->hidden_units;
  const size_t full_width = n_local_heads_ * head_dim_;
  const size_t group_width = full_width / o_local_groups_;
  reduce.shape = {total_rows, hidden};
  reduce.dtype = attention.dtype;
  auto project = [&](size_t rows, size_t offset, bool is_decode) -> Status {
    if (rows == 0) return Status();
    const size_t groups = is_decode ? o_local_groups_ / decode_tp_size_ : o_local_groups_;
    Tensor input = attention.GetView({rows, groups, group_width}, offset * full_width);
    // Both phases reuse the same workspace; prefill wo_b completes before decode wo_a.
    Tensor intermediate = workspace.GetView({rows, groups * o_lora_rank_});
    STATUS_CHECK_RETURN((is_decode ? decode_wo_a_bmm_.get() : wo_a_bmm_.get())->Forward(input, intermediate));
    intermediate.shape = {rows, groups * o_lora_rank_};
    Tensor output = reduce.GetView({rows, hidden}, (token_offset + offset) * hidden);
    STATUS_CHECK_RETURN((is_decode ? decode_wo_b_proj_.get() : wo_b_proj_.get())->Forward(intermediate, output));
    if (is_decode && reduce_decode_heads) {
      // SP consumes these head partials with its own ReduceScatter. Never sum
      // here as well: that would multiply the decoded output by CP size.
      // Sum only decode rows across CP peers: their prefill shards have different
      // lengths/order and MUST NOT enter this collective. The decoder's existing
      // ATTN_TP reduction subsequently combines the orthogonal head shards.
      const auto& comm = context.GetContext()->device->ext->GetBKCLParam().cp_comm;
      const auto ret = bkcl_all_reduce(comm.comm, output.GetPtr<void>(), output.GetPtr<void>(),
                                       output.GetElementNumber(), GetBkclDataType(output.dtype), BKCL_ADD,
                                       context.GetContext()->device->GetPrimaryComputeStream().Get());
      if (ret != BKCL_SUCCESS) return Status(RET_INFER_FAILED, "Decode attention CP head-shard allreduce failed");
    }
    return Status();
  };
  STATUS_CHECK_RETURN(project(prefill, 0, false));
  STATUS_CHECK_RETURN(project(decode, prefill, true));
  auto& stream = context.GetContext()->device->GetPrimaryComputeStream();
  if (token_offset > 0) MemsetAsync(reduce.GetPtr<void>(), 0, token_offset * hidden * reduce.GetDTypeSize(), stream);
  const size_t end = token_offset + prefill + decode;
  if (end < total_rows) {
    MemsetAsync(reduce.GetPtr<uint8_t>() + end * hidden * reduce.GetDTypeSize(), 0,
                (total_rows - end) * hidden * reduce.GetDTypeSize(), stream);
  }
  return Status();
}

Status Dsv41Mqa::PreparePcpSpInputs(SpCommunicator& sp, CpCommunicator& cp, const Tensor& storage,
                                    const Tensor& norm_storage, ForwardingContext& ctx, Dsv41PcpSpInputs& prepared) {
  const auto& input = *ctx.GetModelInput();
  const auto& flash = input.GetFlashMeta();
  const size_t full_rows = sp.Rows();
  const size_t local_rows = input.dp_context_tokens + input.dp_decode_tokens;
  const size_t hidden = ctx.GetForwardingBuffers()->base_cfg->hidden_units;
  Tensor x = sp.OutputBuffer(hidden).GetView({sp.ValidRows(), hidden});
  auto projected = BindInputBuffer(x.shape[0], x.dtype, storage, full_rows, ctx);
  STATUS_CHECK_RETURN(ProjectInputs(x, x, projected));
  CREATE_BUFFER_SCOPE(kv, dsv41_attn_buffer_.cp_full_kv_a_buffer);
  CREATE_BUFFER_SCOPE(q_local, dsv41_attn_buffer_.cp_full_q_a_buffer);
  CREATE_BUFFER_SCOPE(weights, dsv41_attn_buffer_.cp_full_workspace_buffer);
  CREATE_BUFFER_SCOPE(compressed, dsv41_attn_buffer_.kv_compressed_output_buffer);
  Tensor q = norm_storage.GetView({sp.ValidRows(), q_lora_rank_});
  Tensor k = kv[0].GetView({sp.ValidRows(), head_dim_});
  if (sp.ValidRows()) {
    STATUS_CHECK_RETURN(qkv_a_norm_->ForwardParallel(projected.qkv.GetView({sp.ValidRows(), q_lora_rank_}),
                                                     projected.qkv.GetView({sp.ValidRows(), head_dim_}, q_lora_rank_),
                                                     q, k));
  }
  std::vector<Tensor*> fields{&q, &k};
  Tensor compressor;
  if (compressor_v41_) {
    if (compress_ratio_ == 1) {
      compressor = compressed[0].GetView({sp.ValidRows(), head_dim_});
      STATUS_CHECK_RETURN(compressor_v41_->NormalizeProjectedC1(projected.compressor, compressor));
    } else {
      compressor = projected.compressor;
    }
    fields.push_back(&compressor);
  }
  if (sparse_mla_indexer_) fields.push_back(&projected.index_weights);
  STATUS_CHECK_RETURN(sp.GatherInputs(fields));
  prepared.kv_a = k;
  prepared.compressor = compressor;
  auto scatter = [&](Tensor& full, Tensor& local) -> Status {
    Tensor pref_src = full.GetView({flash.token_reverse_index.shape[0], full.shape[1]});
    Tensor pref_dst = local.GetView({input.dp_context_tokens, full.shape[1]});
    STATUS_CHECK_RETURN(cp.ScatterToLocal(pref_src, pref_dst, flash.local_abs_positions_dev));
    if (input.dp_decode_tokens) {
      Tensor src = full.GetView({input.dp_decode_tokens, full.shape[1]}, pref_src.shape[0] * full.shape[1]);
      Tensor dst = local.GetView({input.dp_decode_tokens, full.shape[1]}, input.dp_context_tokens * full.shape[1]);
      STATUS_CHECK_RETURN(copy_layer_->Forward(&src, &dst));
    }
    return Status();
  };
  prepared.q_a = q_local[0].GetView({local_rows, q_lora_rank_});
  STATUS_CHECK_RETURN(scatter(q, prepared.q_a));
  if (reuse_q_quant_) {
    Tensor quantized, scales;
    STATUS_CHECK_RETURN(wq_b_proj_->QuantizeInput(prepared.q_a, quantized, scales));
    prepared.q_a = quantized;
  }
  if (sparse_mla_indexer_) {
    prepared.index_weights =
        Tensor(LOCATION_DEVICE, TYPE_FP32, {local_rows, projected.index_weights.shape[1]}, weights[0].GetPtr<void>());
    STATUS_CHECK_RETURN(scatter(projected.index_weights, prepared.index_weights));
  }
  // Buffer scopes close before the consumer acquires them. Tensor views keep
  // stable storage; all producer/consumer kernels are ordered on the primary stream.
  return Status();
}

Status Dsv41Mqa::ForwardKunlunPcp(CpCommunicator& communicator, const Tensor& x, const Tensor& norm_scratch,
                                  Tensor& attn_output, ForwardingContext& forwarding_context,
                                  const Dsv41PcpSpInputs* prepared, Tensor& local_topk_indices) {
  const auto& model_input = forwarding_context.GetModelInput();
  auto& flash = model_input->GetFlashMeta();
  auto& shared = static_cast<DeepSeekV41SharedAttentionMeta&>(model_input->GetSharedAttentionMeta());
  const size_t local_prefill = model_input->dp_context_tokens;
  const size_t decode = model_input->dp_decode_tokens;
  const size_t local_rows = local_prefill + decode;
  const size_t full_prefill = flash.token_reverse_index.shape[0];
  const size_t full_rows = full_prefill + decode;
  // The batch-level row counts live on Dsv41MqaBatchMeta (shared.mqa_v41.batch) after the batch-meta
  // refactor: token_num is the CP group's whole gathered prefill+decode set, pcp_rows this rank's plan.
  KLLM_CHECK(full_rows == shared.mqa_v41.batch.token_num && local_rows == shared.mqa_v41.batch.pcp_rows);

  auto gather_prefill = [&](const Tensor& local, Tensor& full) {
    return communicator.AllGatherKvWithLocalTail(local, full, flash.token_reverse_index, flash.cp_max_rank_tokens,
                                                 local_prefill);
  };

  CREATE_BUFFER_SCOPE(projected_tensors, dsv41_attn_buffer_.cp_full_workspace_buffer);
  Dsv41InputBuffer projected;
  if (prepared) {
    projected.index_weights = prepared->index_weights;
  } else {
    projected = BindInputBuffer(local_rows, x.dtype, projected_tensors[0], local_rows, forwarding_context);
    STATUS_CHECK_RETURN(ProjectInputs(x, x, projected));
  }

  const size_t q_width = q_lora_rank_;
  const size_t kv_width = head_dim_;
  Tensor q_a = prepared ? prepared->q_a : norm_scratch.GetView({local_rows, q_width});
  Tensor kv_a = norm_scratch.GetView({local_rows, kv_width}, local_rows * q_width);
  if (!prepared && local_rows > 0) {
    STATUS_CHECK_RETURN(qkv_a_norm_->ForwardParallel(projected.qkv.GetView({local_rows, q_width}),
                                                     projected.qkv.GetView({local_rows, kv_width}, q_width), q_a,
                                                     kv_a));
  }
  if (!prepared && reuse_q_quant_) {
    // PCP bypasses the ordinary/SP input path. Quantize its local prefill and
    // decode tail here too, before either skip-quant Q projection consumes it.
    Tensor quantized_q, q_scales;
    STATUS_CHECK_RETURN(wq_b_proj_->QuantizeInput(q_a, quantized_q, q_scales));
    q_a = quantized_q;
  }
  CREATE_BUFFER_SCOPE(kv_tensors, dsv41_attn_buffer_.cp_full_kv_a_buffer);
  Tensor full_kv = prepared ? prepared->kv_a : kv_tensors[0].GetView({full_rows, kv_width});
  if (!prepared) STATUS_CHECK_RETURN(gather_prefill(kv_a, full_kv));

  CREATE_BUFFER_SCOPE(workspace_tensors, dsv41_attn_buffer_.cp_full_x_buffer);
  CREATE_BUFFER_SCOPE(compressed_tensors, dsv41_attn_buffer_.kv_compressed_output_buffer);
  // Plain decode stamps a small logical shape on this shared buffer. PCP's C2
  // gather must see the original allocation capacity, not the preceding decode's
  // token count. Use a local view so we do not change non-CP consumers' shape.
  Tensor compressed = compressed_tensors[0].GetView({dsv41_attn_buffer_.kv_compressed_capacity_rows, kv_width});
  if (compressor_v41_) {
    if (prepared) {
      STATUS_CHECK_RETURN(compressor_v41_->ForwardPcpPrepared(prepared->compressor, workspace_tensors[0], compressed,
                                                              communicator, forwarding_context));
    } else {
      CREATE_BUFFER_SCOPE(compressor_projection, dsv41_attn_buffer_.cp_full_q_a_buffer);
      STATUS_CHECK_RETURN(compressor_v41_->ForwardPcp(projected.compressor, compressor_projection[0],
                                                      workspace_tensors[0], compressed, communicator,
                                                      forwarding_context));
    }
  }

  // Owned by ForwardImpl for the whole step: re-acquiring the TensorBuffer here would throw
  // "dsv41_attn_buffer.cp_local_topk_indices_buffer is in use".
  Tensor local_topk = local_topk_indices.GetView({local_rows, local_topk_indices.shape[1]});
  if (sparse_mla_indexer_) {
    CREATE_BUFFER_SCOPE(q_indexer_tensors, dsv41_attn_buffer_.q_indexer_buffer);
    STATUS_CHECK_RETURN(sparse_mla_indexer_->Forward(x, q_a, workspace_tensors[0], /*context_use_dsa=*/true, local_topk,
                                                     forwarding_context, compressor_v41_ ? &compressed : nullptr,
                                                     /*cp_full_rotary_pos=*/nullptr, &q_indexer_tensors[0],
                                                     &projected.index_weights));

    shared.published_topk_ratio = static_cast<int>(compress_ratio_);
  }
  if (pcp_tail_boundary_ && shared.late_layer_tail && shared.late_layer_tail->prepared &&
      shared.late_layer_tail->layout.total_tail_tokens > 0) {
    // The replay tail switches back to the packed sequence, so publish its C1 source once at the boundary.
    // published_topk_ratio is sticky across layers, so verify this layer itself produced the C1 topk.
    KLLM_CHECK_WITH_INFO(sparse_mla_indexer_ != nullptr && compress_ratio_ == 1,
                         fmt::format("tail boundary local layer {} must publish a C1 topk (indexer={}, ratio={})",
                                     local_layer_idx_, sparse_mla_indexer_ != nullptr, compress_ratio_));
    KLLM_CHECK(shared.late_layer_tail->local_full_tokens == full_rows);
    CREATE_BUFFER_SCOPE(topk_tensors, dsv41_attn_buffer_.topk_indices_buffer);
    Tensor full_topk = topk_tensors[0].GetView({full_rows, local_topk.shape[1]});
    STATUS_CHECK_RETURN(gather_prefill(local_topk, full_topk));
  }

  CREATE_BUFFER_SCOPE(q_tensors, dsv41_attn_buffer_.cp_full_q_buffer);
  Tensor q = q_tensors[0].GetView({local_rows, n_local_heads_ * head_dim_});
  STATUS_CHECK_RETURN(ProjectQueries(q_a, q, local_prefill, decode));
  Dsv4AttentionInputs inputs;
  inputs.q = &q;
  inputs.kv = &full_kv;
  inputs.attn_sink = &attn_sink_weight_;
  inputs.mqa_meta = &shared.mqa_v41.batch;
  if (compress_ratio_ > 0) inputs.extra_indices = &local_topk;
  if (decode_tp_size_ == 1) return flash_dsv4_attention_layer_->ForwardPcpLocal(inputs, &attn_output);

  // Write the full gathered KV exactly once, even when this rank owns zero
  // prefill rows. Attend prefill and decode using different head geometries.
  const size_t prefill_width = n_local_heads_ * head_dim_;
  Tensor prefill_q = q.GetView({local_prefill, prefill_width});
  Tensor prefill_out = attn_output.GetView({local_prefill, prefill_width});
  Tensor prefill_topk = local_topk.GetView({local_prefill, local_topk.shape[1]});
  inputs.q = &prefill_q;
  if (compress_ratio_ > 0) inputs.extra_indices = &prefill_topk;
  STATUS_CHECK_RETURN(flash_dsv4_attention_layer_->ForwardPcpLocal(inputs, &prefill_out));
  if (decode > 0) {
    const size_t decode_width = prefill_width / decode_tp_size_;
    Tensor decode_q = q.GetView({decode, decode_width}, local_prefill * prefill_width);
    Tensor decode_out = attn_output.GetView({decode, decode_width}, local_prefill * prefill_width);
    Tensor decode_topk = local_topk.GetView({decode, local_topk.shape[1]}, local_prefill * local_topk.shape[1]);
    inputs.q = &decode_q;
    inputs.attn_sink = &decode_attn_sink_weight_;
    if (compress_ratio_ > 0) inputs.extra_indices = &decode_topk;
    STATUS_CHECK_RETURN(decode_flash_attention_layer_->ForwardPcpLocal(inputs, &decode_out, local_prefill,
                                                                       /*write_kv=*/false));
  }
  return Status();
}
#endif  // ENABLE_KUNLUN

#ifndef ENABLE_KUNLUN
// PCP two-phase (see the header's doc comment). Mirrors Dsv4Mqa::RunDsv4AttentionCP's structure.
// Note: the original branch-side version also built a Kunlun attend-phase host geometry here
// (local request groupings from flash_meta.local_abs_positions) for the retired Kunlun SWA
// framework; that part was dropped with the master SWA refactor (b8fca643a) and must be
// redesigned on Dsv41MqaMeta if Kunlun PCP is re-landed.
Status Dsv41Mqa::RunDsv4AttentionCP(std::shared_ptr<CpCommunicator> cp_communicator, FlashAttentionMeta& flash_meta,
                                    Dsv41MqaBatchMeta& mqa_meta, Tensor& local_q, Tensor& full_kv,
                                    Tensor& full_rotary_pos, Tensor& local_topk_indices, Tensor& attn_output,
                                    Tensor& layer_kv_cache_ptr, Tensor& layer_swa_kv_cache_ptr_tensor,
                                    size_t full_token_count, size_t local_token_count,
                                    ForwardingContext& forwarding_context) {
  // PCP does not shard KV storage: every rank's SWA pool is a replica, so the write half of the
  // fused kernel still has to cover the CP group's whole gathered new-token set. Q normalization is
  // a per-token transform with no cross-token dependency, so it does NOT have to: it runs in a
  // second, rank-local launch below, and the full-sequence Q plus its 64-head expansion scratch that
  // ForwardWriteOnly used to require are gone (see Dsv41Mqa::CreateBuffers).
  //
  // Expanded-Q geometry follows the layer's SM120 native-head policy; Hopper's packed path expands Q
  // to 64 heads, while kFp8E4M3 emits DENSE fp8 at the true n_local_heads_ width.
  const bool q_is_dense_fp8 = (kv_cache_dtype_ == DataType::TYPE_FP8_E4M3);
  const size_t expanded_q_cols = flash_dsv4_attention_layer_->GetExpandedQueryHeadCount() * head_dim_;

  // ── Phase 1: insert the gathered KV into this rank's replicated pool. ──
  Dsv4AttentionInputs kv_inputs;
  kv_inputs.rotary_embedding_pos = &full_rotary_pos;
  kv_inputs.kv = &full_kv;
  kv_inputs.layer_swa_kv_cache = &layer_swa_kv_cache_ptr_tensor;
  kv_inputs.raw_out_loc = &mqa_meta.raw_out_loc_tensor;
  STATUS_CHECK_RETURN(flash_dsv4_attention_layer_->ForwardKVInsertOnly(kv_inputs));

  if (local_token_count == 0) {
    return Status();
  }

  // This rank's own rows of full_rotary_pos (PER-REQUEST-RELATIVE positions -- not the global
  // batch-concatenated flash_meta.rotary_embedding_pos; see Dsv4Mqa's identical comment).
  CREATE_BUFFER_SCOPE(cp_local_rotary_pos_tensors, dsv41_attn_buffer_.cp_local_rotary_pos_buffer);
  Tensor local_rotary_pos = cp_local_rotary_pos_tensors[0].GetView({local_token_count}, 0);
  STATUS_CHECK_RETURN(
      cp_communicator->ScatterToLocal(full_rotary_pos, local_rotary_pos, flash_meta.local_abs_positions_dev));

  // ── Phase 2: QNorm + RoPE (+ head expand / fp8 quantize) on this rank's own Q rows only. ──
  CREATE_BUFFER_SCOPE(cp_local_expanded_q_tensors, dsv41_attn_buffer_.cp_local_expanded_q_buffer);
  Tensor local_expanded_q = cp_local_expanded_q_tensors[0].GetView({local_token_count, expanded_q_cols}, 0);
  // The scratch is created in the format's own element size (fp8 = 1 byte, bf16 = 2), so the view
  // above already has the row pitch ForwardAttendOnlyT expects; assert the capacity covers it.
  const size_t expanded_q_bytes =
      local_token_count * expanded_q_cols * (q_is_dense_fp8 ? 1u : GetTypeSize(DataType::TYPE_BF16));
  KLLM_CHECK_WITH_INFO(cp_local_expanded_q_tensors[0].GetTotalBytes() >= expanded_q_bytes,
                       fmt::format("PCP local Q scratch holds {} bytes, needs {} ({} rows x {} cols)",
                                   cp_local_expanded_q_tensors[0].GetTotalBytes(), expanded_q_bytes, local_token_count,
                                   expanded_q_cols));
  Dsv4AttentionInputs qnorm_inputs;
  qnorm_inputs.rotary_embedding_pos = &local_rotary_pos;
  qnorm_inputs.q = &local_q;
  STATUS_CHECK_RETURN(flash_dsv4_attention_layer_->ForwardQNormRopeOnly(qnorm_inputs, &local_expanded_q));

  // ── This rank's own top-k rows, already produced by the rank-local indexer run. ──
  // (Before the indexer was localized on this backend, a full-sequence top-k result was scattered here.)

  // This rank's own rows of the SWA window indices (mqa_meta.window_indices_tensor is computed for
  // the whole gathered sequence; attend must read the rows matching local_expanded_q). Mirrors
  // DeepSeekV4's identical ScatterToLocal of window_indices.
  CREATE_BUFFER_SCOPE(cp_local_swa_tensors, dsv41_attn_buffer_.cp_local_swa_block_indices_buffer);
  const size_t swa_width = mqa_meta.window_indices_tensor.shape[1];
  if (local_token_count * swa_width > cp_local_swa_tensors[0].GetElementNumber()) {
    return Status(RET_EXCEED_CAPACITY, "PCP local SWA indices exceed the allocated buffer capacity");
  }
  Tensor local_swa_indices = cp_local_swa_tensors[0].GetView({local_token_count, swa_width}, 0);
  STATUS_CHECK_RETURN(cp_communicator->ScatterToLocal(mqa_meta.window_indices_tensor, local_swa_indices,
                                                      flash_meta.local_abs_positions_dev));

  // ── Phase 3: attend -- only this rank's own local Q rows. ──
  Dsv4AttentionInputs attend_inputs;
  attend_inputs.rotary_embedding_pos = &local_rotary_pos;
  attend_inputs.layer_swa_kv_cache = &layer_swa_kv_cache_ptr_tensor;
  attend_inputs.attn_sink = &attn_sink_weight_;
  attend_inputs.swa_indices = &local_swa_indices;
  // ForwardAttendOnlyT dereferences tile_scheduler_metadata/num_splits unconditionally; select them
  // exactly as the non-CP RunDsv4Attention does (same per-compress-ratio tensors) or the attend kernel
  // receives null pointers.
  // Every scheduler tensor now lives on the layer-owned batch meta (c0/c1/c2), so the CP path selects
  // them exactly like the non-CP RunDsv4Attention; the model-level MLA meta no longer carries one.
  Tensor& tile_sched_meta = compress_ratio_ == 0   ? mqa_meta.c0_tile_scheduler_metadata
                            : compress_ratio_ == 1 ? mqa_meta.c1_tile_scheduler_metadata
                                                   : mqa_meta.c2_tile_scheduler_metadata;
  Tensor& num_splits = compress_ratio_ == 0   ? mqa_meta.c0_num_splits
                       : compress_ratio_ == 1 ? mqa_meta.c1_num_splits
                                              : mqa_meta.c2_num_splits;
  attend_inputs.tile_scheduler_metadata = &tile_sched_meta;
  attend_inputs.num_splits = &num_splits;
  if (compress_ratio_ > 0) {
    attend_inputs.layer_extra_kv_cache = &layer_kv_cache_ptr;
    attend_inputs.extra_indices = &local_topk_indices;
  }
  STATUS_CHECK_RETURN(flash_dsv4_attention_layer_->ForwardAttendOnly(attend_inputs, local_expanded_q, &attn_output));
  // Mark tile_scheduler_metadata as initialized, exactly as the non-CP RunDsv4Attention and
  // Dsv4Mqa::RunDsv4AttentionCP both do -- including the rank guard, since the c1/c2 metas are not
  // guaranteed 3-D. shape[2] is the init flag InvokeFlashSparseMlaWithKVCache reads (see
  // FlashDsv4AttentionLayer::ForwardAttendOnlyT's sched_meta_initialized argument); leaving it at 0
  // made every CP layer re-plan an identical schedule instead of reusing layer 0's. Perf only --
  // the flash and paged paths select tile_sched_meta from different metas, so a mixed prefill+decode
  // step can never have one reuse the other's plan.
  if (tile_sched_meta.shape.size() > 2) {
    tile_sched_meta.shape[2] = 1;
  }

  return Status();
}

#endif  // ENABLE_KUNLUN

}  // namespace ksana_llm
