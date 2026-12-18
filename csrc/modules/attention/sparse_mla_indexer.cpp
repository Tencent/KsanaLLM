/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/sparse_mla_indexer.h"

#ifdef ENABLE_KUNLUN
#  include "cache_manager/cache_layout/glm5_int8_kv.h"
#  include "layers/kunlun/dsv4_indexer_layer.h"
#endif
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/base/attention_meta/indexer_attention_meta.h"
#include "models/base/attention_meta/indexer_shared_attention_meta.h"
#include "models/base/attention_meta/kpool_attention_meta.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "profiler/profile_event.h"
#include "utils/logger.h"
#include "utils/tensor.h"

namespace ksana_llm {

SparseMlaIndexer::SparseMlaIndexer(int layer_idx, LayerCreationContext& creation_context,
                                   ModelCreationConfig& model_creation_config,
                                   std::shared_ptr<LayerWorkspaceManager> query_workspace_mgr)
    : layer_idx_(layer_idx) {
  auto& attn_config = model_creation_config.attn_config;
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
  auto& runtime_config = creation_context.runtime_config;

  // V4.1 init: determine kv-source role and compress/hierarchical settings
  const auto* dsv41_cfg = base_cfg->dsv41_attn;
  is_kv_source_ = dsv41_cfg == nullptr || dsv41_cfg->IsKvSourceLayer(static_cast<uint32_t>(layer_idx));
  is_v41_model_ = dsv41_cfg != nullptr;
#ifdef ENABLE_KUNLUN
  const auto& parallel = runtime_config.parallel_basic_config;
  pcp_query_sharding_ = is_v41_model_ && parallel.IsPcpTp4Topology();
#endif

  if (dsv41_cfg != nullptr) {
    KLLM_CHECK_WITH_INFO(base_cfg->dsv4_attn != nullptr, "SparseMlaIndexer: V4.1 requires a dsv4_attn config");
    v41_compress_ratio_ = base_cfg->dsv4_attn->compress_ratios[layer_idx_];
    KLLM_CHECK_WITH_INFO(v41_compress_ratio_ == 1 || v41_compress_ratio_ == 2,
                         fmt::format("SparseMlaIndexer: unsupported V4.1 compress_ratio {} on layer {}",
                                     v41_compress_ratio_, layer_idx_));

    if (dsv41_cfg->IsHierarchicalIndexerEnabled()) {
      if (dsv41_cfg->IsCandidateSourceLayer(layer_idx_) || dsv41_cfg->UsesCandidates(layer_idx_)) {
        KLLM_CHECK_WITH_INFO(
            v41_compress_ratio_ == 1,
            fmt::format("SparseMlaIndexer: hierarchical top-k requires compress_ratio == 1 on layer {}", layer_idx_));
        hierarchical_mode_ = dsv41_cfg->IsCandidateSourceLayer(layer_idx_) ? 1 : 2;
      }
    }
#ifndef ENABLE_KUNLUN
    KLLM_CHECK_WITH_INFO(
        !(v41_compress_ratio_ == 1 && hierarchical_mode_ == 0),
        fmt::format("SparseMlaIndexer: V4.1 ratio-1 index-source layer {} requires the hierarchical top-k "
                    "(candidate_source_layer >= 0 and this layer at/after it)",
                    layer_idx_));
#endif
  }

#ifdef ENABLE_KUNLUN
  // The ratio is only read from the V4.1 config, so models without it (GLM5) leave it zero and fall back
  // to index_kpool when the indexer parameters are built.
  KLLM_CHECK_WITH_INFO(dsv41_cfg == nullptr || v41_compress_ratio_ != 0,
                       "Kunlun SparseMlaIndexer requires a nonzero V4.1 compress ratio");
  KLLM_CHECK_WITH_INFO(
      hierarchical_mode_ == 0,
      fmt::format("Kunlun SparseMlaIndexer: hierarchical top-k is not implemented on layer {}", layer_idx_));
#endif

  // Initialize dimensions from model config
  n_heads_ = base_cfg->dsa->index_n_heads;
  head_dim_ = base_cfg->dsa->index_head_dim;
  index_topk_ = base_cfg->dsa->index_topk;
  index_kpool_ = base_cfg->dsa->index_kpool;

  // block_size指的是一个block 里面有多少个token，区别cache block size：表示一个block的字节个数
  block_size_ = runtime_config.attn_backend_config.block_token_num;

  const std::string layer_prefix = fmt::format("model.layers.{}.self_attn", layer_idx);
  const auto& linear_compute_backend = model_creation_config.attn_config.layer_info.quant_backend;

  // Initialize linear layers
  // Only Q uses the optional dedicated workspace; K and weights keep the ordinary shared one.
  LayerCreationContext query_creation_context = creation_context;
  if (query_workspace_mgr) query_creation_context.workspace_mgr = query_workspace_mgr;
  wq_b_ =
      std::make_shared<Linear>(layer_prefix + ".indexer.wq_b.weight", query_creation_context, linear_compute_backend,
                               /*skip_quant=*/query_workspace_mgr != nullptr);

  wk_ = std::make_shared<Linear>(layer_prefix + ".indexer.wk.weight", creation_context, linear_compute_backend);

  weights_proj_ =
      std::make_shared<Linear>(layer_prefix + ".indexer.weights_proj.weight", creation_context, linear_compute_backend);

  // Initialize layer norm parameters
  k_norm_weight_ = creation_context.base_weight->GetModelWeights(layer_prefix + ".indexer.k_norm.weight");
  k_norm_bias_ = creation_context.base_weight->GetModelWeights(layer_prefix + ".indexer.k_norm.bias");
  k_norm_eps_ = model_creation_config.layernorm_config.layernorm_eps;

  // V4.1 kv-source: store compressed K rows; flash/paged indexer receives empty K on these layers
  if (base_cfg->dsv41_attn != nullptr && is_kv_source_) {
    KLLM_CHECK_WITH_INFO(
        base_cfg->dsa->index_head_dim == 128,
        fmt::format("V4.1 indexer K store requires dsa->index_head_dim 128, got {}", base_cfg->dsa->index_head_dim));
    compressor_layer_ = std::make_unique<CompressorLayer>();
    std::vector<std::any> compressor_param;
    compressor_param.push_back(v41_compress_ratio_);
    compressor_param.push_back(1);
    compressor_param.push_back(static_cast<int>(base_cfg->size_per_head));
    compressor_param.push_back(static_cast<int>(base_cfg->dsv4_attn->qk_rope_head_dim));
    compressor_param.push_back(model_creation_config.layernorm_config.layernorm_eps);
    compressor_param.push_back(attn_config.idx);
    compressor_param.push_back(attn_config.layer_info.position_encoding);
    compressor_param.push_back(attn_config.compress_rope_theta);
    compressor_param.push_back(attn_config.layer_info.compress_cos_sin_cache_ptr);
    compressor_param.push_back(attn_config.layer_info.compress_cos_sin_cache_ptr);
    compressor_param.push_back(base_cfg->rope_scaling_factor_config);
    compressor_param.push_back(base_cfg->max_position_embeddings);
    compressor_param.push_back(static_cast<int>(runtime_config.attn_backend_config.block_token_num));
    compressor_param.push_back(static_cast<int64_t>(runtime_config.attn_backend_config.block_size));
    compressor_param.push_back(attn_config.layer_info.kv_cache_dtype);
    compressor_param.push_back(runtime_config.compressor_config.state_dtype);
    compressor_layer_->Init(compressor_param, runtime_config, creation_context.context, creation_context.rank);
  }

  // Optional k-pool compress gate/ape
  if (index_kpool_ > 1) {
    index_kpool_compress_gate_ = std::make_shared<Linear>(layer_prefix + ".indexer.index_kpool_compress_gate",
                                                          creation_context, linear_compute_backend);
    index_kpool_compress_ape_ =
        creation_context.base_weight->GetModelWeights(layer_prefix + ".indexer.index_kpool_compress_ape");
  }
#ifdef ENABLE_KUNLUN
  if (weights_proj_) weights_proj_->DisableFastBfp16Fc();
  if (index_kpool_compress_gate_) index_kpool_compress_gate_->DisableFastBfp16Fc();
#endif

  // Initialize flash and paged indexer layers with local layer index
#ifdef ENABLE_KUNLUN
  // The V4.1 layers validate a compress ratio of {1, 2}; models without a V4.1 config (GLM5) use the
  // kpool path of the base layers instead.
  if (dsv41_cfg != nullptr) {
    flash_sparse_mla_indexer_layer_ = std::make_unique<FlashDsv4IndexerLayer>();
    paged_sparse_mla_indexer_layer_ = std::make_unique<PagedDsv4IndexerLayer>();
  } else {
    flash_sparse_mla_indexer_layer_ = std::make_unique<FlashSparseMlaIndexerLayer>();
    paged_sparse_mla_indexer_layer_ = std::make_unique<PagedSparseMlaIndexerLayer>();
  }
#else
  flash_sparse_mla_indexer_layer_ = std::make_unique<FlashSparseMlaIndexerLayer>();
  paged_sparse_mla_indexer_layer_ = std::make_unique<PagedSparseMlaIndexerLayer>();
#endif

  // acsends's image g++ is 9.4.0, it do not support convert
  // from '<brace-enclosed initializer list>' to 'std::vector<std::any>' so
  // we use push back to make it work.
  std::vector<std::any> indexer_param;
  indexer_param.push_back(static_cast<int>(n_heads_));                                      // n_heads
  indexer_param.push_back(static_cast<int>(head_dim_));                                     // head_dim
  indexer_param.push_back(static_cast<int>(attn_config.layer_info.mla->qk_rope_head_dim));  // rope_head_dim
  indexer_param.push_back(static_cast<int>(base_cfg->dsa->index_topk));                     // index_topk
  indexer_param.push_back(static_cast<int>(block_size_));             // block_size (kv block size)
  indexer_param.push_back(128);                                       // quant_block_size (quantization block size)
  indexer_param.push_back(attn_config.layer_info.position_encoding);  // rotary_embedding type
  indexer_param.push_back(dsv41_cfg != nullptr ? attn_config.compress_rope_theta
                                               : attn_config.layer_info.base_cfg->rope_theta);  // rope_theta
  indexer_param.push_back(dsv41_cfg != nullptr ? attn_config.layer_info.compress_cos_sin_cache_ptr
                                               : attn_config.layer_info.cos_sin_cache_ptr);     // cos/sin cache
  indexer_param.push_back(attn_config.layer_info.base_cfg->rope_scaling_factor_config);         // rope scaling
  indexer_param.push_back(static_cast<int>(attn_config.layer_info.max_batch_size));             // max_batch_size
  indexer_param.push_back(base_cfg->max_position_embeddings);                                   // max_seq_len
  indexer_param.push_back(attn_config.idx);                                                     // local_layer_idx
  indexer_param.push_back(static_cast<int>(attn_config.layer_info.layer_num_on_node));          // layer_num_on_node
  indexer_param.push_back(base_cfg->dsa->indexer_rope_interleave);                              // rope_interleave
  indexer_param.push_back(base_cfg->quant ? base_cfg->quant->scale_fmt : std::string("none"));  // scale_fmt
  indexer_param.push_back(v41_compress_ratio_ != 0 ? v41_compress_ratio_ : index_kpool_);       // compress_ratio
  indexer_param.push_back(hierarchical_mode_);
  indexer_param.push_back(hierarchical_mode_ != 0 ? base_cfg->dsv41_attn->candidate_topk_blocks : 0u);
  indexer_param.push_back(hierarchical_mode_ != 0 ? base_cfg->dsv41_attn->candidate_block_size : 0u);
  flash_sparse_mla_indexer_layer_->Init(indexer_param, creation_context.runtime_config, creation_context.context,
                                        creation_context.rank);
  flash_sparse_mla_indexer_layer_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(flash_sparse_mla_indexer_layer_->GetWorkspaceSize()));

  indexer_param.push_back(
      static_cast<int>(attn_config.layer_info.max_decode_tokens_per_req));  // 20: max_decode_tokens_per_req
  paged_sparse_mla_indexer_layer_->Init(indexer_param, creation_context.runtime_config, creation_context.context,
                                        creation_context.rank);
  paged_sparse_mla_indexer_layer_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(paged_sparse_mla_indexer_layer_->GetWorkspaceSize()));
}

Status SparseMlaIndexer::Forward(const Tensor& x, const Tensor& qr, const Tensor& workspace, const bool context_use_dsa,
                                 Tensor& topk_indices, ForwardingContext& forwarding_context, const Tensor* latent,
                                 const Tensor* cp_full_rotary_pos, Tensor* q_indexer_out,
                                 const Tensor* projected_input, bool pcp_local) {
  PreparedForward prep;
  STATUS_CHECK_RETURN(ForwardProjections(x, qr, workspace, context_use_dsa, forwarding_context, latent, q_indexer_out,
                                         projected_input, &prep));
  return ForwardIndexLayers(prep, topk_indices, forwarding_context, cp_full_rotary_pos, LayerExecContext{}, pcp_local);
}

Status SparseMlaIndexer::ForwardProjections(const Tensor& x, const Tensor& qr, const Tensor& workspace,
                                            const bool context_use_dsa, ForwardingContext& forwarding_context,
                                            const Tensor* latent, Tensor* q_indexer_out, const Tensor* projected_input,
                                            PreparedForward* out) {
#ifdef ENABLE_KUNLUN
  KLLM_CHECK_WITH_INFO(qr.dtype != TYPE_INT8 || context_use_dsa, "Pre-quantized indexer Q requires context_use_dsa");
#endif
  if (projected_input) {
    KLLM_CHECK(context_use_dsa && projected_input->dtype == TYPE_FP32);
    KLLM_CHECK_WITH_INFO(index_kpool_ <= 1, "projected_input path assumes x is not readable");
    KLLM_CHECK_WITH_INFO(!is_kv_source_ || latent != nullptr,
                         "projected_input path requires latent for the key projection");
    KLLM_CHECK_WITH_INFO(q_indexer_out != nullptr, "projected_input path requires dedicated indexer Q scratch");
  }
  const int rank = forwarding_context.GetCurrentRank();
  last_gate_rows_ = 0;

  PROFILE_EVENT_SCOPE(mla_forward, "sparse_mla_index_forward", rank);
  // x.shape = [total_tokens, hidden_dim]
  const size_t total_tokens = x.shape[0];
  out->total_tokens = total_tokens;
  out->context_use_dsa = context_use_dsa;

  KLLM_LOG_DEBUG << fmt::format("SparseMlaIndexer Forward: layer={}, total_tokens={}", layer_idx_, total_tokens);

  // Step 1: Key projection k = wk(x)
  // Input: x [total_tokens, dim]
  // Output: k [total_tokens, head_dim]
  size_t workspace_offset = 0;
  // PCP may publish a full K latent while Q and weights cover only the local rows.
  const size_t k_rows = is_kv_source_ ? (latent ? latent->shape[0] : total_tokens) : 0;
  std::vector<Tensor> k_indexer_tensors{workspace.GetView({k_rows, head_dim_})};
  if (k_rows > 0) {
    workspace_offset += k_indexer_tensors[0].GetElementNumber();
    PROFILE_EVENT_SCOPE(wk_forward, "indexer_wk", rank);
    STATUS_CHECK_RETURN(wk_->Forward(latent != nullptr ? *latent : x, k_indexer_tensors));
  }

  // Calculate token counts
  const auto& model_input = forwarding_context.GetModelInput();
  const size_t dp_decode_tokens = model_input->dp_decode_tokens;
  const size_t dp_context_tokens =
      total_tokens > dp_decode_tokens ? total_tokens - dp_decode_tokens : model_input->dp_context_tokens;
  out->dp_decode_tokens = dp_decode_tokens;
  out->dp_context_tokens = dp_context_tokens;

  if (compressor_layer_) {
    auto& dsv41_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(model_input->GetSharedAttentionMeta());
    auto& v41_shared = dsv41_shared.shared_compressor_v41.batch;
    STATUS_CHECK_RETURN(compressor_layer_->ForwardIndexerStore(
        &k_indexer_tensors[0], &k_norm_weight_, k_norm_eps_,
#ifdef ENABLE_KUNLUN
        v41_compress_ratio_ == 2 ? &v41_shared.positions_minus1_tensor : &v41_shared.positions_tensor,
#else
        &v41_shared.positions_tensor,
#endif
        &model_input->GetSharedAttentionMeta().GetDSA()->layer_indexer_kv_cache_ptr,
        v41_compress_ratio_ == 2 ? &v41_shared.c2_out_loc_tensor : &v41_shared.c1_out_loc_tensor));
  }

  // Step 2: Compute weights = weights_proj(x)
  // Input: x [total_tokens, dim]
  // Output: weight [total_tokens, n_local_heads] FP32
  std::vector<Tensor> weights_tensors{projected_input ? *projected_input
                                                      : workspace.GetView({total_tokens, n_heads_}, workspace_offset)};
  weights_tensors[0].dtype = DataType::TYPE_FP32;  // output as fp32
  workspace_offset += weights_tensors[0].GetElementNumber() * /*for fp32*/ 2;
  {
    PROFILE_EVENT_SCOPE(weights_proj_forward, "indexer_weights_proj", rank);
    if (!projected_input) {
      if (context_use_dsa || dp_context_tokens == 0) {
        STATUS_CHECK_RETURN(weights_proj_->Forward(x, weights_tensors));
      } else if (dp_decode_tokens > 0) {
        Tensor decode_x = x.GetView({dp_decode_tokens, x.shape[1]}, dp_context_tokens * x.shape[1]);
        std::vector<Tensor> decode_weights_tensors = {
            weights_tensors[0].GetView({dp_decode_tokens, n_heads_}, dp_context_tokens * n_heads_)};
        STATUS_CHECK_RETURN(weights_proj_->Forward(decode_x, decode_weights_tensors));
        weights_tensors[0].shape = decode_weights_tensors[0].shape;
      }
    }
  }

  // Optional k-pool compress gate score = index_kpool_compress_gate(x)
  // Input: x [total_tokens, hidden_dim]
  // Output: gate_score [total_tokens, head_dim]
  Tensor gate_score;
  if (index_kpool_ > 1) {
    PROFILE_EVENT_SCOPE(gate_forward, "indexer_kpool_compress_gate", rank);
    gate_score = workspace.GetView({total_tokens, head_dim_}, workspace_offset);
    workspace_offset += gate_score.GetElementNumber();
    STATUS_CHECK_RETURN(index_kpool_compress_gate_->Forward(x, gate_score));
  }

  // Step 3: Query projection q = wq_b(qr)
  const Tensor* q_scratch_src = q_indexer_out != nullptr ? q_indexer_out : &x;
  if (q_indexer_out == nullptr) {
    KLLM_CHECK_WITH_INFO(
        x.shape.size() >= 2 && n_heads_ * head_dim_ <= x.shape[1],
        fmt::format("SparseMlaIndexer: indexer Q row ({} heads x {} dim == {}) does not fit in the x row it would be "
                    "scratch-written over ({}); pass q_indexer_out for such a model",
                    n_heads_, head_dim_, n_heads_ * head_dim_, x.shape.size() >= 2 ? x.shape[1] : 0));
  } else {
    KLLM_CHECK_WITH_INFO(
        q_indexer_out->GetElementNumber() >= total_tokens * n_heads_ * head_dim_,
        fmt::format("SparseMlaIndexer: q_indexer_out holds {} elements, needs {} ({} tokens x {} heads x {} dim)",
                    q_indexer_out->GetElementNumber(), total_tokens * n_heads_ * head_dim_, total_tokens, n_heads_,
                    head_dim_));
  }
  std::vector<Tensor> q_indexer_tensors{q_scratch_src->GetView({total_tokens, n_heads_, head_dim_})};
  {
    PROFILE_EVENT_SCOPE(wq_b_forward, "indexer_wq_b", rank);
#ifdef ENABLE_KUNLUN
    if (pcp_query_sharding_ && !forwarding_context.IsGraphCapturing()) {
      STATUS_CHECK_RETURN(ProjectScoringQueries(qr, q_indexer_tensors[0], dp_context_tokens, dp_decode_tokens,
                                                context_use_dsa, forwarding_context));
    } else if (total_tokens > 0 && (context_use_dsa || dp_context_tokens == 0)) {
      STATUS_CHECK_RETURN(wq_b_->Forward(qr, q_indexer_tensors));
    } else if (dp_decode_tokens > 0) {
      Tensor decode_qr = qr.GetView({dp_decode_tokens, qr.shape[1]}, dp_context_tokens * qr.shape[1]);
      std::vector<Tensor> decode_q_indexer_tensors = {q_indexer_tensors[0].GetView(
          {dp_decode_tokens, n_heads_ * head_dim_}, dp_context_tokens * n_heads_ * head_dim_)};
      STATUS_CHECK_RETURN(wq_b_->Forward(decode_qr, decode_q_indexer_tensors));
      q_indexer_tensors[0].shape = decode_q_indexer_tensors[0].shape;
    }
#else
    if (total_tokens > 0 && (context_use_dsa || dp_context_tokens == 0)) {
      STATUS_CHECK_RETURN(wq_b_->Forward(qr, q_indexer_tensors));
    } else if (dp_decode_tokens > 0) {
      Tensor decode_qr = qr.GetView({dp_decode_tokens, qr.shape[1]}, dp_context_tokens * qr.shape[1]);
      std::vector<Tensor> decode_q_indexer_tensors = {q_indexer_tensors[0].GetView(
          {dp_decode_tokens, n_heads_ * head_dim_}, dp_context_tokens * n_heads_ * head_dim_)};
      STATUS_CHECK_RETURN(wq_b_->Forward(decode_qr, decode_q_indexer_tensors));
      q_indexer_tensors[0].shape = decode_q_indexer_tensors[0].shape;
    }
#endif
  }

  // Step 4: Prepare workspace for FP8 quantization of Q and bind outputs for ForwardIndexLayers.
  const size_t quant_fp8_bytes = total_tokens * n_heads_ * head_dim_;
  const size_t quant_scale_bytes = total_tokens * n_heads_ * sizeof(float);
  const size_t workspace_elem_bytes = workspace.GetDTypeSize();
  const size_t quant_workspace_elems =
      (quant_fp8_bytes + workspace_elem_bytes - 1) / workspace_elem_bytes + quant_scale_bytes / workspace_elem_bytes;
  out->k_indexer = k_indexer_tensors[0];
  out->weights = weights_tensors[0];
  out->gate_score = gate_score;
  out->q_indexer = q_indexer_tensors[0];
  out->quant_workspace = workspace.GetView({quant_workspace_elems}, workspace_offset);
  return Status();
}

#ifdef ENABLE_KUNLUN
Status SparseMlaIndexer::ProjectScoringQueries(const Tensor& qr, Tensor& output, size_t prefill, size_t decode,
                                               bool context_use_dsa, ForwardingContext& context) {
  const size_t width = n_heads_ * head_dim_;
  auto project = [&](size_t begin, size_t rows) -> Status {
    if (rows == 0) return Status();
    // INT8 views retain their row address in the shared quantization workspace;
    // the matmul layer rebases activation scales by the same input offset.
    Tensor input = qr.GetView({rows, qr.shape[1]}, begin * qr.shape[1]);
    Tensor result = output.GetView({rows, width}, begin * width);
    return wq_b_->Forward(input, result);
  };
  KLLM_CHECK(qr.shape[0] == prefill + decode && output.shape[0] == qr.shape[0]);
  // V4.1 now scores one merged varlen decode batch. Use the same owner as
  // ForwardIndexLayers, not the generic paged buckets retained for other models.
  const auto& meta =
      static_cast<const DeepSeekV41SharedAttentionMeta&>(context.GetModelInput()->GetSharedAttentionMeta())
          .shared_indexer.decode;
  KLLM_CHECK_WITH_INFO(meta.token_num == decode, "Indexer projection and merged scoring token domains must agree");
  const auto& shard = meta.ratio_metas[v41_compress_ratio_ - 1].shard;
  if (!shard.enabled) {
    return project(context_use_dsa ? 0 : prefill, context_use_dsa ? prefill + decode : decode);
  }
  KLLM_CHECK(shard.token_begin <= decode && shard.token_num <= decode - shard.token_begin);
  // Rank0's prefix and owned decode rows are adjacent: retain a single GEMM.
  // Other ranks must not project the gap belonging to another scoring owner.
  if (context_use_dsa && shard.token_begin == 0) return project(0, prefill + shard.token_num);
  if (context_use_dsa) STATUS_CHECK_RETURN(project(0, prefill));
  return project(prefill + shard.token_begin, shard.token_num);
}

bool SparseMlaIndexer::SupportsSpInputGather(bool context_use_dsa, size_t dp_context_tokens) const {
  return !compressor_layer_ && is_kv_source_ && (context_use_dsa || dp_context_tokens == 0);
}

size_t SparseMlaIndexer::SpInputGatherRowBytes(DataType act_dtype) const {
  const size_t elem_bytes = GetTypeSize(act_dtype);
  size_t bytes = head_dim_ * elem_bytes + n_heads_ * sizeof(float);
  if (index_kpool_ > 1) {
    bytes += head_dim_ * elem_bytes;
  }
  return bytes;
}

Status SparseMlaIndexer::ForwardSpInputProjections(const Tensor& local_x, size_t local_tokens, size_t total_tokens,
                                                   const Tensor& workspace, bool context_use_dsa,
                                                   ForwardingContext& forwarding_context, PreparedForward* out) {
  const auto& model_input = forwarding_context.GetModelInput();
  const size_t dp_decode_tokens = model_input->dp_decode_tokens;
  const size_t dp_context_tokens =
      total_tokens > dp_decode_tokens ? total_tokens - dp_decode_tokens : model_input->dp_context_tokens;
  out->total_tokens = total_tokens;
  out->dp_decode_tokens = dp_decode_tokens;
  out->dp_context_tokens = dp_context_tokens;
  out->context_use_dsa = context_use_dsa;

  // Reserve full-sequence strides so SpCommunicator::GatherInputs can expand each field in place.
  size_t workspace_offset = 0;
  std::vector<Tensor> k_indexer_tensors{workspace.GetView({local_tokens, head_dim_}, workspace_offset)};
  workspace_offset += total_tokens * head_dim_;

  std::vector<Tensor> weights_tensors{workspace.GetView({local_tokens, n_heads_}, workspace_offset)};
  weights_tensors[0].dtype = DataType::TYPE_FP32;
  workspace_offset += total_tokens * n_heads_ * 2;

  Tensor gate_score;
  if (index_kpool_ > 1) {
    gate_score = workspace.GetView({local_tokens, head_dim_}, workspace_offset);
    workspace_offset += total_tokens * head_dim_;
  }

  if (local_tokens > 0) {
    const int rank = forwarding_context.GetCurrentRank();
    {
      PROFILE_EVENT_SCOPE(wk_forward, "indexer_wk", rank);
      STATUS_CHECK_RETURN(wk_->Forward(local_x, k_indexer_tensors));
    }
    {
      PROFILE_EVENT_SCOPE(weights_proj_forward, "indexer_weights_proj", rank);
      STATUS_CHECK_RETURN(weights_proj_->Forward(local_x, weights_tensors));
    }
    if (index_kpool_ > 1) {
      PROFILE_EVENT_SCOPE(gate_forward, "indexer_kpool_compress_gate", rank);
      STATUS_CHECK_RETURN(index_kpool_compress_gate_->Forward(local_x, gate_score));
    }
  }

  const size_t quant_fp8_bytes = total_tokens * n_heads_ * head_dim_;
  const size_t quant_scale_bytes = total_tokens * n_heads_ * sizeof(float);
  const size_t workspace_elem_bytes = workspace.GetDTypeSize();
  const size_t quant_workspace_elems =
      (quant_fp8_bytes + workspace_elem_bytes - 1) / workspace_elem_bytes + quant_scale_bytes / workspace_elem_bytes;

  out->k_indexer = k_indexer_tensors[0];
  out->weights = weights_tensors[0];
  out->gate_score = gate_score;
  out->quant_workspace = workspace.GetView({quant_workspace_elems}, workspace_offset);
  return Status();
}

Status SparseMlaIndexer::ForwardSpQueryAndQuant(const Tensor& qr, Tensor* q_indexer_out, PreparedForward* out) {
  KLLM_CHECK_WITH_INFO(
      q_indexer_out != nullptr && q_indexer_out->GetElementNumber() >= out->total_tokens * n_heads_ * head_dim_,
      "SparseMlaIndexer::ForwardSpQueryAndQuant requires a dedicated q_indexer_out buffer");
  std::vector<Tensor> q_indexer_tensors{q_indexer_out->GetView({out->total_tokens, n_heads_, head_dim_})};
  if (out->total_tokens > 0) {
    STATUS_CHECK_RETURN(wq_b_->Forward(qr, q_indexer_tensors));
  }
  out->q_indexer = q_indexer_tensors[0];
  return Status();
}
#endif

Status SparseMlaIndexer::ForwardIndexLayers(const PreparedForward& prep, Tensor& topk_indices,
                                            ForwardingContext& forwarding_context, const Tensor* cp_full_rotary_pos,
                                            const LayerExecContext& exec_ctx, bool pcp_local) {
  const auto& model_input = forwarding_context.GetModelInput();
  auto* flash_indexer = model_input->GetFlashMeta().GetIndexer();
  auto* shared_indexer = model_input->GetSharedAttentionMeta().GetIndexer();
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  // V4.1 keeps its indexer metadata in the layer-owned Dsv4IndexerMeta. PCP (pcp_local) runs the indexer
  // rank-local, so it reads the twin owner whose prefill rows cover only this rank's zigzag share while the
  // K side stays global; the full-sequence owner above is what the late-layer tail replay is built from.
  const auto* v41_shared =
      is_v41_model_ ? &static_cast<const DeepSeekV41SharedAttentionMeta&>(model_input->GetSharedAttentionMeta())
                    : nullptr;
  const Dsv4IndexerMeta* v41_indexer =
      v41_shared == nullptr ? nullptr
                            : (pcp_local ? &v41_shared->shared_indexer_local : &v41_shared->shared_indexer);
#endif
  const size_t total_tokens = prep.total_tokens;
  const size_t dp_decode_tokens = prep.dp_decode_tokens;
  const size_t dp_context_tokens = prep.dp_context_tokens;
  const bool context_use_dsa = prep.context_use_dsa;
  Tensor quant_workspace = prep.quant_workspace;
  auto& attn_ctx = forwarding_context.GetAttentionForwardContext();
  // Owned here so a rank-local candidate view below outlives the layer call that borrows its address.
  Tensor candidates_local;

  if (dp_context_tokens > 0) {
    // Flash attention for prefill tokens (first dp_context_tokens)
    Tensor context_q_indexer = prep.q_indexer.GetView({dp_context_tokens, n_heads_, head_dim_});
    Tensor context_k_indexer =
        prep.k_indexer.GetView({(is_kv_source_ && !compressor_layer_) ? dp_context_tokens : 0, head_dim_});
    Tensor context_weights = (context_use_dsa ? prep.weights.GetView({dp_context_tokens, n_heads_}) : Tensor{});

    std::vector<Tensor> context_output_tensors = {topk_indices.GetView({dp_context_tokens, topk_indices.shape[1]})};
    FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams fparams{};
#ifdef ENABLE_KUNLUN
    fparams.fold_int8_slots = Glm5Int8ShouldPreFoldSlots(
        Glm5Int8KvEnabled(), index_kpool_, topk_indices.shape.size() >= 2 ? topk_indices.shape[1] : 0, index_topk_);
#endif
    fparams.q = &context_q_indexer;
    fparams.k = &context_k_indexer;
    fparams.k_norm_weight = &k_norm_weight_;
    fparams.k_norm_bias = &k_norm_bias_;
    fparams.k_norm_eps = k_norm_eps_;
    fparams.weights = &context_weights;
    fparams.quant_workspace = &quant_workspace;
#if defined(ENABLE_KUNLUN) || defined(ENABLE_CUDA)
    // Only V4.1 models carry the layer-owned indexer batch meta; GLM5 and the other models use the per-field
    // views below, so the downcast must not run for them.
    const bool v41_indexer_meta = is_v41_model_;
    if (v41_indexer_meta) {
      fparams.indexer_meta = &v41_indexer->prefill;
    }
    if (!v41_indexer_meta) {
#else
    {
#endif
      auto& flash_dsa = *model_input->GetFlashMeta().GetDSA();
      // PCP: the meta's own rotary_embedding_pos covers only this rank's zigzag-LOCAL rows (see
      // PrepareFlashRotary's cp_size > 1 branch), but context_q_indexer above spans the CP group's
      // FULL gathered prefill set. Borrow the caller-owned tensor through the layer call;
      // a view local to this block would leave fparams with a dangling pointer.
      if (cp_full_rotary_pos != nullptr) {
        KLLM_CHECK_WITH_INFO(cp_full_rotary_pos->GetElementNumber() >= dp_context_tokens,
                             fmt::format("SparseMlaIndexer: cp_full_rotary_pos has {} rows, needs {}",
                                         cp_full_rotary_pos->GetElementNumber(), dp_context_tokens));
        fparams.rotary_embedding_pos = cp_full_rotary_pos;
      } else {
        fparams.rotary_embedding_pos = &model_input->GetFlashMeta().rotary_embedding_pos;
      }
      fparams.store_out_loc = &flash_dsa.store_out_loc;
      fparams.seq_len_offset = &flash_indexer->compressed_seq_len_offset_tensor;
      fparams.block_table = &model_input->GetFlashMeta().block_table;
      fparams.cu_seq_len_start = &flash_indexer->cu_seq_len_start_tensor;
      fparams.cu_seq_len_end = &flash_indexer->cu_seq_len_end_tensor;
      fparams.cu_seq_len_k_start = &flash_indexer->cu_seq_len_k_start_tensor;
      fparams.cu_seq_len_k_end = &flash_indexer->cu_seq_len_k_end_tensor;
      fparams.batch_indices = &flash_indexer->batch_indices_tensor;
      fparams.layer_kv_cache_ptr = &model_input->GetSharedAttentionMeta().GetDSA()->layer_indexer_kv_cache_ptr;
      fparams.chunk_token_starts_host = &shared_indexer->chunk_token_starts_host;
      fparams.chunk_kv_token_ranges_host = &shared_indexer->chunk_kv_token_ranges_host;
      fparams.chunk_max_compressed_kv_lens_host = &shared_indexer->chunk_max_compressed_kv_lens_host;
    }
    fparams.batch_size = static_cast<int>(attn_ctx.forward_shape.shape[7]);
    fparams.total_prefix_tokens = static_cast<int>(attn_ctx.forward_shape.shape[11]);
    // Keep request boundaries separate from indexer compute chunks, which can
    // merge several requests or split one long request.
    // GLM-5.3-Flash index kpool branch
    Tensor context_gate_score;
    if (index_kpool_ > 1) {
      context_gate_score = prep.gate_score.GetView({dp_context_tokens, head_dim_});
      // Recorded for the test hook: a flash stage must score its context rows only, never the decode rows that share
      // the batch.
      last_gate_rows_ = static_cast<int64_t>(dp_context_tokens);
      fparams.gate_score = &context_gate_score;
      fparams.index_kpool_compress_ape = &index_kpool_compress_ape_;

      auto* shared_kpool = model_input->GetSharedAttentionMeta().GetKpool();
      auto* flash_kpool = model_input->GetFlashMeta().GetKpool();
      KLLM_CHECK_WITH_INFO(shared_kpool != nullptr && flash_kpool != nullptr,
                           "KPOOL flash requires model-specific shared and flash metadata");
      fparams.layer_kpool_state_ptr = &shared_kpool->layer_kpool_state_ptr_tensor;
      fparams.kpool_state_buffer = &shared_kpool->dsa_kpool_state_buffer;
      fparams.kpool_assemble_plan = &flash_kpool->assemble_plan;
#ifdef ENABLE_KUNLUN
      fparams.kpool_gather_loc = &flash_kpool->gather_loc_tensor;
      fparams.kpool_gather_pool_num = flash_kpool->kpool_gather_pool_num;
#endif
      fparams.kpool_tail_scatter_plan = &flash_kpool->tail_scatter_plan;
      fparams.kpool_seq_lens = &flash_kpool->kpool_seq_lens_tensor;
      fparams.kpool_seq_lens_host = &flash_kpool->kpool_seq_lens_host;
      fparams.kpool_visible_lengths = &flash_kpool->kpool_visible_lengths_tensor;
      fparams.kpool_visible_row_data = &flash_kpool->kpool_visible_row_data_tensor;
      fparams.dense_local_lengths = &flash_kpool->kpool_local_lengths_tensor;
      fparams.kpool_tail_lengths = &flash_kpool->kpool_tail_lengths_tensor;
      fparams.kpool_query_starts_host = &flash_kpool->kpool_query_starts_host;
      fparams.kpool_query_starts = &flash_kpool->kpool_query_starts_tensor;
      fparams.kpool_pages = &flash_kpool->kpool_pages_tensor;
      fparams.kpool_qlod_host = &flash_kpool->kpool_qlod_host;
      fparams.kpool_kvlod_host = &flash_kpool->kpool_kvlod_host;
      fparams.kpool_qlod = &flash_kpool->kpool_qlod_tensor;
      fparams.kpool_kvlod = &flash_kpool->kpool_kvlod_tensor;
    }
    if (hierarchical_mode_ != 0) {
      auto* dsa_shared = model_input->GetSharedAttentionMeta().GetDSA();
      auto& candidate_blocks = dsa_shared->hierarchical_candidate_blocks;
      if (pcp_local) {
        // The rank-local run owns candidate-vector rows [0, dp_context_tokens): the candidate source
        // layer writes them (and the consumer layers read them) at this rank's own row indices, which
        // also index the same tensor the decode rows follow at dp_context_tokens. Dsv41Mqa publishes
        // them into the global packed layout when the late-layer tail replay needs it.
        candidates_local = candidate_blocks.GetView({dp_context_tokens, candidate_blocks.shape[1]}, 0);
        fparams.hierarchical_candidate_blocks = &candidates_local;
      } else {
        fparams.hierarchical_candidate_blocks = &candidate_blocks;
      }
      if (!is_v41_model_) fparams.cu_seq_len_blocks = &flash_indexer->cu_seq_len_blocks_tensor;
    }
    STATUS_CHECK_RETURN(flash_sparse_mla_indexer_layer_->Forward(fparams, &context_output_tensors[0], exec_ctx));
  }

  if (dp_decode_tokens > 0) {
    // Both decode paths share tensor slicing; metadata selection stays with the caller.
    auto forward_decode = [&](size_t current_tokens, size_t skip_tokens,
                              PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams& pparams) -> Status {
      Tensor current_q_indexer =
          prep.q_indexer.GetView({current_tokens, n_heads_, head_dim_}, skip_tokens * n_heads_ * head_dim_);
      Tensor current_k_indexer = prep.k_indexer.GetView(
          {(is_kv_source_ && !compressor_layer_) ? current_tokens : 0, head_dim_}, skip_tokens * head_dim_);
      Tensor current_weights = prep.weights.GetView({current_tokens, n_heads_}, skip_tokens * n_heads_);
      Tensor current_output =
          topk_indices.GetView({current_tokens, topk_indices.shape[1]}, skip_tokens * topk_indices.shape[1]);

      pparams.q = &current_q_indexer;
      pparams.k = &current_k_indexer;
      pparams.k_norm_weight = &k_norm_weight_;
      pparams.k_norm_bias = &k_norm_bias_;
      pparams.k_norm_eps = k_norm_eps_;
      pparams.weights = &current_weights;
      pparams.quant_workspace = &quant_workspace;
#if defined(ENABLE_KUNLUN) || defined(ENABLE_CUDA)
      pparams.graph_capturing = forwarding_context.IsGraphCapturing();
#endif
#ifdef ENABLE_KUNLUN
      pparams.fold_int8_slots = Glm5Int8ShouldPreFoldSlots(
          Glm5Int8KvEnabled(), index_kpool_, topk_indices.shape.size() >= 2 ? topk_indices.shape[1] : 0, index_topk_);
#endif
      Tensor current_candidate_blocks;
      if (hierarchical_mode_ != 0) {
        auto* dsa_shared = model_input->GetSharedAttentionMeta().GetDSA();
        auto& candidate_blocks = dsa_shared->hierarchical_candidate_blocks;
        current_candidate_blocks = candidate_blocks.GetView({current_tokens, candidate_blocks.shape[1]},
                                                            skip_tokens * candidate_blocks.shape[1]);
        pparams.hierarchical_candidate_blocks = &current_candidate_blocks;
      }
      return paged_sparse_mla_indexer_layer_->Forward(pparams, &current_output, exec_ctx);
    };

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
    if (is_v41_model_) {
      const auto& merged_decode = v41_indexer->decode;
      PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams pparams{};
      pparams.indexer_meta = &merged_decode;
      pparams.block_table = &merged_decode.block_table_tensor;
      pparams.layer_kv_cache_ptr = &merged_decode.layer_kv_cache_ptr_tensor;
      STATUS_CHECK_RETURN(forward_decode(merged_decode.token_num, dp_context_tokens, pparams));
    } else {
#else
    {
#endif
      // Other models retain one indexer invocation per decode page bucket.
      size_t skip_tokens = dp_context_tokens;
      for (const auto& page : model_input->GetPagedMetas()) {
        auto* page_indexer = page->GetIndexer();
        const size_t current_tokens = page_indexer->total_dp_input_ids_len;
        auto& page_dsa = *page->GetDSA();
        PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams pparams{};
        pparams.rotary_embedding_pos = &page->rotary_embedding_pos;
        pparams.store_out_loc = &page_dsa.store_out_loc;
        pparams.block_table = &page->block_table;
        pparams.expanded_block_table = &page_dsa.expanded_block_table;
        pparams.cu_seq_len_start = &page_indexer->cu_seq_len_start_tensor;
        pparams.cu_seq_len_end = &page_indexer->cu_seq_len_end_tensor;
        pparams.layer_kv_cache_ptr = &model_input->GetSharedAttentionMeta().GetDSA()->layer_indexer_kv_cache_ptr;
        pparams.schedule_meta = &page_dsa.paged_schedule_meta;
        pparams.max_compressed_seq_len = static_cast<int64_t>(page_indexer->max_compressed_seq_len);
        pparams.sched_meta_initialized =
            (page_dsa.paged_schedule_meta.shape.size() > 2 && page_dsa.paged_schedule_meta.shape[2] != 0);
        // GLM-5.3-Flash index kpool branch
        Tensor current_gate_score;
        if (index_kpool_ > 1) {
          current_gate_score = prep.gate_score.GetView({current_tokens, head_dim_}, skip_tokens * head_dim_);
          pparams.gate_score = &current_gate_score;
          pparams.index_kpool_compress_ape = &index_kpool_compress_ape_;

          auto* shared_kpool = model_input->GetSharedAttentionMeta().GetKpool();
          auto* paged_kpool = page->GetKpool();
          KLLM_CHECK_WITH_INFO(shared_kpool != nullptr && paged_kpool != nullptr,
                               "KPOOL paged requires model-specific shared and paged metadata");
          pparams.layer_kpool_state_ptr = &shared_kpool->layer_kpool_state_ptr_tensor;
          pparams.kpool_state_buffer = &shared_kpool->dsa_kpool_state_buffer;
          pparams.kpool_seq_lens = &paged_kpool->kpool_seq_lens_tensor;
          pparams.kpool_seq_lens_host =
              paged_kpool->kpool_seq_lens_host.empty() ? nullptr : paged_kpool->kpool_seq_lens_host.data();
          pparams.kpool_seq_lens_host_count = paged_kpool->kpool_seq_lens_host.size();
          const auto& table = page->block_table_host;
          pparams.block_table_host = table.empty() ? nullptr : table.data();
          pparams.block_table_host_count = table.size();
          if (page->q_seq_len == 1) {
            pparams.kpool_state_indices_host =
                paged_kpool->kpool_state_indices_host.empty() ? nullptr : paged_kpool->kpool_state_indices_host.data();
            pparams.kpool_state_indices_host_count = paged_kpool->kpool_state_indices_host.size();
            pparams.kpool_state_indices = &paged_kpool->kpool_state_indices_tensor;
#ifdef ENABLE_KUNLUN
            if (paged_kpool->kunlun_kpool_decode.max_seq_len > 0) {
              pparams.kunlun_decode_meta = &paged_kpool->kunlun_kpool_decode;
            }
#endif
          } else {
#ifdef ENABLE_KUNLUN
            pparams.kunlun_verify_meta = &paged_kpool->kunlun_kpool_verify;
#endif
            pparams.kpool_write_plan = &paged_kpool->write_plan;
            pparams.kpool_write_req_host = paged_kpool->kpool_write_req_host.data();
            pparams.kpool_write_req_host_count = paged_kpool->kpool_write_req_host.size();
            pparams.kpool_write_start_host = paged_kpool->kpool_write_start_host.data();
            pparams.kpool_write_start_host_count = paged_kpool->kpool_write_start_host.size();
            pparams.kpool_write_loc_host = paged_kpool->kpool_write_loc_host.data();
            pparams.kpool_write_loc_host_count = paged_kpool->kpool_write_loc_host.size();
          }
        }
        if (hierarchical_mode_ != 0) pparams.cu_seq_len_blocks = &page_indexer->cu_seq_len_blocks_tensor;
        STATUS_CHECK_RETURN(forward_decode(current_tokens, skip_tokens, pparams));
        // Only CUDA fills the DSA scheduler tensor; Kunlun leaves its shape empty.
        if (page_dsa.paged_schedule_meta.shape.size() > 2) {
          page_dsa.paged_schedule_meta.shape[2] = 1;
        }
        skip_tokens += current_tokens;
      }
    }
  }

  // Correctly set the output shape
  topk_indices.shape = {total_tokens, topk_indices.shape[1]};

  KLLM_LOG_DEBUG << fmt::format("SparseMlaIndexer Forward completed: layer={}", layer_idx_);

  return Status();
}

}  // namespace ksana_llm
