/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/multihead_latent_attention.h"

#include "device/device_types.h"
#include "device/device_utils.h"
#include "modules/basic/layernorm.h"
#include "profiler/profile_event.h"
#include "utils/indexer_skip_config.h"
#include "utils/tensor.h"
#ifdef ENABLE_CUDA
#  include "layers/set_torch_stream_layer.h"
#endif
#ifdef ENABLE_KUNLUN
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#  include "models/communicator/sp_communicator.h"
#endif

namespace ksana_llm {

MultiHeadLatentAttention::MultiHeadLatentAttention(int layer_idx, bool is_neox, LayerCreationContext& creation_context,
                                                   ModelCreationConfig& model_creation_config, MlaBuffers& mla_buffers)
    : layer_idx_(layer_idx),
      tensor_parallel_size_(creation_context.runtime_config.parallel_basic_config.tensor_parallel_size),
      mla_buffers_(mla_buffers),
      cp_size_(model_creation_config.attn_config.layer_info.cp_size),
      cp_rank_(model_creation_config.attn_config.layer_info.cp_rank) {
  if (creation_context.runtime_config.enable_o_proj_out_of_dp) {
    o_proj_out_of_dp_ = true;
    KLLM_LOG_DEBUG << "Enable o_proj_out_of_dp";
  }

  auto& attn_config = model_creation_config.attn_config;
  KLLM_CHECK_WITH_INFO(attn_config.layer_info.mla != nullptr,
                       "MultiHeadLatentAttention requires a non-null mla config");
  use_dsa_ = attn_config.layer_info.dsa != nullptr;
  KLLM_CHECK_WITH_INFO(!(use_dsa_ && cp_size_ > 1),
                       "Context parallelism (PCP) does not yet support DeepSeek Sparse Attention (DSA)");
  // DSA is not always beneficial. Adaptive fallback to MHA for context tokens
  // when input length < context_dsa_threshold_
  // Without data parallelism, DSA is slower, so a higher threshold (256k vs 20k) is used
  // The threshold can be adjusted by setting env CONTEXT_DSA_THRESHOLD (aimed at debugging)
  context_dsa_threshold_ = GetEnvAsPositiveInt(
      "CONTEXT_DSA_THRESHOLD",
      creation_context.runtime_config.parallel_basic_config.attn_data_parallel_size == tensor_parallel_size_
          ? 20 * 1024
          : 256 * 1024);
  use_q_lora_ = (attn_config.layer_info.mla->q_lora_rank != 0);
  if (use_dsa_) {
    KLLM_CHECK_WITH_INFO(use_q_lora_, "DeepSeek sparse attention must use q lora");
  }
  use_output_gate_ = attn_config.layer_info.mla->mla_use_output_gate;

  // attn_config.idx is the offset in kv_cache list.
  // e.g., master has normal layer 0-30 and nextn layer 61, the offset of layer_idx_61 is 31
  // e.g., master has normal layer 31-60, the offset of layer_idx_31 is 0
  attn_config.idx = creation_context.pipeline_config.ComputeLocalLayerIdx(
      layer_idx, static_cast<int>(model_creation_config.attn_config.layer_info.base_cfg->num_layer));

  // Initialize sparse MLA indexer if using sparse MLA
  if (use_dsa_) {
    const std::unordered_set<int> indexer_skip_layers = GetIndexerSkipLayers(
        attn_config.layer_info.base_cfg->num_layer, attn_config.layer_info.base_cfg->num_nextn_predict_layers,
        attn_config.layer_info.dsa->index_skip_topk_offset, attn_config.layer_info.dsa->index_topk_freq,
        attn_config.layer_info.dsa->index_share_for_mtp_iteration, nullptr);
    if (!indexer_skip_layers.count(layer_idx_)) {
      sparse_mla_indexer_ = std::make_shared<SparseMlaIndexer>(layer_idx, creation_context, model_creation_config);
    }
    // GLM's five NextN forwards are all this layer, so the layer-number skip never fires.
    // Share the step-0 top-k with the following draft steps instead. The first step still runs.
    if (attn_config.layer_info.dsa->index_share_for_mtp_iteration &&
        layer_idx_ == static_cast<int>(attn_config.layer_info.base_cfg->num_layer) && sparse_mla_indexer_) {
      index_share_nextn_steps_ = true;
      KLLM_LOG_INFO << "NextN indexer top-k is computed on draft step 0 and reused afterwards, layer " << layer_idx_;
    }
#ifdef ENABLE_KUNLUN
    if (sparse_mla_indexer_ && sparse_mla_indexer_->IndexKpool() > 1) {
      EventCreateWithFlags(&indexer_proj_event_, EVENT_DISABLE_TIMING);
      EventCreateWithFlags(&indexer_done_event_, EVENT_DISABLE_TIMING);
      indexer_events_ready_ = true;
    }
#endif
  }

  flash_mla_attention_layers_ = std::make_shared<FlashMlaAttention>(layer_idx, is_neox, creation_context, attn_config);
  paged_mla_attention_layers_ = std::make_shared<PagedMlaAttention>(layer_idx, is_neox, creation_context, attn_config);

  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  kv_a_layernorms_ =
      std::make_shared<Layernorm>(layer_prefix + ".self_attn.kv_a_layernorm.weight",
                                  model_creation_config.layernorm_config.layernorm_eps, creation_context);
  q_a_layernorms_ = std::make_shared<Layernorm>(layer_prefix + ".self_attn.q_a_layernorm.weight",
                                                model_creation_config.layernorm_config.layernorm_eps, creation_context);

  const auto& linear_compute_backend = model_creation_config.attn_config.layer_info.quant_backend;

  const std::string fused_lora_a_projs_weight_name = layer_prefix + ".self_attn.fused_lora_a_proj.weight";
  const bool has_fused_lora_a =
      creation_context.base_weight->GetModelWeights(fused_lora_a_projs_weight_name).GetElementNumber() > 0;

#ifdef ENABLE_KUNLUN
  // Kunlun: requires fused_lora_a_proj.weight for rmsnorm_split_col path.
  // W4A8_KLX weights must be loaded; absent weights indicate misconfiguration.
  KLLM_CHECK_WITH_INFO(
      has_fused_lora_a,
      fmt::format("{} requires fused_lora_a_proj.weight; ensure W4A8_KLX weights are loaded", layer_prefix));
  use_fused_lora_a_ = true;

  enable_fast_xbfp16_attn_ = creation_context.runtime_config.enable_fast_xbfp16_attn;

  q_a_layernorm_weight_ =
      creation_context.base_weight->GetModelWeights(layer_prefix + ".self_attn.q_a_layernorm.weight");
  kv_a_layernorm_weight_ =
      creation_context.base_weight->GetModelWeights(layer_prefix + ".self_attn.kv_a_layernorm.weight");

  rmsnorm_split_col_layer_ = std::make_shared<KunlunRmsnormSplitColLayer>();
  rmsnorm_split_col_layer_->Init({model_creation_config.layernorm_config.layernorm_eps,
                                  static_cast<int64_t>(attn_config.layer_info.mla->q_lora_rank),
                                  static_cast<int64_t>(attn_config.layer_info.mla->kv_lora_rank),
                                  static_cast<int64_t>(attn_config.layer_info.mla->qk_rope_head_dim)},
                                 creation_context.runtime_config, creation_context.context, creation_context.rank);

  attn_fused_lora_a_projs_ =
      std::make_shared<Linear>(fused_lora_a_projs_weight_name, creation_context, linear_compute_backend);
#else
  // TODO(huicongyao, jinxcwu): suppport INT4 model to keep use_fused_lora_a_ always true
  if (has_fused_lora_a) {
    use_fused_lora_a_ = true;
    attn_fused_lora_a_projs_ =
        std::make_shared<Linear>(fused_lora_a_projs_weight_name, creation_context, linear_compute_backend);
  } else {
    use_fused_lora_a_ = false;
    if (use_q_lora_) {
      attn_q_a_projs_ = std::make_shared<Linear>(layer_prefix + ".self_attn.q_a_proj.weight", creation_context,
                                                 linear_compute_backend);
    }
    attn_kv_a_lora_projs_ = std::make_shared<Linear>(layer_prefix + ".self_attn.kv_a_lora_proj.weight",
                                                     creation_context, linear_compute_backend);
    if (qk_rope_head_dim_ > 0) {
      attn_kv_a_ropes_ = std::make_shared<Linear>(layer_prefix + ".self_attn.kv_a_rope_proj.weight", creation_context,
                                                  linear_compute_backend);
    }
  }
#endif

  attn_q_b_projs_ = std::make_shared<Linear>(layer_prefix + ".self_attn.q_b_nope_rope_proj.weight", creation_context,
                                             linear_compute_backend);

  split_ = std::make_shared<Split>(creation_context);

  attn_o_proj_ =
      std::make_shared<Linear>(layer_prefix + ".self_attn.o_proj.weight", creation_context, linear_compute_backend);
  attn_w_uk_t_bmm_ =
      std::make_shared<Bmm>(layer_prefix + ".self_attn.w_uk_t.weight", creation_context, linear_compute_backend);
  attn_w_uv_bmm_ =
      std::make_shared<Bmm>(layer_prefix + ".self_attn.w_uv.weight", creation_context, linear_compute_backend);

  if (o_proj_out_of_dp_) {
    mem_adjuster_ = std::make_shared<MemAdjuster>(creation_context);
  }
  if (use_output_gate_) {
    attn_g_proj_ =
        std::make_shared<Linear>(layer_prefix + ".self_attn.g_proj.weight", creation_context, linear_compute_backend);
    mla_output_gate_ = std::make_unique<MlaOutputGateLayer>();
    mla_output_gate_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
  }

#ifdef ENABLE_CUDA
  set_torch_stream_layers_ = std::make_shared<SetTorchStreamLayer>();
  set_torch_stream_layers_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
#endif
}

MultiHeadLatentAttention::~MultiHeadLatentAttention() {
#ifdef ENABLE_KUNLUN
  if (indexer_events_ready_) {
    EventDestroy(indexer_proj_event_);
    EventDestroy(indexer_done_event_);
    indexer_events_ready_ = false;
  }
#endif
}

Status MultiHeadLatentAttention::CreateBuffers(BufferManager* buffer_mgr, const AttentionCreationConfig& attn_config,
                                               const RuntimeConfig& runtime_config, MlaBuffers& mla_buffers) {
  const DataType weight_type = attn_config.layer_info.base_cfg->weight_data_type;
  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t head_num = attn_config.layer_info.base_cfg->head_num;
  const size_t max_decode_tokens = runtime_config.max_batch_size * attn_config.layer_info.max_decode_tokens_per_req;

  // attn_config.layer_info.head_num_per_tp (not runtime_config.parallel_basic_config.attn_tensor_parallel_size
  // directly) already accounts for CP: layer_creation_context.cpp derives it from
  // GlobalContext::GetAttentionWeightShardSize() (tp/cp under CP, tp/dp otherwise).
  head_num_per_atp_ = static_cast<size_t>(attn_config.layer_info.head_num_per_tp);
  qk_nope_head_dim_ = attn_config.layer_info.mla->qk_nope_head_dim;
  qk_rope_head_dim_ = attn_config.layer_info.mla->qk_rope_head_dim;
  kv_lora_rank_ = attn_config.layer_info.mla->kv_lora_rank;
  q_lora_rank_ = attn_config.layer_info.mla->q_lora_rank;
  o_proj_k_dim_ = head_num_per_atp_ * attn_config.layer_info.mla->v_head_dim;

  const size_t kv_lora_or_q_nope_rope_buffer_size =
      max_token_num * std::max(head_num_per_atp_ * (qk_nope_head_dim_ + qk_rope_head_dim_), kv_lora_rank_);
  mla_buffers.kv_lora_or_q_nope_rope_buffer = buffer_mgr->CreateBufferTensor(
      "mla_buffers.kv_lora_or_q_nope_rope_buffer", {kv_lora_or_q_nope_rope_buffer_size}, weight_type);

  // The q_nope_buffer holds the w_uk_t bmm output in decode. Non-DSA decode is its only consumer,
  // so it is safe to enlarge for the Kunlun stride-bmm path (both fast and non-fast): there the
  // w_uk_t bmm stride-writes q into [tokens, heads, kv_lora_rank + qk_rope_head_dim] (nope from the
  // bmm; rope tail from the bmm's copy2d in the non-fast same-type path, or reserved for RoPE v2 in
  // the fast mixed path), so no separate q split/concat is needed. Other backends keep the compact size.
  size_t q_nope_head_dim = kv_lora_rank_;
#ifdef ENABLE_KUNLUN
  q_nope_head_dim = kv_lora_rank_ + qk_rope_head_dim_;
#endif
  const size_t q_nope_buffer_size =
      attn_config.layer_info.dsa != nullptr ? 0 : max_decode_tokens * head_num_per_atp_ * q_nope_head_dim;
  mla_buffers.q_nope_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.q_nope_buffer", {q_nope_buffer_size}, weight_type);

  const size_t q_rope_buffer_size =
      attn_config.layer_info.dsa != nullptr ? 0 : max_decode_tokens * head_num_per_atp_ * qk_rope_head_dim_;
  mla_buffers.q_rope_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.q_rope_buffer", {q_rope_buffer_size}, weight_type);

  const size_t kv_buffer_size = max_token_num * kv_lora_rank_;
  mla_buffers.kv_buffer = buffer_mgr->CreateBufferTensor("mla_buffers.kv_buffer", {kv_buffer_size}, weight_type);

#ifdef ENABLE_KUNLUN
  // Kunlun: k_rope_buffer is used for both compressed_kv_with_k_rope and softmax_lse.
  // compressed_kv_with_k_rope layout: [max_token_num, kv_lora_rank_ + qk_rope_head_dim_]
  // k_rope_buffer is reused for softmax_lse storage in flash_mla prefix-cache path.
  // Total capacity needed (in float elements): 4 * max_token_num * head_num_per_atp
  //   factor 1: sizeof(float) / sizeof(weight_type)   — LSE is float, buffer is weight_type
  //   factor 2: input + transposed output (no in-place transpose)
  //   factor 3: lse_new + lse_prefix (self-attn + cross-attn)
  // The first factor compensates dtype size; the last two give 4x float-element headroom.
  // softmax_lse brings no extra cost for MLA model in TP8, max_token_num * 64 < max_token_num * 576
  const size_t k_rope_buffer_size =
      std::max(max_token_num * (kv_lora_rank_ + qk_rope_head_dim_),
               max_token_num * head_num_per_atp_ * (sizeof(float) / GetTypeSize(weight_type)) * 2 * 2);
#else
  const size_t k_rope_buffer_size = max_token_num * qk_rope_head_dim_;
#endif
  mla_buffers.k_rope_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.k_rope_buffer", {k_rope_buffer_size}, weight_type);

  // Context parallelism (prefill): full-sequence scratch for CpCommunicator::AllGatherKv's output,
  // gathered from every CP rank's local zigzag shard before the kv_b_nope_proj_/v_head_proj_ absorb
  // projections run (see FlashMlaAttention::Forward). Worst case is the whole CP group's tokens;
  // zero-sized (no extra memory) when cp_size <= 1.
  const int cp_size = attn_config.layer_info.cp_size;
  const size_t cp_full_kv_buffer_size = cp_size > 1 ? static_cast<size_t>(cp_size) * max_token_num * kv_lora_rank_ : 0;
  mla_buffers.cp_full_kv_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.cp_full_kv_buffer", {cp_full_kv_buffer_size}, weight_type);
  const size_t cp_full_k_rope_buffer_size =
      cp_size > 1 ? static_cast<size_t>(cp_size) * max_token_num * qk_rope_head_dim_ : 0;
  mla_buffers.cp_full_k_rope_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.cp_full_k_rope_buffer", {cp_full_k_rope_buffer_size}, weight_type);

  // Context parallelism (prefill): dedicated full-sequence destinations for the kv_b_nope_proj_ /
  // v_head_proj_ absorb outputs, computed on cp_full_kv_buffer once it holds the full gathered
  // latent. These stay separate from the attn-output / reduce_buffer scratch that the non-CP path
  // aliases for this purpose (see FlashMlaAttention::Forward), since that scratch is sized to this
  // rank's local (zigzag) query token count -- too small once the gather makes the projection input
  // full-sequence-sized. Zero-sized when cp_size <= 1.
  const size_t cp_full_k_nope_buffer_size =
      cp_size > 1 ? static_cast<size_t>(cp_size) * max_token_num * head_num_per_atp_ * qk_nope_head_dim_ : 0;
  mla_buffers.cp_full_k_nope_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.cp_full_k_nope_buffer", {cp_full_k_nope_buffer_size}, weight_type);
  const size_t cp_full_v_buffer_size = cp_size > 1 ? static_cast<size_t>(cp_size) * max_token_num * o_proj_k_dim_ : 0;
  mla_buffers.cp_full_v_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.cp_full_v_buffer", {cp_full_v_buffer_size}, weight_type);

  // Context parallelism (prefill): local-row hidden-state scratch selected out of the (now
  // full-sequence) trunk buffer before this rank's local attention computation; see MlaBuffers::
  // cp_local_hidden_buffer. One rank's local rows never exceed max_token_num, so that alone bounds it.
  const size_t hidden_units = attn_config.layer_info.base_cfg->hidden_units;
  const size_t cp_local_hidden_buffer_size = cp_size > 1 ? max_token_num * hidden_units : 0;
  mla_buffers.cp_local_hidden_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.cp_local_hidden_buffer", {cp_local_hidden_buffer_size}, weight_type);
  mla_buffers.cp_local_residual_buffer = buffer_mgr->CreateBufferTensor("mla_buffers.cp_local_residual_buffer",
                                                                        {cp_local_hidden_buffer_size}, weight_type);
  const size_t cp_full_attn_output_buffer_size =
      cp_size > 1 ? static_cast<size_t>(cp_size) * max_token_num * hidden_units : 0;
  mla_buffers.cp_full_attn_output_buffer = buffer_mgr->CreateBufferTensor(
      "mla_buffers.cp_full_attn_output_buffer", {cp_full_attn_output_buffer_size}, weight_type);

#ifdef ENABLE_KUNLUN
  // XFA dsa_prefill consumes topk as the physical row stride and only requires
  // an even width. The kpool selector still publishes 2051 packed columns;
  // its existing copy2d expands those rows into this real 2052-wide buffer.
  // Do not let align64 padding become additional zero-slot softmax lanes.
  constexpr size_t kTopkAlign = 2;
#else
  // The flash_mla sparse kernels require the topk indices width to be a multiple of
  // TOPK_BLOCK_SIZE (64), so pad index_topk + index_kpool - 1 up to a multiple of 64.
  constexpr size_t kTopkAlign = 64;
#endif
  const size_t topk_indices_cols =
      attn_config.layer_info.dsa != nullptr
          ? (attn_config.layer_info.dsa->index_topk + attn_config.layer_info.dsa->index_kpool - 1 + kTopkAlign - 1) /
                kTopkAlign * kTopkAlign
          : 0;
  mla_buffers.topk_indices_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.topk_indices_buffer", {max_token_num, topk_indices_cols}, TYPE_INT32);

  // DSA indexer Q scratch, [max_token_num, index_n_heads, index_head_dim]. index_n_heads is NOT TP-sharded
  // (SparseMlaIndexer reads it straight from dsa->index_n_heads), so size by the full head count. DSA + CP
  // is rejected at construction, so max_token_num alone bounds the rows.
  const size_t q_indexer_buffer_size =
      attn_config.layer_info.dsa != nullptr
          ? max_token_num * attn_config.layer_info.dsa->index_n_heads * attn_config.layer_info.dsa->index_head_dim
          : 0;
  mla_buffers.q_indexer_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.q_indexer_buffer", {q_indexer_buffer_size}, weight_type);

  const size_t g_buffer_size = attn_config.layer_info.mla->mla_use_output_gate ? max_token_num * o_proj_k_dim_ : 0;
  mla_buffers.g_buffer = buffer_mgr->CreateBufferTensor("mla_buffers.g_buffer", {g_buffer_size}, weight_type);
  return Status();
}

namespace {

struct NextnQueryRow {
  int64_t req_id;
  size_t q;
  size_t last_row;
};

std::vector<NextnQueryRow> NextnQueryRows(const ModelInput& input) {
  const auto& offsets = input.input_offset_list_uint64;
  const auto& prefixes = input.input_prefix_list_uint64;
  const auto& req_ids = input.nextn_index_share_req_ids;
  KLLM_CHECK_WITH_INFO(offsets.size() == prefixes.size() && !offsets.empty() && offsets.size() == req_ids.size() + 1,
                       "NextN index share request list does not match the packed query layout");
  std::vector<NextnQueryRow> rows;
  rows.reserve(req_ids.size());
  size_t packed = 0;
  for (size_t i = 0; i < req_ids.size(); ++i) {
    const size_t full = offsets[i + 1] - offsets[i];
    const size_t skip = prefixes[i + 1] - prefixes[i];
    KLLM_CHECK_WITH_INFO(full >= skip, "NextN index share prefix is longer than the request");
    const size_t q = full - skip;
    KLLM_CHECK_WITH_INFO(q > 0, "NextN index share saw an empty query");
    rows.push_back(NextnQueryRow{req_ids[i], q, packed + q - 1});
    packed += q;
  }
  return rows;
}

}  // namespace

Status MultiHeadLatentAttention::CaptureNextnIndexShare(const Tensor& indices, ForwardingContext& forwarding_context) {
  KLLM_CHECK_WITH_INFO(indices.shape.size() >= 2 && indices.dtype == TYPE_INT32,
                       "NextN index share expected an int32 [tokens, topk] indices tensor");
  const auto rows = NextnQueryRows(*forwarding_context.GetModelInput());
  size_t packed = 0;
  if (!rows.empty()) {
    packed = rows.back().last_row + 1;
  }
  KLLM_CHECK_WITH_INFO(indices.shape[0] == packed, "NextN index share row count does not match the packed queries");
  const size_t cols = indices.shape[1];
#ifdef ENABLE_KUNLUN
  Stream& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
  auto* xpu_ctx = static_cast<xpytorch::xpu::api::Context*>(
      forwarding_context.GetContext()->device->ext->GetXpuKernelContext(stream.Get()));
  if (nextn_saved_topk_dev_.GetElementNumber() < rows.size() * cols) {
    if (nextn_saved_topk_dev_.GetElementNumber() > 0) {
      StreamSynchronize(stream);
    }
    nextn_saved_topk_dev_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {rows.size(), cols});
  }
  nextn_saved_topk_cols_ = cols;
  nextn_saved_row_idx_.clear();
  bool contiguous = (packed == rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    nextn_saved_row_idx_[rows[i].req_id] = i;
    if (rows[i].last_row != i) {
      contiguous = false;
    }
  }
  if (!rows.empty()) {
    if (contiguous) {
      const int rc = XpuCopy<int32_t>(xpu_ctx, indices.GetPtr<int32_t>(), nextn_saved_topk_dev_.GetPtr<int32_t>(),
                                      static_cast<int64_t>(rows.size() * cols));
      if (rc != 0) {
        return Status(RET_RUNTIME_FAILED, "Kunlun NextN index share device capture failed");
      }
    } else {
      for (size_t i = 0; i < rows.size(); ++i) {
        const int rc = XpuCopy<int32_t>(xpu_ctx, indices.GetPtr<int32_t>() + rows[i].last_row * cols,
                                        nextn_saved_topk_dev_.GetPtr<int32_t>() + i * cols, static_cast<int64_t>(cols));
        if (rc != 0) {
          return Status(RET_RUNTIME_FAILED, "Kunlun NextN index share device capture row failed");
        }
      }
    }
  }
#else
  StreamSynchronize(forwarding_context.GetContext()->device->GetPrimaryComputeStream());
  // One entry per request of this draft chain: drop the previous chain so the cache cannot grow with the number
  // of requests served (index_topk * 4B each).
  nextn_saved_topk_.clear();
  for (const auto& row : rows) {
    auto& saved = nextn_saved_topk_[row.req_id];
    saved.resize(cols);
    Memcpy(saved.data(), indices.GetPtr<int32_t>() + row.last_row * cols, cols * sizeof(int32_t),
           MEMCPY_DEVICE_TO_HOST);
  }
#endif
  return Status();
}

Status MultiHeadLatentAttention::ReuseNextnIndexShare(Tensor& indices, ForwardingContext& forwarding_context) {
  KLLM_CHECK_WITH_INFO(indices.shape.size() >= 2 && indices.dtype == TYPE_INT32,
                       "NextN index share expected an int32 indices buffer");
  const auto rows = NextnQueryRows(*forwarding_context.GetModelInput());
  const size_t cols = indices.shape[1];
#ifdef ENABLE_KUNLUN
  bool contiguous = !rows.empty() && nextn_saved_topk_cols_ == cols;
  for (size_t i = 0; i < rows.size(); ++i) {
    KLLM_CHECK_WITH_INFO(rows[i].q == 1, "NextN index share reuse expects one query token per request");
    const auto found = nextn_saved_row_idx_.find(rows[i].req_id);
    KLLM_CHECK_WITH_INFO(found != nextn_saved_row_idx_.end() && nextn_saved_topk_cols_ == cols,
                         "NextN index share is missing this request's draft-step-0 top-k");
    if (found->second != i) {
      contiguous = false;
    }
  }
  const size_t packed = rows.size();
  indices.shape = {packed, cols};
  if (packed > 0) {
    Stream& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
    auto* xpu_ctx = static_cast<xpytorch::xpu::api::Context*>(
        forwarding_context.GetContext()->device->ext->GetXpuKernelContext(stream.Get()));
    if (contiguous) {
      const int rc = XpuCopy<int32_t>(xpu_ctx, nextn_saved_topk_dev_.GetPtr<int32_t>(), indices.GetPtr<int32_t>(),
                                      static_cast<int64_t>(packed * cols));
      if (rc != 0) {
        return Status(RET_RUNTIME_FAILED, "Kunlun NextN index share device reuse failed");
      }
    } else {
      for (size_t i = 0; i < rows.size(); ++i) {
        const size_t src_row = nextn_saved_row_idx_.at(rows[i].req_id);
        const int rc = XpuCopy<int32_t>(xpu_ctx, nextn_saved_topk_dev_.GetPtr<int32_t>() + src_row * cols,
                                        indices.GetPtr<int32_t>() + i * cols, static_cast<int64_t>(cols));
        if (rc != 0) {
          return Status(RET_RUNTIME_FAILED, "Kunlun NextN index share device reuse row failed");
        }
      }
    }
  }
#else
  for (const auto& row : rows) {
    KLLM_CHECK_WITH_INFO(row.q == 1, "NextN index share reuse expects one query token per request");
    const auto found = nextn_saved_topk_.find(row.req_id);
    KLLM_CHECK_WITH_INFO(found != nextn_saved_topk_.end() && found->second.size() == cols,
                         "NextN index share is missing this request's draft-step-0 top-k");
  }
  const size_t packed = rows.size();
  indices.shape = {packed, cols};
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& saved = nextn_saved_topk_.at(rows[i].req_id);
    Memcpy(indices.GetPtr<int32_t>() + i * cols, saved.data(), cols * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
  }
#endif
  return Status();
}

Status MultiHeadLatentAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                         std::vector<Tensor>& reduce_buffer_tensors,
                                         std::shared_ptr<TpCommunicator> tp_comm,
                                         std::shared_ptr<CpCommunicator> cp_communicator, bool is_multi_token_forward,
                                         ForwardingContext& forwarding_context, SpCommunicator* sp_communicator) {
  const int rank = forwarding_context.GetCurrentRank();

  const size_t total_tokens = hidden_buffer_tensors_0[0].shape[0];
  const size_t hidden_units = hidden_buffer_tensors_0[0].shape[1];
  const size_t hidden_units_bytes = hidden_units * hidden_buffer_tensors_0[0].GetDTypeSize();

  // `dp_group_id` is responsible for the tokens in `[dp_token_offset, dp_token_offset + dp_context_tokens +
  // dp_decode_tokens)`
  // When disable attention dp, `dp_token_offset = 0, dp_context_tokens + dp_decode_tokens = total_tokens`
  const size_t dp_group_id = forwarding_context.GetModelInput()->attn_dp_group_id_;
  const int dp_token_offset = forwarding_context.GetModelInput()->attn_dp_group_offsets_[dp_group_id];
  const size_t dp_context_tokens = forwarding_context.GetModelInput()->dp_context_tokens;
  const size_t dp_decode_tokens = forwarding_context.GetModelInput()->dp_decode_tokens;
  const size_t dp_total_tokens = dp_context_tokens + dp_decode_tokens;
  // DeepSeek Sparse MLA applies weight absorption for all tokens,
  // while MLA only applies weight absorption for decode tokens.
  const bool context_use_dsa =
      use_dsa_ && forwarding_context.GetModelInput()->dp_multi_token_request_max_tokens > context_dsa_threshold_;
  const size_t dp_absorb_tokens = (context_use_dsa ? dp_total_tokens : dp_decode_tokens);
  KLLM_LOG_DEBUG << fmt::format(
      "rank: {}, dp_group_id: {}, dp_token_offset: {}, dp_context_tokens: {}, dp_decode_tokens: {}, dp_absorb_tokens: "
      "{}",
      rank, dp_group_id, dp_token_offset, dp_context_tokens, dp_decode_tokens, dp_absorb_tokens);

  PROFILE_EVENT_SCOPE(CommonAttention_seq_len_,
                      fmt::format("CommonAttention_seq_len_{}_hidden_units_{}", dp_total_tokens, hidden_units), rank);

#ifdef ENABLE_CUDA
  static_cast<SetTorchStreamLayer*>(set_torch_stream_layers_.get())->Forward();
#endif

  // Only take tokens assigned to the current dp group
  const Tensor& dp_hidden_input =
      hidden_buffer_tensors_0[0].GetView({dp_total_tokens, hidden_units}, dp_token_offset * hidden_units);
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  CREATE_BUFFER_SCOPE(kv_buffer_tensors, mla_buffers_.kv_buffer);
  CREATE_BUFFER_SCOPE(k_rope_buffer_tensors, mla_buffers_.k_rope_buffer);
  CREATE_BUFFER_SCOPE(q_nope_tensors, mla_buffers_.q_nope_buffer);
  CREATE_BUFFER_SCOPE(q_rope_tensors, mla_buffers_.q_rope_buffer);
  CREATE_BUFFER_SCOPE(q_nope_rope_buffer_tensors, mla_buffers_.kv_lora_or_q_nope_rope_buffer);
  CREATE_BUFFER_SCOPE(indices_tensors, mla_buffers_.topk_indices_buffer);
  CREATE_BUFFER_SCOPE(g_buffer_tensors, mla_buffers_.g_buffer);
  CREATE_BUFFER_SCOPE(cp_full_kv_buffer_tensors, mla_buffers_.cp_full_kv_buffer);
  CREATE_BUFFER_SCOPE(cp_full_k_rope_buffer_tensors, mla_buffers_.cp_full_k_rope_buffer);
  CREATE_BUFFER_SCOPE(cp_full_k_nope_buffer_tensors, mla_buffers_.cp_full_k_nope_buffer);
  CREATE_BUFFER_SCOPE(cp_full_v_buffer_tensors, mla_buffers_.cp_full_v_buffer);
  CREATE_BUFFER_SCOPE(q_indexer_tensors, mla_buffers_.q_indexer_buffer);
  auto& indices_tensor = indices_tensors[0];
  if (use_dsa_) {
    const size_t offset =
        (dp_total_tokens - dp_absorb_tokens) * head_num_per_atp_ * (kv_lora_rank_ + qk_rope_head_dim_);
    q_nope_tensors[0] =
        hidden_buffer_tensors_0[0].GetView({dp_absorb_tokens, head_num_per_atp_ * kv_lora_rank_}, offset);
    q_rope_tensors[0] = hidden_buffer_tensors_0[0].GetView({dp_absorb_tokens, head_num_per_atp_ * qk_rope_head_dim_},
                                                           q_nope_tensors[0].GetElementNumber() + offset);
  }

  Tensor k_rope_view = k_rope_buffer_tensors[0];

  if (dp_total_tokens > 0) {
    std::vector<Tensor>& q_buffer_tensors = reduce_buffer_tensors;
    const int share_step = forwarding_context.GetModelInput()->nextn_index_share_step;
    bool sp_gathered_inputs = false;
    bool sp_indexer_proj_ready = false;
    SparseMlaIndexer::PreparedForward sp_indexer_prep;
#ifdef ENABLE_KUNLUN
    const bool sp_active = sp_communicator != nullptr && sp_communicator->IsActive() &&
                           !forwarding_context.IsGraphCapturing() && sp_communicator->Rows() == dp_total_tokens;
    if (sp_active) {
      const bool run_indexer_proj = sparse_mla_indexer_ && !(index_share_nextn_steps_ && share_step > 0);
      size_t sp_row_bytes = (q_lora_rank_ + kv_lora_rank_) * GetTypeSize(hidden_buffer_tensors_0[0].dtype);
      if (run_indexer_proj) {
        sp_row_bytes += sparse_mla_indexer_->SpInputGatherRowBytes(hidden_buffer_tensors_0[0].dtype);
      }
      const bool can_sp_gather =
          use_fused_lora_a_ && !use_output_gate_ && qk_rope_head_dim_ == 0 &&
          forwarding_context.GetModelInput()->attn_dp_group_size_ == 1 && !forwarding_context.IsGraphCapturing() &&
          sp_communicator->Rows() == dp_total_tokens &&
          sp_row_bytes <= hidden_units * GetTypeSize(hidden_buffer_tensors_0[0].dtype) &&
          (!run_indexer_proj || sparse_mla_indexer_->SupportsSpInputGather(context_use_dsa, dp_context_tokens));
      if (!can_sp_gather) {
        STATUS_CHECK_RETURN(sp_communicator->AllGather(sp_communicator->OutputBuffer(), hidden_buffer_tensors_0[0]));
      } else {
        const size_t sp_valid_rows = sp_communicator->ValidRows();
        Tensor sp_local_input = sp_communicator->OutputBuffer().GetView({sp_valid_rows, hidden_units});
        Tensor q_local = q_buffer_tensors[0].GetView({sp_valid_rows, q_lora_rank_});
        Tensor kv_local = kv_buffer_tensors[0].GetView({sp_valid_rows, kv_lora_rank_});
        if (sp_valid_rows > 0) {
          {
            PROFILE_EVENT_SCOPE(attn_fused_lora_a_projs, "attn_fused_lora_a_proj", rank);
            STATUS_CHECK_RETURN(attn_fused_lora_a_projs_->Forward(sp_local_input, hidden_buffer_tensors_1));
          }
          Tensor k_rope_local = k_rope_buffer_tensors[0].GetView({sp_valid_rows, kv_lora_rank_});
          {
            PROFILE_EVENT_SCOPE(rmsnorm_split_col, "rmsnorm_split_col", rank);
            std::vector<Tensor> rsc_output = {q_local, kv_local, k_rope_local};
            STATUS_CHECK_RETURN(rmsnorm_split_col_layer_->Forward(
                {hidden_buffer_tensors_1[0], q_a_layernorm_weight_, kv_a_layernorm_weight_}, rsc_output));
          }
        }
        std::vector<Tensor*> gather_fields = {&q_local, &kv_local};
        if (run_indexer_proj) {
          STATUS_CHECK_RETURN(sparse_mla_indexer_->ForwardSpInputProjections(
              sp_local_input, sp_valid_rows, dp_total_tokens, hidden_buffer_tensors_1[0], context_use_dsa,
              forwarding_context, &sp_indexer_prep));
          gather_fields.push_back(&sp_indexer_prep.k_indexer);
          gather_fields.push_back(&sp_indexer_prep.weights);
          if (sp_indexer_prep.gate_score.GetElementNumber() > 0 || sparse_mla_indexer_->IndexKpool() > 1) {
            gather_fields.push_back(&sp_indexer_prep.gate_score);
          }
          sp_indexer_proj_ready = true;
        }
        STATUS_CHECK_RETURN(sp_communicator->GatherInputs(gather_fields));
        q_buffer_tensors[0].shape = {dp_total_tokens, q_lora_rank_};
        kv_buffer_tensors[0].shape = {dp_total_tokens, kv_lora_rank_};
        // can_sp_gather guarantees qk_rope_head_dim_ == 0, so k_rope carries no RoPE slice;
        // alias via local view instead of mutating the persistent TensorBuffer slot.
        k_rope_view = kv_buffer_tensors[0].GetView({dp_total_tokens, kv_lora_rank_});
        sp_gathered_inputs = true;
      }
    }
    if (!sp_gathered_inputs) {
      // ---- Kunlun: fused rmsnorm_split_col replaces split + layernorm ----
      {
        PROFILE_EVENT_SCOPE(attn_fused_lora_a_projs, "attn_fused_lora_a_proj", rank);
        STATUS_CHECK_RETURN(attn_fused_lora_a_projs_->Forward(dp_hidden_input, hidden_buffer_tensors_1));
      }

      q_buffer_tensors[0].shape = {dp_total_tokens, q_lora_rank_};
      kv_buffer_tensors[0].shape = {dp_total_tokens, kv_lora_rank_};
      k_rope_buffer_tensors[0].shape = {dp_total_tokens, kv_lora_rank_ + qk_rope_head_dim_};

      {
        PROFILE_EVENT_SCOPE(rmsnorm_split_col, "rmsnorm_split_col", rank);
        std::vector<Tensor> rsc_output = {q_buffer_tensors[0], kv_buffer_tensors[0], k_rope_buffer_tensors[0]};
        STATUS_CHECK_RETURN(rmsnorm_split_col_layer_->Forward(
            {hidden_buffer_tensors_1[0], q_a_layernorm_weight_, kv_a_layernorm_weight_}, rsc_output));
      }
      k_rope_view = k_rope_buffer_tensors[0];
    }

    Tensor q_b_input = q_buffer_tensors[0];
#else
    std::vector<Tensor>& kv_lora_buffer_tensors = q_nope_rope_buffer_tensors;
    // ---- Other platforms: split + layernorm (original logic) ----
    if (use_fused_lora_a_) {
      PROFILE_EVENT_SCOPE(attn_fused_lora_a_projs, "attn_fused_lora_a_proj", rank);
      // weight_shape = (q_lora_rank + kv_lora_rank + qk_rope_head_dim, hidden_units)
      STATUS_CHECK_RETURN(attn_fused_lora_a_projs_->Forward(dp_hidden_input, hidden_buffer_tensors_1));

      // split to q_buffer_tensors, kv_lora_buffer_tensors, k_rope_buffer_tensors
      q_buffer_tensors[0].shape = {dp_total_tokens, q_lora_rank_};
      kv_lora_buffer_tensors[0].shape = {dp_total_tokens, kv_lora_rank_};
      k_rope_buffer_tensors[0].shape = {dp_total_tokens, qk_rope_head_dim_};
      std::vector<Tensor> split_output_tensors = {q_buffer_tensors[0], kv_lora_buffer_tensors[0]};
      if (qk_rope_head_dim_ > 0) {
        split_output_tensors.push_back(k_rope_buffer_tensors[0]);
      }
      split_->Forward(hidden_buffer_tensors_1[0], split_output_tensors);
    } else {
      {  // kv_a_lora proj MatMul
        PROFILE_EVENT_SCOPE(attn_kv_a_lora_proj, "attn_kv_a_lora_proj", rank);
        STATUS_CHECK_RETURN(attn_kv_a_lora_projs_->Forward(
            dp_hidden_input, kv_lora_buffer_tensors));  // weight_shape = (kv_lora_rank, hidden_units)
      }
      if (qk_rope_head_dim_ > 0) {  // kv_a_rope_lora proj MatMul
        PROFILE_EVENT_SCOPE(kv_a_rope_proj, "kv_a_rope_proj", rank);
        STATUS_CHECK_RETURN(attn_kv_a_ropes_->Forward(
            dp_hidden_input, k_rope_buffer_tensors));  // weight_shape = (qk_rope_head_dim, hidden_units)
      } else {
        k_rope_buffer_tensors[0].shape = {dp_total_tokens, qk_rope_head_dim_};
      }
    }
    {
      PROFILE_EVENT_SCOPE(kv_a_layernorm, "kv_a_layernorm", rank);
      kv_a_layernorms_->Forward(kv_lora_buffer_tensors[0], kv_buffer_tensors[0]);
    }

    if (use_output_gate_) {
      PROFILE_EVENT_SCOPE(attn_g_proj, "attn_g_proj", rank);
      STATUS_CHECK_RETURN(attn_g_proj_->Forward(dp_hidden_input, g_buffer_tensors));
    }

    Tensor q_b_input = dp_hidden_input;
    // 降维度，q_lora_rank存在
    if (use_q_lora_) {
      if (!use_fused_lora_a_) {
        // q_a proj MatMul
        PROFILE_EVENT_SCOPE(q_a_proj, "q_a_proj", rank);
        // weight_shape = (q_lora_rank, hidden_units)
        STATUS_CHECK_RETURN(attn_q_a_projs_->Forward(dp_hidden_input, q_buffer_tensors));
      }
      {
        PROFILE_EVENT_SCOPE(q_a_layernorm, "q_a_layernorm", rank);
        q_a_layernorms_->Forward(q_buffer_tensors[0], hidden_buffer_tensors_1[0]);
      }
      q_b_input = hidden_buffer_tensors_1[0];
    }
    k_rope_view = k_rope_buffer_tensors[0];
#endif

    auto run_q_b_and_absorb = [&]() -> Status {
      PROFILE_EVENT_SCOPE(q_b_nope_rope_proj_weight, "q_b_nope_rope_proj", rank);
      STATUS_CHECK_RETURN(attn_q_b_projs_->Forward(q_b_input, q_nope_rope_buffer_tensors));
      if (dp_absorb_tokens > 0) {
        Tensor q_nope_rope = q_nope_rope_buffer_tensors[0].GetView(
            {dp_absorb_tokens * head_num_per_atp_, (qk_nope_head_dim_ + qk_rope_head_dim_)},
            (dp_total_tokens - dp_absorb_tokens) * head_num_per_atp_ * (qk_nope_head_dim_ + qk_rope_head_dim_));

#ifdef ENABLE_KUNLUN
        {
          PROFILE_EVENT_SCOPE(attn_w_uk_t_bmm, "attn_w_uk_t_bmm", rank);
          q_nope_rope.shape = {dp_absorb_tokens, head_num_per_atp_, qk_nope_head_dim_ + qk_rope_head_dim_};
          q_nope_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_, kv_lora_rank_ + qk_rope_head_dim_};
          if (enable_fast_xbfp16_attn_) {
            q_nope_rope.dtype = TYPE_BF16;
            q_nope_tensors[0].dtype = TYPE_FP16;
          }
          STATUS_CHECK_RETURN(attn_w_uk_t_bmm_->Forward(q_nope_rope, q_nope_tensors[0]));
          q_nope_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_ * (kv_lora_rank_ + qk_rope_head_dim_)};
        }
#else
        {
          if (qk_rope_head_dim_ > 0) {
            q_buffer_tensors[0].shape = {dp_absorb_tokens * head_num_per_atp_, qk_nope_head_dim_};
            q_rope_tensors[0].shape = {dp_absorb_tokens * head_num_per_atp_, qk_rope_head_dim_};
            std::vector<Tensor> split_output_tensors = {q_buffer_tensors[0], q_rope_tensors[0]};
            split_->Forward(q_nope_rope, split_output_tensors);
          }

          PROFILE_EVENT_SCOPE(attn_w_uk_t_bmm, "attn_w_uk_t_bmm", rank);
          Tensor& q_nope_bmm_input = (qk_rope_head_dim_ > 0) ? q_buffer_tensors[0] : q_nope_rope;
          q_nope_bmm_input.shape = {dp_absorb_tokens, head_num_per_atp_, qk_nope_head_dim_};
          STATUS_CHECK_RETURN(attn_w_uk_t_bmm_->Forward(q_nope_bmm_input, q_nope_tensors[0]));

          q_rope_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_ * qk_rope_head_dim_};
          q_nope_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_ * kv_lora_rank_};
        }
#endif
      }
      return Status();
    };

#ifdef ENABLE_KUNLUN
    const bool overlap_indexer_with_q_absorb =
        indexer_events_ready_ && sparse_mla_indexer_ && !(index_share_nextn_steps_ && share_step > 0) &&
        q_indexer_tensors[0].GetPtr<void>() != nullptr && !forwarding_context.IsGraphCapturing();
#else
    constexpr bool overlap_indexer_with_q_absorb = false;
#endif

    if (index_share_nextn_steps_ && share_step > 0) {
      STATUS_CHECK_RETURN(ReuseNextnIndexShare(indices_tensor, forwarding_context));
      STATUS_CHECK_RETURN(run_q_b_and_absorb());
    } else if (overlap_indexer_with_q_absorb) {
#ifdef ENABLE_KUNLUN
      Tensor& indexer_workspace = hidden_buffer_tensors_1[0];
      SparseMlaIndexer::PreparedForward indexer_prep;
      if (sp_indexer_proj_ready) {
        indexer_prep = sp_indexer_prep;
        STATUS_CHECK_RETURN(
            sparse_mla_indexer_->ForwardSpQueryAndQuant(q_b_input, &q_indexer_tensors[0], &indexer_prep));
      } else {
        STATUS_CHECK_RETURN(sparse_mla_indexer_->ForwardProjections(
            dp_hidden_input, q_b_input, indexer_workspace, context_use_dsa, forwarding_context,
            /*latent=*/nullptr, &q_indexer_tensors[0], /*projected_input=*/nullptr, &indexer_prep));
      }
      auto& device = *forwarding_context.GetContext()->device;
      Stream& primary = device.GetPrimaryComputeStream();
      Stream& secondary = device.GetSecondaryComputeStream();
      struct Join {
        Stream& primary;
        Stream& secondary;
        Event& done;
        bool joined = false;
        ~Join() {
          if (!joined) {
            EventRecord(done, secondary);
            StreamWaitEvent(primary, done);
          }
        }
      } join{primary, secondary, indexer_done_event_};
      EventRecord(indexer_proj_event_, primary);
      StreamWaitEvent(secondary, indexer_proj_event_);
      STATUS_CHECK_RETURN(sparse_mla_indexer_->ForwardIndexLayers(
          indexer_prep, indices_tensor, forwarding_context, /*cp_full_rotary_pos=*/nullptr,
          LayerExecContext{secondary}));
      STATUS_CHECK_RETURN(run_q_b_and_absorb());
      EventRecord(indexer_done_event_, secondary);
      StreamWaitEvent(primary, indexer_done_event_);
      join.joined = true;
      if (index_share_nextn_steps_ && share_step == 0) {
        STATUS_CHECK_RETURN(CaptureNextnIndexShare(indices_tensor, forwarding_context));
      }
#endif
    } else if (sparse_mla_indexer_) {
#ifdef ENABLE_KUNLUN
      Tensor& indexer_workspace = hidden_buffer_tensors_1[0];
      if (sp_indexer_proj_ready) {
        STATUS_CHECK_RETURN(
            sparse_mla_indexer_->ForwardSpQueryAndQuant(q_b_input, &q_indexer_tensors[0], &sp_indexer_prep));
        STATUS_CHECK_RETURN(sparse_mla_indexer_->ForwardIndexLayers(sp_indexer_prep, indices_tensor, forwarding_context,
                                                                    /*cp_full_rotary_pos=*/nullptr));
      } else {
        STATUS_CHECK_RETURN(sparse_mla_indexer_->Forward(
            dp_hidden_input, q_b_input,
            /*workspace*/ indexer_workspace, context_use_dsa, indices_tensor, forwarding_context,
            /*latent=*/nullptr, /*cp_full_rotary_pos=*/nullptr,
            &q_indexer_tensors[0]));
      }
#else
      Tensor& indexer_workspace = reduce_buffer_tensors[0];
      STATUS_CHECK_RETURN(sparse_mla_indexer_->Forward(
          dp_hidden_input, q_b_input,
          /*workspace*/ indexer_workspace, context_use_dsa, indices_tensor, forwarding_context,
          /*latent=*/nullptr, /*cp_full_rotary_pos=*/nullptr,
          &q_indexer_tensors[0]));
#endif
      // NextN index share: draft step 0 keeps each request's indexer top-k row for the following steps.
      if (index_share_nextn_steps_ && share_step == 0) {
        STATUS_CHECK_RETURN(CaptureNextnIndexShare(indices_tensor, forwarding_context));
      }
      STATUS_CHECK_RETURN(run_q_b_and_absorb());
    } else {
      STATUS_CHECK_RETURN(run_q_b_and_absorb());
    }
  }

  // TODO(robertyuan): swap with reduce_buffer_tensors needs optimize.
  // Swap required: AllReduce only accepts reduce_buffer_tensors as input
  if (forwarding_context.GetModelCommunicator() && o_proj_out_of_dp_) {
    std::swap(hidden_buffer_tensors_0, reduce_buffer_tensors);
  }

  const size_t attn_output_offset = o_proj_out_of_dp_ ? dp_token_offset * o_proj_k_dim_ : 0;

  if (dp_context_tokens > 0) {
    PROFILE_EVENT_SCOPE(FlashAttentionForward, "FlashAttentionForward", forwarding_context.GetCurrentRank());

    // Prepare tensors for context forward
    Tensor context_q_nope_rope =
        context_use_dsa
            ? Tensor{}
            : q_nope_rope_buffer_tensors[0].GetView({dp_context_tokens, q_nope_rope_buffer_tensors[0].shape[1]});
    Tensor context_q_nope =
        context_use_dsa ? q_nope_tensors[0].GetView({dp_context_tokens, q_nope_tensors[0].shape[1]}) : Tensor{};
    Tensor context_q_rope =
        context_use_dsa ? q_rope_tensors[0].GetView({dp_context_tokens, q_rope_tensors[0].shape[1]}) : Tensor{};
    Tensor context_indices_tensor =
        context_use_dsa ? indices_tensor.GetView({dp_context_tokens, indices_tensor.shape[1]}) : Tensor{};

    // Swap the usage of output_tensors and workspace_buffer for absorb tokens
    // to ensure the result of bmm can be placed in output_tensors
    auto& workspace_tensors = (context_use_dsa ? /*unused*/ hidden_buffer_tensors_0 : reduce_buffer_tensors);
    std::vector<Tensor> attn_output_tensors = {
        context_use_dsa ? reduce_buffer_tensors[0].GetView({dp_context_tokens, head_num_per_atp_ * kv_lora_rank_})
                        : hidden_buffer_tensors_0[0].GetView({dp_context_tokens, o_proj_k_dim_}, attn_output_offset)};

    // kv_buffer_tensors[0]/k_rope_buffer_tensors[0] were just projected over this whole call's
    // dp_total_tokens rows (prefill followed by decode, see dp_hidden_input above) -- under CP,
    // dp_context_tokens has already been shrunk to this rank's local zigzag row count (see
    // DeepSeekV3DecoderLayer::Forward), so restricting to the first dp_context_tokens rows here
    // selects exactly the prefill-shard's own latent, excluding decode's. FlashMlaAttention::Forward's
    // CpCommunicator::AllGatherKv call requires its local_kv argument's row count to match this step's
    // cp_max_rank_tokens contract exactly -- passing the unrestricted (decode-extended) tensor makes it
    // overshoot that and abort. Harmless when CP is inactive too: same base pointer at offset 0, and
    // the non-CP chunk loop indexes via its own pointer arithmetic, not this shape.
    Tensor context_kv_buffer = kv_buffer_tensors[0].GetView({dp_context_tokens, kv_buffer_tensors[0].shape[1]}, 0);
    Tensor context_k_rope_buffer = k_rope_view.GetView({dp_context_tokens, k_rope_view.shape[1]}, 0);

    STATUS_CHECK_RETURN(flash_mla_attention_layers_->Forward(
        forwarding_context.GetModelInput(), forwarding_context.GetAttentionForwardContext(),
        /*k_buffer*/ hidden_buffer_tensors_1, /*v_buffer*/ workspace_tensors, context_q_nope_rope, context_q_nope,
        context_q_rope, context_kv_buffer, context_k_rope_buffer, context_indices_tensor, attn_output_tensors,
        cp_communicator, cp_full_kv_buffer_tensors[0], cp_full_k_rope_buffer_tensors[0],
        cp_full_k_nope_buffer_tensors[0], cp_full_v_buffer_tensors[0]));
  }

  if (dp_decode_tokens > 0) {
    PROFILE_EVENT_SCOPE(PagedAttentionForward, "PagedAttentionForward", forwarding_context.GetCurrentRank());

    // Reshape `reduce_buffer_tensors` to avoid memory checker error in the following `GetView`.
    // NOTE: the rebase onto master dropped this line; without it reduce_buffer_tensors[0] keeps a
    // stale shape from the prefill/projection phase, and the GetView below over-reads it.
    reduce_buffer_tensors[0].shape = {dp_decode_tokens, head_num_per_atp_ * kv_lora_rank_};

    // Swap the usage of output_tensors and workspace_buffer for absorb tokens
    // to ensure the result of bmm can be placed in output_tensors
    Tensor attn_output_tensor =
        reduce_buffer_tensors[0].GetView({dp_decode_tokens, head_num_per_atp_ * kv_lora_rank_},
                                         (dp_absorb_tokens - dp_decode_tokens) * head_num_per_atp_ * kv_lora_rank_);

    // Process each page_meta sequentially
    // Page_inputs are ordered by token_num in descending order, align with the order of forward requests
    size_t skip_tokens = dp_context_tokens;
    for (auto& page_meta : forwarding_context.GetModelInput()->page_metas) {
      const size_t current_tokens = page_meta->total_dp_input_ids_len;

      // Offset tensors by `skip_tokens` or `skip_tokens - dp_context_tokens`
      Tensor current_q_nope_tensor = q_nope_tensors[0].GetView(
          {current_tokens, q_nope_tensors[0].shape[1]},
          (context_use_dsa ? skip_tokens : skip_tokens - dp_context_tokens) * q_nope_tensors[0].shape[1]);
#ifdef ENABLE_KUNLUN
      // Kunlun: q was NOT split (both fast and non-fast go through the stride w_uk_t bmm). Carry the
      // RAW q (bf16, un-split, un-roped) that the bmm left in q_nope_rope_buffer. paged_mla_attention
      // maps this argument to inputs.q_pe, which PagedMlaAttentionLayer reads as RoPE v2's query_in.
      // Row = head_num_per_atp_ * (qk_nope+qk_rope); decode-only, so the absorb region starts at
      // dp_context_tokens*row and offset skip_tokens*row is exact. current_q_nope_tensor already views
      // the full [nope|rope] q row (nope written by the bmm; rope tail filled by copy2d or RoPE v2).
      const size_t raw_q_row = head_num_per_atp_ * (qk_nope_head_dim_ + qk_rope_head_dim_);
      Tensor current_q_rope_tensor =
          q_nope_rope_buffer_tensors[0].GetView({current_tokens, raw_q_row}, skip_tokens * raw_q_row);
#else
      Tensor current_q_rope_tensor = q_rope_tensors[0].GetView(
          {current_tokens, q_rope_tensors[0].shape[1]},
          (context_use_dsa ? skip_tokens : skip_tokens - dp_context_tokens) * q_rope_tensors[0].shape[1]);
#endif
      Tensor current_kv_buffer_tensor = kv_buffer_tensors[0].GetView({current_tokens, kv_buffer_tensors[0].shape[1]},
                                                                     skip_tokens * kv_buffer_tensors[0].shape[1]);
      Tensor current_k_rope_buffer_tensor =
          k_rope_view.GetView({current_tokens, k_rope_view.shape[1]}, skip_tokens * k_rope_view.shape[1]);
      // The physical-slot indices this rank computed (indices_tensor) are what
      // PagedSparseMlaAttentionLayer reads directly.
      Tensor current_indices_tensor =
          use_dsa_ ? indices_tensor.GetView({current_tokens, indices_tensor.shape[1]},
                                            skip_tokens * indices_tensor.shape[1])
                   : Tensor{};
      std::vector<Tensor> current_output_tensors = {
          attn_output_tensor.GetView({current_tokens, attn_output_tensor.shape[1]},
                                     (skip_tokens - dp_context_tokens) * attn_output_tensor.shape[1])};

      STATUS_CHECK_RETURN(paged_mla_attention_layers_->Forward(
          forwarding_context.GetModelInput(), *page_meta, forwarding_context.GetAttentionForwardContext(),
          hidden_buffer_tensors_1, current_q_nope_tensor, current_q_rope_tensor, current_kv_buffer_tensor,
          current_k_rope_buffer_tensor, current_indices_tensor, current_output_tensors));

      skip_tokens += current_tokens;
    }
  }

  if (dp_absorb_tokens > 0) {
    reduce_buffer_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_, kv_lora_rank_};
    std::vector<Tensor> absorb_attn_output_tensors = {hidden_buffer_tensors_0[0].GetView(
        {dp_absorb_tokens, o_proj_k_dim_}, (dp_total_tokens - dp_absorb_tokens) * o_proj_k_dim_ + attn_output_offset)};
#ifdef ENABLE_KUNLUN
    DataType reduce_buffer_pre_w_uv_dtype = TYPE_INVALID;  // saved dtype for marker reset after w_uv
    if (enable_fast_xbfp16_attn_) {
      // Fast-bf16 path: the paged decode attention wrote its output into reduce_buffer as xbf16
      // (marked TYPE_FP16). The w_uv bmm reads it as xbf16 and emits bf16 → mixed (xbf16→bf16) path.
      // Record the original dtype so we can reset the marker right after w_uv — reduce_buffer_tensors[0]
      // is a shared scratch that downstream (o_proj via ExtractSubMatrix) will rewrite as bf16; a leaked
      // TYPE_FP16 marker would make an INT8 o_proj hit BatchedMatMulLayer's (TYPE_FP16, TYPE_BF16)
      // whitelist and dispatch XpuBatchedMatMulInt8Mixed<xbfloat16_t, T>, silently misreading bf16 as xbf16.
      // Convention: Kunlun fast-bf16 path uses TYPE_FP16 to tag xbf16 data (same 2-byte width as fp16);
      // see batched_matmul_layer.cpp ForwardT for the centralized description. Callers MUST reset dtype
      // after consuming the marker.
      reduce_buffer_pre_w_uv_dtype = reduce_buffer_tensors[0].dtype;  // save original (bf16)
      reduce_buffer_tensors[0].dtype = TYPE_FP16;                     // mark xbf16
      absorb_attn_output_tensors[0].dtype = TYPE_BF16;
    }
#endif
    STATUS_CHECK_RETURN(attn_w_uv_bmm_->Forward(reduce_buffer_tensors[0], absorb_attn_output_tensors[0]));
#ifdef ENABLE_KUNLUN
    // Reset the xbf16 marker right after w_uv consumes it. reduce_buffer_tensors[0] is reused as the
    // o_proj input (rewritten as bf16 by ExtractSubMatrix below); leaving TYPE_FP16 would leak the marker.
    if (enable_fast_xbfp16_attn_) {
      reduce_buffer_tensors[0].dtype = reduce_buffer_pre_w_uv_dtype;
    }
#endif
  }

  if (use_output_gate_ && dp_total_tokens > 0) {
    PROFILE_EVENT_SCOPE(attn_output_gate, "attn_output_gate", rank);
    Tensor attn_output = hidden_buffer_tensors_0[0].GetView({dp_total_tokens, o_proj_k_dim_}, attn_output_offset);
    STATUS_CHECK_RETURN(mla_output_gate_->Forward(&attn_output, &g_buffer_tensors[0], /*output=*/&attn_output));
  }

  if (o_proj_out_of_dp_) {
    const size_t o_proj_k_dim_per_tp = o_proj_k_dim_ / tensor_parallel_size_;
    PROFILE_EVENT_SCOPE(o_proj, fmt::format("o_proj_ouf_of_dp_m_{}_n_{}", total_tokens, o_proj_k_dim_per_tp), rank);
    hidden_buffer_tensors_0[0].shape = {total_tokens, o_proj_k_dim_};
    if (dp_token_offset > 0) {
      // `[0, dp_token_offset)`
      MemsetAsync(hidden_buffer_tensors_0[0].GetPtr<void>(), 0,
                  dp_token_offset * o_proj_k_dim_ * hidden_buffer_tensors_0[0].GetDTypeSize(),
                  forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    }
    if (dp_token_offset + dp_total_tokens < total_tokens) {
      // `[dp_token_offset + dp_total_tokens, total_tokens)`
      MemsetAsync(hidden_buffer_tensors_0[0].GetPtr<uint8_t>() +
                      (dp_token_offset + dp_total_tokens) * o_proj_k_dim_ * hidden_buffer_tensors_0[0].GetDTypeSize(),
                  0,
                  (total_tokens - dp_token_offset - dp_total_tokens) * o_proj_k_dim_ *
                      hidden_buffer_tensors_0[0].GetDTypeSize(),
                  forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    }
    tp_comm->AllReduce(hidden_buffer_tensors_0, hidden_buffer_tensors_1, is_multi_token_forward, forwarding_context);

    mem_adjuster_->ExtractSubMatrix(hidden_buffer_tensors_1[0], reduce_buffer_tensors[0],
                                    o_proj_k_dim_per_tp * dp_group_id, o_proj_k_dim_per_tp);

    attn_o_proj_->Forward(reduce_buffer_tensors[0], hidden_buffer_tensors_0[0]);
  } else if (dp_total_tokens > 0) {
    PROFILE_EVENT_SCOPE(o_proj, fmt::format("o_proj_m_{}_n_{}", dp_total_tokens, o_proj_k_dim_), rank);
    if (forwarding_context.GetModelCommunicator()) {
      std::swap(hidden_buffer_tensors_1, reduce_buffer_tensors);
    }
    Tensor o_input = hidden_buffer_tensors_0[0].GetView({dp_total_tokens, o_proj_k_dim_});
    // Only output tokens assigned to the current dp group
    std::vector<Tensor> o_outputs = {
        hidden_buffer_tensors_1[0].GetView({dp_total_tokens, hidden_units}, dp_token_offset * hidden_units)};
    attn_o_proj_->Forward(o_input, o_outputs);
    if (forwarding_context.GetModelCommunicator()) {
      std::swap(hidden_buffer_tensors_1, reduce_buffer_tensors);
    }
  }

  // swap back
  if (forwarding_context.GetModelCommunicator() && o_proj_out_of_dp_) {
    std::swap(hidden_buffer_tensors_0, reduce_buffer_tensors);
  }
  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);

  if (forwarding_context.GetModelCommunicator()) {
    if (!o_proj_out_of_dp_) {
      // The output is now in the `reduce_buffer_tensors[0]` for the following allreduce
      // We should set the output of tokens not assigned to the current dp group to zero
      if (dp_token_offset > 0) {
        // `[0, dp_token_offset)`
        MemsetAsync(reduce_buffer_tensors[0].GetPtr<void>(), 0, dp_token_offset * hidden_units_bytes,
                    forwarding_context.GetContext()->device->GetPrimaryComputeStream());
      }
      if (dp_token_offset + dp_total_tokens < total_tokens) {
        // `[dp_token_offset + dp_total_tokens, total_tokens)`
        MemsetAsync(
            reduce_buffer_tensors[0].GetPtr<uint8_t>() + (dp_token_offset + dp_total_tokens) * hidden_units_bytes, 0,
            (total_tokens - dp_token_offset - dp_total_tokens) * hidden_units_bytes,
            forwarding_context.GetContext()->device->GetPrimaryComputeStream());
      }
    }
    // correctly set the output shape
    reduce_buffer_tensors[0].shape = {total_tokens, hidden_units};
  } else {
    // The output is now in the `hidden_buffer_tensors_0[0]`
    // We should correctly set the output shape
    hidden_buffer_tensors_0[0].shape = {total_tokens, hidden_units};
  }

#ifdef ENABLE_CUDA
  set_torch_stream_layers_->Clear();
#endif

  return Status();
}

}  // namespace ksana_llm
