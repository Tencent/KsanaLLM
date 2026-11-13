/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/qsa_attention.h"

#ifdef ENABLE_CUDA
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_ple/ple_kernels.h"
#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_qsa/qsa_indexer.h"
#include "device/device_utils.h"
#include "fmt/core.h"
#include "kernels/nvidia/qsa_aux_kernels.h"
#include "kernels/nvidia/qsa_kernel_wrapper.h"
#include "kernels/nvidia/triton_qsa_wrapper.h"
#include "models/base/model_input.h"
#include "runtime/forward_request.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

// Indexer geometry fixed by the checkpoint's config. The QsaConfig that reaches
// the module carries the same values; the module cross-checks rather than
// trusting one source.
constexpr size_t kQsaQHeadsPadded = 8;     // >= indexer_n_heads; the padding heads are zeroed
constexpr size_t kQsaBlockTopk = 512;      // compressed blocks kept per row
constexpr size_t kQsaTokenTopk = 2048;     // logical token positions a block row expands to
constexpr size_t kQsaFinalTopk = 2051;     // token_topk + ratio - 1 (the causal tail)
constexpr size_t kQsaMqaRowsPerCta = 16;   // TileLang block_q = 128 / heads = 16
constexpr int32_t kQsaCompPageOffset = 1;  // compressed-K pool page 0 is reserved

// sglang bounds the [query_rows, compressed_keys] fp32 prefill logits tile with
// a 128 MiB budget and tiles the rows over it (qsa_indexer.py,
// _QSA_PREFILL_LOGITS_BUDGET_BYTES). Top-k is row independent, so the tiling
// changes the workspace size only.
constexpr size_t kQsaLogitsBudgetBytes = 128ull * 1024ull * 1024ull;

size_t RoundUp(size_t value, size_t multiple) {
  return multiple == 0 ? value : (value + multiple - 1) / multiple * multiple;
}

// Takes a BufferManager tensor once and releases the in-use flag: the QSA pools
// belong to this subsystem for the model's lifetime, so callers never go
// through CREATE_BUFFER_SCOPE. BufferManager keeps the allocation alive.
Tensor CreateBuffer(BufferManager* buffer_mgr, const std::string& name, const std::vector<size_t>& shape,
                    DataType dtype, MemoryLocation location = MemoryLocation::LOCATION_DEVICE) {
  TensorBuffer* buffer = buffer_mgr->CreateBufferTensor(name, shape, dtype, location);
  KLLM_CHECK_WITH_INFO(buffer != nullptr, fmt::format("QSA: failed to create buffer {}", name));
  std::vector<Tensor>& tensors = buffer->GetTensors();
  const Tensor tensor = tensors[0];
  buffer->FreeTensors();
  return tensor;
}

}  // namespace

QsaPackedKv::~QsaPackedKv() {
  if (k != nullptr) {
    cudaFree(k);
  }
  if (v != nullptr) {
    cudaFree(v);
  }
}

void QsaPackedKv::Ensure(size_t need, size_t row_bytes, bool with_v) {
  const size_t want_rows = std::max<size_t>(need, 1);
  // Grow-only pool. Both axes can grow between forwards: the extend gather
  // raises the row count with the prompt length, and the prefill logits tile's
  // width follows the compressed-key count, so compare the row width too.
  // V must be reallocated with K: the pool was first sized for the shortest
  // forward, and leaving V behind makes QsaGatherContextKv write -- and the
  // sparse kernel read -- past the end of a stale allocation.
  if (want_rows > rows || row_bytes > row_bytes_) {
    if (k != nullptr) {
      cudaFree(k);
      k = nullptr;
    }
    if (v != nullptr) {
      cudaFree(v);
      v = nullptr;
    }
    KLLM_CHECK_WITH_INFO(cudaMalloc(&k, want_rows * row_bytes) == cudaSuccess,
                         "QSA: packed K buffer allocation failed");
    rows = want_rows;
    row_bytes_ = row_bytes;
  }
  if (with_v && v == nullptr) {
    KLLM_CHECK_WITH_INFO(cudaMalloc(&v, rows * row_bytes_) == cudaSuccess,
                         "QSA: packed V buffer allocation failed");
  }
}

Status Qwen4ExpQsaAttention::CreateBuffers(BufferManager* buffer_mgr, const LayerCreationContext& creation_context,
                                           const RuntimeConfig& runtime_config,
                                           const AttentionCreationConfig& attn_config, const QsaConfig& qsa_config,
                                           size_t num_fa_layers, size_t num_blocks, size_t max_blocks_per_req,
                                           QsaBuffers& buffers) {
  const BaseModelConfig* base_cfg = attn_config.layer_info.base_cfg;
  const size_t max_tokens = std::max<size_t>(runtime_config.max_step_token_num, 1);
  const size_t max_reqs = std::max<size_t>(runtime_config.max_batch_size, 1);
  const size_t block_token_num = std::max<size_t>(runtime_config.attn_backend_config.block_token_num, 1);
  const size_t ratio = std::max<size_t>(qsa_config.indexer_compress_ratio, 1);
  const size_t index_head_dim = qsa_config.indexer_head_dim;
  const size_t index_n_heads = qsa_config.indexer_n_heads;
  const size_t index_kv_heads = qsa_config.indexer_kv_heads;

  KLLM_CHECK_WITH_INFO(block_token_num % ratio == 0,
                       fmt::format("QSA: block_token_num {} must be a multiple of compress_ratio {}", block_token_num,
                                   ratio));
  KLLM_CHECK_WITH_INFO(index_n_heads <= kQsaQHeadsPadded,
                       fmt::format("QSA: indexer_n_heads {} exceeds the padded q head count {}", index_n_heads,
                                   kQsaQHeadsPadded));

  const size_t comp_page = block_token_num / ratio;
  const size_t num_fa = std::max<size_t>(num_fa_layers, 1);
  // +1 page: page 0 is the inert sink that an absent (block_id < 0) entry maps
  // onto, so the paged indexer MQA never indexes outside the pool.
  const size_t compressed_slots = (num_blocks + 1) * comp_page;
  // The raw-K ring is indexed by the scheduler's compressor slot, which is
  // 1-based ([1, slot_pool_capacity]; slot 0 is the pool's NULL sentinel).
  const size_t slot_pool_capacity =
      max_reqs * std::max<size_t>(runtime_config.max_pp_batch_num, 1);
  const size_t ring_slots = ratio * (slot_pool_capacity + 1);

  const DataType dtype = runtime_config.inter_data_type;
  KLLM_CHECK_WITH_INFO(dtype == TYPE_BF16, "QSA requires a bf16 activation dtype");

  buffers.num_fa_layers = num_fa;
  buffers.max_tokens = max_tokens;
  buffers.max_reqs = max_reqs;
  buffers.max_blocks_per_req = max_blocks_per_req;
  buffers.block_token_num = block_token_num;
  buffers.num_blocks = num_blocks;
  buffers.comp_page = comp_page;
  buffers.ring_slots = ring_slots;
  buffers.compressed_slots = compressed_slots;
  buffers.mqa_cols = RoundUp(max_blocks_per_req * comp_page, 64);
  // Worst case: every request completes a group this forward.
  buffers.max_groups = max_reqs * (max_tokens / ratio + 1);

  buffers.k_state_ring =
      CreateBuffer(buffer_mgr, "qsa_k_state_ring", {num_fa, ring_slots + max_tokens, index_head_dim}, dtype);
  buffers.compressed_k =
      CreateBuffer(buffer_mgr, "qsa_compressed_k", {num_fa, compressed_slots, index_head_dim}, dtype);
  buffers.rope_position_ring =
      CreateBuffer(buffer_mgr, "qsa_rope_position_ring", {ring_slots + max_tokens, 3}, TYPE_INT64);

  // fp32 cos/sin cache for the indexer (qsa_indexer.h: the row is
  // [cos(half), sin(half)] of width rotary_dim). The model's own RoPE cache is
  // bf16 and model-owned, so QSA keeps a private fp32 one rather than
  // re-deriving it per layer per forward.
  const uint32_t rotary_dim = base_cfg->rotary_embedding;
  const int max_position_embeddings = base_cfg->max_position_embeddings;
  KLLM_CHECK_WITH_INFO(rotary_dim > 0 && rotary_dim <= index_head_dim && rotary_dim % 2 == 0,
                       fmt::format("QSA: rotary_dim {} must be even and <= index_head_dim {}", rotary_dim,
                                   index_head_dim));
  buffers.indexer_cos_sin = CreateBuffer(buffer_mgr, "qsa_indexer_cos_sin",
                                         {static_cast<size_t>(max_position_embeddings), rotary_dim}, TYPE_FP32);
  // All-zero axis map: the three MRoPE axes carry the same coordinate for
  // text-only input, so every pair index may read axis 0.
  buffers.axis_map = CreateBuffer(buffer_mgr, "qsa_axis_map", {rotary_dim / 2}, TYPE_INT32);
  {
    Stream& stream = creation_context.context->device->GetPrimaryComputeStream();
    std::vector<float> host_cos_sin(buffers.indexer_cos_sin.GetElementNumber(), 0.0f);
    const size_t half = rotary_dim / 2;
    for (int pos = 0; pos < max_position_embeddings; ++pos) {
      for (size_t i = 0; i < half; ++i) {
        const float inv_freq =
            1.0f / std::pow(base_cfg->rope_theta, static_cast<float>(2 * i) / static_cast<float>(rotary_dim));
        const float angle = static_cast<float>(pos) * inv_freq;
        host_cos_sin[static_cast<size_t>(pos) * rotary_dim + i] = std::cos(angle);
        host_cos_sin[static_cast<size_t>(pos) * rotary_dim + half + i] = std::sin(angle);
      }
    }
    MemcpyAsync(buffers.indexer_cos_sin.GetPtr<void>(), host_cos_sin.data(), host_cos_sin.size() * sizeof(float),
                MEMCPY_HOST_TO_DEVICE, stream);
    std::vector<int32_t> host_axis(rotary_dim / 2, 0);
    MemcpyAsync(buffers.axis_map.GetPtr<void>(), host_axis.data(), host_axis.size() * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, stream);
    StreamSynchronize(stream);
  }

  const size_t num_heads = attn_config.layer_info.head_num_per_tp;
  const size_t num_kv_heads = attn_config.layer_info.num_kv_heads_per_tp;
  const size_t head_dim = base_cfg->size_per_head;
  buffers.index_qk =
      CreateBuffer(buffer_mgr, "qsa_index_qk", {max_tokens, (index_n_heads + index_kv_heads) * index_head_dim}, dtype);
  buffers.q_indexer =
      CreateBuffer(buffer_mgr, "qsa_q_indexer", {max_tokens, kQsaQHeadsPadded, index_head_dim}, dtype);
  buffers.mqa_logits = CreateBuffer(buffer_mgr, "qsa_mqa_logits", {max_reqs, buffers.mqa_cols}, TYPE_FP32);
  buffers.block_indices = CreateBuffer(buffer_mgr, "qsa_block_indices", {max_tokens, kQsaBlockTopk}, TYPE_INT32);
  // topk_v2 plan scratch: GlobalMetadata plus one PlanItem per row, i.e.
  // (rows + 1) * 2 int32 for the largest row count a single call can see.
  buffers.topk_meta = CreateBuffer(buffer_mgr, "qsa_topk_meta", {(max_tokens + 1) * 2}, TYPE_INT32);
  buffers.topk_indices = CreateBuffer(buffer_mgr, "qsa_topk_indices", {max_tokens, kQsaFinalTopk}, TYPE_INT32);
  buffers.q_rows = CreateBuffer(buffer_mgr, "qsa_q_rows", {max_tokens, num_heads, head_dim}, dtype);
  buffers.k_rows = CreateBuffer(buffer_mgr, "qsa_k_rows", {max_tokens, num_kv_heads, head_dim}, dtype);
  buffers.v_rows = CreateBuffer(buffer_mgr, "qsa_v_rows", {max_tokens, num_kv_heads, head_dim}, dtype);
  buffers.attn_out = CreateBuffer(buffer_mgr, "qsa_attn_out", {max_tokens, num_heads, head_dim}, dtype);

  // Block-arena stride of one KV block in K/V token rows. Store, extend gather
  // and the decode packing all address the cache as `slot * row_bytes` from
  // this layer's plane base, while blocks are laid out block_size bytes apart.
  // Encoding block_id * block_token_num therefore made the V plane of block b
  // overwrite the K plane of block b + 1 (and a request's blocks overlap
  // another request's), which races whenever a chunk spans >= 2 blocks.
  const size_t kv_row_bytes = num_kv_heads * head_dim * buffers.k_rows.GetDTypeSize();
  const size_t kv_block_size = runtime_config.attn_backend_config.block_size;
  KLLM_CHECK_WITH_INFO(
      kv_block_size > 0 && kv_block_size % kv_row_bytes == 0,
      fmt::format("QSA: kv block_size {} is not a positive multiple of the K/V row bytes {}", kv_block_size,
                  kv_row_bytes));
  buffers.kv_block_stride_rows = kv_block_size / kv_row_bytes;
  KLLM_CHECK_WITH_INFO(buffers.kv_block_stride_rows % block_token_num == 0,
                       fmt::format("QSA: block stride {} rows is not a multiple of block_token_num {}",
                                   buffers.kv_block_stride_rows, block_token_num));
  buffers.block_table = CreateBuffer(buffer_mgr, "qsa_block_table", {max_reqs, max_blocks_per_req}, TYPE_INT32);
  // One page-table row per paged (decode) token row; the flash path uses the
  // per-request table instead.
  buffers.block_rows = CreateBuffer(buffer_mgr, "qsa_block_rows", {max_reqs, max_blocks_per_req}, TYPE_INT32);
  buffers.cu_q_arange = CreateBuffer(buffer_mgr, "qsa_cu_q_arange", {max_reqs + 1}, TYPE_INT32);

  auto& meta32 = buffers.meta32;
  size_t off32 = 0;
  auto alloc32 = [&off32](size_t count) {
    const size_t at = off32;
    off32 += count;
    return at;
  };
  meta32.req_of_row = alloc32(max_tokens);
  meta32.query_positions = alloc32(max_tokens);
  meta32.row_seq_len = alloc32(max_tokens);
  meta32.kv_slots = alloc32(max_tokens);
  meta32.mqa_starts = alloc32(max_tokens);
  meta32.mqa_ends = alloc32(max_tokens);
  meta32.req_starts = alloc32(max_reqs + 1);
  meta32.req_prefix_len = alloc32(max_reqs);
  meta32.req_seq_len = alloc32(max_reqs);
  meta32.req_indices = alloc32(max_reqs);
  meta32.tail_src = alloc32(max_reqs * ratio);
  meta32.tail_dst = alloc32(max_reqs * ratio);
  meta32.tail_count = alloc32(max_reqs);
  meta32.req_group_start = alloc32(max_reqs + 1);
  meta32.req_cu_c = alloc32(max_reqs + 1);
  meta32.req_cu_k = alloc32(max_reqs + 1);
  meta32.req_cu_q = alloc32(max_reqs + 1);
  meta32.group_locs = alloc32(buffers.max_groups * ratio);
  meta32.write_locs = alloc32(buffers.max_groups);
  meta32.valid_counts = alloc32(max_reqs);
  meta32.cu_k = alloc32(max_reqs + 1);
  meta32.total = off32;
  buffers.meta_i32 = CreateBuffer(buffer_mgr, "qsa_meta_i32", {meta32.total}, TYPE_INT32);

  auto& meta64 = buffers.meta64;
  size_t off64 = 0;
  auto alloc64 = [&off64](size_t count) {
    const size_t at = off64;
    off64 += count;
    return at;
  };
  meta64.cache_loc = alloc64(max_tokens);
  meta64.query_positions = alloc64(max_tokens);
  meta64.total = off64;
  buffers.meta_i64 = CreateBuffer(buffer_mgr, "qsa_meta_i64", {meta64.total}, TYPE_INT64);

  buffers.host_i32.assign(meta32.total, 0);
  buffers.host_i64.assign(meta64.total, 0);
  buffers.forward_epoch = 0;
  buffers.built_epoch = 0;

  KLLM_LOG_INFO << fmt::format(
      "QSA buffers: fa_layers={} max_tokens={} max_reqs={} max_blocks_per_req={} block_token_num={} num_blocks={} "
      "ratio={} ring_slots={} compressed_slots={} mqa_cols={}",
      num_fa, max_tokens, max_reqs, max_blocks_per_req, block_token_num, num_blocks, ratio, ring_slots,
      compressed_slots, buffers.mqa_cols);
  return Status();
}

Qwen4ExpQsaAttention::Qwen4ExpQsaAttention(int layer_idx, int local_layer_idx, bool is_neox,
                                           const QsaConfig& qsa_config, LayerCreationContext& creation_context,
                                           ModelCreationConfig& model_creation_config, QsaBuffers& buffers)
    : layer_idx_(layer_idx), local_layer_idx_(local_layer_idx), is_neox_(is_neox), buffers_(buffers) {
  node_layer_idx_ = layer_idx - creation_context.pipeline_config.lower_layer_idx;
  const BaseModelConfig* base_cfg = creation_context.base_cfg;
  const RuntimeConfig& runtime_config = creation_context.runtime_config;
  const LinearComputeBackend& quant_backend = model_creation_config.attn_config.layer_info.quant_backend;
  rank_ = creation_context.rank;

  num_heads_ = model_creation_config.attn_config.layer_info.head_num_per_tp;
  num_kv_heads_ = model_creation_config.attn_config.layer_info.num_kv_heads_per_tp;
  head_dim_ = base_cfg->size_per_head;
  rotary_dim_ = base_cfg->rotary_embedding;
  eps_ = static_cast<float>(base_cfg->layernorm_eps);
  softmax_scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));

  ratio_ = qsa_config.indexer_compress_ratio;
  // Flat kv block ids come from ExecutorInferRequest::AppendFlatKVCacheBlkIds, which scales the raw
  // block id by the number of layers that actually own a kv block. For a hybrid GDN model only the
  // full-attention layers own one, so mirror that selection here instead of using num_layer.
  const AttnBackendConfig& attn_cfg = runtime_config.attn_backend_config;
  size_t layer_num_per_block = static_cast<size_t>(base_cfg->num_layer);
  if (base_cfg->mla != nullptr && base_cfg->dsa == nullptr) {
    if (attn_cfg.layer_num_per_block > 0) layer_num_per_block = attn_cfg.layer_num_per_block;
  } else if (attn_cfg.full_attention_layer_num > 0) {
    layer_num_per_block = attn_cfg.full_attention_layer_num;
  }
  buffers_.kv_flat_divisor =
      base_cfg->dsa != nullptr ? 1 : (base_cfg->mla != nullptr ? layer_num_per_block : layer_num_per_block * 2);
  index_head_dim_ = qsa_config.indexer_head_dim;
  index_n_heads_ = qsa_config.indexer_n_heads;
  index_kv_heads_ = qsa_config.indexer_kv_heads;
  q_heads_padded_ = kQsaQHeadsPadded;
  block_topk_ = kQsaBlockTopk;
  final_topk_ = kQsaFinalTopk;
  KLLM_CHECK_WITH_INFO(static_cast<size_t>(ratio_) * buffers_.comp_page == buffers_.block_token_num,
                       fmt::format("QSA: compress_ratio {} disagrees with the allocated comp_page {} / "
                                   "block_token_num {}",
                                   ratio_, buffers_.comp_page, buffers_.block_token_num));
  // The generated kernels bake the expand width; token_topk + ratio - 1 must
  // land on it exactly.
  KLLM_CHECK_WITH_INFO(kQsaTokenTopk + static_cast<size_t>(ratio_) - 1 == final_topk_,
                       fmt::format("QSA: token_topk {} + ratio {} - 1 != the baked expand width {}", kQsaTokenTopk,
                                   ratio_, final_topk_));

  const std::string attn_prefix = fmt::format("model.layers.{}.self_attn", layer_idx);

  // The weight loader de-interleaves the checkpoint's fused q_proj (per head:
  // query interleaved with the gate half) into these tensors, so the module
  // binds ordinary GEMMs (see qwen3_5_weight_loader.cpp PostProcessFaLayer).
  q_proj_ = std::make_shared<Linear>(attn_prefix + ".q_proj.weight", creation_context, quant_backend);
  attn_gate_proj_ = std::make_shared<Linear>(attn_prefix + ".attn_gate.weight", creation_context, quant_backend);
  k_proj_ = std::make_shared<Linear>(attn_prefix + ".k_proj.weight", creation_context, quant_backend);
  v_proj_ = std::make_shared<Linear>(attn_prefix + ".v_proj.weight", creation_context, quant_backend);
  o_proj_ = std::make_shared<Linear>(attn_prefix + ".o_proj.weight", creation_context, quant_backend);
  index_qk_proj_ =
      std::make_shared<Linear>(attn_prefix + ".indexer.index_qk_proj.weight", creation_context, quant_backend);

  // GemmaRMSNorm (1 + w) for both the indexer q/k and the attention q/k, applied
  // to the raw checkpoint weight: sglang's QSA path normalises with
  // GemmaRMSNorm, while InvokeFusedQKVRmsNorm is plain and the loader does not
  // pre-increment.
  q_norm_w_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".q_norm.weight");
  k_norm_w_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".k_norm.weight");
  q_layernorm_w_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".indexer.q_layernorm.weight");
  k_layernorm_w_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".indexer.k_layernorm.weight");

  // attn_output_gate is fixed to sigmoid for Qwen4-Exp. The raw pre-activation
  // gate lands in a private buffer: the shared workspace is scribbled on by the
  // q/k/v GEMMs' cuBLAS scratch.
  attn_gate_buffer_ = Tensor(MemoryLocation::LOCATION_DEVICE, creation_context.input_type,
                             {buffers_.max_tokens, static_cast<size_t>(num_heads_) * head_dim_},
                             "qwen4_exp_qsa_attn_gate");
  output_gate_ = std::make_unique<MlaOutputGateLayer>();
  STATUS_CHECK_FAILURE(output_gate_->Init({}, runtime_config, creation_context.context, rank_));

  Stream& stream = creation_context.context->device->GetPrimaryComputeStream();
  void* cos_sin_cache_ptr =
      std::any_cast<void*>(model_creation_config.attn_config.layer_info.cos_sin_cache_ptr);
  KLLM_CHECK_WITH_INFO(cos_sin_cache_ptr != nullptr, "QSA: the model's RoPE cos/sin cache is not available");
  rotary_embedding_cuda_.emplace();
  rotary_embedding_cuda_->SetConfig<__nv_bfloat16>(
      cos_sin_cache_ptr, static_cast<int>(rotary_dim_), static_cast<int>(base_cfg->max_position_embeddings),
      base_cfg->rope_theta, static_cast<int>(head_dim_), static_cast<int>(head_dim_), static_cast<int>(num_heads_),
      static_cast<int>(num_kv_heads_), static_cast<int>(num_heads_ * head_dim_), is_neox_, stream.Get());

  // RotaryEmbeddingCuda dereferences mask[token_idx] unconditionally, so an
  // all-ones mask is the only way to say "no mask".
  rope_mask_ones_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {buffers_.max_tokens}, "qsa_rope_mask");
  {
    std::vector<int64_t> ones(buffers_.max_tokens, 1);
    MemcpyAsync(rope_mask_ones_.GetPtr<void>(), ones.data(), ones.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                stream);
  }

  // This layer's slice of the shared pools.
  const size_t ring_rows = buffers_.ring_slots + buffers_.max_tokens;
  const size_t k_row_bytes = static_cast<size_t>(index_head_dim_) * buffers_.k_state_ring.GetDTypeSize();
  k_state_ring_base_ =
      static_cast<char*>(buffers_.k_state_ring.GetPtr<void>()) + static_cast<size_t>(local_layer_idx_) * ring_rows *
                                                                  k_row_bytes;
  compressed_k_base_ = static_cast<char*>(buffers_.compressed_k.GetPtr<void>()) +
                       static_cast<size_t>(local_layer_idx_) * buffers_.compressed_slots * k_row_bytes;
  rope_position_ring_base_ = reinterpret_cast<int64_t*>(buffers_.rope_position_ring.GetPtr<void>());
  StreamSynchronize(stream);
}

Status Qwen4ExpQsaAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                     std::vector<Tensor>& reduce_buffer_tensors, const bool is_multi_token_forward,
                                     ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                     Qwen35FlashAttentionMeta& flash) {
  ModelInput* model_input = forwarding_context.GetModelInput().get();
  const size_t rows = model_input->input_ids.shape[0];
  const size_t pre_tok = static_cast<size_t>(flash.prefill_token_count);
  const size_t decode_reqs = static_cast<size_t>(shared.decode_request_count);
  // Sparse/speculative decode puts more than one token on a decode request,
  // which the ring and the group plan do not model (see BuildMeta).
  KLLM_CHECK_WITH_INFO(rows == pre_tok + decode_reqs,
                       fmt::format("QSA forward expects one token per decode request: rows={} prefill_tokens={} "
                                   "decode_requests={} (speculative decode is not supported)",
                                   rows, pre_tok, decode_reqs));
  rows_ = rows;
  pre_tok_ = pre_tok;
  if (rows == 0) {
    return Status();
  }

  Stream& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
  const cudaStream_t stream_raw = stream.Get();

  if (buffers_.built_epoch != buffers_.forward_epoch) {
    STATUS_CHECK_RETURN(BuildMeta(forwarding_context, shared, flash, rows, pre_tok));
    buffers_.built_epoch = buffers_.forward_epoch;
    aux_epoch_ = buffers_.forward_epoch;
  }

  // This layer's K/V cache in the block arena. The shared host tensor holds
  // [0] = block count, then K/V per node-local layer (layer-major over ALL
  // layers, GDN slots included) -- hence node_layer_idx_, not the FA-dense
  // local_layer_idx_ that addresses the per-layer pools.
  void** layer_kv_cache_ptr = reinterpret_cast<void**>(shared.layer_kv_cache_ptr.GetPtr<int64_t>() + 1);
  void* k_cache = layer_kv_cache_ptr[static_cast<size_t>(node_layer_idx_) * 2];
  void* v_cache = layer_kv_cache_ptr[static_cast<size_t>(node_layer_idx_) * 2 + 1];
  KLLM_CHECK_WITH_INFO(k_cache != nullptr && v_cache != nullptr,
                       fmt::format("QSA: layer {} K/V cache is not registered", node_layer_idx_));

  const size_t hidden_units = model_input->input_ids.shape[1];
  const Tensor& hidden = hidden_buffer_tensors_0[0];
  const Tensor x = hidden.shape[0] == rows ? hidden : hidden.GetView({rows, hidden_units}, 0);

  STATUS_CHECK_RETURN(ForwardIndexer(x, stream_raw));
  STATUS_CHECK_RETURN(ForwardAttention(x, k_cache, v_cache, stream_raw));

  Tensor gated = buffers_.attn_out.GetView({rows, static_cast<size_t>(num_heads_), head_dim_}, 0);
  // MatMulLayer 用 input.shape[1] 作为 k 维，必须喂 [rows, heads*head_dim] 的
  // 2D 视图；3D 的 [rows, heads, head_dim] 会让 GEMM 以 heads 为 k 导致结果全错。
  Tensor gated_2d = buffers_.attn_out.GetView({rows, static_cast<size_t>(num_heads_) * head_dim_}, 0);
  if (forwarding_context.GetModelCommunicator()) {
    STATUS_CHECK_RETURN(o_proj_->Forward(gated_2d, reduce_buffer_tensors[0]));
  } else {
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
    STATUS_CHECK_RETURN(o_proj_->Forward(gated_2d, hidden_buffer_tensors_1[0]));
    std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  }
  return Status();
}


Status Qwen4ExpQsaAttention::BuildMeta(ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                       Qwen35FlashAttentionMeta& flash, size_t rows, size_t pre_tok) {
  ModelInput* model_input = forwarding_context.GetModelInput().get();
  QsaBuffers::Meta32& m32 = buffers_.meta32;
  QsaBuffers::Meta64& m64 = buffers_.meta64;
  std::vector<int32_t>& h32 = buffers_.host_i32;
  std::vector<int64_t>& h64 = buffers_.host_i64;
  Stream& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
  const cudaStream_t stream_raw = stream.Get();
  const size_t ratio = ratio_;
  const size_t block_token_num = buffers_.block_token_num;

  // Request order is [prefill | decode]: the row layout puts extend rows first,
  // and the indexer's per-request inputs (slot_indices, and the extend/decode
  // split QsaBuildGroupPlan keys on) follow that order. Decode requests are not
  // enumerated on the flash meta, so they come from the dp_reqs of every paged
  // bucket in bucket order -- the same enumeration the shared builder counts.
  std::vector<ForwardRequest*> reqs;
  reqs.reserve(buffers_.max_reqs);
  for (ForwardRequest* req : flash.dp_reqs) {
    if (req != nullptr) {
      reqs.push_back(req);
    }
  }
  const size_t num_prefill = reqs.size();
  for (const std::unique_ptr<PagedAttentionMeta>& meta : model_input->GetPagedMetas()) {
    if (meta == nullptr) {
      continue;
    }
    for (ForwardRequest* req : meta->dp_reqs) {
      if (req != nullptr) {
        reqs.push_back(req);
      }
    }
  }
  const size_t num_reqs = reqs.size();
  KLLM_CHECK_WITH_INFO(num_reqs <= buffers_.max_reqs,
                       fmt::format("QSA: {} requests exceed the buffer capacity {}", num_reqs, buffers_.max_reqs));
  buffers_.num_reqs = num_reqs;
  buffers_.num_prefill_reqs = num_prefill;
  buffers_.num_decode_reqs = num_reqs - num_prefill;
  if (num_reqs == 0) {
    buffers_.groups = 0;
    return Status();
  }

  // Pass 1: the block table's real width, which sizes the H2D and the kernels'
  // row stride. Padding to the model maximum instead would copy megabytes per
  // forward for nothing.
  size_t max_req_blocks = 0;
  size_t max_seq_len = 0;
  for (ForwardRequest* req : reqs) {
    const std::vector<int32_t>& block_ids = req->atb_kv_cache_base_blk_ids;
    max_req_blocks = std::max(max_req_blocks, block_ids.size());
    max_seq_len = std::max(max_seq_len, req->forwarding_tokens->size());
  }
  max_req_blocks = std::max<size_t>(max_req_blocks, 1);
  buffers_.chunk_req_stride = RoundUp(max_seq_len, block_token_num);
  buffers_.max_req_blocks = max_req_blocks;
  KLLM_CHECK_WITH_INFO(buffers_.chunk_req_stride <= max_req_blocks * block_token_num,
                       fmt::format("QSA: req_to_token stride {} needs {} blocks but the table holds {}",
                                   buffers_.chunk_req_stride, buffers_.chunk_req_stride / block_token_num,
                                   max_req_blocks));

  // The ring refresh is a flat scatter over every request's `ratio` ring rows;
  // a request whose chunk is shorter than `ratio` fills only a prefix. The
  // entries left at 0 are an identity copy (row 0 -> row 0), which is what lets
  // one flat scatter serve every request.
  const size_t tail_span = num_reqs * ratio;
  std::fill(h32.begin() + m32.tail_src, h32.begin() + m32.tail_src + tail_span, 0);
  std::fill(h32.begin() + m32.tail_dst, h32.begin() + m32.tail_dst + tail_span, 0);

  std::vector<int32_t> block_table_host(num_reqs * max_req_blocks, -1);
  size_t row_cursor = 0;
  size_t group_cursor = 0;
  size_t cu_c_cursor = 0;
  size_t max_chunk = 1;
  int32_t cu_q_cursor = 0;
  int32_t cu_k_cursor = 0;
  h32[m32.req_cu_q] = 0;
  h32[m32.req_cu_k] = 0;
  std::vector<int32_t> raw_ids;
  for (size_t i = 0; i < num_reqs; ++i) {
    ForwardRequest* req = reqs[i];
    const int32_t prefix_len = static_cast<int32_t>(req->GetSkipTokenNum());
    const int32_t chunk_len = static_cast<int32_t>(req->GetInputIdsLength());
    const int32_t seq_len = static_cast<int32_t>(req->forwarding_tokens->size());
    KLLM_CHECK_WITH_INFO(prefix_len + chunk_len == seq_len,
                         fmt::format("QSA: request {} has prefix {} + chunk {} != seq {}", i, prefix_len, chunk_len,
                                     seq_len));
    if (i >= num_prefill) {
      KLLM_CHECK_WITH_INFO(chunk_len == 1, "QSA: a decode request must carry exactly one token");
    }
    h32[m32.req_prefix_len + i] = prefix_len;
    h32[m32.req_seq_len + i] = seq_len;
    h32[m32.req_indices + i] = static_cast<int32_t>(i);
    h32[m32.req_starts + i] = static_cast<int32_t>(row_cursor);

    const std::vector<int32_t>& block_ids = req->atb_kv_cache_base_blk_ids;
    // Flat ATB-plane ids -> raw block ids: every QSA kernel (expand, group
    // plan, packed gathers, store_kv) addresses per-layer caches and the
    // private compressed-K pool with raw ids.
    const int32_t flat_divisor = static_cast<int32_t>(buffers_.kv_flat_divisor);
    raw_ids.resize(block_ids.size());
    for (size_t b = 0; b < block_ids.size(); ++b) {
      const int32_t flat = block_ids[b];
      KLLM_CHECK_WITH_INFO(flat < 0 || flat % flat_divisor == 0,
                           fmt::format("QSA: flat kv block id {} is not a multiple of the layer stride {}", flat,
                                       flat_divisor));
      const int32_t raw = flat < 0 ? -1 : flat / flat_divisor;
      // The compressed-K pool holds one page per block id, so an id past the pool would read
      // out of bounds inside the kernels; fail here with the two numbers instead.
      KLLM_CHECK_WITH_INFO(raw < static_cast<int32_t>(buffers_.num_blocks),
                           fmt::format("QSA: raw kv block id {} is outside the {} block pool", raw,
                                       buffers_.num_blocks));
      raw_ids[b] = raw;
    }
    for (size_t b = 0; b < raw_ids.size(); ++b) {
      block_table_host[i * max_req_blocks + b] = raw_ids[b];
    }

    // Compressed groups this forward completes. The extend range is
    // [prefix_len / ratio, seq_len / ratio) and the decode range is the single
    // group holding the new token; the two coincide because a request's prefix
    // is always seq_len - chunk_len.
    const int32_t complete_blocks = seq_len / static_cast<int32_t>(ratio);
    const int32_t group_start =
        (i < num_prefill) ? prefix_len / static_cast<int32_t>(ratio)
                          : complete_blocks - ((seq_len % static_cast<int32_t>(ratio)) == 0 ? 1 : 0);
    h32[m32.req_group_start + i] = static_cast<int32_t>(group_cursor);
    group_cursor += static_cast<size_t>(std::max(complete_blocks - std::max(group_start, 0), 0));
    h32[m32.req_cu_c + i] = static_cast<int32_t>(cu_c_cursor);
    cu_c_cursor += static_cast<size_t>(complete_blocks);

    if (i < num_prefill) {
      max_chunk = std::max(max_chunk, static_cast<size_t>(chunk_len));
      cu_q_cursor += chunk_len;
      cu_k_cursor += seq_len;
      h32[m32.req_cu_q + i + 1] = cu_q_cursor;
      h32[m32.req_cu_k + i + 1] = cu_k_cursor;
    }

    for (int32_t t = 0; t < chunk_len; ++t) {
      const size_t r = row_cursor + static_cast<size_t>(t);
      const int32_t pos = prefix_len + t;
      h32[m32.req_of_row + r] = static_cast<int32_t>(i);
      h32[m32.query_positions + r] = pos;
      h32[m32.row_seq_len + r] = seq_len;
      h64[m64.query_positions + r] = pos;
      // Block-arena slot of this token in the layer's K/V cache. Blocks are
      // kv_block_stride_rows token rows apart, not block_token_num: see
      // CreateBuffers.
      const size_t block_index = static_cast<size_t>(pos) / block_token_num;
      const int32_t block_id = block_index < raw_ids.size() ? raw_ids[block_index] : -1;
      h32[m32.kv_slots + r] =
          block_id < 0 ? -1
                       : static_cast<int32_t>(static_cast<int64_t>(block_id) *
                                                  static_cast<int64_t>(buffers_.kv_block_stride_rows) +
                                              static_cast<int64_t>(static_cast<size_t>(pos) % block_token_num));
      if (i < num_prefill) {
        // The row's window in the batch's packed compressed-K: its own
        // request's rows, limited to the blocks that are already visible.
        const int32_t cu_c = h32[m32.req_cu_c + i];
        const int32_t visible = (pos + 1) / static_cast<int32_t>(ratio);
        h32[m32.mqa_starts + r] = cu_c;
        h32[m32.mqa_ends + r] = cu_c + std::min(visible, complete_blocks);
      } else {
        // The paged MQA logits are indexed by compressed position, so the
        // window is [0, compressed context length).
        h32[m32.mqa_starts + r] = 0;
        h32[m32.mqa_ends + r] = complete_blocks;
      }
    }
    row_cursor += static_cast<size_t>(chunk_len);
  }
  h32[m32.req_starts + num_reqs] = static_cast<int32_t>(row_cursor);
  h32[m32.req_group_start + num_reqs] = static_cast<int32_t>(group_cursor);
  h32[m32.req_cu_c + num_reqs] = static_cast<int32_t>(cu_c_cursor);
  buffers_.groups = group_cursor;
  buffers_.max_prefill_chunk = max_chunk;
  KLLM_CHECK_WITH_INFO(row_cursor == rows, fmt::format("QSA: row cursor {} != rows {}", row_cursor, rows));
  KLLM_CHECK_WITH_INFO(buffers_.groups <= buffers_.max_groups,
                       fmt::format("QSA: {} groups exceed the buffer capacity {}", buffers_.groups,
                                   buffers_.max_groups));

  // Up: the dense per-request block table. The shared meta's table rows carry
  // per-segment strides, so QSA builds its own uniform table.
  MemcpyAsync(buffers_.block_table.GetPtr<void>(), block_table_host.data(),
              block_table_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);

  int32_t* d32 = buffers_.meta_i32.GetPtr<int32_t>();
  int64_t* d64 = buffers_.meta_i64.GetPtr<int64_t>();
  auto upload32 = [&](size_t offset, size_t count) {
    MemcpyAsync(d32 + offset, h32.data() + offset, count * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
  };
  upload32(m32.req_of_row, rows);
  upload32(m32.query_positions, rows);
  upload32(m32.row_seq_len, rows);
  upload32(m32.kv_slots, rows);
  upload32(m32.mqa_starts, rows);
  upload32(m32.mqa_ends, rows);
  upload32(m32.req_starts, num_reqs + 1);
  upload32(m32.req_prefix_len, num_reqs);
  upload32(m32.req_seq_len, num_reqs);
  upload32(m32.req_indices, num_reqs);
  upload32(m32.req_group_start, num_reqs + 1);
  upload32(m32.req_cu_c, num_reqs + 1);
  upload32(m32.tail_src, tail_span);
  upload32(m32.tail_dst, tail_span);
  if (num_prefill > 0) {
    upload32(m32.req_cu_q, num_prefill + 1);
    upload32(m32.req_cu_k, num_prefill + 1);
  }
  KLLM_LOG_INFO << "QSA BuildMeta: num_prefill=" << num_prefill << " num_reqs=" << num_reqs << " rows=" << rows
                << " pre_tok=" << pre_tok << " groups=" << buffers_.groups
                << " max_chunk=" << buffers_.max_prefill_chunk << " ring_slots=" << buffers_.ring_slots;
  MemcpyAsync(d64 + m64.query_positions, h64.data() + m64.query_positions, rows * sizeof(int64_t),
              MEMCPY_HOST_TO_DEVICE, stream);

  const int32_t* slot_indices = shared.slot_indices_buf.GetPtr<int32_t>();
  void* block_table_dev = buffers_.block_table.GetPtr<void>();

  // Per-request (position -> block-arena slot) map, consumed by the extend
  // context gather and the decode FA2 packing.
  buffers_.req_to_token.Ensure(num_reqs * buffers_.chunk_req_stride, sizeof(int32_t), /*with_v=*/false);
  QsaExpandBlockTable(block_table_dev, buffers_.req_to_token.k, num_reqs, max_req_blocks, block_token_num,
                      buffers_.kv_block_stride_rows, buffers_.chunk_req_stride, buffers_.chunk_req_stride,
                      stream_raw);

  // Per-token raw-K pool slot (staged in the chunk region) and the ring refresh.
  QsaBuildRowMeta(d32 + m32.req_of_row, slot_indices, d32 + m32.req_seq_len, d32 + m32.req_starts,
                  d64 + m64.cache_loc, d32 + m32.tail_src, d32 + m32.tail_dst, d32 + m32.tail_count, rows, num_reqs,
                  ratio, buffers_.ring_slots, stream_raw);

  // Compressed groups completed this forward.
  QsaBuildGroupPlan(d32 + m32.req_prefix_len, d32 + m32.req_seq_len, d32 + m32.req_starts, slot_indices,
                    block_table_dev, d32 + m32.req_group_start, d32 + m32.group_locs, d32 + m32.write_locs, num_reqs,
                    num_prefill, ratio, buffers_.ring_slots, max_req_blocks, block_token_num, buffers_.comp_page,
                    kQsaCompPageOffset, stream_raw);

  // Page table of the paged indexer MQA: one row per decode token row, tightly
  // packed (the MQA reads `max_req_blocks` columns).
  if (buffers_.num_decode_reqs > 0) {
    QsaGatherBlockRows(block_table_dev, d32 + m32.req_of_row + pre_tok, buffers_.block_rows.GetPtr<void>(),
                       buffers_.num_decode_reqs, max_req_blocks, max_req_blocks, kQsaCompPageOffset, stream_raw);
  }
  return Status();
}

namespace {

// d32 lives on device — the host may not dereference it. This syncs one u32
// through a pinned staging slot for the two host-side decisions (block-index
// fill branch and packed-context sizing) that need the value on CPU.
uint32_t SyncReadDeviceU32(const int32_t* dev_ptr, cudaStream_t stream) {
  static thread_local uint32_t* pinned = nullptr;
  if (pinned == nullptr) {
    KLLM_CHECK_WITH_INFO(cudaHostAlloc(reinterpret_cast<void**>(&pinned), sizeof(uint32_t),
                                       cudaHostAllocDefault) == cudaSuccess,
                         "QSA: pinned staging alloc failed");
  }
  cudaError_t err = cudaMemcpyAsync(pinned, dev_ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
  KLLM_CHECK_WITH_INFO(err == cudaSuccess, fmt::format("QSA: device-u32 read failed: {}", cudaGetErrorString(err)));
  err = cudaStreamSynchronize(stream);
  KLLM_CHECK_WITH_INFO(err == cudaSuccess, fmt::format("QSA: device-u32 sync failed: {}", cudaGetErrorString(err)));
  return *pinned;
}

}  // namespace

Status Qwen4ExpQsaAttention::ForwardIndexer(const Tensor& x, cudaStream_t stream) {
  QsaBuffers::Meta32& m32 = buffers_.meta32;
  QsaBuffers::Meta64& m64 = buffers_.meta64;
  int32_t* d32 = buffers_.meta_i32.GetPtr<int32_t>();
  int64_t* d64 = buffers_.meta_i64.GetPtr<int64_t>();
  const float* cos_sin = buffers_.indexer_cos_sin.GetPtr<float>();
  const int32_t* axis_map = buffers_.axis_map.GetPtr<int32_t>();
  const size_t rows = rows_;
  const size_t pre_tok = pre_tok_;
  const size_t num_decode = buffers_.num_decode_reqs;
  const size_t hd = index_head_dim_;
  std::shared_ptr<TritonQsaWrapper> triton = Singleton<TritonQsaWrapper>::GetInstance();

  // 1. index_qk projection: [rows, (n_heads + kv_heads) * head_dim].
  Tensor index_qk = buffers_.index_qk.GetView(
      {rows, (static_cast<size_t>(index_n_heads_) + index_kv_heads_) * hd}, 0);
  STATUS_CHECK_RETURN(index_qk_proj_->Forward(x, index_qk));
  // 2. Fused index-q prep: split, Gemma norm, MRoPE, raw-K ring store, and the
  //    per-slot RoPE coordinates of the token keys.
  void* q_indexer = buffers_.q_indexer.GetPtr<void>();
  llm_kernels::nvidia::qsa::launch_qsa_index_q_prep(index_qk.GetPtr<void>(), q_indexer,
                          q_layernorm_w_.GetPtr<void>(), cos_sin, axis_map,
                          d64 + m64.query_positions, static_cast<int64_t>(buffers_.max_tokens),
                          /*num_axes=*/1, d64 + m64.cache_loc, k_state_ring_base_, rope_position_ring_base_, rows,
                          index_n_heads_, q_heads_padded_, hd, rotary_dim_, eps_, is_neox_,
                          /*dtype_is_bf16=*/true, /*use_pdl=*/true, stream);

  // 3. Compress every completed group: fp32 mean, Gemma norm, MRoPE at the
  //    group-start position, store into the compressed-K pool. Members below
  //    the request's prefix come from the ring, the rest from this forward's
  //    staged chunk rows (QsaBuildGroupPlan chose the addresses).
  if (buffers_.groups > 0) {
    llm_kernels::nvidia::qsa::launch_qsa_index_k_compress(k_state_ring_base_, d32 + m32.group_locs,
                                rope_position_ring_base_, cos_sin, axis_map, k_layernorm_w_.GetPtr<void>(),
                                d32 + m32.write_locs, compressed_k_base_, static_cast<int64_t>(buffers_.groups),
                                static_cast<int64_t>(ratio_), hd, rotary_dim_, eps_, is_neox_,
                                /*dtype_is_bf16=*/true, /*use_pdl=*/true, stream);
  }

  // 4. Publish this forward's tail rows into the per-request rings. Must follow
  //    the compress, which still reads the ring for pre-prefix group members.
  const size_t tail_span = buffers_.num_reqs * ratio_;
  const size_t k_row_bytes = hd * buffers_.k_state_ring.GetDTypeSize();
  const size_t rope_row_bytes = 3 * sizeof(int64_t);
  QsaScatterRows(k_state_ring_base_, d32 + m32.tail_src, d32 + m32.tail_dst, k_state_ring_base_, tail_span,
                 k_row_bytes, stream);
  QsaScatterRows(rope_position_ring_base_, d32 + m32.tail_src, d32 + m32.tail_dst, rope_position_ring_base_,
                 tail_span, rope_row_bytes, stream);

  // 5. Block selection per row: top-512 compressed blocks, expanded to the
  //    2051 logical token positions the sparse kernels consume.
  Tensor block_indices = buffers_.block_indices.GetView({rows, block_topk_}, 0);
  Tensor topk_indices = buffers_.topk_indices.GetView({rows, final_topk_}, 0);
  const int32_t* query_positions = d32 + m32.query_positions;
  const int32_t* row_seq_len = d32 + m32.row_seq_len;

  if (pre_tok > 0) {
    const size_t keys = SyncReadDeviceU32(d32 + m32.req_cu_c + buffers_.num_prefill_reqs, stream);
    if (keys == 0) {
      // No request has a complete compressed block: nothing to score, every
      // row's selection is the causal tail the expand step adds. -1 is
      // 0xFFFFFFFF, so a byte fill expresses it.
      KLLM_CHECK_WITH_INFO(cudaMemsetAsync(block_indices.GetPtr<void>(), 0xFF, pre_tok * block_topk_ * sizeof(int32_t),
                                           stream) == cudaSuccess,
                           "QSA: block index fill failed");
    } else {
      const size_t keys_padded = std::max(RoundUp(keys, 64), static_cast<size_t>(4096));
      buffers_.comp_k_packed.Ensure(keys_padded, hd * buffers_.compressed_k.GetDTypeSize(), /*with_v=*/false);
      QsaGatherCompressedK(compressed_k_base_, buffers_.block_table.GetPtr<void>(), d32 + m32.req_indices,
                           d32 + m32.req_cu_c, buffers_.comp_k_packed.k, buffers_.num_prefill_reqs,
                           hd * buffers_.compressed_k.GetDTypeSize(), buffers_.max_req_blocks, buffers_.comp_page,
                           kQsaCompPageOffset, stream);

      // Row tiles: the fp32 logits tile is [rows, keys_padded], so the row
      // count per launch is what the 128 MiB budget bounds. The kernel's grid
      // covers whole block_q row groups, so the last tile can write up to
      // block_q-1 rows past `chunk`: the tile carries that much slack.
      const size_t bytes_per_row = keys_padded * sizeof(float);
      size_t row_tile = std::max<size_t>(kQsaMqaRowsPerCta, kQsaLogitsBudgetBytes / bytes_per_row);
      row_tile = std::max<size_t>(kQsaMqaRowsPerCta, row_tile / kQsaMqaRowsPerCta * kQsaMqaRowsPerCta);
      row_tile = std::min(row_tile, pre_tok);
      buffers_.logits_pre.Ensure(row_tile + kQsaMqaRowsPerCta, bytes_per_row, /*with_v=*/false);
      const int32_t* starts = d32 + m32.mqa_starts;
      const int32_t* ends = d32 + m32.mqa_ends;
      void* const q_all = buffers_.q_indexer.GetPtr<void>();
      const size_t q_row_bytes = static_cast<size_t>(q_heads_padded_) * hd * buffers_.q_indexer.GetDTypeSize();
      for (size_t row_start = 0; row_start < pre_tok; row_start += row_tile) {
        const size_t chunk = std::min(row_tile, pre_tok - row_start);
        void* q_tile = static_cast<char*>(q_all) + row_start * q_row_bytes;
        triton->InvokeQsaMqaPrefill(q_tile, buffers_.comp_k_packed.k, buffers_.logits_pre.k,
                                    const_cast<int32_t*>(starts) + row_start,
                                    const_cast<int32_t*>(ends) + row_start, static_cast<int>(chunk),
                                    static_cast<int>(keys_padded), static_cast<int>(q_heads_padded_),
                                    static_cast<int>(hd), stream);
        // The prefill cubin emits the raw ReLU'd head sum; upstream divides by
        // sqrt(index_head_dim) in its python wrapper. The decode cubin bakes
        // the divisor in, so apply it here to keep both paths' logits on the
        // same numerics before the top-k.
        QsaScaleF32(buffers_.logits_pre.k, 1.0f / std::sqrt(static_cast<float>(hd)),
                    chunk * keys_padded, stream);
        triton->InvokeQsaMqaMask(buffers_.logits_pre.k, const_cast<int32_t*>(starts) + row_start,
                                 const_cast<int32_t*>(ends) + row_start, static_cast<int>(chunk),
                                 static_cast<int>(keys_padded), stream);
        QsaFastTopk(buffers_.logits_pre.k, static_cast<int64_t>(keys_padded), starts + row_start, ends + row_start,
                    static_cast<int32_t*>(block_indices.GetPtr<void>()) + row_start * block_topk_,
                    buffers_.topk_meta.GetPtr<void>(), chunk, stream);
      }
    }
  }

  if (num_decode > 0) {
    // The paged MQA writes logits[b, pos] only for pos < context_len; the rest
    // of the row must already be -inf or the block top-k picks cold garbage.
    const size_t max_model_len = buffers_.mqa_cols;
    const size_t max_pages = buffers_.max_req_blocks;
    void* logits = buffers_.mqa_logits.GetPtr<void>();
    QsaFillF32(logits, -std::numeric_limits<float>::infinity(), num_decode * max_model_len, stream);
    triton->InvokeQsaMqaDecode(static_cast<char*>(buffers_.q_indexer.GetPtr<void>()) +
                                   pre_tok * static_cast<size_t>(q_heads_padded_) * hd *
                                       buffers_.q_indexer.GetDTypeSize(),
                               compressed_k_base_, buffers_.block_rows.GetPtr<void>(), d32 + m32.mqa_ends + pre_tok,
                               logits, static_cast<int>(num_decode), static_cast<int>(max_pages),
                               static_cast<int>(max_pages), static_cast<int>(max_model_len),
                               static_cast<int>(q_heads_padded_), static_cast<int>(hd),
                               static_cast<int>(buffers_.comp_page), stream);
    QsaFastTopk(logits, static_cast<int64_t>(max_model_len), d32 + m32.mqa_starts + pre_tok,
                d32 + m32.mqa_ends + pre_tok,
                static_cast<int32_t*>(block_indices.GetPtr<void>()) + pre_tok * block_topk_,
                buffers_.topk_meta.GetPtr<void>(), num_decode, stream);
  }

  triton->InvokeQsaExpandBlockIndices(block_indices.GetPtr<void>(), const_cast<int32_t*>(query_positions),
                                      const_cast<int32_t*>(row_seq_len), topk_indices.GetPtr<void>(),
                                      static_cast<int>(rows), stream);
  return Status();
}

Status Qwen4ExpQsaAttention::ForwardAttention(const Tensor& x, void* k_cache, void* v_cache, cudaStream_t stream) {
  QsaBuffers::Meta32& m32 = buffers_.meta32;
  int32_t* d32 = buffers_.meta_i32.GetPtr<int32_t>();
  const int64_t* d64 = buffers_.meta_i64.GetPtr<int64_t>();
  const size_t rows = rows_;
  const size_t pre_tok = pre_tok_;
  const size_t num_decode = buffers_.num_decode_reqs;
  const size_t num_prefill = buffers_.num_prefill_reqs;
  const size_t q_dim = static_cast<size_t>(num_heads_) * head_dim_;
  const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;
  const size_t data_size = buffers_.q_rows.GetDTypeSize();

  // attn_output_gate: project the still-normed input before the q/k/v GEMMs.
  STATUS_CHECK_RETURN(attn_gate_proj_->Forward(x, attn_gate_buffer_));

  Tensor q = buffers_.q_rows.GetView({rows, static_cast<size_t>(num_heads_), head_dim_}, 0);
  Tensor k = buffers_.k_rows.GetView({rows, static_cast<size_t>(num_kv_heads_), head_dim_}, 0);
  Tensor v = buffers_.v_rows.GetView({rows, static_cast<size_t>(num_kv_heads_), head_dim_}, 0);
  STATUS_CHECK_RETURN(q_proj_->Forward(x, q));
  STATUS_CHECK_RETURN(k_proj_->Forward(x, k));
  STATUS_CHECK_RETURN(v_proj_->Forward(x, v));

  // Gemma q/k norm, one group per head.
  __nv_bfloat16* q_ptr = q.GetPtr<__nv_bfloat16>();
  __nv_bfloat16* k_ptr = k.GetPtr<__nv_bfloat16>();
  llm_kernels::nvidia::qwen4_exp::ple_grouped_rmsnorm_one_plus_w<__nv_bfloat16>(q_ptr,
                                                q_norm_w_.GetPtr<__nv_bfloat16>(), q_ptr, rows, q_dim, head_dim_, eps_,
                                                stream, /*broadcast_weight=*/true);
  llm_kernels::nvidia::qwen4_exp::ple_grouped_rmsnorm_one_plus_w<__nv_bfloat16>(k_ptr,
                                                k_norm_w_.GetPtr<__nv_bfloat16>(), k_ptr, rows, kv_dim, head_dim_, eps_,
                                                stream, /*broadcast_weight=*/true);

  // (M)RoPE over the partial-rotary prefix of q and k.
  rotary_embedding_cuda_->SetInput(d64 + buffers_.meta64.query_positions, rope_mask_ones_.GetPtr<int64_t>(),
                                   q.GetPtr<void>(), k.GetPtr<void>(), rows, stream, static_cast<int64_t>(q_dim),
                                   static_cast<int64_t>(kv_dim), static_cast<int>(head_dim_),
                                   static_cast<int>(head_dim_));
  rotary_embedding_cuda_->Forward<__nv_bfloat16>();

  // Store this forward's K/V before the extend gather, which reads the cache.
  QsaStoreKvCache(k.GetPtr<void>(), v.GetPtr<void>(), d32 + m32.kv_slots, k_cache, v_cache, rows, kv_dim * data_size,
                  stream);

  void* const attn_out = buffers_.attn_out.GetPtr<void>();
  const int32_t* topk_indices = buffers_.topk_indices.GetPtr<int32_t>();

  if (pre_tok > 0) {
    // Extend: pack every request's full context, then the chunk-prefill sparse
    // kernel. Selected indices are positions in that packed context.
    const size_t context_rows = SyncReadDeviceU32(d32 + m32.req_cu_k + num_prefill, stream);
    buffers_.packed_ctx.Ensure(context_rows, kv_dim * data_size, /*with_v=*/true);
    QsaGatherContextKv(k_cache, v_cache, buffers_.req_to_token.k, d32 + m32.req_indices, d32 + m32.req_cu_k,
                       buffers_.packed_ctx.k, buffers_.packed_ctx.v, num_prefill, kv_dim * data_size,
                       buffers_.chunk_req_stride, stream);
    Singleton<TritonQsaWrapper>::GetInstance()->InvokeQsaSparseGqaChunkPrefill(
        buffers_.q_rows.GetPtr<void>(), buffers_.packed_ctx.k, buffers_.packed_ctx.v, attn_out,
        const_cast<int32_t*>(topk_indices), d32 + m32.req_cu_q, d32 + m32.req_cu_k, d32 + m32.req_seq_len,
        softmax_scale_, static_cast<int>(pre_tok), static_cast<int>(buffers_.max_prefill_chunk),
        static_cast<int>(num_prefill), static_cast<int>(num_heads_), static_cast<int>(num_kv_heads_), stream);
  }

  if (num_decode > 0) {
    // Decode: FA2 packing over each row's selected rows, then a varlen call
    // with one query per request.
    const size_t packed_rows = num_decode * final_topk_;
    buffers_.packed.Ensure(packed_rows, kv_dim * data_size, /*with_v=*/true);
    QsaDecodeVarlenAttention(
        static_cast<char*>(buffers_.q_rows.GetPtr<void>()) + pre_tok * q_dim * data_size, k_cache, v_cache,
        buffers_.req_to_token.k, d32 + m32.req_indices + num_prefill, topk_indices + pre_tok * final_topk_,
        d32 + m32.row_seq_len + pre_tok, d32 + m32.valid_counts, buffers_.cu_q_arange.GetPtr<void>(),
        d32 + m32.cu_k, buffers_.packed.k, buffers_.packed.v,
        static_cast<char*>(attn_out) + pre_tok * q_dim * data_size, num_decode, num_heads_, num_kv_heads_, head_dim_,
        final_topk_, buffers_.chunk_req_stride, static_cast<double>(softmax_scale_), rank_, stream);
  }

  // out = attn_out * sigmoid(gate), in place. The layer requires x and gate to
  // have identical shapes, so the gate buffer is viewed per-head too.
  Tensor gated = buffers_.attn_out.GetView({rows, static_cast<size_t>(num_heads_), head_dim_}, 0);
  Tensor gate = attn_gate_buffer_.GetView({rows, static_cast<size_t>(num_heads_), head_dim_}, 0);
  STATUS_CHECK_RETURN(output_gate_->Forward(&gated, &gate, &gated));
  return Status();
}

}  // namespace ksana_llm

#else

namespace ksana_llm {

QsaPackedKv::~QsaPackedKv() = default;

void QsaPackedKv::Ensure(size_t, size_t, bool) { KLLM_THROW("Qwen4-Exp QSA requires CUDA support"); }

Qwen4ExpQsaAttention::Qwen4ExpQsaAttention(int, int, bool, const QsaConfig&, LayerCreationContext&,
                                           ModelCreationConfig&, QsaBuffers&) {
  // No state to initialize on non-CUDA backends. CreateBuffers rejects QSA through
  // Status before model layer construction; Forward also returns RET_NOT_IMPLEMENTED.
}

Status Qwen4ExpQsaAttention::CreateBuffers(BufferManager*, const LayerCreationContext&, const RuntimeConfig&,
                                           const AttentionCreationConfig&, const QsaConfig&, size_t, size_t, size_t,
                                           QsaBuffers&) {
  return Status(RET_NOT_IMPLEMENTED, "Qwen4-Exp QSA requires CUDA support");
}

Status Qwen4ExpQsaAttention::Forward(std::vector<Tensor>&, std::vector<Tensor>&, bool, ForwardingContext&,
                                     Qwen35SharedAttentionMeta&, Qwen35FlashAttentionMeta&) {
  return Status(RET_NOT_IMPLEMENTED, "Qwen4-Exp QSA requires CUDA support");
}

}  // namespace ksana_llm

#endif
