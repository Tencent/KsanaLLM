/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// DeepSeek-V4.1 SWA attention for prefill and decode. Host request geometry
// supplies causal positions; the model owns the SWA pool and its prefix-tail rows.

#include <limits>
#include <vector>

#include "device/common_device.h"
#include "kernels/kunlun/dsv4_swa_kunlun.h"
#include "layers/dsv4_attention_types.h"
#include "layers/flash_dsv4_attention_layer.h"
#include "layers/paged_dsv4_attention_layer.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

// The window width this SDK pins the cache and both cache-touching ops to.
constexpr int kSwaWindowSize = 128;

Status InitSwaState(const std::shared_ptr<Dsv4SwaKunlunState>& state, int num_heads, int head_dim, int rope_dim,
                    int max_tokens, int max_position, float eps, float scale, int compress_ratio, int max_draft_tokens,
                    Context* context, const char* layer_name) {
  Dsv4SwaKunlunSpec spec;
  spec.num_heads = num_heads;
  spec.head_dim = head_dim;
  spec.rope_dim = rope_dim;
  spec.window_size = kSwaWindowSize;
  spec.max_tokens = max_tokens;
  spec.max_draft_tokens = max_draft_tokens;
  spec.max_position = max_position;
  spec.eps = eps;
  spec.scale = scale;
  spec.compress_ratio = compress_ratio;
  return state->Init(spec, max_tokens, context, layer_name);
}

// Host lods describe both phases. Without them, decode has one query per request
// and its position is the prefix length; prefill requires explicit request boundaries.
Dsv4SwaKunlunRequests BuildRequestGeometry(const Dsv4AttentionInputs& inputs, bool is_flash,
                                           std::vector<int64_t>* decode_positions, const char* layer_name) {
  const int64_t token_num = inputs.q->shape[0];
  Dsv4SwaKunlunRequests reqs;
  reqs.noncausal = inputs.noncausal;
  if (inputs.host_q_lods != nullptr && inputs.host_prefix_lods != nullptr) {
    const auto& q_lods = *inputs.host_q_lods;
    const auto& p_lods = *inputs.host_prefix_lods;
    KLLM_CHECK(q_lods.size() == p_lods.size() && q_lods.size() >= 2);
    KLLM_CHECK(q_lods.front() == 0 && q_lods.back() == token_num);
    reqs.batch = static_cast<int>(q_lods.size()) - 1;
    reqs.q_lod = q_lods;
    reqs.prefix_len.resize(reqs.batch);
    for (int b = 0; b < reqs.batch; ++b) {
      reqs.prefix_len[b] = p_lods[b + 1] - p_lods[b];
    }
  } else {
    KLLM_CHECK_WITH_INFO(!is_flash, fmt::format("{}: prefill requires host request geometry", layer_name));
    decode_positions->resize(token_num);
    Memcpy(decode_positions->data(), inputs.rotary_embedding_pos->GetPtr<void>(), token_num * sizeof(int64_t),
           MEMCPY_DEVICE_TO_HOST);
    reqs.batch = static_cast<int>(token_num);
    reqs.q_lod.resize(token_num + 1);
    reqs.prefix_len.resize(token_num);
    for (int64_t t = 0; t < token_num; ++t) {
      reqs.q_lod[t] = static_cast<int32_t>(t);
      reqs.prefix_len[t] = static_cast<int32_t>((*decode_positions)[t]);
    }
    reqs.q_lod[token_num] = static_cast<int32_t>(token_num);
  }
  return reqs;
}

Status ForwardDsv4Swa(const std::shared_ptr<Dsv4SwaKunlunState>& state, const Dsv4AttentionInputs& inputs,
                      bool is_flash, Tensor* output, Context* context, int layer_index, int block_token_num,
                      int block_bytes, const char* layer_name) {
  const int64_t token_num = inputs.q->shape[0];
  if (token_num == 0) {
    return Status();
  }
  KLLM_CHECK(token_num <= state->spec.max_tokens);

  // Pool rows include every layer's region between consecutive blocks.
  const Tensor& pool_meta = *inputs.layer_swa_kv_cache;
  const int64_t pool_blocks = pool_meta.GetPtr<int64_t>()[0];
  const int64_t pool_block_bytes = pool_meta.GetPtr<int64_t>()[1];
  const int64_t row_bytes = state->spec.head_dim * sizeof(uint16_t);
  const int64_t rows_per_block = pool_block_bytes / row_bytes;
  KLLM_CHECK(pool_blocks * rows_per_block <= std::numeric_limits<int32_t>::max());
  const Dsv4SwaPoolGeometry pool_geom{block_token_num, rows_per_block};

  // Prepare owns all host tables. Its positions also stage the decode fallback above.
  const auto reqs = BuildRequestGeometry(inputs, is_flash, &state->plan.positions, layer_name);
  KLLM_CHECK_WITH_INFO(!reqs.noncausal || state->spec.compress_ratio == 0,
                       "DSpark noncausal attention requires SWA-only draft layers");
  PrepareDsv4SwaHost(state->spec, reqs, inputs.host_raw_out_loc->data(), inputs.host_prefix_tail_rows->data(),
                     inputs.prefix_tail_stride, pool_geom, &state->plan);
  const auto& plan = state->plan;
  KLLM_CHECK_WITH_INFO(static_cast<size_t>(plan.window_width) <= state->win_indices->shape[1],
                       "SWA window width exceeds the capacity reserved at initialization");
  Stream& stream = context->device->GetPrimaryComputeStream();
  // Shared device scratch must be uploaded on the stream that consumes it.
  MemcpyAsync(state->positions->GetPtr<void>(), plan.positions.data(), plan.positions.size() * sizeof(int64_t),
              MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(state->kv_len->GetPtr<void>(), plan.kv_len.data(), plan.kv_len.size() * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(state->q_lod->GetPtr<void>(), plan.q_lod.data(), plan.q_lod.size() * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(state->slot_mapping->GetPtr<void>(), plan.slot_mapping.data(), plan.slot_mapping.size() * sizeof(int64_t),
              MEMCPY_HOST_TO_DEVICE, stream);

  Dsv4SwaKunlunBuffers buffers;
  buffers.q = inputs.q->GetPtr<void>();
  buffers.kv = inputs.kv->GetPtr<void>();
  buffers.cos_sin_cache = reinterpret_cast<const float*>(state->cos_sin_cache);
  buffers.positions = state->positions->GetPtr<int64_t>();
  buffers.slot_mapping = state->slot_mapping->GetPtr<int64_t>();
  buffers.win_indices = state->win_indices->GetPtr<int32_t>();
  buffers.win_indices_host = plan.win_indices.data();
  buffers.window_width = plan.window_width;
  buffers.noncausal = reqs.noncausal;
  buffers.pool_base = pool_meta.GetPtr<void*>()[2 + layer_index];
  buffers.pool_rows = pool_blocks * rows_per_block;
  buffers.q_lod_host = plan.q_lod.data();
  buffers.batch_num = plan.kv_len.size();
  buffers.max_seq_q = plan.max_seq_q;
  buffers.kv_len_host = plan.kv_len.data();
  buffers.q_lod_device = state->q_lod->GetPtr<int32_t>();
  buffers.kv_len_device = state->kv_len->GetPtr<int32_t>();
  buffers.o = output->GetPtr<void>();
  KLLM_CHECK(inputs.attn_sink->dtype == TYPE_FP32);
  buffers.attn_sink = inputs.attn_sink->GetPtr<float>();

  if (state->spec.compress_ratio > 0 && inputs.layer_extra_kv_cache != nullptr && inputs.extra_indices != nullptr) {
    const Tensor& com_meta = *inputs.layer_extra_kv_cache;
    const int64_t com_blocks = com_meta.GetPtr<int64_t>()[0];
    const int64_t com_rows_per_block = static_cast<int64_t>(block_bytes) / row_bytes;
    const int64_t com_cbt = static_cast<int64_t>(block_token_num) / state->spec.compress_ratio;
    const int64_t topk_columns = inputs.extra_indices->shape[1];
    KLLM_CHECK_WITH_INFO(com_blocks > 0 && com_cbt > 0 && com_rows_per_block > 0,
                         fmt::format("{}: invalid compressed-pool geometry", layer_name));
    KLLM_CHECK_WITH_INFO(com_blocks * com_rows_per_block <= std::numeric_limits<int32_t>::max(),
                         fmt::format("{}: compressed-pool rows must fit in int32", layer_name));
    buffers.com_indices = inputs.extra_indices->GetPtr<int32_t>();
    buffers.com_pool_base = com_meta.GetPtr<void*>()[1 + static_cast<size_t>(layer_index) * 2];
    buffers.com_rows = com_blocks * com_rows_per_block;
    buffers.com_topk_columns = topk_columns;
  }

  return Dsv4SwaKunlunForward(state->spec, buffers, plan.token_num, context);
}

}  // namespace

// ── FlashDsv4AttentionLayer (prefill) ───────────────────────────────────────

Status FlashDsv4AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));
  swa_state_ = std::make_shared<Dsv4SwaKunlunState>();
  STATUS_CHECK_RETURN(
      InitSwaState(swa_state_, num_heads_, static_cast<int>(head_size_), static_cast<int>(qk_rope_head_dim_),
                   static_cast<int>(runtime_config.max_step_token_num), max_position_embeddings_, layernorm_eps_,
                   attn_scale_, static_cast<int>(std::any_cast<const uint32_t>(parameters.back())),
                   static_cast<int>(runtime_config.mtp_step_num), context.get(), "FlashDsv4AttentionLayer"));
  KLLM_CHECK_WITH_INFO(rotary_embedding_klx_.has_value(), "Dsv4SwaAttentionLayer requires a RoPE cache");
  swa_state_->cos_sin_cache = rotary_embedding_klx_->GetCosSinCache();
  return Status();
}

size_t FlashDsv4AttentionLayer::GetWorkspaceSize() { return 0; }

Status FlashDsv4AttentionLayer::Forward(const Dsv4AttentionInputs& inputs, Tensor* output) {
  return ForwardDsv4Swa(swa_state_, inputs, /*is_flash=*/true, output, context_.get(), layer_index_, block_token_num_,
                        block_size_, "FlashDsv4AttentionLayer");
}

// ── PagedDsv4AttentionLayer (decode) ────────────────────────────────────────

Status PagedDsv4AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));
  swa_state_ = std::make_shared<Dsv4SwaKunlunState>();
  STATUS_CHECK_RETURN(
      InitSwaState(swa_state_, num_heads_, static_cast<int>(head_size_), static_cast<int>(qk_rope_head_dim_),
                   static_cast<int>(runtime_config.max_step_token_num), max_position_embeddings_, layernorm_eps_,
                   attn_scale_, static_cast<int>(std::any_cast<const uint32_t>(parameters.back())),
                   static_cast<int>(runtime_config.mtp_step_num), context.get(), "PagedDsv4AttentionLayer"));
  KLLM_CHECK_WITH_INFO(rotary_embedding_klx_.has_value(), "Dsv4SwaAttentionLayer requires a RoPE cache");
  swa_state_->cos_sin_cache = rotary_embedding_klx_->GetCosSinCache();
  return Status();
}

Status PagedDsv4AttentionLayer::Forward(const Dsv4AttentionInputs& inputs, Tensor* output) {
  return ForwardDsv4Swa(swa_state_, inputs, /*is_flash=*/false, output, context_.get(), layer_index_, block_token_num_,
                        block_size_, "PagedDsv4AttentionLayer");
}

}  // namespace ksana_llm
