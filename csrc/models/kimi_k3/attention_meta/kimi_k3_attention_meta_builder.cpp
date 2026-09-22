/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta_builder.h"

#include <fmt/core.h>

#include "device/device_utils.h"
#ifdef ENABLE_CUDA
#  include "kernels/nvidia/kda_kernel_wrapper.h"
#else
constexpr int kKdaChunkSize = 64;
#endif
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

// Resolve layer_mamba_kv_cache_ptr_tensor at first Prepare: slot 0 = total_block_num,
// per-layer conv/recurrent offsets → absolute pointers.
void InitMambaBasePointersIfNeeded(KimiK3SharedAttentionMeta& kimi_shared) {
  if (kimi_shared.layer_mamba_kv_cache_ptr_initialized) {
    return;
  }

  KLLM_CHECK_WITH_INFO(kimi_shared.mamba_state_buffer.GetPtr<void>() != nullptr,
                       "KimiK3SharedAttentionMeta::mamba_state_buffer is not allocated (Init was not called).");

  kimi_shared.layer_mamba_kv_cache_ptr_initialized = true;

  // Total slots = capacity * decode_token_num, derived from the buffer shape.
  const int64_t mamba_pool_block_num =
      static_cast<int64_t>(kimi_shared.mamba_state_buffer.shape[0] * kimi_shared.mamba_state_buffer.shape[1]);

  int64_t* mamba_meta = kimi_shared.layer_mamba_kv_cache_ptr_tensor.GetPtr<int64_t>();
  mamba_meta[0] = mamba_pool_block_num;

  int64_t* layer_mamba_ptr = mamba_meta + 1;
  const uintptr_t cache_base = reinterpret_cast<uintptr_t>(kimi_shared.mamba_state_buffer.GetPtr<uint8_t>());

  KLLM_LOG_INFO << fmt::format("init KimiK3 mamba pool base_ptr={} total_block_num={}",
                               reinterpret_cast<const void*>(cache_base), mamba_pool_block_num);

  for (int i = 0; i < kimi_shared.layer_num_on_node; ++i) {
    layer_mamba_ptr[0] = static_cast<int64_t>(cache_base + static_cast<uintptr_t>(layer_mamba_ptr[0]));  // conv
    layer_mamba_ptr[1] = static_cast<int64_t>(cache_base + static_cast<uintptr_t>(layer_mamba_ptr[1]));  // recurrent
    layer_mamba_ptr += 2;
  }
}

}  // namespace

// ── Flash builder ──────────────────────────────────────────────────────────

void KimiK3FlashAttentionMetaBuilder::Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta,
                                            size_t dp_total_prefix_len) {
  // Inherit full DeepSeekV3 flash build: MLA + DSA + Indexer prepare steps.
  DeepSeekV3FlashAttentionMetaBuilder::Build(meta, shared_meta, dp_total_prefix_len);

  // kNextN is the extra MTP layer, not backbone verify. Do not reset or
  // cursor-advance the KDA mamba slots owned by kMain.
  if (config_.run_mode == RunMode::kNextN) return;

  auto& kimi_shared = static_cast<KimiK3SharedAttentionMeta&>(shared_meta);
  InitMambaBasePointersIfNeeded(kimi_shared);

  auto& kda_meta = static_cast<KimiK3FlashAttentionMeta&>(meta);
  PrepareStateIndices(kda_meta, kimi_shared);
  PrepareConv1D(kda_meta, kimi_shared);
  ResetFreshStateSlots(kda_meta, kimi_shared);
  PrepareChunkKDA(kda_meta, kimi_shared);

  // The standard builder records this event before the KDA-specific H2D
  // uploads above. Re-record it so CommonModel's existing compute-stream wait
  // also covers state indices, initial-state flags, and chunk metadata.
  EventRecord(config_.rotary_embedding_event, config_.context->device->GetH2DStream());
}

void KimiK3FlashAttentionMetaBuilder::PrepareStateIndices(KimiK3FlashAttentionMeta& meta,
                                                          KimiK3SharedAttentionMeta& kimi_shared) {
  auto* slot_resource = kimi_shared.slot_resource_;
  KLLM_CHECK_WITH_INFO(slot_resource != nullptr,
                       "PrepareStateIndices: slot_resource_ is null "
                       "(WireInflightResources not called).");
  const size_t batch_size = meta.dp_reqs.size();

  auto& state_indices_host = meta.state_indices_host;
  state_indices_host.resize(batch_size);

  for (size_t i = 0; i < batch_size; ++i) {
    const int slot_id = slot_resource->Get(meta.dp_reqs[i]->req_id);
    state_indices_host[i] =
        slot_id * kimi_shared.mamba_state_buffer.shape[1];  // [s * decode_token_num, (s + 1) * decode_token_num)
  }

  // Slice view from the shared tensor, then upload host data.
  meta.state_indices_tensor =
      kimi_shared.state_indices_tensor.GetView({state_indices_host.size()}, kimi_shared.state_indices_tensor.shape[0]);
  kimi_shared.state_indices_tensor.shape[0] += meta.state_indices_tensor.GetElementNumber();
  MemcpyAsync(meta.state_indices_tensor.GetPtr<void>(), state_indices_host.data(),
              state_indices_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());
}

void KimiK3FlashAttentionMetaBuilder::PrepareConv1D(KimiK3FlashAttentionMeta& meta,
                                                    KimiK3SharedAttentionMeta& kimi_shared) {
  const size_t batch_size = meta.dp_reqs.size();

  auto& has_initial_state_host = meta.has_initial_state_host;
  has_initial_state_host.resize(batch_size);

  int max_extend_len = 0;
  for (size_t i = 0; i < batch_size; ++i) {
    const auto* req = meta.dp_reqs[i];
    const int extend_len = static_cast<int>(req->GetInputIdsLength());
    if (extend_len > max_extend_len) {
      max_extend_len = extend_len;
    }
    has_initial_state_host[i] = (req->prefix_cache_len > 0) ? 1 : 0;
  }
  meta.max_extend_len_host = max_extend_len;

  meta.has_initial_state_tensor = kimi_shared.has_initial_state_tensor.GetView(
      {has_initial_state_host.size()}, kimi_shared.has_initial_state_tensor.shape[0]);
  kimi_shared.has_initial_state_tensor.shape[0] += meta.has_initial_state_tensor.GetElementNumber();
  MemcpyAsync(meta.has_initial_state_tensor.GetPtr<void>(), has_initial_state_host.data(),
              has_initial_state_host.size() * sizeof(uint8_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());
}

// ForwardPrefill 两条路径不一样：
// - conv 有 has_initial_state。false 时 prior window 自填 0，不读上一请求留下的 conv，所以 conv 不用 memset。
// - chunk SSM 没有这个 flag。USE_INITIAL_STATE 编译期为 True，按 state_indices 把 slot 当 h0 读入；
//   不清零的话，上一请求的 recurrent 会混进这次计算。
// 不能把 USE_INITIAL_STATE 改成 False：那表示所有序列从全 0 的 h0 起步、完全不读 slot，prefix 和 decode 都会坏。
void KimiK3FlashAttentionMetaBuilder::ResetFreshStateSlots(const KimiK3FlashAttentionMeta& meta,
                                                           KimiK3SharedAttentionMeta& kimi_shared) {
  const size_t batch_size = meta.dp_reqs.size();
  const size_t decode_token_num = kimi_shared.mamba_state_buffer.shape[1];
  const size_t state_block_size = kimi_shared.mamba_state_buffer.shape[2];
  auto* state_base = kimi_shared.mamba_state_buffer.GetPtr<uint8_t>();
  Stream& stream = config_.context->device->GetPrimaryComputeStream();
  for (size_t i = 0; i < batch_size; ++i) {
    if (meta.has_initial_state_host[i] != 0) {
      continue;
    }
    const int32_t state_index = meta.state_indices_host[i];
    MemsetAsync(state_base + static_cast<size_t>(state_index) * state_block_size, 0,
                decode_token_num * state_block_size, stream);
  }
}

void KimiK3FlashAttentionMetaBuilder::PrepareChunkKDA(KimiK3FlashAttentionMeta& meta,
                                                      KimiK3SharedAttentionMeta& kimi_shared) {
  constexpr int kChunkSize = kKdaChunkSize;
  const size_t batch_size = meta.dp_reqs.size();

  auto& chunk_offsets_host = meta.chunk_offsets_host;
  auto& chunk_indices_host = meta.chunk_indices_host;
  chunk_offsets_host.resize(batch_size + 1);
  chunk_indices_host.clear();

  chunk_offsets_host[0] = 0;
  for (size_t i = 0; i < batch_size; ++i) {
    const int extend_len = static_cast<int>(meta.dp_reqs[i]->GetInputIdsLength());
    const int num_chunks = (extend_len + kChunkSize - 1) / kChunkSize;
    chunk_offsets_host[i + 1] = chunk_offsets_host[i] + num_chunks;
    for (int c = 0; c < num_chunks; ++c) {
      chunk_indices_host.push_back(static_cast<int32_t>(i));  // seq_idx
      chunk_indices_host.push_back(c);                        // local chunk_idx
    }
  }
  meta.num_chunks_host = chunk_offsets_host.back();

  auto stream = config_.context->device->GetH2DStream();
  meta.chunk_offsets_tensor =
      kimi_shared.chunk_offsets_tensor.GetView({chunk_offsets_host.size()}, kimi_shared.chunk_offsets_tensor.shape[0]);
  kimi_shared.chunk_offsets_tensor.shape[0] += meta.chunk_offsets_tensor.GetElementNumber();
  MemcpyAsync(meta.chunk_offsets_tensor.GetPtr<void>(), chunk_offsets_host.data(),
              chunk_offsets_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
  meta.chunk_indices_tensor = kimi_shared.chunk_indices_tensor.GetView({static_cast<size_t>(meta.num_chunks_host), 2},
                                                                       kimi_shared.chunk_indices_tensor.shape[0]);
  kimi_shared.chunk_indices_tensor.shape[0] += meta.chunk_indices_tensor.GetElementNumber();
  MemcpyAsync(meta.chunk_indices_tensor.GetPtr<void>(), chunk_indices_host.data(),
              chunk_indices_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
}

// ── Paged builder ──────────────────────────────────────────────────────────

void KimiK3PagedAttentionMetaBuilder::Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) {
  // Inherit full DeepSeekV3 paged build: MLA + DSA + Indexer prepare steps.
  DeepSeekV3PagedAttentionMetaBuilder::Build(meta, shared_meta);

  if (config_.run_mode == RunMode::kNextN) return;

  auto& kimi_shared = static_cast<KimiK3SharedAttentionMeta&>(shared_meta);
  InitMambaBasePointersIfNeeded(kimi_shared);

  auto& kimi_meta = static_cast<KimiK3PagedAttentionMeta&>(meta);
  PrepareStateIndices(kimi_meta, kimi_shared);

  // Extend the standard paged-attention event to include KDA state indices.
  EventRecord(config_.rotary_embedding_event, config_.context->device->GetH2DStream());
}

void KimiK3PagedAttentionMetaBuilder::PrepareStateIndices(KimiK3PagedAttentionMeta& meta,
                                                          KimiK3SharedAttentionMeta& kimi_shared) {
  auto* slot_resource = kimi_shared.slot_resource_;
  KLLM_CHECK_WITH_INFO(slot_resource != nullptr,
                       "PrepareStateIndices: slot_resource_ is null "
                       "(WireInflightResources not called).");
  const size_t batch_size = meta.dp_reqs.size();
  const size_t tokens_per_request = meta.q_seq_len;
  const size_t state_group_size = kimi_shared.mamba_state_buffer.shape[1];
  // A paged row never exceeds its state group: state_group_size is GetDecodeTokenNumThreshold(), and
  // paged classification requires input_ids_len <= that same threshold.
  KLLM_CHECK_WITH_INFO(
      tokens_per_request >= 1 && tokens_per_request <= state_group_size,
      fmt::format("KDA paged q_seq_len {} is out of range; expected [1, {}].", tokens_per_request, state_group_size));
  // q_seq_len==1: decode or a one-token context tail, only state_indices.
  // q_seq_len>1: the verify chain kernel, which also needs state_group_indices and cu_seqlens. This
  // names the kernel path, not the kind of request: such a bucket holds target verifications when
  // q_seq_len==state_group_size, and context tails otherwise.
  const bool verify = tokens_per_request > 1;

  auto& state_indices_host = meta.state_indices_host;
  state_indices_host.resize(batch_size);
  if (verify) {
    meta.state_group_indices_host.resize(batch_size);
  }
  meta.commit_dst_indices_host.clear();
  meta.commit_dst_indices_tensor.shape = {0};

  for (size_t i = 0; i < batch_size; ++i) {
    const ForwardRequest* req = meta.dp_reqs[i];
    const int slot_id = slot_resource->Get(req->req_id);
    const size_t group_base = static_cast<size_t>(slot_id) * state_group_size;
    const bool is_context = req->infer_stage == InferStage::kContext;
    // Every token of a context request is final, so it reads the group's line 0. Only a speculative
    // request carries an accept count, which addresses one of the previous step's checkpoint lines.
    size_t committed_index = 0;
    if (!is_context) {
      KLLM_CHECK_WITH_INFO(tokens_per_request == 1 || (state_group_size > 1 && tokens_per_request == state_group_size),
                           fmt::format("KDA paged speculative q_seq_len {} is unsupported; expected 1 or {}.",
                                       tokens_per_request, state_group_size));
      KLLM_CHECK_WITH_INFO(
          req->num_accepted_tokens >= 1 && static_cast<size_t>(req->num_accepted_tokens) <= state_group_size,
          fmt::format("KDA paged num_accepted_tokens {} is out of range; expected [1, {}].", req->num_accepted_tokens,
                      state_group_size));
      committed_index = static_cast<size_t>(req->num_accepted_tokens - 1);
    }
    state_indices_host[i] = static_cast<int32_t>(group_base + committed_index);
    if (!verify) {
      continue;
    }
    // Keep checkpoints for every row; context rows also commit their final state.
    meta.state_group_indices_host[i] = slot_id;
    if (is_context) {
      if (meta.commit_dst_indices_host.empty()) {
        meta.commit_dst_indices_host.assign(batch_size, -1);
      }
      meta.commit_dst_indices_host[i] = static_cast<int32_t>(group_base);
    }
  }

  // The shared shape is an append cursor, not the allocation capacity. Check
  // all paged views before submitting any H2D copy for this bucket.
  const size_t max_batch = config_.runtime_config.max_batch_size;
  const auto fits = [](size_t offset, size_t rows, size_t capacity) {
    return offset <= capacity && rows <= capacity - offset;
  };
  KLLM_CHECK_WITH_INFO(fits(kimi_shared.state_indices_tensor.shape[0], batch_size, max_batch),
                       "KDA paged state index capacity exceeded");
  if (verify) {
    KLLM_CHECK_WITH_INFO(fits(kimi_shared.state_group_indices_tensor.shape[0], batch_size, max_batch) &&
                             fits(kimi_shared.verify_cu_seqlens_tensor.shape[0], batch_size + 1, 2 * max_batch),
                         "KDA paged chain metadata capacity exceeded");
    KLLM_CHECK_WITH_INFO(meta.commit_dst_indices_host.empty() ||
                             fits(kimi_shared.commit_dst_indices_tensor.shape[0], batch_size, max_batch),
                         "KDA context commit capacity exceeded");
  }

  // Slice view from the shared tensor, then upload host data.
  meta.state_indices_tensor =
      kimi_shared.state_indices_tensor.GetView({state_indices_host.size()}, kimi_shared.state_indices_tensor.shape[0]);
  kimi_shared.state_indices_tensor.shape[0] += meta.state_indices_tensor.GetElementNumber();
  MemcpyAsync(meta.state_indices_tensor.GetPtr<void>(), state_indices_host.data(),
              state_indices_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());

  if (!verify) {
    return;
  }

  if (!meta.commit_dst_indices_host.empty()) {
    meta.commit_dst_indices_tensor =
        kimi_shared.commit_dst_indices_tensor.GetView({batch_size}, kimi_shared.commit_dst_indices_tensor.shape[0]);
    kimi_shared.commit_dst_indices_tensor.shape[0] += batch_size;
    MemcpyAsync(meta.commit_dst_indices_tensor.GetPtr<void>(), meta.commit_dst_indices_host.data(),
                batch_size * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, config_.context->device->GetH2DStream());
  }

  meta.state_group_indices_tensor =
      kimi_shared.state_group_indices_tensor.GetView({batch_size}, kimi_shared.state_group_indices_tensor.shape[0]);
  kimi_shared.state_group_indices_tensor.shape[0] += meta.state_group_indices_tensor.GetElementNumber();
  MemcpyAsync(meta.state_group_indices_tensor.GetPtr<void>(), meta.state_group_indices_host.data(),
              meta.state_group_indices_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());

  meta.cu_seqlens_host.resize(batch_size + 1);
  for (size_t i = 0; i <= batch_size; ++i) {
    meta.cu_seqlens_host[i] = i * tokens_per_request;
  }
  meta.cu_seqlens_tensor =
      kimi_shared.verify_cu_seqlens_tensor.GetView({batch_size + 1}, kimi_shared.verify_cu_seqlens_tensor.shape[0]);
  kimi_shared.verify_cu_seqlens_tensor.shape[0] += meta.cu_seqlens_tensor.GetElementNumber();
  MemcpyAsync(meta.cu_seqlens_tensor.GetPtr<void>(), meta.cu_seqlens_host.data(),
              meta.cu_seqlens_host.size() * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE,
              config_.context->device->GetH2DStream());
}

}  // namespace ksana_llm
