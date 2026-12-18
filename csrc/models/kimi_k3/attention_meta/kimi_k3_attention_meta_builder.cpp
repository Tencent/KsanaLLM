/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta_builder.h"

#include <fmt/core.h>

#include <algorithm>

#include "device/device_utils.h"
#ifdef ENABLE_CUDA
#  include "kernels/nvidia/kda_kernel_wrapper.h"
#else
constexpr int kKdaChunkSize = 64;
#endif
#include "models/kimi_k3/attention_meta/kimi_k3_compressor_slot_resource.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

// FA 全局块号 → 快照池 mem block id（取 SWA 窗口绑定表）；不在窗口返回 -1。
int32_t LookupSwaMemId(const ForwardRequest& req, size_t fa_block) {
  const auto& offs = req.swa_kv_cache_block_idx_offsets;
  const auto& blks = req.swa_kv_cache_blocks;
  const size_t n = std::min(offs.size(), blks.size());
  for (size_t i = 0; i < n; ++i) {
    if (offs[i] == fa_block) {
      return static_cast<int32_t>(blks[i]);
    }
  }
  return -1;
}

// 块没绑定快照槽（SWA 池按 swa_block_num_ratio 只覆盖一部分块）时跳过本块的快照，
// 留 DEBUG 日志便于对账；命中侧缺槽会硬失败，所以这里不必用 WARNING。
void LogBlockWithoutSnapshotSlot(const char* phase, int64_t req_id, size_t pos) {
  KLLM_LOG_DEBUG << fmt::format("KDA snapshot {} skipped: req {} pos {} has no bound snapshot slot.", phase,
                                req_id, pos);
}

// 填充本步的 state 快照任务表（flash/paged 两个 builder 共用）。
//
// 背景：KDA 的 state 池按 [slot][version][block] 排布，一个 slot 有 decode_token_num 个 version
// （MTP 关闭时 1 个，开启时 1+mtp）。任务表里存的是 state 池的行下标，一行就是一个 [conv|rec]
// 整块，所以搬运时不必再区分 version。
//
// 恢复（快照 → working）：本请求的第一个 forward 且 prefix_cache_len > 0，说明 KV 前缀被复用，
//   state 必须回到该前缀末尾。目标行 = 本次前向读取初始状态的那一行
//   （paged 为 slot*S + committed_index，prefill 为 slot*S）。
// 发布（working → 快照）：只在 FA 块末发布，块大小取 block_token_num（KDA 的 state 算子分块仍是
//   kKdaChunkSize；因为 block_token_num 必须是它的整数倍，块末取到的 state 仍是合法的 chunk 末态）。
//   MTP 开启时一次 decode 会送 1+mtp 个 token 做链式校验，第 j 个 token 之后的状态存在第 j 个
//   version 行，位置是 skip+1+j，此时逐行发布；其它情况只发最后一行。
//   上下文请求（infer_stage == kContext）不走逐行：链式校验结束会把最终状态写回第 0 行，
//   逐行发第 0 行会发成"第 1 个 token 之后"的状态，故调用方传 mtp_version_rows=0 让它只在终点发一次。
// 前缀命中却找不到快照时直接报错：只复用 KV 而不恢复 state 会让模型静默输出错误结果。
void FillKdaSnapshotTasks(KimiK3SharedAttentionMeta& shared, const ForwardRequest& req, int32_t working_row,
                          int32_t version_row_base, size_t block_token_num, size_t end_state_pos,
                          int mtp_version_rows, bool snapshot_enabled) {
  if (!snapshot_enabled) {
    return;
  }
  // Snapshot enabled but no publish layout means this linear-attn implementation has no state snapshot path:
  // the hit side would then never see a published marker and silently keep every cross-request hit at 0.
  KLLM_CHECK_WITH_INFO(shared.snapshot_layout != nullptr,
                       "linear-attn prefix cache is enabled but the model provides no KDA snapshot layout; its "
                       "state can never be published, so prefix hits would stay at 0.");
  KLLM_CHECK_WITH_INFO(block_token_num > 0 && block_token_num % kKdaChunkSize == 0,
                       fmt::format("KDA snapshot requires block_token_num % {} == 0, got {}", kKdaChunkSize,
                                   block_token_num));
  if (req.swa_block_base_addr != nullptr) {
    shared.swa_snapshot_base = req.swa_block_base_addr;
    shared.swa_pool_block_num = req.swa_pool_block_num;
  }
  const size_t skip = req.GetSkipTokenNum();
  // 首个 forward 询问一次即消费；先取再看 skip，避免短路漏掉这一次。
  const bool first_forward = shared.slot_resource_->TakeFirstForward(req.req_id);
  if (first_forward && req.prefix_cache_len > 0) {
    // skip 必须按块对齐：否则 skip / block_token_num - 1 会向下取整到上一块，
    // 恢复出的是"块边界"的 state，而请求需要的是 skip 位置的 state。
    KLLM_CHECK_WITH_INFO(skip % block_token_num == 0,
                         fmt::format("KDA prefix cache hit length {} must align with block_token_num {}.", skip,
                                     block_token_num));
    const int32_t mem = LookupSwaMemId(req, skip / block_token_num - 1);
    // 命中前缀但没有绑定快照（例如绑定已被回收）时不能只复用 KV：state 不恢复会静默算错。
    KLLM_CHECK_WITH_INFO(mem >= 0, fmt::format("KDA req {} hits a {}-token prefix without a bound state snapshot.",
                                               req.req_id, skip));
    shared.snapshot_restore_tasks.push_back({working_row, mem, /*src_row=*/0});
  }

  if (mtp_version_rows > 0) {
    // 链式校验：第 j 个 version 行存的是吃完第 j 个 token 之后的状态，位置 = skip+1+j。
    for (int j = 0; j < mtp_version_rows; ++j) {
      const size_t pos = skip + 1 + static_cast<size_t>(j);
      if (pos % block_token_num != 0) {
        continue;
      }
      const int32_t mem = LookupSwaMemId(req, pos / block_token_num - 1);
      if (mem < 0) {
        LogBlockWithoutSnapshotSlot("publish", req.req_id, pos);
        continue;
      }
      shared.snapshot_publish_tasks.push_back({version_row_base + j, mem, /*src_row=*/0});
    }
    return;
  }
  if (end_state_pos > 0 && end_state_pos % block_token_num == 0) {
    const int32_t mem = LookupSwaMemId(req, end_state_pos / block_token_num - 1);
    if (mem < 0) {
      LogBlockWithoutSnapshotSlot("publish", req.req_id, end_state_pos);
      return;
    }
    shared.snapshot_publish_tasks.push_back({working_row, mem, /*src_row=*/0});
    return;
  }
  // 最后不满一块的尾巴和前面的 token 同一次发射（与关掉 prefix cache 时同样的 launch 形状），
  // 尾巴里刚写满的块没有对应的 state 快照，由 LinearAttnShareableTokens 挡在 radix 之外。
  // 正常路径每次请求都会走到这里，用 INFO 便于对账；真正危险的是“块已入库却没有快照”，
  // 那条由命中侧的 KLLM_CHECK 兜底。
  if (skip / block_token_num < end_state_pos / block_token_num) {
    KLLM_LOG_INFO << fmt::format(
        "KDA req {} tail chunk completes inside block: skip={} end={} block={}; its filled blocks stay out of "
        "the radix tree.",
        req.req_id, skip, end_state_pos, block_token_num);
  }
}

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
    const ForwardRequest* req = meta.dp_reqs[i];
    const int slot_id = slot_resource->Get(req->req_id);
    state_indices_host[i] = kimi_shared.SlotGroupBaseRow(slot_id);
    // 快照任务表：prefill 只在终点发布一次；working 行号 = state_indices（该请求读初始状态的行）。
    FillKdaSnapshotTasks(kimi_shared, *req, state_indices_host[i], state_indices_host[i],
                         config_.runtime_config.attn_backend_config.block_token_num,
                         /*end_state_pos=*/req->GetSkipTokenNum() + req->GetInputIdsLength(),
                         /*mtp_version_rows=*/0,
                         /*snapshot_enabled=*/config_.runtime_config.linear_attn_snapshot_enabled);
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
    meta.state_group_base_rows_host.resize(batch_size);
  }
  meta.commit_dst_indices_host.clear();
  meta.commit_dst_indices_tensor.shape = {0};

  for (size_t i = 0; i < batch_size; ++i) {
    const ForwardRequest* req = meta.dp_reqs[i];
    const int slot_id = slot_resource->Get(req->req_id);
    const size_t group_base = static_cast<size_t>(kimi_shared.SlotGroupBaseRow(slot_id));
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
    // 快照任务表：decode 每步都可能跨 64 边界；working 行号 = state_indices
    // （paged 是 slot*S+committed_index，不是 slot*S）。
    // MTP 链式校验（非上下文请求）逐 version 行发布：行 = slot*S+j，位置 = skip+1+j。
    const bool mtp_chain = !is_context && verify && state_group_size > 1;
    FillKdaSnapshotTasks(kimi_shared, *req, state_indices_host[i], static_cast<int32_t>(group_base),
                         config_.runtime_config.attn_backend_config.block_token_num,
                         /*end_state_pos=*/static_cast<size_t>(std::max(req->kv_cached_token_num, 0)) +
                             req->GetInputIdsLength(),
                         /*mtp_version_rows=*/mtp_chain ? static_cast<int>(tokens_per_request) : 0,
                         /*snapshot_enabled=*/config_.runtime_config.linear_attn_snapshot_enabled);
    if (!verify) {
      continue;
    }
    // Keep checkpoints for every row; context rows also commit their final state.
    meta.state_group_indices_host[i] = slot_id;
    meta.state_group_base_rows_host[i] = static_cast<int32_t>(group_base);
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
