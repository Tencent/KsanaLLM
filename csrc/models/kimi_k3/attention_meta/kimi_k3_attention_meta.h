/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cassert>

#include "layers/kda_attention_layer.h"
#include "models/deepseek_v3/attention_meta/deepseek_v3_attention_meta.h"

namespace ksana_llm {

// Forward declaration.
class CompressorSlotResource;
class KimiK3CompressorSlotResource;
class KDAStateLayout;

// KimiK3 shared attention meta — inherits all DeepSeekV3 shared tensors.
// KDA seqlen tables are [N+1] for one packed flash batch or one paged verify bucket.
// Do not reuse inherited MLA/MHA backings: kv_cache_offset / mla.num_splits are
// [B+1+T] (flash plus every q_seq_len bucket), chunk_kv_cu_seq_lens is [2B]
// singleton {0,len}, indexer cu_seq_len_* is per-token.
struct KimiK3SharedAttentionMeta : public DeepSeekV3SharedAttentionMeta {
  // Pre-allocated shared backing tensors (per-batch views are sliced from these)
  Tensor state_indices_tensor;        // DEVICE, INT32, [B]
  Tensor has_initial_state_tensor;    // DEVICE, BOOL, [B]
  Tensor chunk_offsets_tensor;        // DEVICE, INT32, [B+1]
  Tensor chunk_indices_tensor;        // DEVICE, INT32, [max_num_chunks, 2]
  Tensor state_group_indices_tensor;  // DEVICE, INT32, [B]
  Tensor commit_dst_indices_tensor;   // DEVICE, INT32, [B], only buckets with context commits
  Tensor verify_cu_seqlens_tensor;    // DEVICE, UINT64, [2B], one [N+1] run per multi-token bucket

  int layer_num_on_node = 0;
  bool layer_mamba_kv_cache_ptr_initialized = false;
  // layout: slot 0 = total_block_num (lazy), slot 1+2*i = conv ptr, slot 1+2*i+1 = recurrent ptr.
  // Per-layer values are offsets at Init, resolved to pointers at Prepare time.
  Tensor layer_mamba_kv_cache_ptr_tensor;  // HOST, INT64, [1 + 2 * layer_num_on_node]

  // Logical slots map to physical groups through SlotGroupBaseRow; each group holds decode_token_num versions.
  Tensor mamba_state_buffer;  // DEVICE, BYTES, [slot_pool_capacity + reserve, decode_token_num, block_cache_size]

  // Kunlun MTP reserves a physical group for the vendor's row-0 sentinel, without removing a logical slot.
  int32_t state_group_reserve{0};
  int32_t SlotGroupBaseRow(int slot_id) const {
    // Debug-only: the caller passes a logical slot, the offset comes from the reserve, and rows are
    // (capacity + reserve). Any of the three being off silently addresses another slot's state.
    assert(slot_id >= 0 && (mamba_state_buffer.shape.empty() ||
                            static_cast<size_t>(slot_id) + static_cast<size_t>(state_group_reserve) <
                                mamba_state_buffer.shape[0]));
    return (slot_id + state_group_reserve) * static_cast<int32_t>(mamba_state_buffer.shape[1]);
  }

  // Reuse slot resource from the deepseek-v4 compressor, plus the first-forward latch.
  KimiK3CompressorSlotResource* slot_resource_ = nullptr;

  // state 快照（prefix cache）：任务表由 builder 每步填，首个 KDA 层 restore、末个 publish。
  struct KdaSnapshotTask {
    int32_t working_slot;  // working 池的绝对版本行号；Kunlun MTP 保留物理第 0 组
    int32_t swa_mem_id;    // 快照池 mem block id（>=0）
    // 多版本布局里要搬的版本行；KDA 走 slot-major（任务表已写绝对行号），恒 0，
    // 字段保留供后续按版本行取源。
    int32_t src_row = 0;
  };
  static_assert(sizeof(KdaSnapshotTask) == 3 * sizeof(int32_t), "KDA 任务表整块直传 device，布局必须无填充");
  std::vector<KdaSnapshotTask> snapshot_restore_tasks;  // forward 开头：快照 → working
  std::vector<KdaSnapshotTask> snapshot_publish_tasks;  // forward 末尾：working → 快照
  KDAStateLayout* snapshot_layout = nullptr;            // "SWA-cache" 布局；null = 特性关
  void* swa_snapshot_base = nullptr;                    // 快照池 base（每步从请求的 SWA 基址刷新）
  int64_t swa_pool_block_num = 0;                       // 快照池块数，搬运前用来校验 mem id 不越界
  Tensor snapshot_tasks_buf;                            // DEVICE INT32 [max_batch_size, 3]；特性关时不分配

  // allocate_mamba_state is false on the speculative draft slot. NextN does not run
  // KDA, and that slot's builder returns before touching this buffer.
  virtual void Init(const RuntimeConfig& runtime_config, int layer_num_on_node, int rank,
                    std::shared_ptr<BaseModelCacheLayout> block_cache_layout, bool allocate_mamba_state = true);
};

struct KimiK3FlashAttentionMeta : public DeepSeekV3FlashAttentionMeta {
  // Mamba state indices: per-request mamba_kv_cache_block_id.
  Tensor state_indices_tensor;  // [batch], int32, device
  std::vector<int32_t> state_indices_host;

  // For causal conv1d.
  int max_extend_len_host{0};       // scalar, host — max(req.GetInputIdsLength()) across batch
  Tensor has_initial_state_tensor;  // [batch], bool, device — prefix_cache_len > 0 per request
  std::vector<uint8_t> has_initial_state_host;

  // For KDA chunked prefill (chunk_kda).
  Tensor chunk_indices_tensor;  // [num_chunks, 2], int32, device — (seq_idx, local_chunk_idx)
  Tensor chunk_offsets_tensor;  // [B+1], int32, device — one flash batch, prefix-sum of ceil(seqlen/BT)
  std::vector<int32_t> chunk_indices_host;
  std::vector<int32_t> chunk_offsets_host;
  int num_chunks_host{0};  // scalar, host — total chunks across batch
};

struct KimiK3PagedAttentionMeta : public DeepSeekV3PagedAttentionMeta {
  // Source full-state line selected by request slot and state version.
  Tensor state_indices_tensor;  // [batch], int32, device
  std::vector<int32_t> state_indices_host;

  // Chain destination request groups and packed sequence offsets.
  Tensor state_group_indices_tensor;  // [batch], int32, device
  std::vector<int32_t> state_group_indices_host;
  std::vector<int32_t> state_group_base_rows_host;  // Physical group heads for the Kunlun chain row plan.
  Tensor cu_seqlens_tensor;  // view into verify_cu_seqlens_tensor, [batch + 1]
  std::vector<uint64_t> cu_seqlens_host;

  // Physical canonical line per context row, -1 per verification row. Empty
  // for buckets without context commits; the chain kernels commit on the last step.
  Tensor commit_dst_indices_tensor;  // DEVICE, INT32, [batch] or [0]
  std::vector<int32_t> commit_dst_indices_host;
};

}  // namespace ksana_llm
