/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "layers/batch_meta_upload.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h"
#include "runtime/forward_request.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Fixed V4.1 SWA window; Init validates dsv4_attn->sliding_window against this size.
inline constexpr int kDsv41SwaSize = 128;

// Views and persistent H2D staging for all requests in one DP group.
struct Dsv41MqaBatchMeta {
  enum class Type { kPrefill, kDecode };

  Type type = Type::kDecode;
  bool noncausal = false;
  // Preparation was enqueued for this batch; Prepare skips repeated calls.
  // This does not indicate device completion.
  bool prepared = false;

  size_t token_num = 0;
  size_t token_offset = 0;

  std::vector<const ForwardRequest*> requests;

  Tensor positions_tensor;
  Tensor raw_out_loc_tensor;
  Tensor window_indices_tensor;

  Tensor positions_host;
  Tensor raw_out_loc_host;

#if defined(HAS_SM120) || defined(HAS_SM120A)
  // Immutable SWA views, independent of layer-specific C1/C2 top-k.
  Tensor sm120_swa_indices_tensor;
  Tensor sm120_swa_lengths_tensor;
#endif

  // tile_scheduler_metadata & num_splits sliced from the shared pool per batch
  Tensor c0_tile_scheduler_metadata;
  Tensor c0_num_splits;
  Tensor c1_tile_scheduler_metadata;
  Tensor c1_num_splits;
  Tensor c2_tile_scheduler_metadata;
  Tensor c2_num_splits;

  void Reset() { *this = Dsv41MqaBatchMeta(); }
};

// Owns V4.1 MQA storage, batch metadata and per-layer cache geometry. It must outlive
// metadata views, asynchronous copies and layer calls.
struct MqaV41SharedAttentionMeta {
 public:
  // Prepare the whole batch once; prefill and decode view their respective token rows.
  Dsv41MqaBatchMeta batch;
  Dsv41MqaBatchMeta prefill;
  Dsv41MqaBatchMeta decode;

  size_t swa_width_capacity = kDsv41SwaSize;

  // Starts a new batch, resetting owned metadata and binding prefill/decode views.
  void Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id, bool noncausal);

  // Prepares batch and its bound prefill/decode views once per Partition.
  // Repeated calls are no-ops.
  void Prepare(Stream& stream);

  // SWA pool pointer table, layout:
  //   slot 0       : device_block_num (int64), filled by ResolveSwaBasePointers
  //   slot 1       : swa_block_size   (int64), filled by Init
  //   slot 2..2+N-1: per-layer SWA base — offsets after Init, absolute pointers after
  //                   ResolveSwaBasePointers (must run once at executor startup)
  Tensor layer_swa_kv_cache_ptr_tensor;  // HOST, INT64, [2 + layer_num_on_node]

  // Fixed-capacity backing tensors; active ranges live in batch/prefill/decode views.
  Tensor positions_tensor;       // DEVICE, INT64, [max_token_num]
  Tensor raw_out_loc_tensor;     // DEVICE, INT32, [max_token_num]
  Tensor window_indices_tensor;  // DEVICE, INT32, [max_token_num, swa_width_capacity]
#if defined(HAS_SM120) || defined(HAS_SM120A)
  // Backing storage belongs to the same model-input owner as the original indices.
  Tensor sm120_swa_indices_tensor;
  Tensor sm120_swa_lengths_tensor;
  bool reuse_sm120_swa_metadata = false;
#endif

  // Decode and prefill schedulers, in that order, for each cache geometry.
  std::array<Tensor, 2> c0_tile_scheduler_metadatas;
  Tensor c0_num_splits_tensor;
  std::array<Tensor, 2> c1_tile_scheduler_metadatas;
  Tensor c1_num_splits_tensor;
  std::array<Tensor, 2> c2_tile_scheduler_metadatas;
  Tensor c2_num_splits_tensor;

  // Configuration (set by Init, read-only during Prepare*)
  int layer_num_on_node = 0;
  int swa_block_size = 0;
  int block_token_num = 0;
  bool layer_kv_cache_ptr_initialized = false;

  // Allocates all tensors and initialises configuration. No-op when dsv41_attn is nullptr.
  void Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config, int layer_num_on_node,
            int layer_start_on_node, BaseModelCacheLayout& cache_layout);

  // Resets shared tensor write cursors before each batch.
  void ResetCursor();

  // Resolves SWA pool base addresses eagerly.
  bool NeedsSwaBasePointers() const { return layer_num_on_node > 0 && !layer_kv_cache_ptr_initialized; }
  Status ResolveSwaBasePointers(const void* pool_base, int64_t pool_block_num);
  // Binds a resolved owner's SWA cache once; query storage remains independent.
  Status BindSwaCacheFrom(const MqaV41SharedAttentionMeta& source);

 private:
  // Prefill uses B=1, Q=T; decode uses B=T, Q=1 regardless of request width.
  void BindBatchViews(const std::vector<const ForwardRequest*>& requests, Dsv41MqaBatchMeta::Type type,
                      size_t token_offset, const Dsv41MqaBatchMeta& batch, Dsv41MqaBatchMeta& meta);

  BatchMetaUpload upload_;

  // Per-batch upload views used only by the SWA preparation kernel; empty for zero-token batches.
  Tensor cu_extend_lens_tensor_;
  Tensor cu_extend_lens_host_;
  Tensor swa_prefix_tail_block_indices_tensor_;
  Tensor swa_prefix_tail_block_indices_host_;

  bool global_prefill_ = false;

  size_t num_splits_capacity_ = 0;
};

// Maps a logical token position to its physical slot in the SWA pool.
// Assumes swa_kv_cache_block_idx_offsets are contiguous (offsets[i] == offsets[0] + i).
// Returns -1 when token_pos falls outside the allocated SWA window; that is also how the
// encoder-replay floor is expressed — the request only binds SWA blocks from the replay start
// onwards, so every position below it resolves to -1 and the kernels skip those slots.
// Shared by the V4.1 MQA meta builders and unit tests.
inline int V41SwaPoolTokenPos(const std::vector<int>& swa_block_ids, const std::vector<size_t>& swa_block_idx_offsets,
                              int token_pos, int block_token_num) {
  if (token_pos < 0) return -1;
  if (swa_block_idx_offsets.empty()) return -1;
  const int global_block_idx = token_pos / block_token_num;
  const int local_swa_idx = global_block_idx - static_cast<int>(swa_block_idx_offsets[0]);
  if (local_swa_idx < 0 || local_swa_idx >= static_cast<int>(swa_block_ids.size())) return -1;
  return swa_block_ids[local_swa_idx] * block_token_num + (token_pos % block_token_num);
}

// A bound SWA page can contain tokens that a late layer never computed; mask them
// by absolute position rather than relying on page presence alone.
inline int V41SwaPoolTokenPosWithFloor(const std::vector<int>& swa_block_ids,
                                       const std::vector<size_t>& swa_block_idx_offsets, int token_pos,
                                       int block_token_num, int swa_floor) {
  return token_pos < swa_floor ? -1
                               : V41SwaPoolTokenPos(swa_block_ids, swa_block_idx_offsets, token_pos, block_token_num);
}

#ifdef ENABLE_CUDA
// NVIDIA CPU payload for tail queries; every SWA row is floored in absolute token coordinates.
Status BuildMqaV41TailHost(const std::vector<ForwardRequest*>& reqs, const LateLayerTailLayout& layout,
                           int block_token_num, std::vector<int32_t>& raw_out_loc, std::vector<int32_t>& swa_indices);
#endif

}  // namespace ksana_llm
