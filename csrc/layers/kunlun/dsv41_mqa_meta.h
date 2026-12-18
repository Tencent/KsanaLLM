/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "layers/batch_meta_upload.h"
#include "runtime/forward_request.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Fixed V4.1 SWA window; Init validates dsv4_attn->sliding_window against this size.
inline constexpr int kDsv41SwaSize = 128;

struct LateLayerTailLayout;
struct PagedAttentionMeta;

struct Dsv41MqaLayerMeta {
  void* swa_cache = nullptr;
  const void* compressed_cache = nullptr;

  int64_t swa_rows = 0;
  int64_t compressed_rows = 0;

  int64_t swa_block_bytes = 0;
  int64_t swa_blocks = 0;

  uint32_t compress_ratio = 0;
  // Compressed tokens per physical block.
  int64_t compressed_block_token_num = 0;

  // Replay reserves SWA row 0; clear it once per layer when attention first uses this pool.
  mutable bool zero_row_needs_clear = false;
};

// Views and persistent H2D staging for all requests in one DP group.
struct Dsv41MqaBatchMeta {
  struct QuerySpan {
    int32_t start = 0;
    int32_t length = 0;
    int32_t replay_floor = 0;
  };

  bool noncausal = false;
  // Preparation was enqueued for this batch; Prepare skips repeated calls.
  // This does not indicate device completion.
  bool prepared = false;

  size_t token_num = 0;
  int window_width = kDsv41SwaSize;
  int64_t max_seq_q = 1;
  int64_t max_seq_kv = 0;

  std::vector<const ForwardRequest*> requests;
  // Optional per-request query override used by decoder bounded replay. Empty means the normal
  // [seq - extend, seq) range; otherwise each span supplies absolute positions and a visibility floor.
  std::vector<QuerySpan> query_spans;
  const std::vector<Dsv41MqaLayerMeta>* layers = nullptr;

  Tensor positions_tensor;
  Tensor slot_mapping_tensor;
  Tensor raw_out_loc_tensor;  // Paged write slots consumed by DSpark KV injection.
  Tensor window_indices_tensor;
  Tensor query_start_loc_tensor;
  Tensor kv_len_tensor;

  Tensor positions_host;
  Tensor slot_mapping_host;
  Tensor raw_out_loc_host;
  Tensor window_indices_host;
  Tensor query_start_loc_host;
  Tensor kv_len_host;

  // Kunlun PCP attend geometry (kunlun-cp contract): cumulative query and prefix lengths over the batch's requests,
  // and each request's prefix-tail pool positions, kPrefixTailStride entries per request (-1 before the sequence).
  static constexpr int kPrefixTailStride = kDsv41SwaSize;  // one window of prefix-tail pool rows per request
  std::vector<int32_t> host_q_lods;
  std::vector<int32_t> host_prefix_lods;
  std::vector<int32_t> host_prefix_tail_rows;

  // Kunlun PCP attend plan of this rank: its zigzag prefill rows, then the decode rows, built per step by
  // MqaV41SharedAttentionMeta::PreparePcp and shared by every layer: window pool rows, visible lengths, positions
  // and request boundaries. Layer-invariant: pool rows are the same in every layer.
  size_t pcp_rows = 0;
  int64_t pcp_max_kv = 0;
  Tensor pcp_positions_tensor;    // DEVICE, INT64, [rows]
  Tensor pcp_win_indices_tensor;  // DEVICE, INT32, [rows, kDsv41SwaSize]
  Tensor pcp_kv_len_tensor;       // DEVICE, INT32, [rows]

  Tensor pcp_positions_host;            // [rows] per-request-relative positions
  Tensor pcp_win_indices_host;          // [rows, kDsv41SwaSize] window pool rows
  Tensor pcp_kv_len_host;               // [rows] visible lengths (causal)
  std::vector<int32_t> pcp_q_lod_host;  // [rows + 1] one query per row

  void Reset() { *this = Dsv41MqaBatchMeta(); }
};

// Owns V4.1 MQA storage, batch metadata and per-layer cache geometry. It must outlive
// metadata views, asynchronous copies and layer calls.
struct MqaV41SharedAttentionMeta {
  Dsv41MqaBatchMeta batch;

  void Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config, int layer_num_on_node,
            int layer_start_on_node, BaseModelCacheLayout& cache_layout);

  bool NeedsSwaBasePointers() const { return !layers_.empty() && swa_pool_base_ == nullptr; }
  Status ResolveSwaBasePointers(const void* pool_base, int64_t pool_block_num);
  // Binds SWA addresses/capacity once, retaining this owner's query and zero-row state.
  Status BindSwaCacheFrom(const MqaV41SharedAttentionMeta& source);

  void ResetCursor();

  // Starts a new batch, resetting owned metadata and upload cursors.
  void Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id, bool noncausal);

  // Builds flash tail spans followed by the unchanged decode spans.
  void PartitionReplay(const std::vector<ForwardRequest*>& requests, const LateLayerTailLayout& layout,
                       Dsv41MqaBatchMeta& meta,
                       const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages = nullptr);

  // Enqueues preparation once per Partition; repeated calls are no-ops.
  void Prepare(const Tensor& compressed_cache_ptr_tensor, Stream& stream);

  // Kunlun PCP attend plan of this rank's local rows, prepared with the other per-step metas (the flash builder) when
  // local_abs_positions is non-empty. Causal batches only.
  void PreparePcp(const std::vector<int>& local_abs_positions, Stream& stream);

 private:
  int64_t PoolRow(const ForwardRequest& request, int position) const;

  BatchMetaUpload upload_;

  Tensor positions_tensor_;
  Tensor slot_mapping_tensor_;
  Tensor raw_out_loc_tensor_;
  Tensor window_indices_tensor_;
  Tensor query_start_loc_tensor_;
  Tensor kv_len_tensor_;

  // PCP attend plan storage (see Dsv41MqaBatchMeta::pcp_*): one row per token of the full set at most.
  BatchMetaUpload pcp_upload_;

  Tensor pcp_positions_tensor_;
  Tensor pcp_win_indices_tensor_;
  Tensor pcp_kv_len_tensor_;

  std::vector<size_t> swa_layer_offsets_;
  std::vector<Dsv41MqaLayerMeta> layers_;
  const void* swa_pool_base_ = nullptr;

  size_t max_token_num_ = 0;
  size_t max_batch_size_ = 0;
  size_t window_capacity_ = kDsv41SwaSize;

  // Physical SWA block 0 is reserved as the replay zero row only when CacheManager reserves it; below-floor
  // window columns may point at row 0 (and the row may be cleared) only in that case.
  bool zero_row_reserved_ = false;

  // The PCP attend plan (PreparePcp) exists only under CP; the prefix-tail geometry Prepare computes for it is
  // skipped on non-CP forwards, so PCP-only work never runs (and never fails) in non-CP batches.
  bool pcp_enabled_ = false;

  int block_token_num_ = 0;
  int64_t swa_rows_per_block_ = 0;
  int64_t swa_block_bytes_ = 0;
  int64_t compressed_rows_per_block_ = 0;
};

}  // namespace ksana_llm
