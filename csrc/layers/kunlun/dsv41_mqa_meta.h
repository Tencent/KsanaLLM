/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <cstdint>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "runtime/forward_request.h"
#include "utils/tensor.h"

namespace ksana_llm {

struct Dsv41MqaLayerMeta {
  void* swa_cache = nullptr;
  const void* compressed_cache = nullptr;

  int64_t swa_rows = 0;
  int64_t compressed_rows = 0;

  int64_t swa_block_bytes = 0;
  int64_t swa_blocks = 0;

  uint32_t compress_ratio = 0;
  // Compressed-KV geometry: compressed tokens per block, and rows per physical block.
  int64_t compressed_block_token_num = 0;
  int64_t compressed_rows_per_block = 0;

  // Bounded replay maps its below-floor window columns onto this layer's row 0 of the reserved physical SWA
  // block 0. That block is never bound to a request and only this clear writes it, so the row stays zero for the
  // rest of the process: clearing once per layer (not per step) is enough. Every layer has its own base address
  // (`swa_cache`), so the flag has to be per layer, not per batch.
  mutable bool zero_row_cleared = false;
};

// Views and persistent H2D staging for all requests in one DP group.
struct Dsv41MqaBatchMeta {
  enum class Type { kPrefill, kDecode };

  struct QuerySpan {
    int32_t start = 0;
    int32_t length = 0;
    int32_t replay_floor = 0;
  };

  static constexpr Type type = Type::kDecode;
  bool noncausal = false;
  // Some window column falls below the replay floor and reads the reserved zero row, so it has to be zeroed.
  bool zero_floor_row = false;
  // Preparation was enqueued for this batch; Prepare skips repeated calls.
  // This does not indicate device completion.
  bool prepared = false;

  size_t token_num = 0;
  // SWA window width: the single source of the 128-token window shared by Dsv41MqaMeta's window/tail
  // builders and the SWA attention layers. Must equal dsv4_attn->sliding_window (checked in Init) and
  // MqaV41SharedAttentionMeta::kSwaSize.
  static constexpr int kSwaWindow = 128;
  int window_width = kSwaWindow;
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

  std::vector<int64_t> positions_host;
  std::vector<int64_t> slot_mapping_host;
  std::vector<int32_t> window_indices_host;
  std::vector<int32_t> raw_out_loc_host;
  std::vector<int32_t> query_start_loc_host;
  // Kunlun PCP attend geometry (kunlun-cp contract): cumulative query and prefix lengths over the batch's requests,
  // and each request's prefix-tail pool positions, kPrefixTailStride entries per request (-1 before the sequence).
  static constexpr int kPrefixTailStride = kSwaWindow;  // one window of prefix-tail pool rows per request
  std::vector<int32_t> host_q_lods;
  std::vector<int32_t> host_prefix_lods;
  std::vector<int32_t> host_prefix_tail_rows;
  std::vector<int32_t> kv_len_host;

  // Kunlun PCP attend plan of this rank: its zigzag prefill rows, then the decode rows, built per step by
  // Dsv41MqaMeta::PreparePcp and shared by every layer: the window pool rows and visible length of each local row, its
  // position, and the request boundaries the rows fall into. Layer-invariant: pool rows are the same in every layer.
  size_t pcp_rows = 0;
  int64_t pcp_max_kv = 0;
  std::vector<int64_t> pcp_positions_host;    // [rows] per-request-relative positions
  std::vector<int32_t> pcp_win_indices_host;  // [rows, kSwaWindow] window pool rows
  std::vector<int32_t> pcp_kv_len_host;       // [rows] visible lengths (causal)
  std::vector<int32_t> pcp_q_lod_host;        // [rows + 1] one query per row
  Tensor pcp_positions_tensor;                // DEVICE, INT64, [rows]
  Tensor pcp_win_indices_tensor;              // DEVICE, INT32, [rows, kSwaWindow]
  Tensor pcp_kv_len_tensor;                   // DEVICE, INT32, [rows]
};

// Owns the shared storage and per-layer cache geometry. It must outlive meta
// views, asynchronous copies and layer calls.
class Dsv41MqaMeta {
 public:
  void Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config, int layer_num_on_node,
            int layer_start_on_node, BaseModelCacheLayout& cache_layout);

  void ResetCursor();

  void Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id, bool noncausal,
                 Dsv41MqaBatchMeta& meta);

  // Binds independent owner views for a replay tail and records each request's absolute query span.
  void PartitionReplay(const std::vector<ForwardRequest*>& requests, const std::vector<int32_t>& query_starts,
                       const std::vector<int32_t>& query_lens, const std::vector<int32_t>& replay_floors,
                       Dsv41MqaBatchMeta& meta);

  // Enqueues preparation once per Partition; repeated calls are no-ops.
  void Prepare(Dsv41MqaBatchMeta& meta, const Tensor& compressed_cache_ptr_tensor, Stream& stream);

  // Kunlun PCP attend plan of this rank's local rows, prepared with the other per-step metas (the flash builder) when
  // local_abs_positions is non-empty. Causal batches only.
  void PreparePcp(Dsv41MqaBatchMeta& meta, const std::vector<int>& local_abs_positions, Stream& stream);

 private:
  int64_t PoolRow(const ForwardRequest& request, int position) const;

  Tensor positions_tensor_;
  Tensor slot_mapping_tensor_;
  Tensor raw_out_loc_tensor_;
  Tensor window_indices_tensor_;
  Tensor query_start_loc_tensor_;
  Tensor kv_len_tensor_;
  // PCP attend plan storage (see Dsv41MqaBatchMeta::pcp_*): one row per token of the full set at most.
  Tensor pcp_positions_tensor_;
  Tensor pcp_win_indices_tensor_;
  Tensor pcp_kv_len_tensor_;

  std::vector<size_t> swa_layer_offsets_;
  std::vector<Dsv41MqaLayerMeta> layers_;

  size_t max_token_num_ = 0;
  size_t max_batch_size_ = 0;
  size_t window_capacity_ = 128;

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
