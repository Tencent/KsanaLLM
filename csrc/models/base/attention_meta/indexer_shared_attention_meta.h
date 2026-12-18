/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>

#include <cstdint>

#include "configure/schedule_config_parser.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Base shared attention meta for the Indexer component (DSV3 / compress_ratio=1).
// Holds shared device backing tensors (per-batch views are sliced from these) and
// persistent host staging buffers. Mirrors the shared-tensor half of IndexerMeta.
struct IndexerSharedAttentionMeta {
  // ── Shared device backing tensors ─────────────────────────────────────────
  Tensor cu_seq_len_end_tensor;             // DEVICE, INT32, [max_token_num]
  Tensor cu_seq_len_k_start_tensor;         // DEVICE, INT32, [max_token_num]
  Tensor cu_seq_len_k_end_tensor;           // DEVICE, INT32, [max_token_num]
  Tensor cu_seq_len_blocks_tensor;          // DEVICE, INT32, [max_token_num]
  Tensor batch_indices_tensor;              // DEVICE, INT32, [max_token_num]
  Tensor compressed_seq_len_offset_tensor;  // DEVICE, UINT64, [max_batch_size + 1]

  // ── Host staging (cross-batch persistent) ─────────────────────────────────
  Tensor chunk_token_starts_host;            // HOST, INT32, [max_chunks + 1]
  Tensor chunk_kv_token_ranges_host;         // HOST, INT32, [max_chunks * 2]
  Tensor chunk_max_compressed_kv_lens_host;  // HOST, INT32, [max_chunks], per-chunk max(seq_len/compress_ratio)

  // ── Configuration (set by Init, read-only during Prepare*) ────────────────
  int compress_ratio = 1;
  int max_chunked_q_tokens = 0;
  int max_chunked_kv_tokens = 0;
  // Allocation capacity stays fixed while the host tensors' shapes track the live chunk count.
  size_t chunk_capacity = 0;
  uint32_t attn_dp_group_id = 0;

  // ── Running statistics (written by PrepareFlashIndexer/PreparePagedIndexer) ──
  size_t dp_context_tokens = 0;
  size_t dp_decode_tokens = 0;

  // Allocates all tensors for the DSA (compress_ratio=1) path.
  // No-op when dsa is nullptr.
  virtual void Init(const RuntimeConfig& runtime_config, int rank);

  virtual ~IndexerSharedAttentionMeta() = default;

  // Core allocation without the use_dsa guard; also called by derived class Init().
  void InitCore(const RuntimeConfig& runtime_config, int rank, int compress_ratio_val);

  // Resets shared tensor write cursors and running statistics before each batch.
  virtual void ResetCursor();
};

}  // namespace ksana_llm
