/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "utils/tensor.h"

namespace ksana_llm {

// Base per-batch attention meta for the Indexer component (DSV3 / compress_ratio=1).
// Each FlashAttentionMeta / PagedAttentionMeta embeds one instance as the `indexer` member.
// All tensor fields are views sliced from IndexerSharedAttentionMeta backing tensors.
struct IndexerAttentionMeta {
  // ── Tensor views (sliced from IndexerSharedAttentionMeta) ────────────────
  Tensor cu_seq_len_start_tensor;           // view -- cumulative start positions
  Tensor cu_seq_len_end_tensor;             // view
  Tensor cu_seq_len_k_start_tensor;         // view
  Tensor cu_seq_len_k_end_tensor;           // view
  Tensor cu_seq_len_blocks_tensor;          // view
  Tensor batch_indices_tensor;              // view
  Tensor compressed_seq_len_offset_tensor;  // view

  // ── Host staging vectors (must outlive async H2D memcpy) ─────────────────
  std::vector<int> cu_seq_len_start_host;
  std::vector<int> cu_seq_len_end_host;
  std::vector<int> cu_seq_len_k_start_host;
  std::vector<int> cu_seq_len_k_end_host;
  std::vector<int> cu_seq_len_blocks_host;
  std::vector<int> batch_indices_host;
  // Cumulative compressed lengths: [i] = sum_{j<i} floor(seq_len_j / compress_ratio).
  std::vector<size_t> compressed_seq_len_offset_host;

  size_t total_dp_input_ids_len = 0;

  // Max compressed seq_len across all requests in this input group.
  // Equals max(seq_len / compress_ratio), used for logits buffer column count.
  size_t max_compressed_seq_len = 0;
  // Per-chunk max compressed seq_len (flash path only, indexed by chunk id).
  std::vector<size_t> chunk_max_compressed_seq_lens;
#ifdef ENABLE_KUNLUN
  // Each chunk packs Q LOD [requests+1], K LOD [requests+1], and request ids [requests].
  // One upload per batch; every index-source layer reuses these immutable views.
  Tensor chunk_meta_tensor;
  std::vector<int32_t> chunk_meta_host;
  std::vector<size_t> chunk_meta_offsets;
#endif

  virtual void Reset() {
    cu_seq_len_start_host.clear();
    cu_seq_len_end_host.clear();
    cu_seq_len_k_start_host.clear();
    cu_seq_len_k_end_host.clear();
    cu_seq_len_blocks_host.clear();
    batch_indices_host.clear();
    compressed_seq_len_offset_host.clear();
    total_dp_input_ids_len = 0;
    max_compressed_seq_len = 0;
    chunk_max_compressed_seq_lens.clear();
#ifdef ENABLE_KUNLUN
    chunk_meta_host.clear();
    chunk_meta_offsets.clear();
#endif
  }

  virtual ~IndexerAttentionMeta() = default;
};

}  // namespace ksana_llm
