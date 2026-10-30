/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "configure/schedule_config_parser.h"
#include "models/base/attention_meta/attention_meta.h"

namespace ksana_llm {

// MLA-specific shared tensors (tile scheduler metadata, num_splits, chunked-KV buffers).
// All tensors are pre-allocated once at construction and written per-batch.
struct MLASharedAttentionMeta {
  // Tile-scheduler metadata pool and per-batch num_splits.
  std::vector<Tensor> tile_scheduler_metadatas;
  Tensor num_splits;
  // DCP only (dcp_size > 1): one extra tile-scheduler table generated for the DCP-expanded head
  // count (head_num_per_tp * dcp_size) at q_len == 1, the only shape DCP's decode-only path uses.
  // Must exist because FlashMLA derives num_sm_parts from the num_heads it is called with, so the
  // regular tile_scheduler_metadatas entries (sized for head_num_per_tp) do not match that call.
  Tensor dcp_tile_scheduler_metadata;

  // Chunked-KV buffers (flash/prefill path only).
  // Pre-allocated to the maximum possible sizes; shapes are overwritten per batch
  // by PrepareChunkKV() to reflect the actual number of chunks.
  Tensor chunk_kv_batch_starts_host;      // HOST, INT32, [max_batch_size + 1]
  Tensor chunk_kv_cu_extend_lens_tensor;  // DEVICE, INT32, [2 * max_batch_size]
  Tensor chunk_kv_cu_seq_lens_tensor;     // DEVICE, INT32, [2 * max_batch_size]
#ifdef ENABLE_KUNLUN
  // Per-chunk cross-attention max_seq hints (Kunlun two-step MLA prefill). Filled in PrepareChunkKV
  // alongside the batch_starts: q side = max q_len (new tokens) over the chunk's requests; kv side =
  // max PREFIX length over the chunk's requests (Kunlun cross-attn attends prefix-only KV, so this is
  // max(total_len - q_len), NOT max total_len as NVIDIA's absorb path would use). HOST, INT32,
  // [max_batch_size] (one entry per chunk, at most batch_size chunks).
  Tensor chunk_kv_max_q_host;
  Tensor chunk_kv_max_prefix_host;
#endif

  // Intermediate host staging vectors that must outlive the async H2D memcpy.
  std::vector<int> chunk_kv_cu_extend_lens_list;
  std::vector<int> chunk_kv_cu_seq_lens_list;

  // Maximum total KV tokens allowed per chunk (0 means chunking is disabled).
  int max_chunked_kv_tokens = 0;

  // Allocates MLA tensors based on model/runtime config. No-op when mla is nullptr.
  void Init(const RuntimeConfig& runtime_config, size_t decode_token_num_threshold, int rank);
};

}  // namespace ksana_llm
