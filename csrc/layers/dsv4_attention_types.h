/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "models/communicator/dcp_communicator.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Typed input for FlashDsv4AttentionLayer and PagedDsv4AttentionLayer.
struct Dsv4AttentionInputs {
  // DSpark queries see the same prefix window and the entire draft block.
  bool noncausal = false;
  // Every pointer is defaulted: callers fill in the subset their phase uses, and a field left
  // unset must read as "absent" rather than as whatever was on the stack.
  const Tensor* rotary_embedding_pos = nullptr;
  const Tensor* q = nullptr;
  const Tensor* kv = nullptr;
  const Tensor* layer_swa_kv_cache = nullptr;
  const Tensor* tile_scheduler_metadata = nullptr;
  const Tensor* num_splits = nullptr;
  const Tensor* attn_sink = nullptr;
  const Tensor* raw_out_loc = nullptr;
  const Tensor* swa_indices = nullptr;
  // Optional: non-null when compress_ratio > 0
  const Tensor* layer_extra_kv_cache = nullptr;
  const Tensor* extra_indices = nullptr;
  // Optional: non-null for c128 (compress_ratio == 128)
  const Tensor* extra_topk_length = nullptr;

  // Optional host-side geometry of this batch's requests, both cumulative and [batch + 1]: the
  // extend (query) lengths and the prefix lengths. A backend that builds its own window index rows
  // instead of consuming `swa_indices` — the Kunlun SWA path — needs to know where each request
  // starts; the CUDA path reads the indices out of `swa_indices` and ignores these.
  const std::vector<int32_t>* host_q_lods = nullptr;
  const std::vector<int32_t>* host_prefix_lods = nullptr;

  // The pool rows the scheduler assigned: one per query token (`host_raw_out_loc`), and each
  // request's prefix tail, `prefix_tail_stride` entries per request, entry m naming the pool row of
  // prefix position `prefix_len - (window - 1) + m` in causal mode, or
  // `prefix_len - window + m` for DSpark (and -1 before the sequence starts). Both are
  // host mirrors of what the V4.1 MQA builder already computed for the CUDA index rows; a backend
  // that builds those rows itself reads the model's pool through them.
  const std::vector<int32_t>* host_raw_out_loc = nullptr;
  const std::vector<int32_t>* host_prefix_tail_rows = nullptr;
  int prefix_tail_stride = 0;

  // DCP (Decode Context Parallelism) fields: all null/zero when dcp_size <= 1.
  // dcp_communicator: handles GatherQueryForDcp and CombineDcpAttention.
  const DcpCommunicator* dcp_communicator = nullptr;
  // dcp_write_row_indices: token row indices for DCP Q gather (from mla_buffers).
  const Tensor* dcp_write_row_indices = nullptr;
  // dcp_tile_scheduler_metadata: tile scheduler metadata for DCP sparse attention.
  Tensor* dcp_tile_scheduler_metadata = nullptr;
  // dcp_rank: this rank's index within the DCP group.
  int dcp_rank = 0;
  // dcp_extra_global_positions: GLOBAL LOGICAL top-K positions (output of MergeDcpTopK),
  //   fed to InvokeFilterDcpTopKToLocalSlots to obtain this rank's physical cache slots.
  const Tensor* dcp_extra_global_positions = nullptr;
  // extra_block_table: the expanded_block_table of the extra (C4 compressed) KV pool,
  //   required by InvokeFilterDcpTopKToLocalSlots for physical slot lookup.
  const Tensor* extra_block_table = nullptr;
  // dcp_batch_indices: flash/prefill path only (null for decode, which never needs it -- see
  //   StandardAttentionMeta::dcp_batch_indices). Per-TOKEN row -> extra_block_table row index,
  //   since a flash call's token_num can span many requests while extra_block_table has one row
  //   per request.
  const Tensor* dcp_batch_indices = nullptr;
};

}  // namespace ksana_llm
