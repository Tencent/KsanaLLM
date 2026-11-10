/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "utils/tensor.h"

namespace ksana_llm {

// Page size of the identity page table handed to the kpool expand kernel.
constexpr int kKpoolPageSize = 64;

// xsglang packs one pooled row per token position, so physical block blk starts
// block_token_num rows later (its BLOCK_SIZE_K page stride). Each row is a
// 128-wide bf16 index row.
inline int32_t KpoolWriteLoc(int32_t physical_block, int pool_in_block, int32_t block_token_num) {
  return physical_block * block_token_num + pool_in_block;
}

#ifdef ENABLE_KUNLUN
// GLM paged sparse MLA q_seq_len=1. Owned by shared meta per batch-size bucket,
// never by a layer or a temporary request meta. All tensor addresses and shapes
// are fixed while lengths, LoD and block ids are refreshed outside LayerForward,
// so every layer of a step reads the same buffers. dense_kv is a contiguous
// mirror that the layer rewrites in full on each decode step; rows past the
// gathered length keep whatever the previous step left there, so a consumer must
// not read past the KV LoD.
struct KunlunSparseMlaDecodeMeta {
  Tensor lod_host;       // INT32, [2 * (batch + 1)]: q LoD followed by KV LoD
  Tensor lod_device;     // same layout
  Tensor seq_lens_host;  // INT32, [batch], persistent H2D staging
  Tensor seq_lens;       // same shape, device
  Tensor table_host;     // INT32, [batch, ceil(max_seq_len / block_token_num)]
  Tensor table;          // same fixed-width table, device
  Tensor dense_kv;       // BF16, [1 + batch * max_seq_len, kv_lora_rank]; row 0 is zero padding
  Tensor global_indices;  // INT32, fixed-capacity nonaliasing sparse indices, including batch 1
  Tensor stats;          // FP32, enough for per-query max_logits and lse
  size_t max_seq_len = 0;
};

// Fixed-shape pure-decode indexer inputs/workspaces. F1 addresses block tables
// by state slot, while attention addresses them by batch row; keep the adapted
// table separate and retain all allocations per bs for eager and graph alike.
// Owned by the paged meta of one batch-size bucket and shared by every layer of
// a step: contents (not addresses) are refreshed before each LayerForward, so
// nothing here may carry per-layer state.
struct KunlunKpoolDecodeMeta {
  Tensor params_host;      // INT64 [3*batch]: state slots, positions, active gates
  Tensor params;          // same layout, device
  Tensor table_host;       // INT32 [max_req, 4*(token_pages-1)+1]
  Tensor table;            // F1 state-slot indexed physical block table
  Tensor meta_host;        // INT32: pool lengths, tails, q LoD, packed scoring-K LoD
  Tensor meta;             // same layout, device
  Tensor score_loc_host;   // INT64 capacity [batch, max_pools]; valid rows form one packed prefix
  Tensor score_loc;        // same shape, device
  Tensor seq_lens_host;    // INT32 [batch], used by multi-query causal decode steps
  Tensor seq_lens;         // q=1 aliases sparse MLA lengths; verify owns one tensor per causal query
  Tensor pages;            // INT32 [batch, page_stride], immutable identity mapping
  Tensor tail_k;           // BF16 [max_req, tail_size, 128], contiguous pack
  Tensor tail_score;       // same shape
  Tensor gathered;         // BF16 capacity [batch, max_pools, 128], packed by scoring-K LoD
  Tensor rotated;          // BF16 [batch, index_heads, 128]
  Tensor weights;          // FP32 [batch, index_heads]
  Tensor logits;           // FP32 [batch, score_stride]
  Tensor mqa_logits;       // FP32 [batch, max_pools], output of the batched scoring call
  Tensor packed_indices;   // INT32 [batch, index_topk + pool_size - 1]
  size_t max_seq_len = 0;
};
#endif

// Device columns of the per-pool assemble plan. All columns have shape [n_pools].
struct KpoolAssemblePlan {
  Tensor req;
  Tensor n_from_tail;
  Tensor chunk_src_start;
  Tensor tail_logical_base;
  Tensor write_loc;
};

// Device columns of the tail update plan. All columns have shape [n_rows].
// Each row writes at most pool_size tokens to the request's tail ring.
struct KpoolTailScatterPlan {
  Tensor req;
  Tensor dst_logical_start;
  Tensor chunk_src_start;
  Tensor n_write;
};

// One row per request in a fixed-length paged bucket. The kernel derives the
// pool boundaries and reads every pool from the tail ring after writing it.
struct KpoolWritePlan {
  Tensor req;          // INT32, [batch]
  Tensor write_start;  // INT32, [batch], logical position of the first input token
  Tensor write_loc;    // INT32, [batch, ceil(max_decode_tokens / pool_size)]
};

}  // namespace ksana_llm
