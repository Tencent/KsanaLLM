/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace ksana_llm {

// Gathers, for each row's local top-K indexer candidates, the matching score from that row's full
// local indexer score matrix.
//
// scores:        [num_rows, score_stride], float32. Row-major; only columns [0, local context
//                length) are meaningful, matching this rank's own local indexer K shard.
// raw_indices:   [num_rows, topk], int32. This rank's local top-K column indices into `scores` --
//                i.e. the LOGICAL (pre-page-table) position TopKLayer selected, not the physical
//                cache slot it also emits. -1 marks an unfilled slot (fewer than topk valid local
//                candidates for this row; see topk.cu's "fill invalid indices to -1").
// out_scores:    [num_rows, topk], float32, output. -FLT_MAX where raw_indices is -1, so an
//                unfilled slot always loses the later cross-rank merge instead of being mistaken
//                for a real candidate.
void InvokeGatherTopKScores(const float* scores, const int32_t* raw_indices, float* out_scores, int64_t score_stride,
                            int num_rows, int topk, cudaStream_t stream);

// Merges every DCP rank's local top-K indexer candidates (already AllGathered) into the exact
// global top-K, via the pigeonhole-principle argument (vLLM's _merge_dcp_topk_global): a token in
// the global top-K must also be in its owning rank's local top-K -- otherwise that rank alone would
// have >= topk tokens ranked above it, contradicting the token's own global rank being <= topk. So
// merging only the dcp_size * topk local-top-K candidates from every rank is exact, equivalent to
// sorting the full global score row without ever materializing it.
//
// The DCP round-robin ownership convention (see ComputeDcpLocalDenseLen in
// paged_attention_meta_builder.cpp: global position p is owned by rank p % dcp_size) means rank r's
// local logical index i corresponds to global logical position i * dcp_size + r; this conversion is
// folded into the load phase below using each candidate's own originating rank (recovered from its
// position in the AllGathered layout), so callers never need to pre-convert.
//
// gathered_raw_indices / gathered_scores: [dcp_size, num_rows, topk] (AllGathered layout: the rank
//                axis is outermost), int32 / float32. Every rank's local top-K candidates, as
//                produced by InvokeGatherTopKScores (scores) and TopKLayer's raw_indices output
//                (indices) directly AllGathered with no pre-conversion.
// out_global_positions: [num_rows, topk], int32, output. This row's exact global top-K token
//                positions (GLOBAL LOGICAL, i.e. not yet translated to any rank's physical cache
//                slots), sorted by descending score, -1 padded when fewer than dcp_size*topk valid
//                candidates exist in total. Identical on every rank (same inputs, same algorithm).
void InvokeMergeDcpTopKCandidates(const float* gathered_scores, const int32_t* gathered_raw_indices,
                                  int32_t* out_global_positions, int num_rows, int dcp_size, int topk,
                                  cudaStream_t stream);

// Filters the exact global top-K token positions (identical on every rank, from
// InvokeMergeDcpTopKCandidates) down to the ones THIS rank physically owns
// (global_pos % dcp_size == dcp_rank), converts each to a physical cache slot via this rank's own
// per-request block table -- mirroring topk.cu's page_to_indices: physical = (block_table[req][
// local_idx >> page_bits] << page_bits) | (local_idx & page_mask), where local_idx = global_pos /
// dcp_size -- and compacts the owned entries to the front of each row.
//
// global_positions: [num_rows, topk], int32. Output of InvokeMergeDcpTopKCandidates.
// block_table:      [num_rows, block_table_stride], int32. This rank's own per-request (request ==
//                   row, one decode token per request) logical-block-index -> physical-block-id
//                   table, exactly as passed to TopKLayer/SelectTopK.
// batch_indices:    [num_rows], int32, optional (nullptr -> row indexes block_table directly, the
//                   decode behavior above). Flash/prefill batches concatenate many tokens per
//                   request, so block_table has one row per REQUEST while global_positions/
//                   out_local_indices have one row per TOKEN; when non-null, batch_indices[row]
//                   gives the block_table row (== request index, in dp_reqs iteration order) this
//                   token's request owns. See StandardAttentionMeta::dcp_batch_indices.
// out_local_indices: [num_rows, topk], int32, output. Physical cache slots this rank owns among the
//                   global top-K, compacted to the front of each row; entries at or past
//                   out_topk_length[row] are unspecified (never read by the caller).
// out_topk_length:  [num_rows], int32, output. Per-row valid count -- the exact input
//                   InvokeFlashSparseMlaWithKVCache expects via topk_length_ptr for a variable-length
//                   top-K (see flash_sparse_mla.h).
void InvokeFilterDcpTopKToLocalSlots(const int32_t* global_positions, const int32_t* block_table,
                                     int32_t* out_local_indices, int32_t* out_topk_length, int64_t block_table_stride,
                                     int num_rows, int topk, int dcp_size, int dcp_rank, int page_bits,
                                     cudaStream_t stream, const int32_t* batch_indices = nullptr);

}  // namespace ksana_llm
