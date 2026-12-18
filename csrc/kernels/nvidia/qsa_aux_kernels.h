/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Small native-CUDA glue kernels for the Qwen4-Exp QSA subsystem.
//
// These are NOT ported algorithm kernels: sglang performs both steps with
// generic pool infrastructure (`token_to_kv_pool.set_kv_buffer`, the scheduler's
// `req_to_token` table), which KsanaLLM expresses differently — its KV cache is
// a block arena addressed by global block id, and the (req, position) -> slot
// map has to be materialised per forward. Per the port policy ("kernel bodies
// keep their source language, the tool layer is native CUDA") both steps live
// here as plain CUDA.

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ksana_llm {

// -----------------------------------------------------------------------------
// QsaStoreKvCache
// -----------------------------------------------------------------------------
// Scatter this forward's K/V rows into the layer's block-arena K/V cache.
//
//   dst_slot(row) = slots[row]            (already block-arena-relative:
//                                          block_id * block_token_num + pos % block_token_num)
//
// rows with slots[row] < 0 are skipped (padding). One CTA per row; the row is
// copied as 16-byte vectors with a scalar tail. The vector path needs
// `row_bytes % 16 == 0`, since row i starts at `i * row_bytes`; other row sizes
// take a byte-copy fallback, so any `row_bytes` works.
//
//   k / v        : [rows, row_bytes] source rows (bf16 in practice)
//   slots        : [rows] int32 block-arena slot of each row, encoded as
//                  block_id * block_stride_rows + within-block row (see
//                  QsaExpandBlockTable)
//   k_cache/v_cache : block-arena base pointers for this layer
void QsaStoreKvCache(const void* k, const void* v, const void* slots, void* k_cache, void* v_cache, size_t rows,
                     size_t row_bytes, cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaExpandBlockTable
// -----------------------------------------------------------------------------
// Expand a per-request block-id table into a per-request (position -> slot)
// table, i.e. the `req_to_token` map the sparse-attention packing kernels
// consume:
//
//   req_to_token[r * req_stride + pos] = block_table[r * max_blocks + pos / block_token_num]
//                                        * block_stride_rows + pos % block_token_num
//
// block_stride_rows is the distance between consecutive blocks in K/V token
// rows (block_size / row_bytes), not block_token_num: all QSA consumers
// address a plane as `slot * row_bytes`, so the slot must include the whole
// block stride. block_token_num only defines the rows per block.
//
// Invalid block ids (< 0, i.e. unused table columns beyond a request's block
// count) propagate as negative slots, which the packing kernels treat as
// "not selected". Only the first `max_blocks * block_token_num` columns of each
// row are written; cols_per_row is the count actually needed this forward
// (<= max_blocks * block_token_num).
void QsaExpandBlockTable(const void* block_table, void* req_to_token, size_t rows, size_t max_blocks,
                         size_t block_token_num, size_t block_stride_rows, size_t cols_per_row, size_t req_stride,
                         cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaGatherBlockRows
// -----------------------------------------------------------------------------
// Per-token-row view of the request block table, for the paged indexer MQA:
//
//   out[row * stride + b] = block_table[req_of_row[row] * max_blocks + b] + page_offset
//
// Unlike QsaExpandBlockTable this keeps block ids (not slots), because the
// compressed-K page table addresses pages with page_size =
// block_token_num / compress_ratio. `page_offset` is 1: the compressed-K pool
// reserves page 0 as an inert sink, so a real compressed page is
// block_id + 1 and the garbage columns past a request's block count map onto
// the (readable, zero) page 0. Rows whose req_of_row is negative are filled
// with 0, same reason.
//
//   req_of_row : [rows] int32 request-table row of each token row
//   out        : [rows, stride] int32; only the first max_blocks columns are
//                written, the rest are left untouched (the MQA kernel reads
//                max_pages = max_blocks columns)
void QsaGatherBlockRows(const void* block_table, const void* req_of_row, void* out, size_t rows, size_t max_blocks,
                        size_t stride, int32_t page_offset, cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaGatherCompressedK
// -----------------------------------------------------------------------------
// Pack the compressed-K rows of the requests in this batch into the dense
// request-major layout the packed prefill MQA scores against:
//
//   out[cu_c[r] + j] = comp_k[((block_table[req_r * max_blocks + j / comp_page] + page_offset)
//                              * comp_page + j % comp_page) * row_elems]
//
// sglang does this with `compressed_buffer.index_select(0, compressed_locs)`
// where `compressed_locs = token_slot_table[seq, :blocks * ratio : ratio] //
// ratio` (metadata.py, get_prefill_mqa_inputs) -- pool plumbing, hence native
// CUDA. Row ends up in the packed buffer at its own request's offset, so
// `row_starts` for that request is cu_c[r] (the kernel's window is then
// [cu_c[r], cu_c[r] + visible_blocks)).
//
//   comp_k        : compressed-K pool base for this layer ([slots, row_elems] bf16)
//   block_table   : [req_cap, max_blocks] int32 (full-KV page ids, uncompressed)
//   req_indices   : [batch] int32 request-table row per request
//   cu_c          : [batch + 1] int32 exclusive prefix sum of compressed lengths
//   out           : [cu_c[batch], row_elems] bf16
void QsaGatherCompressedK(const void* comp_k, const void* block_table, const void* req_indices, const void* cu_c,
                          void* out, size_t batch, size_t row_elems, size_t max_blocks, size_t comp_page,
                          int32_t page_offset, cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaScatterRows
// -----------------------------------------------------------------------------
// Row gather-scatter over two regions of the same pool:
//
//   for i in [0, n): dst[dst_rows[i]] = src[src_rows[i]]   (row_bytes each)
//
// Used to publish an extend forward's staged chunk rows into the per-request
// raw-K ring (and the matching RoPE-coordinate rows). One CTA per row.
//
// The 16-byte vector path needs `row_bytes % 16 == 0` (row i starts at
// `i * row_bytes`). The RoPE coordinate rings are int64[3] per row
// (row_bytes == 24) and so always take the byte-copy fallback.
void QsaScatterRows(const void* src, const void* src_rows, const void* dst_rows, void* dst, size_t n, size_t row_bytes,
                    cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaBuildRowMeta
// -----------------------------------------------------------------------------
// Per-token-row raw-K pool slot (`cache_loc`, the index the indexer's q-prep
// kernel stores the token's key state at) plus the ring-refresh plan.
//
// The raw-K pool is dual region (see qsa_attention.h): EVERY row of this
// forward -- extend and decode alike -- is STAGED at `ring_slots + row`,
// because the ring slot it would take may still be read this forward as an
// older member of a group straddling the chunk boundary. The last
// `min(chunk_len, ratio)` staged rows of each request are published to the
// ring afterwards, by QsaScatterRows over (tail_src, tail_dst), which keeps
// the ring holding the request's last `ratio` positions.
//
//   req_of_row     : [rows] int32 request index of each token row (indexes
//                    slot_indices, which is ordered [prefill | decode])
//   slot_indices   : [num_reqs] int32 the scheduler's per-request ring slot
//   req_seq_len    : [num_reqs] int32 full context length
//   req_row_start  : [num_reqs + 1] int32 first token row of each request; the
//                    difference of consecutive entries gives the request's
//                    chunk length this forward
//   cache_loc      : [rows] int64 output
//   tail_src/dst   : [num_reqs * ratio] int32 output; tail_count : [num_reqs] int32
//                    (QsaScatterRows moves tail_count[req] rows from tail_src to
//                    tail_dst at a per-request stride of `ratio`)
void QsaBuildRowMeta(const void* req_of_row, const void* slot_indices, const void* req_seq_len,
                     const void* req_row_start, void* cache_loc, void* tail_src, void* tail_dst, void* tail_count,
                     size_t rows, size_t num_reqs, size_t ratio, size_t ring_slots, cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaBuildGroupPlan
// -----------------------------------------------------------------------------
// Per-request list of the compression groups this forward completes:
//
//   group_locs[g][m] : raw-K pool slot of the group's m-th (oldest first) member
//   write_locs[g]    : compressed-K slot of the group
//
// A group is "complete" once its last member position exists, and its members
// are positions [g * ratio, (g + 1) * ratio). For an extend request the group
// range is [prefix_len / ratio, len / ratio) (sglang's `_qsa_write_plan`); for
// a decode request it is the single group `len / ratio - (len % ratio == 0)`.
// Both reduce to the same set here, because the request's prefix is always
// `len - chunk_len`.
//
// A member position below the request's prefix was staged by an earlier
// forward and is read from the ring; one at or past it belongs to this
// forward's chunk and is read from the staged chunk region.
//
// Groups are written at their precomputed offsets rather than appended through
// an atomic counter: `req_group_start` is the host's exclusive prefix sum of
// the per-request group counts -- the host needs the total anyway to size the
// compress launch -- so a device counter would only add a memset and
// nondeterministic ordering.
//
//   group_locs  : [req_group_start[num_reqs], ratio] int32
//   write_locs  : [req_group_start[num_reqs]] int32
//   block_table : [req_cap, max_blocks] int32; page_offset/comp_page as above
//   req_prefix_len : [num_reqs] int32 already-cached prefix length
//   req_row_start  : [num_reqs + 1] int32
//   req_group_start: [num_reqs + 1] int32 exclusive prefix sum of group counts
//   num_prefill : requests below this index are extend requests
void QsaBuildGroupPlan(const void* req_prefix_len, const void* req_seq_len, const void* req_row_start,
                       const void* slot_indices, const void* block_table, const void* req_group_start,
                       void* group_locs, void* write_locs, size_t num_reqs, size_t num_prefill, size_t ratio,
                       size_t ring_slots, size_t max_blocks, size_t block_token_num, size_t comp_page,
                       int32_t page_offset, cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaGatherContextKv
// -----------------------------------------------------------------------------
// Gather a request's whole context out of the block-arena K/V cache into the
// packed (varlen) layout the sparse chunk kernel consumes:
//
//   for j in [cu_k[r], cu_k[r+1]) with r = req_of_row[row]:
//     out_k[j] = k_cache[req_to_token[req_indices[r] * req_stride + (j - cu_k[r])]]
//
// sglang performs this step with `k_buffer.index_select(0, req_to_token[req, :seq_len])`
// (qwen_sparse_attn_backend.py, extend path) — pool plumbing rather than a
// ported algorithm kernel, hence native CUDA. The write index derived this way
// is the position a query token's expanded top-k indices point at.
//
//   k_cache/v_cache : this layer's block-arena base pointers
//   req_to_token    : [req_cap, req_stride] int32
//   req_indices     : [batch] int32 request-table row per request
//   cu_k            : [batch + 1] int32 (exclusive prefix sum of context lens)
//   out_k/out_v     : [cu_k[batch], row_elems] where row_elems = num_kv_heads * head_dim
void QsaGatherContextKv(const void* k_cache, const void* v_cache, const void* req_to_token, const void* req_indices,
                        const void* cu_k, void* out_k, void* out_v, size_t batch, size_t row_elems,
                        size_t req_stride, cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaTopkCompact
// -----------------------------------------------------------------------------
// Post-pass over one top-k row: keep the indices that fall inside the row's
// window, relabel them window-relative, pack them to the front in ascending
// order, then -1 fill the tail. Rows are `k` int32 wide and contiguous.
//
// The ascending order is part of the contract, not cosmetic. topk_v2 assigns
// its output positions with an intra-CTA atomic counter, so the same logits
// yield the same selected set in a run-dependent order; the QSA sparse
// attention folds over this order, which made prefills nondeterministic once
// the selection path was taken (more than `k` candidate blocks, i.e. > 2048
// tokens at compress_ratio 4). Sorting inside the compaction makes the order a
// function of the selected set alone.
//
// topk_v2 (TopKWrapper::TransformV2) searches [0, seq_lens[row]) and emits the
// raw column index, while the QSA prefill tile packs the batch's compressed-K
// rows into one matrix, so a row's window is [starts[row], seq_lens[row]) with
// starts[row] > 0 for every request but the first. Columns below the window
// start are -inf (the indexer MQA mask), so they can only surface in the top-k
// output when the window holds fewer than k entries; the retired
// launch_topk512 wrote -1 for those slots and put the valid ones first, which
// is what the expand kernel's positional read expects. This kernel restores
// that layout.
//
//   block_indices : [rows, k] int32, in/out
//   starts        : [rows] int32 window start (0 for decode rows: no-op)
void QsaTopkCompact(void* block_indices, const void* starts, size_t rows, size_t k, cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaFillF32
// -----------------------------------------------------------------------------
// Fill `n` float elements with `value`.
//
// Exists because the paged decode MQA only writes `logits[b, pos]` for `pos <
// context_len` (see qwen4_exp_qsa_triton/qsa_mqa_tilelang.py); the rest of the
// row has to already hold -inf or the block top-k picks cold-garbage slots.
// cudaMemsetAsync cannot express -inf (0xFF bytes are a NaN pattern, not
// -inf), so the fill is a kernel.
void QsaFillF32(void* dst, float value, size_t n, cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaScaleF32
// -----------------------------------------------------------------------------
// Multiply `n` float elements by `scale` in place.
//
// The indexer MQA prefill cubin emits the raw ReLU'd head sum; upstream applies
// the 1/sqrt(index_head_dim) score scale in its python wrapper
// (tilelang_qsa_mqa_prefill: logits.div_(...)). The decode cubin bakes the
// divisor in, so the module scales the prefill logits with this kernel to keep
// both paths on the same numerics before QsaFastTopk.
void QsaScaleF32(void* dst, float scale, size_t n, cudaStream_t stream);

}  // namespace ksana_llm
