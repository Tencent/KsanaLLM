/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "utils/status.h"

namespace ksana_llm {

struct Context;
class Tensor;

// DeepSeek-V4.1 sliding-window attention (SWA), composed from the Kunlun primitives that were each
// pinned down against the device in their own probe tests:
//
//   Q/KV side and window write: fused RoPE and XB cache insertion
//   attention   xfa::hybrid_attention                             (XpuHybridAttention)
//   O side      infer_ops::rotary_embedding, inverse
//
// ── Where the window lives ──────────────────────────────────────────────────
//
// In the model's own SWA pool — the "SWA-cache" block pool the scheduler allocates per request and
// that the prefix cache keeps alive between requests. That is the same store the CUDA path uses,
// and it is what makes a prefix hit work: the KV a request reuses is already in the pool when the
// request starts, so the layer reads it instead of having to replay those tokens through itself.
// It also means the layer holds no per-request state at all, so a step's batch order is irrelevant
// and a request that finishes never shifts another one's history.
//
// One pool block holds every layer's region, concatenated, so this layer's rows inside a block are
// contiguous but the regions of consecutive blocks are `block_bytes` apart, not
// `block_token_num * row_bytes`. `Dsv4SwaPoolFlatRow` maps both the write slots and attention indices
// to row offsets that include this stride.
//
// A pool row is `head_dim` bf16 values — the layout the SWA-cache block layout sizes on this
// backend, and the one both the writer and `hybrid_attention` speak. So a step is:
//
//   1. a fused call rotates Q, converts it to XB in place, and writes rotated XB KV to the pool;
//   2. the attention reads the pool directly through the index rows built below.
//
// Each query has a row of `window_size` flat pool indices, beginning at its oldest visible
// position. Causal attention uses the original request boundaries and final sequence lengths;
// XFA derives each query's causal length from its offset inside that request.
//
// Column k's pool row comes from one of two places, both host-visible:
//
//   position <  prefix_len  -> the request's prefix tail, which the MQA builder already resolves to
//                             pool rows (`swa_prefix_tail_block_indices`), one entry per prefix
//                             position from prefix_len - (window - 1) on;
//   position >= prefix_len  -> this step's own token, at `raw_out_loc[token]`.
//
// Short histories need no special case: with `first = 0` the row simply starts at position 0, whose
// tail entry the builder filled from the request's first block.
//
// Columns at or past the token's own position are not read (the kernel's column count excludes
// them), but they still hold a valid row — the token's own — rather than a sentinel: the op was
// measured to treat whatever value a column it reads carries as a row number, `-1` included, so a
// column count that came out one too large must not turn into an out-of-range read.
//
// DSpark instead gives all queries in a request the same last `window_size` prefix rows followed
// by its entire draft block. The index width grows to fit both, and kv_len is the visible row
// count. Query/RoPE positions remain the tokens' original positions.
struct Dsv4SwaKunlunSpec {
  int num_heads = 0;         // query heads per token
  int head_dim = 0;          // pool row width, and the attention head width (512 in this SDK)
  int rope_dim = 0;          // rope tail inside a row, also the rope width of the O-side op (64)
  int window_size = 0;       // window width; the write op requires exactly 128 in this SDK
  int max_tokens = 0;        // maximum query tokens per step
  int max_draft_tokens = 0;  // configured maximum DSpark block length, reserved at initialization
  int max_position = 0;      // rows of the RoPE table, which bounds the O-side op
  float eps = 0.0f;          // RMSNorm epsilon of the KV norm
  float scale = 0.0f;        // softmax scale
  int compress_ratio = 0;    // 0 = window only; 1/2 = the layer also reads a compressed-KV set
};

// The device address of a pool row. `pos` is the pool token position the model hands out
// (`raw_out_loc` / `swa_prefix_tail_block_indices`): `block * block_token_num + offset`.
//
// `hybrid_attention` addresses its cache as one contiguous array of rows — `base + index *
// row_bytes` — with no block dimension, while a pool block carries every layer's region and so is
// `block_bytes` (not `block_token_num * row_bytes`) apart from the next. The flat row index below
// is the position's byte offset measured in rows, which is what makes the strided pool look
// contiguous to the op.
struct Dsv4SwaPoolGeometry {
  int64_t block_token_num = 0;  // rows of this layer inside one block
  int64_t rows_per_block = 0;   // `block_bytes / row_bytes`: the stride between blocks in rows
};

inline int64_t Dsv4SwaPoolFlatRow(int64_t pos, const Dsv4SwaPoolGeometry& geom) {
  return (pos / geom.block_token_num) * geom.rows_per_block + (pos % geom.block_token_num);
}

inline void* Dsv4SwaPoolAddress(void* pool_base, int64_t pos, int64_t block_token_num, int64_t block_bytes,
                                int64_t row_bytes) {
  return static_cast<uint8_t*>(pool_base) + (pos / block_token_num) * block_bytes + (pos % block_token_num) * row_bytes;
}

// Device buffers. The caller owns every one of them; the pool is the model's.
struct Dsv4SwaKunlunBuffers {
  void* q = nullptr;                     // [Σq, num_heads, head_dim] BF16 input, rotated XB output in place
  void* kv = nullptr;                    // [Σq, head_dim] BF16 normalized KV input, preserved
  const float* cos_sin_cache = nullptr;  // [max_pos, rope_dim] fp32, cos in the first half
  const int64_t* positions = nullptr;    // [Σq], the absolute position of every query token

  const int64_t* slot_mapping = nullptr;  // [Σq], flat write slots for the fused cache insertion
  // [Σq, window_width] device rows, uploaded before attention reads them.
  int32_t* win_indices = nullptr;
  const int32_t* win_indices_host = nullptr;  // [Σq, window_width] flat pool row indices
  int window_width = 0;                       // DSpark expands this to hold the prefix and draft block
  bool noncausal = false;

  void* pool_base = nullptr;  // this layer's base inside the model's SWA pool
  int64_t pool_rows = 0;      // addressable flat pool rows, including the stride between blocks

  void* o = nullptr;  // [Σq, num_heads, head_dim] bf16, the attention output, then the O side
                      // rotates its rope tail in place

  // Host mirrors and device copies of attention boundaries [batch_num + 1] and key lengths
  // [batch_num]. DSpark uses one single-query request per token.
  const int32_t* q_lod_host = nullptr;
  const int32_t* kv_len_host = nullptr;
  int32_t* q_lod_device = nullptr;
  int32_t* kv_len_device = nullptr;
  int64_t batch_num = 0;
  int64_t max_seq_q = 1;

  // ── sparse half (compress_ratio != 0 only) ───────────────────────────────
  // XFA attends both pools with one joint softmax, deriving
  // each token's visible compressed count from kv_len / compress_ratio and com_topk_columns.
  const float* attn_sink = nullptr;      // [num_heads] fp32, or null
  const int32_t* com_indices = nullptr;  // [Σq, com_topk_columns] int32, final rows; unused padding is -1
  void* com_pool_base = nullptr;         // this layer's base inside the compressed-KV pool
  int64_t com_rows = 0;                  // addressable flat rows of that region
  int64_t com_topk_columns = 0;          // 0 = no sparse half
};

// One step's per-request geometry, as the model hands it in.
struct Dsv4SwaKunlunRequests {
  int batch = 0;                    // requests in this step
  std::vector<int32_t> q_lod;       // [batch + 1], cumulative extend offsets
  std::vector<int32_t> prefix_len;  // [batch], cached history in front of each request
  bool noncausal = false;
};

// The host-computed geometry of one step. Sized Σq = q_lod[batch].
struct Dsv4SwaKunlunPlan {
  std::vector<int64_t> positions;     // [Σq], prefix_len + offset within the request
  std::vector<int32_t> kv_len;        // per-request causal history or per-token DSpark visible length
  std::vector<int32_t> q_lod;         // causal request boundaries or DSpark single-query boundaries
  std::vector<int64_t> slot_mapping;  // [Σq], flat pool rows for KV writes
  std::vector<int32_t> win_indices;   // [Σq, window_width], flat pool rows for attention
  int window_width = 0;
  int64_t token_num = 0;
  int64_t max_seq_q = 1;
};

// Kunlun-side state of a DeepSeek-V4.1 SWA attention layer.
//
// The layer keeps no window cache of its own: the KV of every token lives in the model's SWA pool,
// in the row the scheduler assigned it, which is what lets a prefix-cache hit and the next decode
// step read it back. This state owns the index workspaces and the host geometry of one
// step. Q is rotated in place; KV input is preserved. See above for the pool layout,
// the index rows and the cache write.
struct Dsv4SwaKunlunState {
  // Model geometry of this layer. `head_dim` must be the pool row width (512 in this SDK) and
  // `window_size` must be 128.
  Dsv4SwaKunlunSpec spec;

  // Device scratch is shared across layers and phases of the same geometry.
  // [max_tokens, aligned(window_size + max_draft_tokens)] int32, allocated once at initialization.
  std::shared_ptr<Tensor> win_indices;
  std::shared_ptr<Tensor> slot_mapping;  // [max_tokens] int64, fused cache-write slots
  std::shared_ptr<Tensor> q_lod;         // [max_tokens + 1] int32, attention request boundaries
  std::shared_ptr<Tensor> kv_len;        // [max_tokens] int32
  std::shared_ptr<Tensor> positions;     // [max_tokens] int64, query positions derived from request geometry

  // Host staging, refreshed every step. The slot and index geometry is computed on the host and
  // uploaded per step on the primary compute stream.
  Dsv4SwaKunlunPlan plan;

  int max_tokens = 0;

  // Model-owned RoPE table initialized by AttentionLayer::Init and borrowed from
  // rotary_embedding_klx_: [max_pos, rope_dim] fp32, cos in the first half.
  const void* cos_sin_cache = nullptr;

  // Allocates every buffer above. The model normalizes KV before passing it to the layer.
  Status Init(const Dsv4SwaKunlunSpec& spec_in, int max_tokens_in, Context* context, const std::string& layer_name);
};

// Builds positions, key lengths, write slots and window indices from request geometry.
//
// `raw_out_loc` holds the pool position assigned to each query token; `prefix_tail_rows` holds
// each request's prefix-tail pool rows,
// `prefix_tail_stride` entries each, entry m holding the pool row of prefix position
// `prefix_len - (window - 1) + m` in causal mode, or `prefix_len - window + m` for DSpark
// (and `-1` for positions before the sequence starts). The index
// rows carry flat rows over the strided pool, not the token positions themselves.
void PrepareDsv4SwaHost(const Dsv4SwaKunlunSpec& spec, const Dsv4SwaKunlunRequests& reqs, const int32_t* raw_out_loc,
                        const int32_t* prefix_tail_rows, int prefix_tail_stride, const Dsv4SwaPoolGeometry& pool,
                        Dsv4SwaKunlunPlan* plan);

// Runs one SWA step: ropes Q and the already-normalized KV in place, copies KV into the model's
// SWA pool, attends jointly over its window and selected compressed KV, and rotates the attention
// result back on the way out. Q becomes XB in place and the BF16 KV input remains unchanged.
//
// The attention result is read and written in place at `buffers.o`.
Status Dsv4SwaKunlunForward(const Dsv4SwaKunlunSpec& spec, const Dsv4SwaKunlunBuffers& buffers, int64_t token_num,
                            Context* context);

}  // namespace ksana_llm
