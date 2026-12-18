/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#ifdef ENABLE_CUDA
#  include <cuda_runtime.h>

#  include "csrc/kernels/nvidia/rotary_embedding/rotary_embedding.h"
#endif

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "layers/mla_output_gate_layer.h"
#include "models/base/buffer_manager.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta.h"
#include "models/qwen4_exp/qwen4_exp_config.h"
#include "modules/basic/linear.h"
#include "utils/status.h"

namespace ksana_llm {

// Growable device scratch for the sparse-attention K/V packing.
//
// The packed row count is data dependent: an extend step packs each request's
// FULL context (sglang's `torch.cat(k_parts)` in qwen_sparse_attn_backend.py),
// while a decode-only step packs just the selected rows.  Sizing the pool for
// the worst case would double the KV cache, so the buffer grows with the
// forward's actual need -- the same lazy-`cudaMalloc` pattern the GDN prefill
// metadata uses (GdnPrefillMetaDevBuf).
struct QsaPackedKv {
  void* k = nullptr;
  void* v = nullptr;
  size_t rows = 0;        // capacity in rows
  size_t row_bytes_ = 0;  // bytes per row of the current allocation
  ~QsaPackedKv();
  // Ensures room for `need` rows of `row_bytes` each.  `with_v` is false for
  // K-only pools (the request-to-token map, the prefill logits tile), which
  // would otherwise waste half the allocation.
  void Ensure(size_t need, size_t row_bytes, bool with_v);
};

// Buffers for the Qwen4-Exp QSA (Qwen Sparse Attention) subsystem.
//
// Persistent pools are indexed by the node-local full-attention layer index,
// because every QSA layer keeps its own indexer state:
//
//   k_state_ring       [num_fa_layers, ring_slots + max_tokens, index_head_dim]
//   compressed_k       [num_fa_layers, compressed_slots, index_head_dim]
//
// with
//   ring_slots       = ratio * (slot_pool_capacity + 1)
//   compressed_slots = (num_blocks + 1) * comp_page
//
// so the compressed-K pool keeps the *same block ids* as the attention KV
// cache: compressed slot = (block_id + 1) * comp_page + (pos %
// block_token_num) / ratio.  Page 0 is reserved as an inert sink so an absent
// (block_id < 0) table entry maps onto readable, zeroed memory instead of
// wrapping into a real page.  The indexer's paged MQA therefore reads the
// per-request block table with page_size = block_token_num / ratio = comp_page.
//
// The raw-K ring holds the last `ratio` positions of every in-flight request
// (slot = req_slot * ratio + pos % ratio) so a compressed group can be built
// from the ring alone even when its members straddle a chunk boundary.
// `rope_position_ring` stores the RoPE coordinates of each ring slot; positions
// depend only on (request, position), never on the layer, so one pool is shared
// by all layers.
//
// Both pools are dual-region, `ring_slots + max_tokens` rows:
//
//   [0, ring_slots)          the per-request ring; row `slot * ratio + pos % ratio`
//   [ring_slots, +max_tokens) this forward's chunk staging: row `ring_slots + row`
//
// EVERY row of a forward is staged in the chunk region, decode rows included.
// A row cannot go straight into its ring slot: the slot it would take may still
// be read this forward as an older member of a group that straddles the chunk
// boundary.  (sglang sidesteps this by asserting ratio-aligned chunk prefixes --
// qwen_sparse_attn_backend.py:585 `torch._assert_async((prefix_lens % ratio ==
// 0).all())` -- which KsanaLLM's scheduler does not guarantee.)  `group_locs`
// addresses pre-prefix members in the ring and this forward's members in the
// chunk region, and a scatter after the compress copies the last
// `min(chunk, ratio)` staged rows into their ring slots.  The ring then always
// holds the request's last `ratio` positions, which is what the next group's
// completion needs.
//
// Scratch buffers are shared by all layers: layers run back to back on the same
// stream, so one per-forward scratch set is enough.
struct QsaBuffers {
  // ---- persistent, per node-local full-attention layer ----
  Tensor k_state_ring;        // [num_fa_layers, ring_slots + max_tokens, index_head_dim]
  Tensor compressed_k;        // [num_fa_layers, compressed_slots, index_head_dim]
  Tensor rope_position_ring;  // [ring_slots + max_tokens, 3] int64

  // ---- persistent, shared by all layers ----
  // The indexer reads a float32 cos/sin cache; the model's RoPE cache is
  // storage-dtype, so QSA owns a private fp32 one rather than a per-layer copy.
  Tensor indexer_cos_sin;  // [max_position_embeddings, rotary_dim] fp32, row = [cos|sin]
  Tensor axis_map;         // [rotary_dim / 2] int32, all-zero (text: one position axis)

  // ---- per-forward scratch, shared by all layers ----
  Tensor index_qk;       // [max_tokens, (index_n_heads + index_kv_heads) * index_head_dim]
  Tensor q_indexer;      // [max_tokens, q_heads_padded, index_head_dim]
  Tensor mqa_logits;     // [max_reqs, mqa_cols] fp32 (decode MQA)
  Tensor block_indices;  // [max_tokens, block_topk] int32
  Tensor topk_indices;   // [max_tokens, final_topk] int32
  Tensor q_rows;         // [max_tokens, num_heads, head_dim]
  Tensor k_rows;         // [max_tokens, num_kv_heads, head_dim]
  Tensor v_rows;         // [max_tokens, num_kv_heads, head_dim]
  Tensor attn_out;       // [max_tokens, num_heads, head_dim]
  Tensor block_table;    // [max_reqs, max_blocks_per_req] int32 (per request)
  Tensor block_rows;     // [max_reqs, max_blocks_per_req] int32 (per decode-token row)
  Tensor cu_q_arange;    // [max_reqs + 1] int32 = iota (varlen query offsets)
  Tensor topk_meta;      // [(max_tokens + 1) * 2] int32 (topk_v2 plan scratch)
  Tensor meta_i32;       // see Meta32
  Tensor meta_i64;       // see Meta64

  // Grown to [max_reqs, req_stride] int32 per forward; req_stride = this
  // forward's block-rounded longest context, so the table stays dense instead
  // of being padded to the model's max context.
  QsaPackedKv req_to_token;

  QsaPackedKv comp_k_packed;  // this batch's compressed-K rows, request-major ([keys, index_head_dim])
  QsaPackedKv packed;         // sparse-attention K/V packing of the selected rows (decode)
  QsaPackedKv packed_ctx;     // full-context K/V packing (extend / chunked prefill)
  QsaPackedKv logits_pre;     // packed prefill MQA logits tile [row_tile, keys] fp32

  // H2D staging, reused across forwards (one BuildMeta per forward).
  std::vector<int32_t> host_i32;
  std::vector<int64_t> host_i64;

  // Per-forward scalars, shared by all layers: only the first QSA layer runs
  // BuildMeta each forward, so these must live on the shared buffers instead
  // of per-instance members (later layers would otherwise read stale zeros).
  size_t num_reqs = 0;
  size_t num_prefill_reqs = 0;
  size_t num_decode_reqs = 0;
  size_t groups = 0;
  size_t max_prefill_chunk = 1;
  size_t chunk_req_stride = 0;  // block-arena token stride of this forward's req_to_token
  size_t max_req_blocks = 0;
  // atb_kv_cache_base_blk_ids carries flat ATB-plane ids (raw block id scaled
  // by the per-block layer stride: 1 for dsa, layer_num for mla, layer_num * 2
  // otherwise for the K/V pair). Every QSA kernel addresses per-layer K/V
  // caches and the private compressed-K pool with RAW block ids, so BuildMeta
  // divides the flat scale out before filling its own tables.
  size_t kv_flat_divisor = 1;

  // Offsets inside meta_i32.  Every array is sized for the model maximum; a
  // forward only fills the prefix it needs.
  struct Meta32 {
    size_t req_of_row = 0;       // [max_tokens] request index owning the token row
    size_t query_positions = 0;  // [max_tokens] absolute position of the row's token
    size_t row_seq_len = 0;      // [max_tokens] full token length visible to the row
    size_t kv_slots = 0;         // [max_tokens] block-arena K/V slot (block_index * stride_rows + row)
    size_t mqa_starts = 0;       // [max_tokens] packed window start of each row (constant 0)
    size_t mqa_ends = 0;         // [max_tokens] compressed context length per row
    size_t req_starts = 0;       // [max_reqs + 1] token-row offsets of each request
    size_t req_prefix_len = 0;   // [max_reqs] already-cached prefix length
    size_t req_seq_len = 0;      // [max_reqs] full context length
    size_t req_group_start = 0;  // [max_reqs + 1] exclusive prefix sum of group counts
    size_t req_cu_c = 0;         // [max_reqs + 1] exclusive prefix sum of compressed lengths
    size_t req_cu_k = 0;         // [max_reqs + 1] exclusive prefix sum of context lengths (prefill)
    size_t req_cu_q = 0;         // [max_reqs + 1] exclusive prefix sum of chunk lengths (prefill)
    size_t req_indices = 0;      // [max_reqs] request index (iota)
    size_t tail_src = 0;         // [max_reqs * ratio] chunk rows staged for the ring
    size_t tail_dst = 0;         // [max_reqs * ratio] their ring slots
    size_t tail_count = 0;       // [max_reqs] staged rows per request
    size_t group_locs = 0;       // [max_groups * ratio] pool slots of a completed group
    size_t write_locs = 0;       // [max_groups] compressed-K slot of a completed group
    size_t valid_counts = 0;     // [max_reqs] valid top-k entries per request
    size_t cu_k = 0;             // [max_reqs + 1] packed-K offsets (decode)
    size_t total = 0;
  } meta32;

  // Offsets inside meta_i64.
  struct Meta64 {
    size_t cache_loc = 0;        // [max_tokens] raw-K ring / chunk-region slot (q-prep input)
    size_t query_positions = 0;  // [max_tokens] absolute position of the row's token
    size_t total = 0;
  } meta64;

  // Geometry (set once by CreateBuffers, read by every layer module).
  size_t ring_slots = 0;
  size_t compressed_slots = 0;
  size_t comp_page = 0;  // block_token_num / ratio: compressed page size
  size_t num_fa_layers = 0;
  size_t max_tokens = 0;
  size_t max_reqs = 0;
  size_t max_blocks_per_req = 0;
  size_t block_token_num = 0;
  // Token rows between the starts of consecutive blocks in the block arena:
  // attn_backend_config.block_size / K/V row bytes (= the full-attention K/V
  // planes per block times block_token_num).  All QSA consumers address a
  // plane as `slot * row_bytes`, so slots and req_to_token encode
  // block_id * kv_block_stride_rows + within-block row; using block_token_num
  // as the stride made V of block b alias K of block b+1 in the same layer.
  size_t kv_block_stride_rows = 0;
  size_t num_blocks = 0;
  size_t req_stride = 0;
  size_t mqa_cols = 0;  // paged decode MQA logits width = round_up(max_blocks_per_req * comp_page, 64)
  size_t max_groups = 0;

  // Bumped by the model once per forward; the first layer to see a new value
  // rebuilds the shared per-forward metadata.
  uint64_t forward_epoch = 0;
  uint64_t built_epoch = 0;
};

// QSA full-attention layer of Qwen4-Exp: replaces the dense MHA of the
// Qwen3.5-MoE full-attention layers.  Ported from sglang PR #36497
// (python/sglang/srt/layers/attention/qsa/*.py +
//  qwen_sparse_attn_backend.py).
//
// Forward chain (per layer, over the normed/mixed hidden states):
//   1. indexer: index_qk_proj -> index-q Gemma norm + MRoPE + raw-K ring store
//      -> raw-K group mean + Gemma norm + MRoPE -> compressed-K cache
//      -> paged MQA logits -> top-512 compressed blocks -> expand to 2051
//      logical token positions.
//   2. attention: q/k/v proj (q carries the fused gate half) -> q/k Gemma norm
//      -> (M)RoPE -> KV cache store -> sparse attention over the selected
//      positions -> attn_out * sigmoid(gate) -> o_proj.
class Qwen4ExpQsaAttention {
 public:
  Qwen4ExpQsaAttention(int layer_idx, int local_layer_idx, bool is_neox, const QsaConfig& qsa_config,
                       LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config,
                       QsaBuffers& buffers);
  ~Qwen4ExpQsaAttention() = default;

  // Input: hidden_buffer_tensors_0[0] = normed/mixed hidden [rows, hidden_units].
  // Output: reduce_buffer_tensors[0] when the model is TP-sharded (the caller
  // all-reduces), otherwise hidden_buffer_tensors_0[0].
  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 const bool is_multi_token_forward, ForwardingContext& forwarding_context,
                 Qwen35SharedAttentionMeta& shared, Qwen35FlashAttentionMeta& flash);

  // Allocate the pools above.  Called once during model creation.
  //
  // `num_blocks` / `max_blocks_per_req` come from the KV block allocator (the
  // caller reads them off the block cache layout) because the compressed-K pool
  // mirrors the attention KV cache's block ids exactly.
  static Status CreateBuffers(BufferManager* buffer_mgr, const LayerCreationContext& creation_context,
                              const RuntimeConfig& runtime_config, const AttentionCreationConfig& attn_config,
                              const QsaConfig& qsa_config, size_t num_fa_layers, size_t num_blocks,
                              size_t max_blocks_per_req, QsaBuffers& buffers);

 private:
#ifdef ENABLE_CUDA
  // Builds this forward's host metadata (per-token ring slots, completed
  // groups, request tables, MRoPE positions) and copies it to the device
  // block.  Called once per forward, before any layer runs.
  Status BuildMeta(ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                   Qwen35FlashAttentionMeta& flash, size_t rows, size_t pre_tok);

  // Steps 1 (indexer) and 2 (sparse attention) of the forward chain. Both read
  // this forward's metadata (buffers_.meta32 / meta64) and the geometry baked
  // into the layer at construction. ForwardAttention leaves its gated result in
  // buffers_.attn_out; the caller applies o_proj and routes the output.
  Status ForwardIndexer(const Tensor& x, cudaStream_t stream);
  Status ForwardAttention(const Tensor& x, void* k_cache, void* v_cache, cudaStream_t stream);

  int layer_idx_ = 0;
  int local_layer_idx_ = 0;  // node-local full-attention layer index (own pool slot)
  // node-local layer index (layer_idx_ - lower_layer_idx): layer_kv_cache_ptr
  // is registered layer-major over ALL node layers (GDN layers included, each
  // holding an unused cache slot), so the cache lookup cannot reuse the
  // FA-dense pool index.
  int node_layer_idx_ = 0;
  int rank_ = 0;
  bool is_neox_ = true;

  size_t rows_ = 0;
  size_t pre_tok_ = 0;  // [0, pre_tok_) = prefill token rows, [pre_tok_, rows_) = decode
  size_t aux_epoch_ = 0;  // epoch of the last BuildMeta this layer consumed

  uint32_t num_heads_ = 0;     // local (per attn-TP rank) q heads
  uint32_t num_kv_heads_ = 0;  // local kv heads
  uint32_t head_dim_ = 0;
  uint32_t rotary_dim_ = 0;
  float eps_ = 1e-6f;
  float softmax_scale_ = 1.0f;

  uint32_t index_head_dim_ = 128;
  uint32_t index_n_heads_ = 4;
  uint32_t index_kv_heads_ = 1;
  uint32_t q_heads_padded_ = 8;
  uint32_t ratio_ = 4;
  uint32_t block_topk_ = 512;
  uint32_t final_topk_ = 2051;

  QsaBuffers& buffers_;

  std::shared_ptr<Linear> index_qk_proj_;
  Tensor q_layernorm_w_;  // indexer q Gemma norm (raw checkpoint w, applied as 1 + w)
  Tensor k_layernorm_w_;  // indexer k Gemma norm

  // Main attention.  The weight loader de-interleaves the checkpoint's fused
  // q_proj into a plain per-head query matrix plus attn_gate
  // (qwen3_5_weight_loader.cpp PostProcessFaLayer), so these bind as four
  // ordinary GEMMs.
  std::shared_ptr<Linear> q_proj_;
  std::shared_ptr<Linear> attn_gate_proj_;
  std::shared_ptr<Linear> k_proj_;
  std::shared_ptr<Linear> v_proj_;
  std::shared_ptr<Linear> o_proj_;
  Tensor q_norm_w_;  // Gemma norm (raw w), applied as 1 + w to match sglang
  Tensor k_norm_w_;

  // Raw pre-activation gate projection; filled before the q/k/v GEMMs so the
  // shared workspace the GEMMs scribble on cannot clobber it.
  Tensor attn_gate_buffer_;

  std::unique_ptr<MlaOutputGateLayer> output_gate_;

  // Main-attention RoPE (rotary_dim = partial rotary prefix, NeoX).
  std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda> rotary_embedding_cuda_;

  // All-ones int64 mask: RotaryEmbeddingCuda dereferences `mask[token_idx]`
  // unconditionally, so there is no "no mask" encoding.
  Tensor rope_mask_ones_;

  // Cached device base pointers of this layer's slices of the shared pools.
  void* k_state_ring_base_ = nullptr;
  int64_t* rope_position_ring_base_ = nullptr;
  void* compressed_k_base_ = nullptr;
#endif
};

}  // namespace ksana_llm
