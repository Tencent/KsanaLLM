/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

// XPU 基础头单独成块，确保排在 xfa/infer_ops 之前（.clang-format 里 IncludeBlocks: Preserve，
// 块内排序、块间不重排）。flash_api.h 来自 XMLIR SDK 且未验证自包含，不要与本块合并。
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <flash_api.h>       // xfa::flash_attention_context_vllm, xfa::paged_attention
#include <infer_ops.h>       // infer_ops::reshape_and_cache
#include <infer_ops_rope.h>  // infer_ops::rotary_embedding_neox

#include <cstdint>
#include <type_traits>

#include "device/kunlun/hybrid_attention_workspace.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"

namespace ksana_llm {

// Template naming convention: see KUNLUN_TEMPLATE_NAMING.md for the shared glossary
// (T, TW, TID, ...). This file additionally uses:
//   TCACHE — KV-cache storage dtype (paged/flash attention)
//   TR     — rotary_pos_emb dtype (RoPE)

// rotary position embedding (neox style): in-place modify query and key
// positions [num_tokens], query [num_tokens, num_heads * head_size]
// key [num_tokens, num_kv_heads * head_size], cos_sin_cache [max_pos, rot_dim]
template <typename T>
int XpuRotaryEmbeddingNeox(xdnn::Context* ctx, const int64_t* positions, T* query, T* key, const T* cos_sin_cache,
                           int rot_dim, int num_heads, int num_kv_heads, int head_size, int num_tokens);

// In-place RoPE on the leading `rot_dim` of each head. cos_sin_cache is
// [max_position, rot_dim] with the first half cos and the second half sin.
// is_neox selects NeoX (half) or GPT-J (adjacent) pairing.
template <typename T>
int XpuRotaryEmbedding(xdnn::Context* ctx, const int64_t* positions, T* query, T* key, const T* cos_sin_cache,
                       int rot_dim, int64_t query_stride, int64_t key_stride, int64_t head_stride, int num_heads,
                       int num_kv_heads, int head_size, int64_t num_tokens, int64_t max_position, bool is_neox);

// flash attention (prefill/context): pass qlod/kvlod for prefill, block_table for decode.
template <typename T, typename TCACHE, typename TID = int32_t>
int XpuFlashAttentionContext(xdnn::Context* ctx, const T* q, const T* k, const T* v, const TCACHE* k_cache,
                             const TCACHE* v_cache, T* output, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv,
                             int64_t max_seq_cache, int64_t head_num, int64_t kv_head_num, int64_t head_dim,
                             bool is_causal, float softmax_scale, const TID* qlod, int qlod_len, const TID* kvlod,
                             int kvlod_len, const TID* cachelod, int cachelod_len, const TID* block_table,
                             int64_t block_size, int64_t max_blocks_per_seq, const TID* qlod_device,
                             const TID* kvlod_device);

// KV cache scatter via slot_mapping
template <typename T>
int XpuReshapeCachedKV(xdnn::Context* ctx, const T* k, const T* v, T* k_cache, T* v_cache, int32_t* slot_mapping,
                       int64_t num_tokens, int64_t num_blocks, int64_t num_heads, int64_t head_size,
                       int64_t block_size);

// paged attention (decode): Q vs paged KV cache
template <typename T, typename TID = int32_t>
int XpuPagedAttention(xdnn::Context* ctx, T* output, const T* query, const T* k_cache, const T* v_cache,
                      int64_t num_kv_heads, float scale, const TID* block_table, const TID* context_len,
                      int64_t block_size, int64_t max_context_len, int64_t batch_num, int64_t head_num,
                      int64_t head_dim, int64_t max_num_blocks_per_seq);

// Fused split(QKV) + RMSNorm(Q,K) + RoPE(Q,K) in one kernel launch.
// qkv: [num_tokens, (head_num + 2*kv_head_num) * head_dim]  (packed input)
// rotary_pos_emb: [2, 1, max_seqlen, rotary_dim]  (neox cache: cos-plane then sin-plane, doubled)
// q/k_norm_weight: [head_dim] in type T
// positions: [num_tokens]
// q_out: [num_tokens, head_num * head_dim], k_out/v_out: [num_tokens, kv_head_num * head_dim]
template <typename T>
int XpuSplitNormRopeNeox(xdnn::Context* ctx, const T* qkv, const T* rotary_pos_emb, const T* q_norm_weight,
                         const T* k_norm_weight, const int64_t* positions, T* q_out, T* k_out, T* v_out,
                         int64_t num_tokens, int64_t max_seqlen, int64_t head_num, int64_t kv_head_num,
                         int64_t head_dim, int64_t rotary_dim, float eps);

// Fused split(QKV) + RoPE(Q,K) in a single kernel launch, for models WITHOUT QK-Norm.
// This is the no-norm counterpart of XpuSplitNormRopeNeox: it replaces the
// 3x copy2d + 1x rotary_embedding_neox sequence with one kernel.
//
// qkv: [num_tokens, (head_num + 2*kv_head_num) * head_dim]  (packed input)
// cos_sin_cache: [max_seqlen, rotary_dim] — the SAME buffer/layout consumed by
//                XpuRotaryEmbeddingNeox (compact COS_SIN layout), NOT the
//                doubled neox cache that XpuSplitNormRopeNeox expects.
// positions: [num_tokens]
// q_out: [num_tokens, head_num * head_dim], k_out/v_out: [num_tokens, kv_head_num * head_dim]
template <typename T>
int XpuSplitRopeNeox(xdnn::Context* ctx, const T* qkv, const T* cos_sin_cache, const int64_t* positions, T* q_out,
                     T* k_out, T* v_out, int64_t num_tokens, int64_t max_seqlen, int64_t head_num, int64_t kv_head_num,
                     int64_t head_dim, int64_t rotary_dim);

// ── xbfloat16 ("fast bf16") cast helpers ─────────────────────────────────────

// bf16 → xbf16 cast. Wraps xdnn::init_te (baidu::xpu::api::init_te<TX, TY>).
// Used at the attention entry to cast q/k/v from bf16 to xbf16 in the fast-bf16 path.
// Equal-width (2-byte) cast: supports in-place (in == out).
// Explicit instantiation: <bfloat16, xbfloat16_t>.
template <typename T_IN, typename T_OUT>
int XpuBf16ToXbf16(xdnn::Context* ctx, const T_IN* in, T_OUT* out, int64_t len);

// xbf16 → bf16 cast. Wraps xdnn::init_te (baidu::xpu::api::init_te<TX, TY>), symmetric with XpuBf16ToXbf16.
// Used before prefill merge to cast o_new/o_prefix from xbf16 to bf16 in the fast-bf16 path.
// Equal-width (2-byte) cast: supports in-place (in == out). Used before prefill merge, which runs in bf16.
// Explicit instantiation: <xbfloat16_t, bfloat16>.
template <typename T_IN, typename T_OUT>
int XpuXbf16ToBf16(xdnn::Context* ctx, const T_IN* in, T_OUT* out, int64_t len);

// ── MLA Kernels ──────────────────────────────────────────────────────────────

// dpsk_prefill_rotary_embedding: fused q_rope + kv_split(k_nope/v) + latent_cache rope + k_pe broadcast
// kv: [num_tokens, kv_head_num, kv_head_dim * 2] (kv_head_dim = qk_nope_head_dim = v_head_dim for MLA)
// q: [num_tokens, q_head_num, q_head_dim + rot_dim]  (in/out, rope applied to last rot_dim)
// latent_cache: [num_tokens, 1, latent_cache_dim + rot_dim] (in/out, rope applied to last rot_dim)
// k: [num_tokens, kv_head_num, kv_head_dim + rot_dim] (output, k_nope from kv + roped k_pe broadcast)
// v: [num_tokens, kv_head_num, kv_head_dim] (output, split from kv)
template <typename T, typename TR, typename TID = int64_t>
int XpuDpskPrefillRotaryEmbedding(xdnn::Context* ctx, const T* kv, const TR* rotary_pos_emb, T* q, T* latent_cache,
                                  T* k, T* v, const TID* positions, int64_t q_head_num, int64_t kv_head_num,
                                  int64_t q_head_dim, int64_t kv_head_dim, int64_t latent_cache_dim, int64_t rot_dim,
                                  int64_t num_tokens);

// dpsk_decode_rotary_embedding: in-place rope on query and key's last rot_dim dimensions
// query: [num_tokens, num_heads, query_stride] rope in [..., query_offset:query_offset+rot_dim]
// key: [num_tokens, num_kv_heads, key_stride] rope in [..., key_offset:key_offset+rot_dim]
template <typename T, typename TR, typename TID = int64_t>
int XpuDpskDecodeRotaryEmbedding(xdnn::Context* ctx, T* query, T* key, const TR* rotary_pos_emb, const TID* positions,
                                 int64_t max_seq_len, int64_t rot_dim, int64_t query_stride, int64_t key_stride,
                                 int64_t query_offset, int64_t key_offset, int64_t num_heads, int64_t num_kv_heads,
                                 int64_t num_tokens);

// dpsk_decode_rotary_embedding_v2: mixed-dtype decode RoPE. query is out-of-place
// (query_in T_IN → query_out T_OUT, e.g. bf16 → xbf16); key is in-place (T_IN,
// e.g. bf16 → bf16). Wraps infer_ops::dpsk_decode_rotary_embedding_v2.
//
// LAYOUT CONTRACT (verified against paged_mla_attention_layer.cpp:148-159 fast path):
//   query_in:   [num_of_tokens, num_heads,  nope_dim        + rope_dim]  (T_IN, raw q)
//                — nope_dim is the raw q's nope (qk_nope_head_dim), NOT kv_lora_rank.
//                RoPE v2 reads ONLY query_in[..., nope_dim:] (the rope tail) for rotation;
//                query_in's nope region is NOT copied or cast to query_out.
//   query_out:  [num_of_tokens, num_heads,  kv_lora_rank   + rope_dim]  (T_OUT)
//                — the first kv_lora_rank columns are written UPSTREAM by the w_uk_t
//                  stride bmm (xbf16); RoPE v2 MUST NOT touch them. RoPE v2 writes only
//                  query_out[..., kv_lora_rank:] (the rotated rope tail, cast T_IN→T_OUT).
//   key_inplace:[num_of_tokens, num_kv_heads, kv_lora_rank  + rope_dim]  (T_IN, in place)
//                — rope is rotated in place at [..., kv_lora_rank:]; nope untouched.
//
// IMPLICATION: nope_dim (query_in's nope width) and kv_lora_rank (query_out/key's nope
// width) are SEPARATE params; RoPE v2 does NOT copy-cast the nope region from query_in to
// query_out. The fast path relies on this — w_uk_t bmm pre-writes query_out's nope.
// rotary_pos_emb (TR): cos/sin cache; positions (TID): [num_of_tokens].
// Explicit instantiation: <bfloat16, xbfloat16_t, float, int64_t>.
template <typename T_IN, typename T_OUT, typename TR, typename TID = int64_t>
int XpuDpskDecodeRotaryEmbeddingV2(xdnn::Context* ctx, const T_IN* query_in, T_OUT* query_out, T_IN* key_inplace,
                                   const TR* rotary_pos_emb, const TID* positions, int64_t max_seq_len,
                                   int64_t rope_dim, int64_t nope_dim, int64_t kv_lora_rank, int64_t num_heads,
                                   int64_t num_kv_heads, int64_t num_of_tokens);

// MLA KV cache write: store [latent|k_pe] into paged blocks (num_heads=1, v=nullptr).
// TCACHE = T (default) → direct copy via reshape_and_cache. TCACHE ≠ T (e.g. T=bf16,
// TCACHE=xbf16) → fused cast+write via reshape_and_cache_cast.
template <typename T, typename TCACHE = T>
int XpuMlaReshapeCachedKV(xdnn::Context* ctx, const T* kv_data, TCACHE* kv_cache, int32_t* slot_mapping,
                          int64_t num_tokens, int64_t num_blocks, int64_t kv_cache_dim, int64_t block_size);

// Sparse MLA packed-latent write with per-step device lengths/block table and
// the physical block stride. Both eager and graph capture use this same kernel.
// num_blocks bounds the physical block ids and cache has num_blocks * block_stride_elems
// uint16 elements; the layer-local cache pointer already includes the layer offset.
int XpuMlaStorePackedKv(xdnn::Context* ctx, const uint16_t* packed, uint16_t* cache, const int32_t* block_table,
                        const int32_t* seq_lens, int64_t batch, int64_t num_blocks, int64_t table_cols,
                        int64_t block_token_num, int64_t kv_lora_rank, int64_t block_stride_elems);

// Store a request-major verify chain at seq_lens[request] - tokens_per_seq + token_index.
int XpuMlaStoreChainKv(xdnn::Context* ctx, const uint16_t* packed, uint16_t* cache, const int32_t* block_table,
                       const int32_t* seq_lens, int64_t tokens_per_seq, int64_t batch, int64_t num_blocks,
                       int64_t table_cols, int64_t block_token_num, int64_t kv_lora_rank, int64_t block_stride_elems);

// Prefix-free prefill store. Device qlod contains batch+1 monotonic boundaries
// starting at 0 and ending at tokens; rows within a request start at token 0.
// Cache is a layer-local pointer with an arbitrary physical block stride in
// uint16 elements. Invalid block ids are skipped, payload bits are unchanged.
// A split-fuse continuation passes a device uint64 prefix_lod (batch+1 cumulative
// prefix lengths, the same metadata as ModelInput::dp_input_prefix_uint64_tensor)
// and its query rows are written at prefix_lod[seq+1]-prefix_lod[seq] + local_query_pos.
int XpuMlaStorePrefillKv(xdnn::Context* ctx, const uint16_t* packed, uint16_t* cache, const int32_t* block_table,
                         const int32_t* qlod, int64_t tokens, int64_t batch, int64_t num_blocks, int64_t table_cols,
                         int64_t block_token_num, int64_t kv_lora_rank, int64_t block_stride_elems,
                         const uint64_t* prefix_lod = nullptr);

// Map request-local sparse indices to concatenated KV rows with row 0 as the
// padding sink: valid ids become kvlod[request] + id + 1; negative or
// out-of-request ids become 0. The caller must prepend one zero KV row while
// kvlod continues to describe the unpadded histories. Device LoD arrays have
// batch+1 monotonic prefix entries starting at 0, and qlod.back()==queries.
// Shifted row indices must fit int32. Output must not alias the input indices.
int XpuMlaGlobalIndices(void* stream, const int32_t* local, int32_t* global, const int32_t* qlod, const int32_t* kvlod,
                        int64_t queries, int64_t width, int64_t batch);

// GLM int8-mixed loc / index / dequant on a per-layer flat pool.
// slot = block_id * block_tokens + offset. Block 0 is the dummy page: loc writes
// -1 and the quant kernel skips it. Invalid sparse ids and even-topk pad columns
// fold to row 0. prefix_lod may be null. out_width is the row stride of `physical`: 0 means `width`, and any
// non-zero value below `width` is rejected so the caller's buffer size is never exceeded.
// Every GLM int8 entry point requires num_blocks > 1 because block 0 is the reserved dummy page.
int XpuGlm5Int8PrefillLoc(void* stream, int32_t* loc, const int32_t* block_table, const int32_t* qlod,
                          const uint64_t* prefix_lod, int64_t tokens, int64_t batch, int64_t num_blocks,
                          int64_t table_cols, int64_t block_tokens);
int XpuGlm5Int8DecodeLoc(void* stream, int32_t* loc, const int32_t* block_table, const int32_t* seq_lens, int64_t batch,
                         int64_t num_blocks, int64_t table_cols, int64_t block_tokens);
int XpuGlm5Int8PagedIndices(void* stream, const int32_t* local, int32_t* physical, const int32_t* block_table,
                            const int32_t* qlod, const int32_t* kvlod, int64_t queries, int64_t width, int64_t batch,
                            int64_t table_cols, int64_t block_tokens, int64_t num_blocks, int64_t out_width = 0);
int XpuGlm5Int8DequantGather(void* stream, const int8_t* cache, uint16_t* dense, const int32_t* block_table,
                             const int32_t* kvlod, int64_t batch, int64_t table_cols, int64_t block_tokens,
                             int64_t num_blocks, int64_t kv_lora);
// Fold negative or out-of-pool slots to 0. Extra output columns are 0.
int XpuGlm5Int8FoldSlots(void* stream, const int32_t* in, int32_t* out, int64_t rows, int64_t in_width,
                         int64_t out_width, int64_t num_slots);

// MLA Prefill Flash Attention: supports vo_head_dim (V output dim ≠ K dim)
template <typename T, typename TID = int32_t>
int XpuFlashMlaAttention(xdnn::Context* ctx, const T* q, const T* k, const T* v, T* output, int64_t batch_num,
                         int64_t max_seq_q, int64_t max_seq_kv, int64_t head_num, int64_t kv_head_num,
                         int64_t qk_head_dim, int64_t v_head_dim, bool is_causal, float softmax_scale, const TID* qlod,
                         int qlod_len, const TID* kvlod, int kvlod_len, int64_t block_size,
                         const TID* qlod_device = nullptr, const TID* kvlod_device = nullptr);

// MLA Decode Paged Attention: decode on compressed [latent|k_pe] cache
// query: [batch_num * q_seq_len, num_heads, kv_lora_rank + qk_rope_head_dim]
// kv_cache: paged blocks of [block_size, 1, kv_lora_rank + qk_rope_head_dim]
// valid_batch_host / valid_batch_device: pre-built [0,1,...,batch_num-1] prefix sequence
//   (host + device mirrors), prepared once per batch in ModelInput::PrepareATBKVCache.
//   Passing the device pointer lets VectorParam::to_xpu() skip its per-forward H2D copy.
template <typename T, typename TID = int32_t>
int XpuPagedMlaAttention(xdnn::Context* ctx, T* output, const T* query, const T* kv_cache, const TID* block_table,
                         const TID* context_len_device, const TID* context_len_host, const TID* valid_batch_host,
                         const TID* valid_batch_device, int64_t batch_num, int64_t q_seq_len, int64_t num_heads,
                         int64_t kv_lora_rank, int64_t qk_rope_head_dim, float scale, int64_t block_size,
                         int64_t max_context_len, int64_t max_num_blocks_per_seq);

// rmsnorm_split_col: fused RMSNorm + column split (wraps infer_ops::rmsnorm_split_col)
// input: [rows, q_dim + kv_dim + rot_dim]
// output_q: [rows, q_dim] — rmsnorm with weight0 (q_a_layernorm)
// output_kv: [rows, kv_dim] — rmsnorm with weight1 (kv_a_layernorm)
// output_latent: [rows, kv_dim + rot_dim] — rmsnorm(kv) concat raw_rope
template <typename T, typename TW>
int XpuRmsnormSplitCol(xdnn::Context* ctx, const T* input, const TW* weight0, const TW* weight1, T* output_q,
                       T* output_kv, T* output_latent, int64_t rows, int64_t q_dim, int64_t kv_dim, int64_t rot_dim,
                       float eps);

// ── MLA Prefix Cache Kernels ─────────────────────────────────────────────────

// Gather MLA compressed KV from paged cache: extracts kv_c and k_pe from paged blocks
// kv_cache: [NUM_BLOCKS, BLOCK_SIZE, kv_lora_rank + qk_rope_dim] (combined latent cache)
// kv_c_out: [sum_seq_length, kv_lora_rank] (gathered kv_a_normed)
// k_pe_out: [sum_seq_length, qk_rope_dim] (gathered k_pe)
// Addressing: src = kv_cache + (block_table[b*max_num_blocks_per_seq + i]*block_size + t) * cache_dim
// seq_lod / seq_lod_len: HOST CSR offsets, len = batch+1; seq b gathers seq_lod[b+1]-seq_lod[b] tokens
//   from token 0, i.e. reads ceil(len/block_size) entries from row b (trailing entries may be -1).
// seq_lod_device: optional DEVICE copy of seq_lod; nullptr lets the wrapper copy it internally.
// block_table: DEVICE [batch, max_num_blocks_per_seq]; values are RAW block ids relative to the passed
//   kv_cache pointer — layer offset must be in the POINTER (kv_cache_layer_ptr), NOT in the ids.
//   Do not pass slot_mapping-style ids (blk + layer_idx) here, that double-counts the layer stride.
// block_size: tokens per block; must equal block_token_num_ (same granularity as block_table/BLOCK_SIZE).
template <typename T, typename TID = int32_t>
int XpuGatherMlaCache(xdnn::Context* ctx, const T* kv_cache, T* kv_c_out, T* k_pe_out, int64_t kv_lora_rank,
                      int64_t qk_rope_dim, const TID* seq_lod, int seq_lod_len, const TID* seq_lod_device,
                      const TID* block_table, int64_t block_size, int64_t max_num_blocks_per_seq);

// Flash MLA Attention with LSE output: same as XpuFlashMlaAttention but returns softmax_lse
template <typename T, typename TID = int32_t>
int XpuFlashMlaAttentionWithLse(xdnn::Context* ctx, const T* q, const T* k, const T* v, T* output, float* softmax_lse,
                                bool unpadded_lse, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv,
                                int64_t head_num, int64_t kv_head_num, int64_t qk_head_dim, int64_t v_head_dim,
                                bool is_causal, float softmax_scale, const TID* qlod, int qlod_len, const TID* kvlod,
                                int kvlod_len, int64_t block_size, const TID* qlod_device = nullptr,
                                const TID* kvlod_device = nullptr);

// Attention merge: combine two attention outputs using their LSEs
// v_a, v_b: [num_tokens, num_heads, head_dim]  (attention outputs)
// s_a, s_b: [num_tokens, num_heads] (softmax LSEs, unpadded layout)
// v_merged: [num_tokens, num_heads, head_dim] (merged output)
// s_merged: [num_tokens, num_heads] or nullptr (merged LSE, optional)
template <typename T>
int XpuAttentionMergeState(xdnn::Context* ctx, const T* v_a, const float* s_a, const T* v_b, const float* s_b,
                           T* v_merged, float* s_merged, int64_t num_tokens, int64_t num_heads, int64_t head_dim);

// K_PE expand: broadcast k_pe from [tokens, 1, rope_dim] to [tokens, heads, rope_dim] and
// write into output at the correct position within [tokens, heads, v_head_dim + k_nope_dim + k_rope_dim]
// This wraps infer_ops::k_pe_expand
template <typename T>
int XpuKpeExpand(xdnn::Context* ctx, const T* k_pe, T* v_k, int64_t tokens, int64_t head_num, int64_t v_head_dim,
                 int64_t k_nope_dim, int64_t k_rope_dim);

// ── DeepSeek-V4.1 SWA attention ─────────────────────────────────────────────

// Enabled by default; set KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH=1 before startup to disable.
bool IsXpuHybridAttentionDualLaunchEnabled();

// DeepSeek-V4.1 sliding-window attention with optional compressed KV; dispatches
// to vendored dual launch or the XFA single-stream implementation.
// q/o: [Σ q_seq, head_num, head_dim]; XB input produces BF16 output, otherwise T.
// win_indices: [Σ q_seq, max_window_size], indexing head_dim-wide rows in the flat win_kv_cache
//   with pool-block strides included. com_indices similarly indexes com_kv_cache.
// Window-only: pass nullptr for com_kv_cache/com_indices, 0 for com_topk/max_seq_com_kv,
//   and a positive compress_ratio.
// qlod: [batch + 1] cumulative query offsets; kvseqlen: [batch] key lengths.
//   Both use host arrays with optional device copies.
// max_logits/lse: optional scratch, [Σ q_seq, head_num] or larger; nullptr is allowed.
// total_win_cache_token_num/total_com_cache_token_num: cache row counts; -1 enables inference.
// workspace: primary-stream scratch owned by the device context. XB compressed
// attention uses the XRE dual launch pair by default; setting
// KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH=1 disables it. The serving startup injects
// XPU_DUAL_LAUNCH_RESERVE_HWQ=1 and CUDA_DEVICE_MAX_CONNECTIONS=8 before importing
// torch; standalone C++ clients must set them before runtime initialization.
// nullptr selects the single-stream path.
template <typename T, typename TID = int32_t>
int XpuHybridAttention(xdnn::Context* ctx, const T* q, const T* win_kv_cache, const TID* win_indices,
                       const T* com_kv_cache, const TID* com_indices,
                       std::conditional_t<std::is_same_v<T, xbfloat16_t>, bfloat16, T>* o, float* max_logits,
                       float* lse, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv, int64_t max_seq_com_kv,
                       int64_t head_num, int64_t head_dim, const TID* qlod, int qlod_len, const TID* qlod_device,
                       const TID* kvseqlen, int kvseqlen_len, const TID* kvseqlen_device, float softmax_scale,
                       bool is_causal, int64_t max_window_size, int64_t compress_ratio, int64_t com_topk,
                       const float* attn_sink, int64_t total_win_cache_token_num, int64_t total_com_cache_token_num,
                       HybridAttentionWorkspace* workspace);

}  // namespace ksana_llm
