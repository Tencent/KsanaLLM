/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU naive paged attention — Phase-2 scaffolding.

Naive O(seq^2) attention for Qwen2-7B. Phase-2 handles only
`enable_blocked_multi_token_forwarding_kv == true` and KV_DTYPE == kAuto.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>

#include "csrc/kernels/hygon/rotary_embedding/rotary_embedding.h"
#include "csrc/utils/quant_type.h"

namespace llm_kernels {
namespace hygon {

// Cache-free full-prefill Graph preparation. actual_tokens is a one-element device value
// refreshed by a captured H2D node; the fixed-size kernel can therefore clear
// a different padding tail on every replay without creating exact-token keys.
void InvokeDensePrefillGraphPadding(void* residual, size_t residual_row_bytes, int64_t* rotary_embedding_pos,
                                    int64_t* rotary_embedding_mask, const size_t* actual_tokens, size_t bucket_tokens,
                                    size_t padding_block_count, hipStream_t stream);

// Convert the padded per-forward cumulative offsets once. All transformer
// layers consume the same sequence boundaries, so dense varlen attention can
// reuse this stable int32 buffer instead of launching one conversion per layer.
void InvokeDensePrefillCuSeqlens(const size_t* offsets, int32_t* cu_seqlens, size_t offset_count, hipStream_t stream);

// Convert Q cumulative offsets and K cumulative offsets into the two metadata
// arrays required by hg_prefix_prefill_varlen_fwd.
void InvokePrefixPrefillMetadata(const size_t* q_offsets, const size_t* k_offsets, int32_t* cu_seqlens_q,
                                 int32_t* seqused_k, size_t batch_size, hipStream_t stream);

// Grow raw HIP scratch buffers before entering stream capture. Existing graph
// programs keep their old addresses alive when a later request grows the pool.
void ReservePrefixPrefillScratch(size_t total_tokens, size_t batch_size);
void ReservePagedDecodeScratch(size_t total_tokens);

template <typename T>
void InvokeQKRmsNorm(void* qkv_ptr, const void* q_gamma, const void* k_gamma, const float layernorm_eps,
                     const int32_t total_tokens, const int32_t num_heads, const int32_t num_kv_heads,
                     const int32_t head_size, const int64_t* mask, hipStream_t stream);

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
// Returns false only when require_graph_safe_attention is set and the HG DAS
// prefix entry point cannot be used; compatibility fallbacks remain enabled
// for eager and piecewise execution.
bool AttenVarlen(void* qkv_ptr, void* rotary_embedding_pos, void* rotary_embedding_mask, void* out, void* seqlen,
                 std::optional<RotaryEmbeddingHip>& rotary_embedding, int total_tokens, int max_tokens,
                 size_t total_k_tokens, int batch, int num_heads, int num_kv_heads, int head_size, int stride_size,
                 float k_scale, float v_scale, size_t tensor_para_size, bool is_causal, int rank, int block_size,
                 void** k_list, void** v_list, void* prefix_offsets, void* block_offsets, int layer_index,
                 float layernorm_eps, bool use_qk_norm, void* q_norm_weight, void* k_norm_weight, bool use_cache,
                 hipStream_t stream, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,
                 int64_t kv_cache_block_num, int max_blocks_per_seq, size_t* without_prefix_offsets,
                 int32_t* precomputed_dense_cu_seqlens, int32_t* precomputed_prefix_seqused_k,
                 int max_forwarding_tokens, bool no_rope, bool enable_blocked_multi_token_forwarding_kv,
                 bool require_graph_safe_attention, bool use_qwen_paged_fa, int sliding_window);

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
// Same fail-closed contract for full paged-KV decode capture.
bool InvokePagedAttention(void* out, void* query, void** key_cache_ptrs, void** value_cache_ptrs,
                          void* context_lens_ptr, int max_context_len, hipStream_t stream, void* cache_offsets_ptr,
                          int num_seqs, int num_heads, int head_size, int num_kv_heads, int stride_size, int block_size,
                          float k_scale, float v_scale, int batch, void* rotary_embedding_pos,
                          void* rotary_embedding_mask, int total_tokens,
                          std::optional<RotaryEmbeddingHip>& rotary_embedding, void* workspace, float layernorm_eps,
                          bool use_qk_norm, void* q_norm_weight, void* k_norm_weight, size_t work_size, int rank,
                          void* qkv_workspace, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,
                          int64_t kv_cache_block_num, int max_blocks_per_seq, bool no_rope,
                          bool enable_blocked_multi_token_forwarding_kv, bool require_graph_safe_attention,
                          bool use_qwen_paged_fa, bool use_dflash_paged_fa, int sliding_window, bool is_causal);

}  // namespace hygon
}  // namespace llm_kernels
