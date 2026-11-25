/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU dense/prefix prefill and paged decode attention.
DAS provides optimized entry points, with naive HIP fallbacks where the
requested cache semantics permit. KV cache uses KV_DTYPE == kAuto.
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

// Convert the padded per-forward cumulative offsets once. All transformer
// layers consume the same sequence boundaries, so dense varlen attention can
// reuse this stable int32 buffer instead of launching one conversion per layer.
void InvokeDensePrefillCuSeqlens(const size_t* offsets, int32_t* cu_seqlens, size_t offset_count, hipStream_t stream);

template <typename T>
void InvokeQKRmsNorm(void* qkv_ptr, const void* q_gamma, const void* k_gamma, const float layernorm_eps,
                     const int32_t total_tokens, const int32_t num_heads, const int32_t num_kv_heads,
                     const int32_t head_size, const int64_t* mask, hipStream_t stream);

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
// Returns false when cached-prefix semantics cannot be honored.
// Eager/piecewise may use legacy DAS; the QKV-only naive fallback requires no cached prefix.
// HIP launch failures throw and are translated to Status by the Ksana wrapper.
bool AttenVarlen(void* qkv_ptr, void* rotary_embedding_pos, void* rotary_embedding_mask, void* out, void* seqlen,
                 std::optional<RotaryEmbeddingHip>& rotary_embedding, int total_tokens, int max_tokens,
                 size_t total_k_tokens, int batch, int num_heads, int num_kv_heads, int head_size, int stride_size,
                 float k_scale, float v_scale, size_t tensor_para_size, bool is_causal, int rank, int block_size,
                 void** k_list, void** v_list, void* prefix_offsets, void* block_offsets, int layer_index,
                 float layernorm_eps, bool use_qk_norm, void* q_norm_weight, void* k_norm_weight, bool use_cache,
                 hipStream_t stream, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,
                 int64_t kv_cache_block_num, int max_blocks_per_seq, size_t* without_prefix_offsets,
                 int32_t* precomputed_dense_cu_seqlens, int max_forwarding_tokens, bool no_rope,
                 bool enable_blocked_multi_token_forwarding_kv, bool require_graph_safe_attention,
                 bool use_qwen_paged_fa, bool has_cached_prefix);

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
// Returns whether the requested eager decode semantics were implemented.
bool InvokePagedAttention(void* out, void* query, void** /*key_cache_ptrs*/, void** /*value_cache_ptrs*/,
                          void* context_lens_ptr, int max_context_len, hipStream_t stream, void* /*cache_offsets_ptr*/,
                          int num_seqs, int num_heads, int head_size, int num_kv_heads, int stride_size, int block_size,
                          float k_scale, float v_scale, int batch, void* rotary_embedding_pos,
                          void* rotary_embedding_mask, int total_tokens,
                          std::optional<RotaryEmbeddingHip>& rotary_embedding, void* workspace, float layernorm_eps,
                          bool use_qk_norm, void* q_norm_weight, void* k_norm_weight, size_t work_size, int rank,
                          void* /*qkv_workspace*/, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,
                          int64_t kv_cache_block_num, int max_blocks_per_seq, bool no_rope,
                          bool enable_blocked_multi_token_forwarding_kv, bool require_graph_safe_attention,
                          bool use_qwen_paged_fa);

}  // namespace hygon
}  // namespace llm_kernels
