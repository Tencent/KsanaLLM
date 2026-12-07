/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU attention wrapper — mirrors csrc/kernels/nvidia/attention_kernel_wrapper.h
but with DCU-only types. Phase-2 covers Qwen2's forward path only:
  - KV_DTYPE == kAuto
  - enable_blocked_multi_token_forwarding_kv == true
  - no FlashInfer / custom-all-reduce / flexible-cache / alibi
  - no PagedAttentionOp (decode goes through InvokePagedAttention directly)

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>

#include "csrc/kernels/hygon/rotary_embedding/rotary_embedding.h"
#include "csrc/utils/quant_type.h"

namespace ksana_llm {

void InvokeDensePrefillGraphPadding(void* residual, size_t residual_row_bytes, int64_t* rotary_embedding_pos,
                                    int64_t* rotary_embedding_mask, const size_t* actual_tokens, size_t bucket_tokens,
                                    size_t padding_block_count, hipStream_t stream);

void InvokeDensePrefillCuSeqlens(const size_t* offsets, int32_t* cu_seqlens, size_t offset_count, hipStream_t stream);

// Builds the metadata consumed by the DCU prefix-prefill FlashAttention path.
// All pointers refer to device memory: q_offsets and k_offsets each contain
// batch_size + 1 cumulative offsets; cu_seqlens_q has batch_size + 1 elements
// and receives q_offsets converted to int32; seqused_k has batch_size elements
// and receives k_offsets[i + 1] - k_offsets[i]. Input offsets and differences
// must fit in int32. The kernel is enqueued asynchronously on stream; null
// pointers or a zero batch_size make this call a no-op.
void InvokePrefixPrefillMetadata(const size_t* q_offsets, const size_t* k_offsets, int32_t* cu_seqlens_q,
                                 int32_t* seqused_k, size_t batch_size, hipStream_t stream);

void ReservePrefixPrefillScratch(size_t total_tokens, size_t batch_size);
void ReservePagedDecodeScratch(size_t total_tokens);

template <typename T>
void InvokeQKRmsNorm(void* qkv_ptr, const void* q_gamma, const void* k_gamma, const float layernorm_eps,
                     const int32_t total_tokens, const int32_t num_heads, const int32_t num_kv_heads,
                     const int32_t head_size, const int64_t* mask, hipStream_t stream);

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
bool AttenVarlen(void* qkv_ptr, void* rotary_embedding_pos, void* rotary_embedding_mask, void* out, void* seqlen,
                 std::optional<llm_kernels::hygon::RotaryEmbeddingHip>& rotary_embedding, int total_tokens,
                 int max_tokens, size_t total_k_tokens, int batch, int num_heads, int num_kv_heads, int head_size,
                 int stride_size, float k_scale, float v_scale, size_t tensor_para_size, bool is_causal, int rank,
                 int block_size, void** k_list, void** v_list, void* prefix_offsets, void* block_offsets,
                 int layer_index, float layernorm_eps, bool use_qk_norm, void* q_norm_weight, void* k_norm_weight,
                 bool use_cache, hipStream_t stream, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,
                 int64_t kv_cache_block_num, int max_blocks_per_seq, size_t* without_prefix_offsets,
                 int32_t* precomputed_dense_cu_seqlens, int32_t* precomputed_prefix_seqused_k,
                 int max_forwarding_tokens, bool no_rope, bool enable_blocked_multi_token_forwarding_kv,
                 bool require_graph_safe_attention, bool use_qwen_paged_fa, int sliding_window);

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
bool InvokePagedAttention(void* out, void* query, void** key_cache_ptrs, void** value_cache_ptrs,
                          void* context_lens_ptr, int max_context_len, hipStream_t stream, void* cache_offsets_ptr,
                          int num_seqs, int num_heads, int head_size, int num_kv_heads, int stride_size, int block_size,
                          float k_scale, float v_scale, int batch, void* rotary_embedding_pos,
                          void* rotary_embedding_mask, int total_tokens,
                          std::optional<llm_kernels::hygon::RotaryEmbeddingHip>& rotary_embedding, void* workspace,
                          float layernorm_eps, bool use_qk_norm, void* q_norm_weight, void* k_norm_weight,
                          size_t work_size, int rank, void* qkv_workspace, void* k_cache_ptr, void* v_cache_ptr,
                          int32_t* block_table_ptr, int64_t kv_cache_block_num, int max_blocks_per_seq, bool no_rope,
                          bool enable_blocked_multi_token_forwarding_kv, bool require_graph_safe_attention,
                          bool use_qwen_paged_fa, bool use_dflash_paged_fa, int sliding_window, bool is_causal);

}  // namespace ksana_llm
