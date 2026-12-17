/* Copyright 2026 Tencent Inc.  All rights reserved.

Plain-C++ shim that hides torch and DAS-specific types from .hip files compiled
by hipcc. Consumers (paged_attention.hip) pass raw device pointers + metadata;
this header exposes only POD-style types and hipStream_t.

Actual DAS function-pointer signatures live in the .cpp — they pull in torch
headers which cannot be included from hipcc-compiled translation units.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ksana_llm {

// Element type of Q/K/V. Only half and bfloat16 are supported by the DAS path
// today; fp32 routes through the naive fallback (DAS .so does not ship fp32).
enum class HygonAttnDtype {
  kFp16,
  kBf16,
};

enum class HygonKvCacheDtype {
  kActivation,
  kFp8E5M2,
};

// Computes the clamped block count for a DAS 4D KV cache tensor view so
// total elements stay within INT32_MAX. Returns false for non-positive
// dimensions or when a single block exceeds INT32_MAX elements.
bool ComputeDasPagedViewBlocks(int32_t num_kv_blocks, int32_t block_size, int32_t num_kv_heads, int32_t head_size,
                               const char* caller, int64_t* out_view_blocks);

// Lightweight capability query for callers that must not include the backend's
// Boost.DLL-dependent header.
bool HasDasPagedKvContiguous();

// Preload the paged decoder before HIP graph capture. It has a lazy internal
// temporary allocation in the flash-attn package.
bool PrewarmDasPagedAttention(int32_t num_heads, int32_t num_kv_heads, int32_t head_size, HygonKvCacheDtype cache_dtype,
                              int32_t device_rank, hipStream_t stream);

// Reserve compact K/V and cu_seqlens_k for graph capture. Eager calls grow the
// same per-thread pool on demand; captured addresses are retained on growth.
bool ReserveDasContiguousKvScratch(size_t token_capacity, int32_t batch_size, int32_t num_kv_heads, int32_t head_size,
                                   int32_t device_rank, hipStream_t stream);

// Reserve a compact Q buffer for fixed-block native paged attention. DFlash
// stores Q inside packed QKV, while the vendor block kernel requires a
// contiguous [batch, q_len, heads, dim] tensor with a graph-stable address.
bool ReserveDasPagedBlockQScratch(size_t token_capacity, int32_t num_heads, int32_t head_size, int32_t device_rank,
                                  hipStream_t stream);

bool InvokeDasPagedBlockAttention(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                                  void* out_ptr, void* seqused_k, void* block_table, int32_t batch_size,
                                  int32_t total_tokens, int32_t q_len, int32_t max_context_len, int32_t num_heads,
                                  int32_t num_kv_heads, int32_t head_size, int32_t num_kv_blocks, int32_t block_size,
                                  int32_t max_blocks_per_seq, float softmax_scale, bool is_causal, HygonAttnDtype dtype,
                                  HygonKvCacheDtype cache_dtype, int32_t device_rank, hipStream_t stream,
                                  int32_t window_size_left);

bool InvokeDasPagedKvContiguousVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                                         void* out_ptr, void* cu_seqlens_q, void* seqused_k, void* block_table,
                                         int32_t batch_size, int32_t total_tokens, size_t total_k_tokens,
                                         int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                                         int32_t max_seqlen_q, int32_t max_seqlen_k, int32_t num_kv_blocks,
                                         int32_t block_size, int32_t max_blocks_per_seq, float softmax_scale,
                                         bool is_causal, bool graph_capture, HygonAttnDtype dtype,
                                         HygonKvCacheDtype cache_dtype, int32_t device_rank, hipStream_t stream,
                                         int32_t window_size_left);

bool InvokeDasPagedAttention(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                             void* out_ptr, void* cache_seqlens, void* block_table, int32_t batch_size,
                             int32_t max_context_len, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                             int32_t num_kv_blocks, int32_t block_size, int32_t max_blocks_per_seq, float softmax_scale,
                             bool is_causal, HygonAttnDtype dtype, HygonKvCacheDtype cache_dtype, int32_t device_rank,
                             hipStream_t stream, int32_t window_size_left);

// ---- Cache-free prefill (dense Q/K/V) -------------------------------------
// Calls the extension module's public mha_varlen_fwd entry point with dense,
// strided THD Q/K/V views and no block table or KV cache. cu_seqlens is int32
// [batch+1] on the device and describes both Q and K.
bool InvokeDasDenseMhaVarlenFwd(void* q_ptr, void* k_ptr, void* v_ptr, int32_t qkv_stride_per_token, void* out_ptr,
                                void* cu_seqlens, int32_t batch_size, int32_t total_tokens, int32_t num_heads,
                                int32_t num_kv_heads, int32_t head_size, int32_t max_seqlen, float softmax_scale,
                                bool is_causal, HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream,
                                int32_t window_size_left);

// ---- Prefill (HG prefix varlen, paged KV cache) ---------------------------
// Graph-safe DAS entry point. seqused_k is int32 [batch] and contains each
// sequence's total cached length after the fresh K/V rows have been written.
bool InvokeDasHgPrefixPrefillVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                                       void* out_ptr, void* cu_seqlens_q, void* seqused_k, void* block_table,
                                       int32_t batch_size, int32_t total_tokens, int32_t num_heads,
                                       int32_t num_kv_heads, int32_t head_size, int32_t max_seqlen_q,
                                       int32_t max_seqlen_k, int32_t num_kv_blocks, int32_t block_size,
                                       int32_t max_blocks_per_seq, float softmax_scale, bool is_causal,
                                       HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream,
                                       int32_t window_size_left);

// ---- Legacy prefill (varlen, paged KV cache) ------------------------------
// Preconditions:
//   - q_ptr        : pointer to Q region inside the packed QKV buffer
//                    (already RoPE'd). Stride between tokens is
//                    q_stride_per_token ELEMENTS (= (H+2*H_kv)*D typically).
//   - k_cache_ptr  : [num_blocks,   block_size,   num_kv_heads, head_size]
//                    contiguous, populated by our WriteKVCacheKernel before
//                    this call.
//   - v_cache_ptr  :  same layout.
//   - out_ptr      : [total_tokens, num_heads * head_size]    pre-allocated,
//                    contiguous.
//   - cu_seqlens_q : int32 [batch+1]   device, cumulative
//   - cu_seqlens_k : int32 [batch+1]   device, cumulative (== cu_seqlens_q
//                                       in the no-prefix Phase-2 path)
//   - block_table  : int32 [batch, max_blocks_per_seq]
//
// Returns true if the DAS call was made, false if preconditions aren't met
// (e.g. backend not loaded). Callers must fall back to their own kernel.
bool InvokeDasMhaVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr, void* out_ptr,
                           void* cu_seqlens_q, void* cu_seqlens_k, void* block_table, int32_t batch_size,
                           int32_t total_tokens, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                           int32_t max_seqlen_q, int32_t max_seqlen_k, int32_t num_kv_blocks, int32_t block_size,
                           int32_t max_blocks_per_seq, float softmax_scale, bool is_causal, HygonAttnDtype dtype,
                           int32_t device_rank, hipStream_t stream, int32_t window_size_left);

// ---- Decode (one query token per sequence, paged KV cache) -----------------
// Preconditions:
//   - q_ptr        : pointer to Q region inside the packed QKV buffer
//                    (already RoPE'd). Stride between tokens is
//                    q_stride_per_token ELEMENTS.
//   - k_cache_ptr  : [num_blocks, block_size, num_kv_heads, head_size] contiguous
//   - v_cache_ptr  :  same layout
//   - out_ptr      : [batch_size, num_heads * head_size] contiguous
//   - cache_seqlens: int32 [batch]   device — total ctx len including new tok
//   - block_table  : int32 [batch, max_blocks_per_seq]
bool InvokeDasMhaFwdKvcache(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                            void* out_ptr, void* cache_seqlens, void* block_table, int32_t batch_size,
                            int32_t max_context_len, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                            int32_t num_kv_blocks, int32_t block_size, int32_t max_blocks_per_seq, float softmax_scale,
                            bool is_causal, HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream,
                            int32_t window_size_left);

}  // namespace ksana_llm
