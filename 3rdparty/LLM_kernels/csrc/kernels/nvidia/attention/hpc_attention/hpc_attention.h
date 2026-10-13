/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * hpc-ops attention kernel interface (decode + prefill).
 * Source: https://github.com/Tencent/hpc-ops (submodule pinned to 1cd3329)
 * SM90+ (Hopper) only. Compiled as static lib with isolated cutlass.
 * ==============================================================================*/
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace llm_kernels {
namespace nvidia {

// --- Shared contract for all four entries below ---
//
// head_size == 128 and GQA group (num_heads / num_kv_heads) in {4, 8}; sm90a only. KV cache layout
// is [num_blocks, block_size, num_kv_heads, head_size] (NHD, contiguous), block_size in {32, 64}.
// Anything outside that reaches no kernel: hpc-ops' dispatchers return without launching and leave
// `out` untouched, so each bridge checks what it can rather than let that pass silently. ksana holds
// both config paths to the same envelope in ResolveUseHpcAttention.
//
// `ldq` is always the row stride of Q *in whatever buffer the caller's Q lives in*, but that is not
// the same buffer for the bf16 and fp8 entries, so the value differs:
//   - bf16: Q is a view into the fused QKV buffer -> (num_heads + 2 * num_kv_heads) * head_size
//   - fp8:  Q has been quantized into its own packed buffer -> num_heads * head_size
// Handing the bf16 value to an fp8 entry is not a compile error, it just reads every row at the
// wrong offset, so keep the two straight.
//
// `num_kvcache_blocks` and `max_blocks_per_seq` appear in the OPPOSITE order in the decode and
// prefill signatures, following hpc-ops' own entries. Both are ints, so swapping them compiles too.

// Paged decode: q attends to the full cached K/V for each sequence, read via block_table.
// bf16 activations and a non-fp8 KV cache. context_lens are TOTAL lengths including this step's
// q_seq_len tokens (the kernel is called with new_kv_included=true).
// q_seq_len <= 3: the static kernel dispatches 1-3 only, one less than the fp8 entry below.
void HpcPagedDecodeAttention(void* out, const void* q, void* kcache, void* vcache, const int* block_table,
                             const int* context_lens, int batch, int q_seq_len, int num_heads, int num_kv_heads,
                             int head_size, int block_size, int max_blocks_per_seq, int num_kvcache_blocks, int ldq,
                             int rank, cudaStream_t stream);

// Paged (blocked) contiguous prefill reading K/V from the paged KV cache via block_table.
// Supports chunked / prefix-cache prefill: cu_seqlens_q are the cumulative query offsets of the
// current chunk ({batch+1}, int32), seqlens_kvcache are the per-sequence TOTAL context lengths in
// cache (prefix + current chunk, {batch}, int32), and block_table maps each sequence to its cache
// blocks ({batch, max_blocks_per_seq}, int32). The causal mask is bottom-right aligned so the
// current chunk's queries attend to the whole cached context. The current chunk's K/V must already
// be written into the paged cache before calling. bf16 only.
void HpcPagedPrefillAttention(void* out, const void* q, void* kcache, void* vcache, const int* block_table,
                              const int* seqlens_kvcache, const int* cu_seqlens_q, int batch, int total_seq_q,
                              int max_seq_q, int num_heads, int num_kv_heads, int head_size, int block_size,
                              int num_kvcache_blocks, int max_blocks_per_seq, int ldq, int rank,
                              cudaStream_t stream);

// --- FP8 (E4M3) variants, per-tensor K/V scale scheme (quant_type=1). SM90 only. ---
// Q must be pre-quantized to fp8_e4m3 by the caller, together with a per-token-per-head fp32
// qscale. K/V caches are fp8_e4m3 with per-tensor fp32 dequant scales (kscale/vscale, device
// float[1]).
//
// Both entries take a `qscale_pad_stride`, but the tensor it describes has a different shape in each
// — decode's is 2-D and packed, prefill's is 3-D and padded — so the value is computed differently.

// FP8 paged decode. qscale: [batch*q_seq_len, num_heads] fp32 row-major, qscale_pad_stride =
// qscale.stride(0) (= num_heads for a contiguous buffer). q_seq_len = mtp+1, up to 4 here.
// is_first_layer gates the dynamic scheduler's task_map assignment. The task_map depends only on this
// call's batch, q_seq_len and KV lengths, which are constant across the layers of a step, so it is
// assigned on the first layer and reused by the rest. The exception is a step whose decode is split
// into several q_seq_len buckets (PagedAttentionLayer's multi_bucket): each bucket has its own batch
// and lengths, so the caller passes true on every call and the task_map is re-assigned per bucket
// per layer — reusing it across buckets would schedule one bucket's work from another's lengths.
void HpcPagedDecodeAttentionFp8(void* out, const void* q_fp8, const float* qscale, const float* kscale,
                                const float* vscale, void* kcache, void* vcache, const int* block_table,
                                const int* context_lens, int batch, int q_seq_len, int num_heads, int num_kv_heads,
                                int head_size, int block_size, int max_blocks_per_seq, int num_kvcache_blocks,
                                int qscale_pad_stride, int ldq, bool is_first_layer, int rank, cudaStream_t stream);

// FP8 paged (blocked) prefill reading fp8 K/V from the paged cache.
// qscale: [batch, num_heads, max_seq_q_pad] fp32 — NOT the packed varlen layout decode takes — with
// max_seq_q_pad = ceil(max_seq_q/128)*128 doubling as the innermost stride. Entries past a
// sequence's own length must be zero.
void HpcPagedPrefillAttentionFp8(void* out, const void* q_fp8, const float* qscale, const float* kscale,
                                 const float* vscale, void* kcache, void* vcache, const int* block_table,
                                 const int* seqlens_kvcache, const int* cu_seqlens_q, int batch, int total_seq_q,
                                 int max_seq_q, int max_seq_q_pad, int num_heads, int num_kv_heads, int head_size,
                                 int block_size, int num_kvcache_blocks, int max_blocks_per_seq, int ldq, int rank,
                                 cudaStream_t stream);

}  // namespace nvidia
}  // namespace llm_kernels
