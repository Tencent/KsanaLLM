/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace llm_kernels {
namespace nvidia {

// KsanaLLM wrapper over the vendored flashinfer sparse-MLA SM120 kernels,
// post-refactor revision (upstream 6870e3f, "unify SM120 execution" #5197).
//
// Two-stage API mirroring upstream: resolve (CPU plan: chunking, splits,
// scratch sizing) then dispatch (kernel launch). The plan is transparent to
// callers here — the wrappers resolve internally per call. Resolve is cheap
// (a few hundred integer ops, no device work); per-shape caching can be added
// later if profiling shows the CPU cost matters.
//
// DSV4 geometry: q [tokens, heads, 512] bf16 (nope 448 + rope 64); KV footer
// pool (576B data + 8B UE8M0 scale footer per token); indices token-granular
// prefix-valid rows + optional per-token lengths. Same contract as the v1
// wrapper (v0.6.18), so the Dsv4 attention layers switch by flipping the
// underlying call.

bool IsFlashinferSparseMlaSm120V2Supported();

// Scratch element counts for decode: [tokens, scratch_heads, splits, 512] bf16
// and [tokens, scratch_heads, splits] fp32 where scratch_heads pads to 16 and
// splits = ceil(topk/64) + ceil(extra_topk/64) (chunk capacity).
int FlashinferSparseMlaSm120V2DecodeNumSplits(int topk, int extra_topk);
size_t FlashinferSparseMlaSm120V2DecodeMidOutElems(int num_tokens, int num_heads, int num_splits);
size_t FlashinferSparseMlaSm120V2DecodeMidLseElems(int num_tokens, int num_heads, int num_splits);

// DSV4 decode (dual-pool capable). Returns false on unsupported shape.
bool InvokeFlashinferSparseMlaSm120V2DecodeDsv4(
    const void* q, const void* kv_cache, const int32_t* indices, const int* topk_length,
    int num_tokens, int num_heads, int topk, int page_block_size,
    const void* extra_kv_cache, const int32_t* extra_indices, const int* extra_topk_length,
    int extra_topk, int extra_page_block_size, size_t stride_extra_kv_block,
    void* mid_out, void* mid_lse, void* output, float* out_lse, const float* attn_sink,
    float sm_scale, size_t stride_kv_block, cudaStream_t stream);

// DSV4 prefill (num_tokens > 64; smaller batches route to decode). Returns
// false on unsupported shape.
bool InvokeFlashinferSparseMlaSm120V2PrefillDsv4(
    const void* q, const void* kv_cache, const int32_t* indices, const int* topk_length,
    int num_tokens, int num_heads, int topk, int page_block_size,
    const void* extra_kv_cache, const int32_t* extra_indices, const int* extra_topk_length,
    int extra_topk, int extra_page_block_size, size_t stride_extra_kv_block,
    void* output, float* out_lse, const float* attn_sink, float sm_scale,
    size_t stride_kv_block, cudaStream_t stream);

}  // namespace nvidia
}  // namespace llm_kernels
