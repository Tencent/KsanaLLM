/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

// Host-only C++ declarations for the fused QSA (Qwen4-Exp sparse attention)
// indexer-prep kernels, ported from sglang PR #36497
// `python/sglang/kernels/jit/csrc/attention/qsa_indexer.cuh`.
//
// The device kernel bodies (eager_round / qsa_mrope_apply / qsa_gemma_norm_row /
// qsa_index_q_prep_kernel / qsa_index_k_compress_kernel) are kept semantically
// identical to upstream; the tvm-ffi TensorMatcher host wrappers are replaced
// by plain C++ launchers operating on raw device pointers (same convention as
// the sibling `topk` port in this tree).
//
// Numerics contract (matches the eager sglang indexer chain step by step):
//   * Gemma norm: fp32 sum of squares in flashinfer RMSNormKernel's partial
//     layout (thread t sums [8t, 8t+8), xor butterfly warp reduce), one
//     rounding to the storage dtype;
//   * (M)RoPE: cos/sin rounded to the storage dtype first, every elementary
//     mul/add rounded per eager aten op;
//   * group mean: fp32 sequential accumulation * 1/ratio, rounded to the
//     storage dtype before the norm reads it.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace llm_kernels {
namespace nvidia {
namespace qsa {

// -----------------------------------------------------------------------------
// launch_qsa_index_q_prep
// -----------------------------------------------------------------------------
// Per-token fused index-Q prep: split -> GemmaRMSNorm(index q) -> MRoPE(index q)
// -> raw-K ring store -> RoPE-position store, one CTA (4 warps) per token.
//
//   qk                  : [tokens, (num_q_heads + 1) * head_dim]  T (device)
//   q_out               : [tokens, q_heads_padded, head_dim]      T (device)
//   weight              : [head_dim] gemma norm weight (kernel applies 1 + w)
//   cos_sin_cache       : [positions_capacity, rotary_dim] fp32
//   axis_map            : [rotary_dim / 2] int32 position-axis per pair index
//   positions           : [num_axes, tokens] int64 (row stride may exceed
//                         tokens; pass the row stride in positions_stride)
//   cache_loc           : [tokens] int64 state slot of each token
//   key_state_buffer    : [slots, head_dim] T raw-K ring (written)
//   rope_position_buffer: [slots, 3] int64 RoPE coordinates (written)
//
// Template/compile-time parameters:
//   T        : storage element type (bf16 via __nv_bfloat16 / fp16 via __half
//              — dispatched through the launcher's dtype flag)
//   head_dim : 64 | 128 | 256 (runtime arg; selects the specialisation)
//   is_neox  : NeoX (true) or GPT-J (false) RoPE pairing
//
// Runtime `dtype_is_bf16` selects the element type; `use_pdl` enables
// programmatic dependent launch via cudaLaunchKernelEx with
// cudaLaunchAttributeProgrammaticStreamSerialization (device-side wait/trigger
// are no-ops below sm_90). rotary_dim is the rotated prefix length
// (2 <= rotary_dim <= head_dim, even); Qwen4-Exp uses rotary_dim=64,
// head_dim=128.
void launch_qsa_index_q_prep(const void* qk, void* q_out, const void* weight, const float* cos_sin_cache,
                             const int32_t* axis_map, const int64_t* positions, int64_t positions_stride,
                             int32_t num_axes, const int64_t* cache_loc, void* key_state_buffer,
                             int64_t* rope_position_buffer, int64_t num_tokens, int64_t num_q_heads,
                             int64_t q_heads_padded, int64_t head_dim, int64_t rotary_dim, float eps, bool is_neox,
                             bool dtype_is_bf16, bool use_pdl, cudaStream_t stream);

// -----------------------------------------------------------------------------
// launch_qsa_index_k_compress
// -----------------------------------------------------------------------------
// Per-group compressed-K prep: gather group -> fp32 mean -> GemmaRMSNorm ->
// MRoPE(group-start position) -> compressed-cache store, one warp per group.
//
//   key_state_buffer    : [slots, head_dim] T raw-K ring
//   group_locs          : [groups, compress_ratio] int32 state slots of each
//                         completed group (rope position read from column 0)
//   rope_position_buffer: [slots, 3] int64 per-slot RoPE coordinates
//   write_locs          : [groups] int32 compressed-cache slots to write
//   compressed_k_buffer : [compressed_slots, head_dim] T (written)
void launch_qsa_index_k_compress(const void* key_state_buffer, const int32_t* group_locs,
                                 const int64_t* rope_position_buffer, const float* cos_sin_cache,
                                 const int32_t* axis_map, const void* weight, const int32_t* write_locs,
                                 void* compressed_k_buffer, int64_t num_groups, int64_t compress_ratio,
                                 int64_t head_dim, int64_t rotary_dim, float eps, bool is_neox, bool dtype_is_bf16,
                                 bool use_pdl, cudaStream_t stream);

}  // namespace qsa
}  // namespace nvidia
}  // namespace llm_kernels
