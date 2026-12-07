/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ksana_llm {

// Apply DFlash2's per-head K RMSNorm followed by NeoX RoPE in place.
// k is contiguous [token_num, local_kv_heads, head_dim].
hipError_t InvokeDFlashPrepareContextK(void* k, const void* k_norm_weight, const int64_t* positions, size_t token_num,
                                       size_t local_kv_heads, size_t head_dim, float rms_norm_eps, float rope_theta,
                                       hipStream_t stream);

// The fused projection is laid out as [token_num, K | V]. Apply K RMSNorm
// and RoPE in place while preserving the row stride across the V half.
hipError_t InvokeDFlashPrepareFusedContextK(void* kv, const void* k_norm_weight, const int64_t* positions,
                                            size_t token_num, size_t local_kv_heads, size_t head_dim,
                                            float rms_norm_eps, float rope_theta, hipStream_t stream);

// The all-layer projection is laid out as
// [token_num, num_layers, K | V]. Apply each layer's K RMSNorm and RoPE in a
// single launch while preserving the full per-token row stride.
hipError_t InvokeDFlashPrepareStackedContextK(void* stacked_kv, const void* stacked_k_norm_weight,
                                              const int64_t* positions, size_t token_num, size_t num_layers,
                                              size_t local_kv_heads, size_t head_dim, float rms_norm_eps,
                                              float rope_theta, hipStream_t stream);

// Scatter contiguous BF16 K/V into an augmented Ksana cache block. Each slot
// is the flattened physical (block * block_size + offset) destination, while
// cache_block_stride_elements is the distance between allocator blocks in
// BF16 elements (it includes target KV and every appended DFlash layer).
hipError_t InvokeDFlashScatterContextKv(const void* k, const void* v, void* k_cache, void* v_cache,
                                        const int64_t* slots, size_t token_num, size_t local_kv_heads,
                                        size_t head_dim, size_t block_size, size_t cache_block_stride_elements,
                                        hipStream_t stream);

// Scatter the row-interleaved [K | V] result produced by the fused KV GEMM.
hipError_t InvokeDFlashScatterFusedContextKv(const void* kv, void* k_cache, void* v_cache, const int64_t* slots,
                                             size_t token_num, size_t local_kv_heads, size_t head_dim,
                                             size_t block_size, size_t cache_block_stride_elements,
                                             hipStream_t stream);

// Scatter one layer view from [token_num, num_layers, K | V] without first
// packing it into a separate contiguous buffer.
hipError_t InvokeDFlashScatterStackedContextKv(const void* stacked_kv, size_t layer_idx, size_t num_layers,
                                               void* k_cache, void* v_cache, const int64_t* slots, size_t token_num,
                                               size_t local_kv_heads, size_t head_dim, size_t block_size,
                                               size_t cache_block_stride_elements, hipStream_t stream);

}  // namespace ksana_llm
