/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

extern "C" int launch_pcp_c2_restore_state(const uint16_t* projected, const int64_t* copies, void* state,
                                           int64_t count, bool use_fp32, int num_clusters, void* stream);

// C2 softmax pooling + RMSNorm + pair-ring parking, for prefill and decode together.
// Input/state rows are [kv(512) | score(512)], in BF16 by default or FP32 when use_fp32.
// Weights and output are BF16; pooling/RMSNorm accumulate in FP32. Only odd positions
// publish latents. Each request reads its old ring before writing its last ring_size rows.
// State strides are in elements of the selected dtype; slot_mapping names ring rows.
extern "C" int launch_compressor_c2_save_compress_norm(const void* input, const int64_t* positions, void* state,
                                                       const int64_t* slot_mapping, const int32_t* query_start_loc,
                                                       const int32_t* token_to_req, const void* norm_weight,
                                                       void* latent, float eps, int64_t num_tokens, int64_t num_reqs,
                                                       int64_t state_blocks, int64_t state_stride0,
                                                       int64_t state_stride1, int64_t ring_size, bool use_fp32,
                                                       int num_clusters, void* stream);

// BF16 latent -> XB cache; head_dim=512, GPT-J rope_dim=64. Preserve the input latent.
// cos_sin is [max_position, 64]; page_stride is in bytes and page_size must be a power of two.
// Negative slots skip latent/table reads and cache writes. Input latent remains read-only.
// Use ratio=1 for C1 and ratio=2 for C2.
// Use original token positions: C1 rotates at position, C2 at the pair's even start position.
extern "C" int launch_compressor_rope_kv_insert(const void* latent, const float* cos_sin, const int64_t* positions,
                                                const int64_t* slots, void* cache, int64_t num_tokens,
                                                int64_t page_size, int64_t page_stride, int compress_ratio,
                                                int num_clusters, void* stream);

// Indexer: in-place BF16 RMSNorm + GPT-J RoPE (128-wide head, 64-wide tail) + XB cache.
// Keep RMSNorm and RoPE intermediates in FP32; convert only the final K/XB stores.
// Negative slots only suppress the cache write; every K row is normalized and rotated
// at the supplied position (C2 passes position - 1).
// page_stride is in bytes; page_size must be a power of two.
extern "C" int launch_indexer_norm_rope_kv_insert(void* key, const void* weight, float eps, const float* cos_sin,
                                                  const int64_t* positions, const int64_t* slots, void* cache,
                                                  int64_t num_tokens, int64_t page_size, int64_t page_stride,
                                                  int num_clusters, void* stream);
