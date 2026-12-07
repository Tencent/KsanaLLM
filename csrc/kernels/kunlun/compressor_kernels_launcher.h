/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

extern "C" int launch_pcp_c2_restore_state(const uint16_t* projected, const int64_t* copies, float* state,
                                           int64_t count, int num_clusters, void* stream);

// BF16 latent -> XB cache; head_dim=512, GPT-J rope_dim=64. Preserve the input latent.
// cos_sin is [max_position, 64]; page_stride is in bytes and page_size must be a power of two.
// Negative slots skip latent/table reads and cache writes. Input latent remains read-only.
// Use ratio=1 for C1 and ratio=2 for C2.
// Use original token positions: C1 rotates at position, C2 at the pair's even start position.
extern "C" int launch_compressor_rope_kv_insert(const void* latent, const float* cos_sin, const int64_t* positions,
                                                const int64_t* slots, void* cache, int64_t num_tokens,
                                                int64_t page_size, int64_t page_stride, int compress_ratio,
                                                int num_clusters, void* stream);
