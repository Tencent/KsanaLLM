/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include "csrc/utils/quant_type.h"

namespace llm_kernels {
namespace nvidia {

// Fused RMSNorm + RoPE + main-attention FP8 store (head_dim 512).
//
// norm_weight != nullptr (C1): RMSNorm over the wkv projection output in
// fp32 (the projection already returns bf16, so the statistic sees the
// loaded values as they are), RoPE tail at the token's own position.
//
// norm_weight == nullptr (C2 store tail): the input is the post-norm latent
// flash_c2_decode/flash_c2_prefill already published, so norm is skipped
// (eps is ignored) and the RoPE position is positions[i] - 1 (the pair's
// even position) instead of the token's own.
//
// kFp8E4M3 stores a 512-byte row without scales. kFp8DsMla stores the V4
// packed layout: 448 FP8 NoPE bytes + 64 BF16 RoPE values per row, followed
// by a separate page region of 8 UE8M0 scale bytes per row (7 groups + pad).
// out_loc[i] < 0 skips the store in either layout.
//
// kv_score_input:       [num_tokens, head_dim] bf16, the wkv projection output
//                       (C1) or the c2-published latent (C2 tail).
// kv_compressed_output: [num_tokens, head_dim] bf16 pre-RoPE latent out; the
//                       C1 entry always publishes it (pass nullptr on the C2
//                       tail, which published via flash_c2_* already).
// norm_weight:          [head_dim] bf16, eps: RMSNorm; nullptr = no norm.
// positions:            [num_tokens] int32, the token's own position.
// freqs_cis:            [max_pos, 64] bf16, split [cos|sin].
// out_loc:              [num_tokens] int32 compressed cache slot.
//                       Page addressing: page = out_loc >> page_bits,
//                       row = out_loc & mask; page_stride is in bytes.
void flash_c1_norm_rope_store(const void* kv_score_input, void* kv_compressed_output, const void* norm_weight,
                              float eps, const int32_t* positions, const void* freqs_cis, void* cache,
                              const int32_t* out_loc, int64_t page_stride, uint32_t page_bits, uint32_t num_tokens,
                              cudaStream_t stream,
                              llm_kernels::utils::KVCacheType cache_type = llm_kernels::utils::KVCacheType::kFp8E4M3);

// Fused RMSNorm + RoPE + indexer FP8 store (head_dim 128).
//
// 1. latent = RMSNorm(input) in fp32, RoPE tail at positions[i] + 1 -
//    compress_ratio: the token's own position for ratio 1, the pair's even
//    base for ratio 2 (whose stored rows are exactly the odd positions).
//    Rows with out_loc < 0 skip the store entirely.
// 2. The whole 128-dim row is one fp8_e4m3 abs-max group: 128 value bytes +
//    one fp32 scale, in the fused_store_indexer_cache page layout
//    [value: 128B * page_size][scale: 4B * page_size].
//
// kv_score_input: [num_tokens, 128] bf16, the wk projection output.
// norm_weight:    [128] bf16, eps: RMSNorm.
// positions:      [num_tokens] int32, the compressed token's position.
// freqs_cis:      [max_pos, 64] bf16, split [cos|sin].
// out_loc:        [num_tokens] int32 indexer cache slot.
//                 Page addressing: page = out_loc >> page_bits,
//                 row = out_loc & mask, value at page * page_stride + row * 128,
//                 scale at page * page_stride + (128 << page_bits) + row * 4.
// compress_ratio: 1 or 2.
void flash_c1_indexer_norm_rope_store(const void* kv_score_input, const void* norm_weight, float eps,
                                      const int32_t* positions, const void* freqs_cis, void* cache,
                                      const int32_t* out_loc, int64_t page_stride, uint32_t page_bits,
                                      uint32_t compress_ratio, uint32_t num_tokens, cudaStream_t stream);

}  // namespace nvidia
}  // namespace llm_kernels
