/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace llm_kernels {
namespace nvidia {

// Fused ratio-2 pair pooling + RMSNorm.
//
// 1. Odd pos: closed-form 2-way softmax pooling with the partner at pos - 1.
// 2. latent = bf16(RMSNorm(bf16(pooled))), published as the pre-RoPE output.
// Even pos parks only; its output row stays unwritten (decode and prefill).
//
// kv_score_input:       [num_tokens, 2 * head_dim] InT (bf16 or fp32), | kv | score |.
// kv_score_buffer:      [num_req_slots * ring_size, 2 * head_dim] InT state ring,
//                       row addressed `indices[t] * ring_size + pos % ring_size`.
// positions:            [num_tokens] int32.
// indices:              [num_tokens] int32 state-ring slot per token.
// norm_weight:          [head_dim] bf16, eps: RMSNorm finish fused.
// kv_compressed_output: [num_tokens, head_dim] bf16; odd rows hold the
//                       latent, even rows untouched (decode and prefill alike;
//                       row validity is derivable from (positions, ratio)).
// ring_size:            >= 2; 2 without speculation, else pow2 >= 2 + draft tokens.
// Supported instantiations: <float, 512>, <__nv_bfloat16, 512>.
template <typename InT, int64_t kHeadDim>
void flash_c2_decode(void* kv_score_buffer, const void* kv_score_input, void* kv_compressed_output,
                     const int32_t* positions, const int32_t* indices, const void* norm_weight, float eps,
                     uint32_t ring_size, uint32_t batch_size, cudaStream_t stream);

// Prefill / extend variant (also the MTP-verify entry): the pooling launch
// carries the fused finish on odd rows; the parking launch stores
// the last min(ring_size, run_len) rows per request, ordered after the
// pooling grid by its PDL wait. num_q_tokens rows, otherwise same contract.
template <typename InT, int64_t kHeadDim>
void flash_c2_prefill(void* kv_score_buffer, const void* kv_score_input, void* kv_compressed_output,
                      const int32_t* positions, const int32_t* indices, const void* norm_weight, float eps,
                      uint32_t ring_size, uint32_t num_q_tokens, cudaStream_t stream);

}  // namespace nvidia
}  // namespace llm_kernels
