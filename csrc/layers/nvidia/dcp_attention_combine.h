/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>

namespace ksana_llm {

// Combines the per-DCP-rank partial decode attention outputs into the same result a single rank
// would get by attending over the full (unsharded) KV sequence, via the online-softmax identity:
//
//   global_lse = logsumexp(lse_0, ..., lse_{dcp_size-1})
//   out        = sum_i exp(lse_i - global_lse) * v_i
//
// where (v_i, lse_i) is rank i's partial attention output and log-sum-exp, computed by attending
// only over its own KV shard.
//
// v_parts:   [dcp_size, num_tokens, num_heads, head_dim], row-major, dtype T.
// lse_parts: [dcp_size, num_tokens, num_heads], float32.
// out:       [num_tokens, num_heads, head_dim], dtype T.
//
// dcp_size must be in [1, kDcpAttentionCombineMaxDcpSize]. dcp_size == 1 is a plain copy of
// v_parts into out (callers are not required to special-case it away).
inline constexpr int kDcpAttentionCombineMaxDcpSize = 16;

template <typename T>
void InvokeDcpAttentionCombine(const T* v_parts, const float* lse_parts, T* out, int dcp_size, int num_tokens,
                               int num_heads, int head_dim, cudaStream_t stream);

// Rescales this rank's partial decode attention output by exp(local_lse - global_lse) and writes it
// in the head-major layout the following ReduceScatter needs.
//
// This is the vLLM/SGLang DCP merge step (vLLM vllm/v1/attention/ops/dcp.py's correct_attn_out +
// cp_lse_ag_out_rs, SGLang sglang/srt/layers/dcp/comm.py's _ag_lse + correct_attn_out): unlike
// InvokeDcpAttentionCombine above, the cross-rank SUM of outputs is NOT done here -- NCCL's
// ReduceScatter does it (see NcclReduceScatterLayer), which is why only the (much smaller) LSE
// needs to be AllGathered. Each rank therefore only ever needs its own partial output plus every
// rank's partial LSE.
//
// local_output:   [num_tokens, num_expanded_heads, head_dim], dtype T. This rank's partial attention
//                 over the whole DCP group's head set, computed from its own KV shard.
// local_lse:      [num_tokens, num_expanded_heads], float32. The matching partial log-sum-exp.
// gathered_lse:   [dcp_size, num_tokens, num_expanded_heads], float32. Every rank's partial LSE;
//                 the global LSE is this buffer's log-sum-exp over its leading axis.
// out:            [num_expanded_heads, num_tokens, head_dim], dtype T. Head-major, so that
//                 ncclReduceScatter -- which splits its input along its leading contiguous axis --
//                 hands rank r exactly the head slice [r*num_expanded_heads/dcp_size, ...).
//                 Callers must follow with a permute back to [num_tokens, heads_per_rank, head_dim]
//                 to match the layer's usual output layout.
template <typename T>
void InvokeDcpAttentionRescale(const T* local_output, const float* local_lse, const float* gathered_lse, T* out,
                               int dcp_size, int num_tokens, int num_expanded_heads, int head_dim, cudaStream_t stream,
                               const float* attn_sink = nullptr);

}  // namespace ksana_llm
