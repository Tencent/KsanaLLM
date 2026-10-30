/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/nvidia/dcp_attention_combine.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cfloat>

#include <fmt/format.h>

#include "device/nvidia/cuda_utils.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

template <typename T>
__device__ __forceinline__ float ToFloat(T v) {
  return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float ToFloat<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float ToFloat<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T FromFloat(float v) {
  return static_cast<T>(v);
}
template <>
__device__ __forceinline__ __half FromFloat<__half>(float v) {
  return __float2half(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 FromFloat<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

// One block combines one (token, head) pair across all dcp_size ranks. dcp_size is small (bounded
// by kDcpAttentionCombineMaxDcpSize) and the same for every block, so the per-rank weights are
// recomputed redundantly by every block instead of being staged through a separate kernel/buffer.
template <typename T>
__global__ void DcpAttentionCombineKernel(const T* __restrict__ v_parts, const float* __restrict__ lse_parts,
                                          T* __restrict__ out, int dcp_size, int num_tokens, int num_heads,
                                          int head_dim) {
  const int token_idx = blockIdx.x;
  const int head_idx = blockIdx.y;

  // lse_parts[i, token_idx, head_idx]; the rank axis has stride num_tokens * num_heads.
  const int64_t lse_rank_stride = static_cast<int64_t>(num_tokens) * num_heads;
  const int64_t lse_base = static_cast<int64_t>(token_idx) * num_heads + head_idx;

  float lse[kDcpAttentionCombineMaxDcpSize];
  float max_lse = -FLT_MAX;
  for (int i = 0; i < dcp_size; ++i) {
    lse[i] = lse_parts[i * lse_rank_stride + lse_base];
    max_lse = fmaxf(max_lse, lse[i]);
  }
  float sum_exp = 0.0f;
  for (int i = 0; i < dcp_size; ++i) {
    sum_exp += expf(lse[i] - max_lse);
  }
  const float global_lse = max_lse + logf(sum_exp);

  float weight[kDcpAttentionCombineMaxDcpSize];
  for (int i = 0; i < dcp_size; ++i) {
    weight[i] = expf(lse[i] - global_lse);
  }

  // v_parts[i, token_idx, head_idx, :]; the rank axis has stride num_tokens * num_heads * head_dim.
  // out has no rank axis, so out's base offset equals v_parts' per-rank base offset.
  const int64_t v_rank_stride = static_cast<int64_t>(num_tokens) * num_heads * head_dim;
  const int64_t base = lse_base * head_dim;

  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int i = 0; i < dcp_size; ++i) {
      acc += weight[i] * ToFloat<T>(v_parts[i * v_rank_stride + base + d]);
    }
    out[base + d] = FromFloat<T>(acc);
  }
}

// Rescales one (token, head) pair by exp(local_lse - global_lse) and writes it at the head-major
// position the following ReduceScatter expects. global_lse is recomputed per block from the
// gathered LSE buffer (dcp_size is small and uniform, so the redundant compute is cheaper than
// staging it through a separate kernel).
//
// attn_sink handling: the attention-sink correction (see
// flash_sparse_mla_test_ref.h's ComputeGoldenReference) is "compute lse/output over the real KV
// content only, then rescale output once by 1/(1+exp(attn_sink-lse))" -- lse itself is NEVER
// adjusted for sink. Callers of this kernel must therefore pass the RAW (sink-uncorrected)
// local_output/local_lse for every rank (i.e. call the per-rank local attention kernel with its own
// attn_sink argument set to null under DCP). Applying each rank's own sink correction locally
// before this combine would scale every rank's local_output by a DIFFERENT rank-dependent factor
// (each using that rank's own local_lse instead of the true global_lse), which the combine's single
// global weight cannot undo -- the sink's probability mass would then be counted once per rank
// instead of once globally, growing proportionally with dcp_size. Folding the identical correction
// in here instead -- after computing global_lse as the logsumexp of every rank's raw local_lse,
// exactly as if sink were just one more (dcp_size+1)-th candidate -- matches a single-rank
// computation over the full unsharded KV sequence.
template <typename T>
__global__ void DcpAttentionRescaleKernel(const T* __restrict__ local_output, const float* __restrict__ local_lse,
                                          const float* __restrict__ gathered_lse, const float* __restrict__ attn_sink,
                                          T* __restrict__ out, int dcp_size, int num_tokens, int num_expanded_heads,
                                          int head_dim) {
  const int token_idx = blockIdx.x;
  const int head_idx = blockIdx.y;

  // gathered_lse[i, token_idx, head_idx]; the rank axis has stride num_tokens * num_expanded_heads.
  const int64_t lse_rank_stride = static_cast<int64_t>(num_tokens) * num_expanded_heads;
  const int64_t lse_base = static_cast<int64_t>(token_idx) * num_expanded_heads + head_idx;

  float max_lse = -FLT_MAX;
  for (int i = 0; i < dcp_size; ++i) {
    max_lse = fmaxf(max_lse, gathered_lse[i * lse_rank_stride + lse_base]);
  }
  float sum_exp = 0.0f;
  for (int i = 0; i < dcp_size; ++i) {
    sum_exp += expf(gathered_lse[i * lse_rank_stride + lse_base] - max_lse);
  }
  const float global_lse = max_lse + logf(sum_exp);
  const float weight = expf(local_lse[lse_base] - global_lse);
  // Sink factor applied exactly once, against the true global (all-ranks) LSE -- see this
  // function's doc comment above.
  const float sink_factor = (attn_sink != nullptr) ? (1.0f / (1.0f + expf(attn_sink[head_idx] - global_lse))) : 1.0f;

  // local_output is [num_tokens, num_expanded_heads, head_dim]; out is [num_expanded_heads,
  // num_tokens, head_dim] -- same within-(token,head) offset, different (token,head) placement.
  const int64_t in_base = lse_base * head_dim;
  const int64_t out_base = (static_cast<int64_t>(head_idx) * num_tokens + token_idx) * head_dim;

  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    out[out_base + d] = FromFloat<T>(weight * sink_factor * ToFloat<T>(local_output[in_base + d]));
  }
}

}  // namespace

template <typename T>
void InvokeDcpAttentionCombine(const T* v_parts, const float* lse_parts, T* out, int dcp_size, int num_tokens,
                               int num_heads, int head_dim, cudaStream_t stream) {
  if (num_tokens <= 0 || num_heads <= 0 || head_dim <= 0) {
    return;
  }
  KLLM_CHECK_WITH_INFO(
      dcp_size >= 1 && dcp_size <= kDcpAttentionCombineMaxDcpSize,
      fmt::format("dcp_size {} out of supported range [1, {}]", dcp_size, kDcpAttentionCombineMaxDcpSize));

  const dim3 grid(num_tokens, num_heads);
  const int block = head_dim < 256 ? head_dim : 256;
  DcpAttentionCombineKernel<T>
      <<<grid, block, 0, stream>>>(v_parts, lse_parts, out, dcp_size, num_tokens, num_heads, head_dim);
  CUDA_CHECK_LAST_ERROR(cudaGetLastError());
}

template void InvokeDcpAttentionCombine<float>(const float*, const float*, float*, int, int, int, int, cudaStream_t);
template void InvokeDcpAttentionCombine<__half>(const __half*, const float*, __half*, int, int, int, int, cudaStream_t);
template void InvokeDcpAttentionCombine<__nv_bfloat16>(const __nv_bfloat16*, const float*, __nv_bfloat16*, int, int,
                                                       int, int, cudaStream_t);

template <typename T>
void InvokeDcpAttentionRescale(const T* local_output, const float* local_lse, const float* gathered_lse, T* out,
                               int dcp_size, int num_tokens, int num_expanded_heads, int head_dim,
                               cudaStream_t stream, const float* attn_sink) {
  if (num_tokens <= 0 || num_expanded_heads <= 0 || head_dim <= 0) {
    return;
  }
  KLLM_CHECK_WITH_INFO(
      dcp_size >= 1 && dcp_size <= kDcpAttentionCombineMaxDcpSize,
      fmt::format("dcp_size {} out of supported range [1, {}]", dcp_size, kDcpAttentionCombineMaxDcpSize));

  const dim3 grid(num_tokens, num_expanded_heads);
  const int block = head_dim < 256 ? head_dim : 256;
  DcpAttentionRescaleKernel<T><<<grid, block, 0, stream>>>(local_output, local_lse, gathered_lse, attn_sink, out,
                                                           dcp_size, num_tokens, num_expanded_heads, head_dim);
  CUDA_CHECK_LAST_ERROR(cudaGetLastError());
}

template void InvokeDcpAttentionRescale<float>(const float*, const float*, const float*, float*, int, int, int, int,
                                               cudaStream_t, const float*);
template void InvokeDcpAttentionRescale<__half>(const __half*, const float*, const float*, __half*, int, int, int, int,
                                                cudaStream_t, const float*);
template void InvokeDcpAttentionRescale<__nv_bfloat16>(const __nv_bfloat16*, const float*, const float*, __nv_bfloat16*,
                                                       int, int, int, int, cudaStream_t, const float*);

}  // namespace ksana_llm
