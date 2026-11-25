/* Copyright 2026 Tencent Inc.  All rights reserved. */

#include "kernels/hygon/qwen_moe_fused_reduce.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace ksana_llm {
namespace {

__global__ void QwenMoeAppendSharedRouteKernel(const float* __restrict__ routed_weights,
                                               const int32_t* __restrict__ routed_ids,
                                               float* __restrict__ output_weights, int32_t* __restrict__ output_ids,
                                               size_t token_num, size_t routed_topk, int32_t shared_expert_id) {
  const size_t token = blockIdx.x;
  if (token >= token_num) return;
  const size_t output_topk = routed_topk + 1;
  for (size_t route = threadIdx.x; route < routed_topk; route += blockDim.x) {
    output_weights[token * output_topk + route] = routed_weights[token * routed_topk + route];
    output_ids[token * output_topk + route] = routed_ids[token * routed_topk + route];
  }
  if (threadIdx.x == 0) {
    output_weights[token * output_topk + routed_topk] = 1.0f;
    output_ids[token * output_topk + routed_topk] = shared_expert_id;
  }
}

struct alignas(8) BFloat16x4 {
  hip_bfloat16 values[4];
};

template <int kRoutedTopK>
__global__ void QwenMoeFusedSharedReduceBf16Kernel(const hip_bfloat16* __restrict__ fc2,
                                                   const hip_bfloat16* __restrict__ shared_gate,
                                                   hip_bfloat16* __restrict__ output, size_t token_num,
                                                   size_t hidden_size) {
  const size_t vector_count = hidden_size / 4;
  const size_t token_stride = (kRoutedTopK + 1) * hidden_size;

  for (size_t token = blockIdx.x; token < token_num; token += gridDim.x) {
    const hip_bfloat16* token_fc2 = fc2 + token * token_stride;
    const auto* token_fc2_vec = reinterpret_cast<const BFloat16x4*>(token_fc2);
    auto* output_vec = reinterpret_cast<BFloat16x4*>(output + token * hidden_size);
    const float gate = static_cast<float>(shared_gate[token]);

    for (size_t vec_idx = threadIdx.x; vec_idx < vector_count; vec_idx += blockDim.x) {
      float routed[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int route = 0; route < kRoutedTopK; ++route) {
        const BFloat16x4 values = token_fc2_vec[route * vector_count + vec_idx];
#pragma unroll
        for (int element = 0; element < 4; ++element) {
          routed[element] += static_cast<float>(values.values[element]);
        }
      }
      const BFloat16x4 shared = token_fc2_vec[kRoutedTopK * vector_count + vec_idx];
      BFloat16x4 result;
#pragma unroll
      for (int element = 0; element < 4; ++element) {
        // These explicit conversions are intentional. They reproduce:
        //   BF16(routed FP32 sum) + BF16(shared BF16 * gate BF16)
        // followed by the final BF16 add used by the unfused model path.
        const hip_bfloat16 routed_bf16 = hip_bfloat16::round_to_bfloat16(routed[element]);
        const hip_bfloat16 gated_shared_bf16 =
            hip_bfloat16::round_to_bfloat16(static_cast<float>(shared.values[element]) * gate);
        result.values[element] =
            hip_bfloat16::round_to_bfloat16(static_cast<float>(routed_bf16) + static_cast<float>(gated_shared_bf16));
      }
      output_vec[vec_idx] = result;
    }
  }
}

template <int kRoutedTopK>
void Launch(const hip_bfloat16* fc2, const hip_bfloat16* shared_gate, hip_bfloat16* output, size_t token_num,
            size_t hidden_size, dim3 grid, dim3 block, hipStream_t stream) {
  hipLaunchKernelGGL(HIP_KERNEL_NAME(QwenMoeFusedSharedReduceBf16Kernel<kRoutedTopK>), grid, block, 0, stream, fc2,
                     shared_gate, output, token_num, hidden_size);
}

}  // namespace

hipError_t InvokeQwenMoeAppendSharedRoute(const float* routed_weights, const int32_t* routed_ids, float* output_weights,
                                          int32_t* output_ids, size_t token_num, size_t routed_topk,
                                          int32_t shared_expert_id, hipStream_t stream) {
  if (token_num == 0) return hipSuccess;
  if (routed_weights == nullptr || routed_ids == nullptr || output_weights == nullptr || output_ids == nullptr ||
      routed_topk == 0 || shared_expert_id < 0) {
    return hipErrorInvalidValue;
  }
  hipLaunchKernelGGL(QwenMoeAppendSharedRouteKernel, dim3(token_num), dim3(32), 0, stream, routed_weights, routed_ids,
                     output_weights, output_ids, token_num, routed_topk, shared_expert_id);
  return hipGetLastError();
}

hipError_t InvokeQwenMoeFusedSharedReduceBf16(const void* fc2, const void* shared_gate, void* output, size_t token_num,
                                              size_t hidden_size, size_t routed_topk, hipStream_t stream) {
  if (token_num == 0 || hidden_size == 0) return hipSuccess;
  if (hidden_size % 4 != 0) return hipErrorInvalidValue;
  const dim3 grid(static_cast<unsigned int>(std::min<size_t>(token_num, 65535)));
  const dim3 block(128);
  const auto* typed_fc2 = static_cast<const hip_bfloat16*>(fc2);
  const auto* typed_gate = static_cast<const hip_bfloat16*>(shared_gate);
  auto* typed_output = static_cast<hip_bfloat16*>(output);

#define LAUNCH_QWEN_REDUCE(TOPK)                                                                    \
  case TOPK:                                                                                        \
    Launch<TOPK>(typed_fc2, typed_gate, typed_output, token_num, hidden_size, grid, block, stream); \
    break
  switch (routed_topk) {
    LAUNCH_QWEN_REDUCE(1);
    LAUNCH_QWEN_REDUCE(2);
    LAUNCH_QWEN_REDUCE(3);
    LAUNCH_QWEN_REDUCE(4);
    LAUNCH_QWEN_REDUCE(5);
    LAUNCH_QWEN_REDUCE(6);
    LAUNCH_QWEN_REDUCE(7);
    LAUNCH_QWEN_REDUCE(8);
    LAUNCH_QWEN_REDUCE(9);
    LAUNCH_QWEN_REDUCE(10);
    default:
      return hipErrorInvalidValue;
  }
#undef LAUNCH_QWEN_REDUCE
  return hipGetLastError();
}

}  // namespace ksana_llm
