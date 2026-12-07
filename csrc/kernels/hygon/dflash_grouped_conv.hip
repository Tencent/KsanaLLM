/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "kernels/hygon/dflash_grouped_conv.h"

#include <hip/hip_bfloat16.h>

namespace ksana_llm {
namespace {

__global__ void DFlashGroupedConvBf16Kernel(const hip_bfloat16* hidden, const hip_bfloat16* delta,
                                            const hip_bfloat16* base, hip_bfloat16* output, int tokens, int hidden_size,
                                            int block_size, int group_size, int taps, int side) {
  const int token = blockIdx.x;
  const int channel = blockIdx.y * blockDim.x + threadIdx.x;
  if (token >= tokens || channel >= hidden_size) return;
  const int groups = hidden_size / group_size;
  const int group = channel / group_size;
  const int block_position = token % block_size;
  float value = 0.0f;
  for (int tap = 0; tap < taps && tap <= block_position; ++tap) {
    const int64_t delta_offset = ((static_cast<int64_t>(token) * 2 + side) * taps + tap) * groups + group;
    const int64_t base_offset = (static_cast<int64_t>(side) * taps + tap) * hidden_size + channel;
    const float coefficient = static_cast<float>(base[base_offset]) + static_cast<float>(delta[delta_offset]);
    value = fmaf(coefficient, static_cast<float>(hidden[(token - tap) * hidden_size + channel]), value);
  }
  output[token * hidden_size + channel] = hip_bfloat16(value);
}

}  // namespace

hipError_t InvokeDFlashGroupedConvBf16(const void* hidden, const void* delta, const void* base, void* output,
                                       int tokens, int hidden_size, int block_size, int group_size, int taps, int side,
                                       hipStream_t stream) {
  if (hidden == nullptr || delta == nullptr || base == nullptr || output == nullptr || tokens <= 0 ||
      hidden_size <= 0 || block_size <= 0 || group_size <= 0 || hidden_size % group_size != 0 || taps <= 0 ||
      side < 0 || side > 1) {
    return hipErrorInvalidValue;
  }
  constexpr int kThreads = 256;
  hipLaunchKernelGGL(DFlashGroupedConvBf16Kernel, dim3(tokens, (hidden_size + kThreads - 1) / kThreads), dim3(kThreads),
                     0, stream, static_cast<const hip_bfloat16*>(hidden), static_cast<const hip_bfloat16*>(delta),
                     static_cast<const hip_bfloat16*>(base), static_cast<hip_bfloat16*>(output), tokens, hidden_size,
                     block_size, group_size, taps, side);
  return hipGetLastError();
}

}  // namespace ksana_llm
