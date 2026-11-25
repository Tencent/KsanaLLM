/* Copyright 2026 Tencent Inc. All rights reserved. */
#include "kernels/hygon/qwen_gdn_spec_conv.h"

#include <hip/hip_bfloat16.h>

namespace ksana_llm {
namespace {

template <int Width, int Threads, bool Split>
__global__ __launch_bounds__(Threads) void QwenGdnSpecConvKernel(
    const hip_bfloat16* mixed, const hip_bfloat16* weight, hip_bfloat16* state, const int32_t* slots,
    const int32_t* num_accepted, const int32_t* query_start, hip_bfloat16* output, int request_count, int token_count,
    int channel_count, int mixed_stride, int kernel_width, int state_width, int slot_stride, int key_size,
    int value_heads, const hip_bfloat16* ba, hip_bfloat16* gate_output) {
  const int request = blockIdx.x;
  const int channel = blockIdx.y * Threads + threadIdx.x;
  if (request >= request_count || channel >= channel_count) return;
  const int width = Width == 0 ? kernel_width : Width;

  const int first = query_start[request];
  const int last = query_start[request + 1];
  const int accepted = num_accepted[request];
  const int slot = slots[request];
  if (slot <= 0 || first < 0 || last > token_count || first >= last || accepted < 1 ||
      accepted + width - 2 > state_width || last - first > state_width - width + 2)
    return;

  hip_bfloat16* state_row = state + slot * slot_stride + channel * state_width;
  const hip_bfloat16* weight_row = weight + channel * width;
  constexpr int kHistorySize = Width == 0 ? 7 : Width - 1;
  float history[kHistorySize];
  for (int j = 0; j < width - 1; ++j) {
    history[j] = static_cast<float>(state_row[accepted - 1 + j]);
  }
  constexpr int kWeightSize = Width == 0 ? 1 : Width;
  float weights[kWeightSize];
  if constexpr (Width != 0) {
#pragma unroll
    for (int j = 0; j < Width; ++j) weights[j] = static_cast<float>(weight_row[j]);
  }
  int output_stride = channel_count;
  hip_bfloat16* out = output + first * channel_count + channel;
  if constexpr (Split) {
    if (channel < key_size) {
      out = output + first * key_size + channel;
      output_stride = key_size;
    } else if (channel < 2 * key_size) {
      out = output + token_count * key_size + first * key_size + channel - key_size;
      output_stride = key_size;
    } else {
      output_stride = channel_count - 2 * key_size;
      out = output + 2 * token_count * key_size + first * output_stride + channel - 2 * key_size;
    }
  }
  const hip_bfloat16* input_ptr = mixed + first * mixed_stride + channel;
  for (int token = first; token < last; ++token) {
    const float input = static_cast<float>(*input_ptr);
    // Match causal_conv1d_update's oldest-to-newest accumulation order.
    float value = 0.0f;
    for (int j = 0; j < width - 1; ++j) {
      if constexpr (Width == 0)
        value = fmaf(history[j], static_cast<float>(weight_row[j]), value);
      else
        value = fmaf(history[j], weights[j], value);
    }
    if constexpr (Width == 0)
      value = fmaf(input, static_cast<float>(weight_row[width - 1]), value);
    else
      value = fmaf(input, weights[Width - 1], value);
    *out = hip_bfloat16(value / (1.0f + expf(-value)));
    input_ptr += mixed_stride;
    out += output_stride;
    for (int j = 0; j < width - 2; ++j) history[j] = history[j + 1];
    history[width - 2] = input;
  }

  // Advance past every committed token; rejected candidates remain only in
  // the speculative suffix until the next accepted position is selected.
  for (int j = 0; j < width - 2; ++j) state_row[j] = state_row[j + accepted];
  for (int token = first; token < last; ++token) {
    state_row[width - 2 + token - first] = mixed[token * mixed_stride + channel];
  }

  // Gates are independent of the convolution history; copy all queries in parallel.
  if constexpr (Split) {
    if (blockIdx.y == 0) {
      const int lanes = channel_count < Threads ? channel_count : Threads;
      for (int item = threadIdx.x; item < (last - first) * value_heads; item += lanes) {
        const int token = first + item / value_heads;
        const int head = item % value_heads;
        gate_output[token * value_heads + head] = ba[token * 2 * value_heads + head];
        gate_output[token_count * value_heads + token * value_heads + head] =
            ba[token * 2 * value_heads + value_heads + head];
      }
    }
  }
}

template <int Width, int Threads, bool Split>
void LaunchQwenGdnSpecConv(const void* mixed_qkv, const void* weight, void* conv_state, const int32_t* slots,
                           const int32_t* num_accepted, const int32_t* query_start, void* output, int request_count,
                           int token_count, int channel_count, int mixed_stride, int kernel_width, int state_width,
                           int slot_stride, hipStream_t stream, int key_size, int value_heads, const void* ba,
                           void* gate_output) {
  hipLaunchKernelGGL(
      (QwenGdnSpecConvKernel<Width, Threads, Split>), dim3(request_count, (channel_count + Threads - 1) / Threads),
      dim3(Threads), 0, stream, static_cast<const hip_bfloat16*>(mixed_qkv), static_cast<const hip_bfloat16*>(weight),
      static_cast<hip_bfloat16*>(conv_state), slots, num_accepted, query_start, static_cast<hip_bfloat16*>(output),
      request_count, token_count, channel_count, mixed_stride, kernel_width, state_width, slot_stride, key_size,
      value_heads, static_cast<const hip_bfloat16*>(ba), static_cast<hip_bfloat16*>(gate_output));
}

}  // namespace

hipError_t InvokeQwenGdnSpecConv(const void* mixed_qkv, const void* weight, void* conv_state, const int32_t* slots,
                                 const int32_t* num_accepted, const int32_t* query_start, void* output,
                                 int request_count, int token_count, int channel_count, int mixed_stride,
                                 int kernel_width, int state_width, int slot_stride, hipStream_t stream, int key_size,
                                 int value_heads, const void* ba, void* gate_output) {
  if (request_count <= 0 || token_count <= 0 || channel_count <= 0 || kernel_width < 2 || kernel_width > 8 ||
      state_width < kernel_width - 1)
    return hipErrorInvalidValue;
  if (gate_output != nullptr && (ba == nullptr || key_size <= 0 || 2LL * key_size >= channel_count || value_heads <= 0))
    return hipErrorInvalidValue;
  if (gate_output != nullptr && kernel_width == 4) {
    LaunchQwenGdnSpecConv<4, 128, true>(mixed_qkv, weight, conv_state, slots, num_accepted, query_start, output,
                                        request_count, token_count, channel_count, mixed_stride, kernel_width,
                                        state_width, slot_stride, stream, key_size, value_heads, ba, gate_output);
  } else if (gate_output != nullptr) {
    LaunchQwenGdnSpecConv<0, 256, true>(mixed_qkv, weight, conv_state, slots, num_accepted, query_start, output,
                                        request_count, token_count, channel_count, mixed_stride, kernel_width,
                                        state_width, slot_stride, stream, key_size, value_heads, ba, gate_output);
  } else {
    LaunchQwenGdnSpecConv<0, 256, false>(mixed_qkv, weight, conv_state, slots, num_accepted, query_start, output,
                                         request_count, token_count, channel_count, mixed_stride, kernel_width,
                                         state_width, slot_stride, stream, key_size, value_heads, ba, gate_output);
  }
  return hipGetLastError();
}

}  // namespace ksana_llm
