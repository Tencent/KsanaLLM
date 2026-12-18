/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "kernels/hygon/dflash_context_kv.h"

#include <hip/hip_bfloat16.h>

#include <cmath>

namespace ksana_llm {
namespace {

__global__ void PrepareContextKKernel(hip_bfloat16* k, const hip_bfloat16* weight, const int64_t* positions,
                                      size_t local_kv_heads, size_t head_dim, size_t row_stride, float eps,
                                      float rope_theta) {
  const size_t token = blockIdx.x;
  const size_t head = blockIdx.y;
  hip_bfloat16* values = k + token * row_stride + head * head_dim;

  float sum = 0.0f;
  for (size_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    const float value = static_cast<float>(values[i]);
    sum += value * value;
  }
  __shared__ float partial[256];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse_rms = rsqrtf(partial[0] / static_cast<float>(head_dim) + eps);
  for (size_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    values[i] = hip_bfloat16(static_cast<float>(values[i]) * inverse_rms * static_cast<float>(weight[i]));
  }
  __syncthreads();

  // DFlash2/Qwen uses NeoX rotary layout: pair the first and second halves.
  const size_t half = head_dim / 2;
  for (size_t i = threadIdx.x; i < half; i += blockDim.x) {
    const float inverse_frequency = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    const float angle = static_cast<float>(positions[token]) * inverse_frequency;
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float x = static_cast<float>(values[i]);
    const float y = static_cast<float>(values[i + half]);
    values[i] = hip_bfloat16(x * cosine - y * sine);
    values[i + half] = hip_bfloat16(y * cosine + x * sine);
  }
}

__global__ void PrepareStackedContextKKernel(hip_bfloat16* stacked_kv, const hip_bfloat16* stacked_weight,
                                             const int64_t* positions, size_t num_layers, size_t local_kv_heads,
                                             size_t head_dim, float eps, float rope_theta) {
  const size_t token = blockIdx.x;
  const size_t head = blockIdx.y;
  const size_t layer = blockIdx.z;
  if (layer >= num_layers) return;
  const size_t kv_width = local_kv_heads * head_dim;
  const size_t layer_width = 2 * kv_width;
  hip_bfloat16* values = stacked_kv + token * num_layers * layer_width + layer * layer_width + head * head_dim;
  const hip_bfloat16* weight = stacked_weight + layer * head_dim;

  float sum = 0.0f;
  for (size_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    const float value = static_cast<float>(values[i]);
    sum += value * value;
  }
  __shared__ float partial[256];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse_rms = rsqrtf(partial[0] / static_cast<float>(head_dim) + eps);
  for (size_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    values[i] = hip_bfloat16(static_cast<float>(values[i]) * inverse_rms * static_cast<float>(weight[i]));
  }
  __syncthreads();

  const size_t half = head_dim / 2;
  for (size_t i = threadIdx.x; i < half; i += blockDim.x) {
    const float inverse_frequency = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    const float angle = static_cast<float>(positions[token]) * inverse_frequency;
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float x = static_cast<float>(values[i]);
    const float y = static_cast<float>(values[i + half]);
    values[i] = hip_bfloat16(x * cosine - y * sine);
    values[i + half] = hip_bfloat16(y * cosine + x * sine);
  }
}

__global__ void ScatterContextKvKernel(const hip_bfloat16* k, const hip_bfloat16* v, hip_bfloat16* k_cache,
                                       hip_bfloat16* v_cache, const int64_t* slots, size_t local_kv_heads,
                                       size_t head_dim, size_t k_row_stride, size_t v_row_stride, size_t block_size,
                                       size_t cache_block_stride_elements) {
  const size_t token = blockIdx.x;
  const size_t head = blockIdx.y;
  const int64_t slot = slots[token];
  if (slot < 0) return;
  const size_t block = static_cast<size_t>(slot) / block_size;
  const size_t offset = static_cast<size_t>(slot) % block_size;
  const size_t cache_head = block * cache_block_stride_elements + offset * local_kv_heads * head_dim + head * head_dim;
  const size_t k_source_head = token * k_row_stride + head * head_dim;
  const size_t v_source_head = token * v_row_stride + head * head_dim;
  for (size_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    k_cache[cache_head + i] = k[k_source_head + i];
    v_cache[cache_head + i] = v[v_source_head + i];
  }
}

}  // namespace

hipError_t InvokeDFlashPrepareContextK(void* k, const void* k_norm_weight, const int64_t* positions, size_t token_num,
                                       size_t local_kv_heads, size_t head_dim, float rms_norm_eps, float rope_theta,
                                       hipStream_t stream) {
  if (k == nullptr || k_norm_weight == nullptr || positions == nullptr || token_num == 0 || local_kv_heads == 0 ||
      head_dim == 0 || head_dim % 2 != 0 || !std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f ||
      !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
    return hipErrorInvalidValue;
  }
  dim3 grid(token_num, local_kv_heads);
  constexpr int kThreads = 256;
  PrepareContextKKernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<hip_bfloat16*>(k), reinterpret_cast<const hip_bfloat16*>(k_norm_weight), positions,
      local_kv_heads, head_dim, local_kv_heads * head_dim, rms_norm_eps, rope_theta);
  return hipGetLastError();
}

hipError_t InvokeDFlashPrepareFusedContextK(void* kv, const void* k_norm_weight, const int64_t* positions,
                                            size_t token_num, size_t local_kv_heads, size_t head_dim,
                                            float rms_norm_eps, float rope_theta, hipStream_t stream) {
  if (kv == nullptr || k_norm_weight == nullptr || positions == nullptr || token_num == 0 || local_kv_heads == 0 ||
      head_dim == 0 || head_dim % 2 != 0 || !std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f ||
      !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
    return hipErrorInvalidValue;
  }
  dim3 grid(token_num, local_kv_heads);
  constexpr int kThreads = 256;
  PrepareContextKKernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<hip_bfloat16*>(kv), reinterpret_cast<const hip_bfloat16*>(k_norm_weight), positions,
      local_kv_heads, head_dim, 2 * local_kv_heads * head_dim, rms_norm_eps, rope_theta);
  return hipGetLastError();
}

hipError_t InvokeDFlashPrepareStackedContextK(void* stacked_kv, const void* stacked_k_norm_weight,
                                              const int64_t* positions, size_t token_num, size_t num_layers,
                                              size_t local_kv_heads, size_t head_dim, float rms_norm_eps,
                                              float rope_theta, hipStream_t stream) {
  if (stacked_kv == nullptr || stacked_k_norm_weight == nullptr || positions == nullptr || token_num == 0 ||
      num_layers == 0 || local_kv_heads == 0 || head_dim == 0 || head_dim % 2 != 0 ||
      !std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f || !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
    return hipErrorInvalidValue;
  }
  dim3 grid(token_num, local_kv_heads, num_layers);
  constexpr int kThreads = 256;
  PrepareStackedContextKKernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<hip_bfloat16*>(stacked_kv), reinterpret_cast<const hip_bfloat16*>(stacked_k_norm_weight),
      positions, num_layers, local_kv_heads, head_dim, rms_norm_eps, rope_theta);
  return hipGetLastError();
}

hipError_t InvokeDFlashScatterContextKv(const void* k, const void* v, void* k_cache, void* v_cache,
                                        const int64_t* slots, size_t token_num, size_t local_kv_heads,
                                        size_t head_dim, size_t block_size, size_t cache_block_stride_elements,
                                        hipStream_t stream) {
  if (k == nullptr || v == nullptr || k_cache == nullptr || v_cache == nullptr || slots == nullptr || token_num == 0 ||
      local_kv_heads == 0 || head_dim == 0 || block_size == 0 || cache_block_stride_elements == 0) {
    return hipErrorInvalidValue;
  }
  dim3 grid(token_num, local_kv_heads);
  const int threads = head_dim < 128 ? static_cast<int>(head_dim) : 128;
  ScatterContextKvKernel<<<grid, threads, 0, stream>>>(
      reinterpret_cast<const hip_bfloat16*>(k), reinterpret_cast<const hip_bfloat16*>(v),
      reinterpret_cast<hip_bfloat16*>(k_cache), reinterpret_cast<hip_bfloat16*>(v_cache), slots, local_kv_heads,
      head_dim, local_kv_heads * head_dim, local_kv_heads * head_dim, block_size, cache_block_stride_elements);
  return hipGetLastError();
}

hipError_t InvokeDFlashScatterFusedContextKv(const void* kv, void* k_cache, void* v_cache, const int64_t* slots,
                                             size_t token_num, size_t local_kv_heads, size_t head_dim,
                                             size_t block_size, size_t cache_block_stride_elements,
                                             hipStream_t stream) {
  if (kv == nullptr || k_cache == nullptr || v_cache == nullptr || slots == nullptr || token_num == 0 ||
      local_kv_heads == 0 || head_dim == 0 || block_size == 0 || cache_block_stride_elements == 0) {
    return hipErrorInvalidValue;
  }
  dim3 grid(token_num, local_kv_heads);
  const int threads = head_dim < 128 ? static_cast<int>(head_dim) : 128;
  const size_t kv_width = local_kv_heads * head_dim;
  const auto* fused = reinterpret_cast<const hip_bfloat16*>(kv);
  ScatterContextKvKernel<<<grid, threads, 0, stream>>>(
      fused, fused + kv_width, reinterpret_cast<hip_bfloat16*>(k_cache), reinterpret_cast<hip_bfloat16*>(v_cache),
      slots, local_kv_heads, head_dim, 2 * kv_width, 2 * kv_width, block_size, cache_block_stride_elements);
  return hipGetLastError();
}

hipError_t InvokeDFlashScatterStackedContextKv(const void* stacked_kv, size_t layer_idx, size_t num_layers,
                                               void* k_cache, void* v_cache, const int64_t* slots, size_t token_num,
                                               size_t local_kv_heads, size_t head_dim, size_t block_size,
                                               size_t cache_block_stride_elements, hipStream_t stream) {
  if (stacked_kv == nullptr || k_cache == nullptr || v_cache == nullptr || slots == nullptr || token_num == 0 ||
      num_layers == 0 || layer_idx >= num_layers || local_kv_heads == 0 || head_dim == 0 || block_size == 0 ||
      cache_block_stride_elements == 0) {
    return hipErrorInvalidValue;
  }
  dim3 grid(token_num, local_kv_heads);
  const int threads = head_dim < 128 ? static_cast<int>(head_dim) : 128;
  const size_t kv_width = local_kv_heads * head_dim;
  const size_t layer_width = 2 * kv_width;
  const size_t row_stride = num_layers * layer_width;
  const auto* layer = reinterpret_cast<const hip_bfloat16*>(stacked_kv) + layer_idx * layer_width;
  ScatterContextKvKernel<<<grid, threads, 0, stream>>>(
      layer, layer + kv_width, reinterpret_cast<hip_bfloat16*>(k_cache), reinterpret_cast<hip_bfloat16*>(v_cache),
      slots, local_kv_heads, head_dim, row_stride, row_stride, block_size, cache_block_stride_elements);
  return hipGetLastError();
}

}  // namespace ksana_llm
