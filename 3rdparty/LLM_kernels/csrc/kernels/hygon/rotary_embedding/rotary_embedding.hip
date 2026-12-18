/* Copyright 2026 Tencent Inc.  All rights reserved.

Phase-2 naive RoPE kernel for DCU. Implements RotaryEmbeddingType::DEFAULT
only (vLLM-compatible). cos_sin_cache layout matches the NVIDIA version:
  [max_position_embeddings, rotary_dim] — first rotary_dim/2 entries are
  cos, next rotary_dim/2 are sin.
==============================================================================*/
#include "rotary_embedding.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hipcub/block/block_reduce.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace llm_kernels {
namespace hygon {

namespace {
void CheckHipStatus(hipError_t status, const char* operation) {
  if (status == hipSuccess) {
    return;
  }
  std::fprintf(stderr, "DCU rotary embedding %s failed: %s\n", operation, hipGetErrorString(status));
  std::abort();
}

__device__ inline float ToF(float x) { return x; }
__device__ inline float ToF(__half x) { return __half2float(x); }
__device__ inline float ToF(hip_bfloat16 x) { return static_cast<float>(x); }

__device__ inline float FromF(float v, float* /*tag*/) { return v; }
__device__ inline __half FromF(float v, __half* /*tag*/) { return __float2half(v); }
__device__ inline hip_bfloat16 FromF(float v, hip_bfloat16* /*tag*/) { return hip_bfloat16(v); }

template <typename T, bool IS_NEOX>
__device__ inline void ApplyRotary(T* __restrict__ arr, const T* __restrict__ cos_ptr, const T* __restrict__ sin_ptr,
                                   int rot_offset, int embed_dim) {
  int x_index, y_index;
  float cos_f, sin_f;
  if (IS_NEOX) {
    x_index = rot_offset;
    y_index = rot_offset + embed_dim;
    cos_f = ToF(cos_ptr[rot_offset]);
    sin_f = ToF(sin_ptr[rot_offset]);
  } else {
    x_index = 2 * rot_offset;
    y_index = 2 * rot_offset + 1;
    cos_f = ToF(cos_ptr[rot_offset]);
    sin_f = ToF(sin_ptr[rot_offset]);
  }
  const float x = ToF(arr[x_index]);
  const float y = ToF(arr[y_index]);
  arr[x_index] = FromF(x * cos_f - y * sin_f, static_cast<T*>(nullptr));
  arr[y_index] = FromF(y * cos_f + x * sin_f, static_cast<T*>(nullptr));
}

// One block owns one Q or K head. This keeps the same BlockReduce order as the
// standalone QKRmsNorm kernel, then performs NeoX RoPE before normalized data
// leaves registers. Converting norm_x/norm_y through T is intentional: the
// unfused path stores BF16 after RMSNorm and reads it back in RotaryKernel.
template <typename T>
__global__ void QKRmsNormNeoxRopeKernel(T* __restrict__ query, T* __restrict__ key, const T* __restrict__ query_gamma,
                                        const T* __restrict__ key_gamma, const int64_t* __restrict__ positions,
                                        const int64_t* __restrict__ mask, const T* __restrict__ cos_sin_cache,
                                        int rotary_dim, int64_t query_stride, int64_t key_stride, int num_heads,
                                        int num_kv_heads, int query_head_size, int key_head_size, float eps) {
  const int token_idx = blockIdx.x;
  const int combined_head = blockIdx.y;
  if (mask != nullptr && mask[token_idx] == 0) return;

  const bool is_query = combined_head < num_heads;
  const int head_idx = is_query ? combined_head : combined_head - num_heads;
  if ((!is_query && head_idx >= num_kv_heads) || (is_query && query_gamma == nullptr) ||
      (!is_query && key_gamma == nullptr)) {
    return;
  }
  const int head_size = is_query ? query_head_size : key_head_size;
  const int64_t stride = is_query ? query_stride : key_stride;
  T* base = is_query ? query : key;
  const T* gamma = is_query ? query_gamma : key_gamma;
  T* vec = base + static_cast<int64_t>(token_idx) * stride + head_idx * head_size;

  using BlockReduce = hipcub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage reduction;
  __shared__ float s_sum;
  float local = 0.0f;
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    const float value = ToF(vec[i]);
    local += value * value;
  }
  const float sum = BlockReduce(reduction).Sum(local);
  if (threadIdx.x == 0) s_sum = sum;
  __syncthreads();

  const float rrms = rsqrtf(s_sum / static_cast<float>(head_size) + eps);
  const int half = rotary_dim / 2;
  const T* cache = cos_sin_cache + positions[token_idx] * rotary_dim;
  const T* cos_ptr = cache;
  const T* sin_ptr = cache + half;
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const T norm_x = FromF(ToF(vec[i]) * rrms * ToF(gamma[i]), static_cast<T*>(nullptr));
    const T norm_y = FromF(ToF(vec[i + half]) * rrms * ToF(gamma[i + half]), static_cast<T*>(nullptr));
    const float x = ToF(norm_x);
    const float y = ToF(norm_y);
    const float cos_value = ToF(cos_ptr[i]);
    const float sin_value = ToF(sin_ptr[i]);
    vec[i] = FromF(x * cos_value - y * sin_value, static_cast<T*>(nullptr));
    vec[i + half] = FromF(y * cos_value + x * sin_value, static_cast<T*>(nullptr));
  }
}
}  // namespace

// Launch site clips threads at 512 (= num_heads * rotary_dim / 2 for typical
// LLMs). Tell the compiler so it sizes the per-thread register budget for the
// actual block size; otherwise DTK's clang assumes the default of 256 and the
// runtime spills to LDS/scratch when 512 threads are launched.
template <typename T, bool IS_NEOX>
__launch_bounds__(512) __global__
    void RotaryKernel(const int64_t* __restrict__ positions, const int64_t* __restrict__ mask, T* __restrict__ query,
                      T* __restrict__ key, const T* __restrict__ cos_sin_cache, const int rotary_dim,
                      const int64_t query_stride, const int64_t key_stride, const int num_heads, const int num_kv_heads,
                      const int query_head_size, const int key_head_size) {
  const int token_idx = blockIdx.x;
  const int64_t pos = positions[token_idx];
  if (mask != nullptr && mask[token_idx] == 0) return;

  const T* cache_ptr = cos_sin_cache + pos * rotary_dim;
  const int embed_dim = rotary_dim / 2;
  const T* cos_ptr = cache_ptr;
  const T* sin_ptr = cache_ptr + embed_dim;

  const int nq = num_heads * embed_dim;
  for (int i = threadIdx.x; i < nq; i += blockDim.x) {
    const int head_idx = i / embed_dim;
    const int rot_offset = i % embed_dim;
    const int64_t token_head = token_idx * query_stride + head_idx * query_head_size;
    if (query != nullptr) {
      ApplyRotary<T, IS_NEOX>(query + token_head, cos_ptr, sin_ptr, rot_offset, embed_dim);
    }
  }

  const int nk = num_kv_heads * embed_dim;
  for (int i = threadIdx.x; i < nk; i += blockDim.x) {
    const int head_idx = i / embed_dim;
    const int rot_offset = i % embed_dim;
    const int64_t token_head = token_idx * key_stride + head_idx * key_head_size;
    if (key != nullptr) {
      ApplyRotary<T, IS_NEOX>(key + token_head, cos_ptr, sin_ptr, rot_offset, embed_dim);
    }
  }
}

template <typename T>
void RotaryEmbeddingHip::SetConfig(void* cos_sin_cache, const int rotary_dim, const int max_position_embeddings,
                                   const float base, const int query_head_size, const int key_head_size,
                                   const int num_heads, const int num_kv_heads, const int stride_size,
                                   const bool is_neox, hipStream_t& stream,
                                   const RotaryEmbeddingType rotary_embedding_type, const float scaling_factor,
                                   const float low_freq_factor, const float high_freq_factor,
                                   const int original_max_position_embeddings, const float scaling_alpha,
                                   const int* mrope_section, const int* xdrope_section, const float beta_fast,
                                   const float beta_slow, const float mscale, const float mscale_all_dim,
                                   const bool use_deepseek_rope) {
  cos_sin_cache_ = cos_sin_cache;
  params_.rotary_dim = rotary_dim;
  params_.max_position_embeddings = max_position_embeddings;
  params_.base = base;
  params_.query_head_size = query_head_size;
  params_.key_head_size = key_head_size;
  params_.num_heads = num_heads;
  params_.num_kv_heads = num_kv_heads;
  params_.query_stride = stride_size;
  params_.key_stride = stride_size;
  params_.is_neox = is_neox;
  params_.stream = stream;
  params_.rotary_embedding_type = rotary_embedding_type;
  params_.scaling_factor = scaling_factor;
  params_.low_freq_factor = low_freq_factor;
  params_.high_freq_factor = high_freq_factor;
  params_.original_max_position_embeddings = original_max_position_embeddings;
  params_.scaling_alpha = scaling_alpha;
  params_.mrope_section = mrope_section;
  params_.xdrope_section = xdrope_section;
  params_.beta_fast = beta_fast;
  params_.beta_slow = beta_slow;
  params_.mscale = mscale;
  params_.mscale_all_dim = mscale_all_dim;

  if (rotary_embedding_type != RotaryEmbeddingType::DEFAULT) {
    std::fprintf(stderr, "DCU RotaryEmbeddingHip: only DEFAULT type is supported in Phase-2 (got %d)\n",
                 static_cast<int>(rotary_embedding_type));
    std::abort();
  }

  // Build cos_sin_cache on host then copy to device. Layout:
  // [max_position_embeddings, rotary_dim] with first rotary_dim/2 = cos, next = sin.
  const int embed_dim = rotary_dim / 2;
  std::vector<float> host_cache(static_cast<size_t>(max_position_embeddings) * rotary_dim);
  for (int pos = 0; pos < max_position_embeddings; ++pos) {
    for (int rid = 0; rid < embed_dim; ++rid) {
      const float inv_freq = 1.0f / std::pow(base, (2.0f * rid) / static_cast<float>(rotary_dim));
      const float freq = (static_cast<float>(pos) * inv_freq) / scaling_factor;
      host_cache[static_cast<size_t>(pos) * rotary_dim + rid] = std::cos(freq);
      host_cache[static_cast<size_t>(pos) * rotary_dim + embed_dim + rid] = std::sin(freq);
    }
  }
  // Convert to destination dtype and upload.
  const size_t elem_count = static_cast<size_t>(max_position_embeddings) * rotary_dim;
  std::vector<T> host_typed(elem_count);
  for (size_t i = 0; i < elem_count; ++i) {
    if constexpr (std::is_same<T, float>::value) {
      host_typed[i] = host_cache[i];
    } else if constexpr (std::is_same<T, __half>::value) {
      host_typed[i] = __float2half(host_cache[i]);
    } else {
      host_typed[i] = hip_bfloat16(host_cache[i]);
    }
  }
  CheckHipStatus(
      hipMemcpyAsync(cos_sin_cache, host_typed.data(), elem_count * sizeof(T), hipMemcpyHostToDevice, stream),
      "cache upload");
  CheckHipStatus(hipStreamSynchronize(stream), "cache upload synchronization");
}

void RotaryEmbeddingHip::SetInput(const int64_t* positions, const int64_t* mask, void* query, void* key, int num_tokens,
                                  hipStream_t& stream, int64_t query_stride, int64_t key_stride, int query_head_size,
                                  int key_head_size, bool is_reverse) {
  params_.positions = positions;
  params_.mask = mask;
  params_.num_tokens_ = num_tokens;
  params_.stream = stream;
  if (query_stride > 0) params_.query_stride = query_stride;
  if (key_stride > 0) params_.key_stride = key_stride;
  if (query_head_size > 0) params_.query_head_size = query_head_size;
  if (key_head_size > 0) params_.key_head_size = key_head_size;
  params_.is_reverse = is_reverse;
  query_ = query;
  key_ = key;
}

template <typename T>
void RotaryEmbeddingHip::Forward() {
  if (params_.num_tokens_ <= 0) return;
  const int threads = std::min(params_.num_heads * params_.rotary_dim / 2, 512);
  dim3 grid(params_.num_tokens_);
  dim3 block(threads > 0 ? threads : 1);
  T* q = reinterpret_cast<T*>(query_);
  T* k = reinterpret_cast<T*>(key_);
  T* cache = reinterpret_cast<T*>(cos_sin_cache_);

  if (params_.is_neox) {
    RotaryKernel<T, true><<<grid, block, 0, params_.stream>>>(
        params_.positions, params_.mask, q, k, cache, params_.rotary_dim, params_.query_stride, params_.key_stride,
        params_.num_heads, params_.num_kv_heads, params_.query_head_size, params_.key_head_size);
  } else {
    RotaryKernel<T, false><<<grid, block, 0, params_.stream>>>(
        params_.positions, params_.mask, q, k, cache, params_.rotary_dim, params_.query_stride, params_.key_stride,
        params_.num_heads, params_.num_kv_heads, params_.query_head_size, params_.key_head_size);
  }
}

template <typename T>
bool RotaryEmbeddingHip::ForwardQKRmsNorm(const void* query_gamma, const void* key_gamma, float eps) {
  if (!params_.is_neox || params_.num_tokens_ <= 0 || query_ == nullptr || key_ == nullptr ||
      cos_sin_cache_ == nullptr || params_.positions == nullptr || query_gamma == nullptr || key_gamma == nullptr ||
      params_.rotary_dim <= 0 || params_.rotary_dim != params_.query_head_size ||
      params_.rotary_dim != params_.key_head_size || (params_.rotary_dim & 1) != 0) {
    return false;
  }
  constexpr int kThreads = 256;
  QKRmsNormNeoxRopeKernel<T>
      <<<dim3(params_.num_tokens_, params_.num_heads + params_.num_kv_heads), kThreads, 0, params_.stream>>>(
          reinterpret_cast<T*>(query_), reinterpret_cast<T*>(key_), reinterpret_cast<const T*>(query_gamma),
          reinterpret_cast<const T*>(key_gamma), params_.positions, params_.mask,
          reinterpret_cast<const T*>(cos_sin_cache_), params_.rotary_dim, params_.query_stride, params_.key_stride,
          params_.num_heads, params_.num_kv_heads, params_.query_head_size, params_.key_head_size, eps);
  return true;
}

template void RotaryEmbeddingHip::SetConfig<float>(void*, const int, const int, const float, const int, const int,
                                                   const int, const int, const int, const bool, hipStream_t&,
                                                   const RotaryEmbeddingType, const float, const float, const float,
                                                   const int, const float, const int*, const int*, const float,
                                                   const float, const float, const float, const bool);
template void RotaryEmbeddingHip::SetConfig<__half>(void*, const int, const int, const float, const int, const int,
                                                    const int, const int, const int, const bool, hipStream_t&,
                                                    const RotaryEmbeddingType, const float, const float, const float,
                                                    const int, const float, const int*, const int*, const float,
                                                    const float, const float, const float, const bool);
template void RotaryEmbeddingHip::SetConfig<hip_bfloat16>(void*, const int, const int, const float, const int,
                                                          const int, const int, const int, const int, const bool,
                                                          hipStream_t&, const RotaryEmbeddingType, const float,
                                                          const float, const float, const int, const float, const int*,
                                                          const int*, const float, const float, const float,
                                                          const float, const bool);

template void RotaryEmbeddingHip::Forward<float>();
template void RotaryEmbeddingHip::Forward<__half>();
template void RotaryEmbeddingHip::Forward<hip_bfloat16>();
template bool RotaryEmbeddingHip::ForwardQKRmsNorm<float>(const void*, const void*, float);
template bool RotaryEmbeddingHip::ForwardQKRmsNorm<__half>(const void*, const void*, float);
template bool RotaryEmbeddingHip::ForwardQKRmsNorm<hip_bfloat16>(const void*, const void*, float);

// KsanaLLM's DCU `float16` type is a storage-only `uint16_t` alias (see
// csrc/device/device_types.h:81). Provide overloads that forward to __half so
// templates instantiated from ksana_llm::float16 resolve — the memory layout is
// identical (IEEE 754 half in 16 bits).
template <>
void RotaryEmbeddingHip::SetConfig<uint16_t>(
    void* cos_sin_cache, const int rotary_dim, const int max_position_embeddings, const float base,
    const int query_head_size, const int key_head_size, const int num_heads, const int num_kv_heads,
    const int stride_size, const bool is_neox, hipStream_t& stream, const RotaryEmbeddingType rotary_embedding_type,
    const float scaling_factor, const float low_freq_factor, const float high_freq_factor,
    const int original_max_position_embeddings, const float scaling_alpha, const int* mrope_section,
    const int* xdrope_section, const float beta_fast, const float beta_slow, const float mscale,
    const float mscale_all_dim, const bool use_deepseek_rope) {
  SetConfig<__half>(cos_sin_cache, rotary_dim, max_position_embeddings, base, query_head_size, key_head_size, num_heads,
                    num_kv_heads, stride_size, is_neox, stream, rotary_embedding_type, scaling_factor, low_freq_factor,
                    high_freq_factor, original_max_position_embeddings, scaling_alpha, mrope_section, xdrope_section,
                    beta_fast, beta_slow, mscale, mscale_all_dim, use_deepseek_rope);
}

template <>
void RotaryEmbeddingHip::Forward<uint16_t>() {
  Forward<__half>();
}

}  // namespace hygon
}  // namespace llm_kernels
