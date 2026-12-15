/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "humming_wfp4afp8_decode_moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels::nvidia::moe {
namespace {

template <typename T>
__device__ __forceinline__ void Unpack(const uint4& packed, float* values) {
  if constexpr (std::is_same_v<T, float>) {
    float4 v;
    memcpy(&v, &packed, sizeof(v));
    values[0] = v.x;
    values[1] = v.y;
    values[2] = v.z;
    values[3] = v.w;
  } else {
    const uint32_t words[] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 v;
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        __nv_bfloat162 pair;
        memcpy(&pair, &words[i], sizeof(pair));
        v = __bfloat1622float2(pair);
      } else {
        __half2 pair;
        memcpy(&pair, &words[i], sizeof(pair));
        v = __half22float2(pair);
      }
      values[2 * i] = v.x;
      values[2 * i + 1] = v.y;
    }
  }
}

template <typename T>
__device__ __forceinline__ uint4 Pack(const float* values) {
  uint4 packed;
  if constexpr (std::is_same_v<T, float>) {
    const float4 v = make_float4(values[0], values[1], values[2], values[3]);
    memcpy(&packed, &v, sizeof(packed));
  } else {
    uint32_t words[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const auto pair = __floats2bfloat162_rn(values[2 * i], values[2 * i + 1]);
        memcpy(&words[i], &pair, sizeof(pair));
      } else {
        const auto pair = __floats2half2_rn(values[2 * i], values[2 * i + 1]);
        memcpy(&words[i], &pair, sizeof(pair));
      }
    }
    packed = make_uint4(words[0], words[1], words[2], words[3]);
  }
  return packed;
}

template <typename T>
__device__ __forceinline__ void StoreOutput(float* values, const T* shared, T* output, size_t index) {
  constexpr int kVec = 16 / sizeof(T);
  if (shared != nullptr) {
    float shared_values[kVec];
    Unpack<T>(reinterpret_cast<const uint4*>(shared)[index], shared_values);
#pragma unroll
    for (int i = 0; i < kVec; ++i) values[i] += shared_values[i];
  }
  reinterpret_cast<uint4*>(output)[index] = Pack<T>(values);
}

template <typename T, int kTopk, int kTokenTile, bool kWeighted, bool kIndexed, bool kExpertParallel>
__global__ void __launch_bounds__(64 * kTokenTile)
    HummingMoeFinalizeKernel(const T* __restrict__ input, const float* __restrict__ weights,
                             const int32_t* __restrict__ ids, const int32_t* __restrict__ pairs, const T* shared,
                             T* output, int tokens, int hidden, int topk) {
  constexpr int kVec = 16 / sizeof(T);
  constexpr int kPairs = kTopk > 0 ? kTopk : 16;
  const int token = blockIdx.y * kTokenTile + threadIdx.x / 64;
  const int col = blockIdx.x * 64 + threadIdx.x % 64;
  const int width = hidden / kVec;
  if (token >= tokens || col >= width) {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }
  const int count = kTopk > 0 ? kTopk : topk;
  float weight[kPairs];
  uint4 loaded[kPairs];
  const auto* vectors = reinterpret_cast<const uint4*>(input);
  const size_t slot_base = static_cast<size_t>(token) * count;
  const size_t output_index = static_cast<size_t>(token) * width + col;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  // Issue independent expert loads before unpacking and accumulating.
#pragma unroll
  for (int k = 0; k < count; ++k) {
    const size_t slot = slot_base + k;
    int row;
    if constexpr (kIndexed) {
      row = pairs[slot];
    } else if constexpr (kExpertParallel) {
      row = ids[slot] < 0 ? -1 : static_cast<int>(slot);
    } else {
      row = static_cast<int>(slot);
    }
    if constexpr (kIndexed || kExpertParallel) {
      loaded[k] = row >= 0 ? vectors[static_cast<size_t>(row) * width + col] : make_uint4(0, 0, 0, 0);
      if constexpr (kWeighted) weight[k] = row >= 0 ? weights[slot] : 0.0f;
    } else {
      loaded[k] = vectors[static_cast<size_t>(row) * width + col];
      if constexpr (kWeighted) weight[k] = weights[slot];
    }
  }
  float acc[kVec] = {};
#pragma unroll
  for (int k = 0; k < count; ++k) {
    float v[kVec];
    Unpack<T>(loaded[k], v);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      if constexpr (kWeighted)
        acc[i] += v[i] * weight[k];
      else
        acc[i] += v[i];
    }
  }
  StoreOutput<T>(acc, shared, output, output_index);
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename T, int kThreads>
__global__ void __launch_bounds__(kThreads)
    HummingMoeAddKernel(const T* input, const T* shared, T* output, size_t vectors) {
  const size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i < vectors) {
    float values[16 / sizeof(T)];
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif
    Unpack<T>(reinterpret_cast<const uint4*>(input)[i], values);
    StoreOutput<T>(values, shared, output, i);
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename T, int kTopk, bool kWeighted, bool kIndexed, bool kExpertParallel>
void LaunchFinalize(const T* input, const float* weights, const int32_t* ids, const int32_t* pairs, const T* shared,
                    T* output, int tokens, int hidden, int topk, cudaStream_t stream, int tile) {
  const int columns = (hidden / (16 / sizeof(T)) + 63) / 64;
  auto launch = [&](auto tag) {
    constexpr int kTile = decltype(tag)::value;
    constexpr auto kernel = HummingMoeFinalizeKernel<T, kTopk, kTile, kWeighted, kIndexed, kExpertParallel>;
    const dim3 grid(columns, (tokens + kTile - 1) / kTile);
    LAUNCH_KERNEL_WITH_PDL(kernel, grid, 64 * kTile, 0, stream, input, weights, ids, pairs, shared, output, tokens,
                           hidden, topk);
  };
  if (tile == 4)
    launch(std::integral_constant<int, 4>{});
  else if (tile == 2)
    launch(std::integral_constant<int, 2>{});
  else
    launch(std::integral_constant<int, 1>{});
}

template <typename T, bool kWeighted, bool kIndexed>
void DispatchFinalize(const T* input, const float* weights, const int32_t* ids, const int32_t* pairs, const T* shared,
                      T* output, int tokens, int hidden, int topk, bool is_ep, cudaStream_t stream, int tile) {
  auto launch = [&](auto tag) {
    if (is_ep) {
      LaunchFinalize<T, decltype(tag)::value, kWeighted, kIndexed, true>(input, weights, ids, pairs, shared, output,
                                                                         tokens, hidden, topk, stream, tile);
    } else {
      LaunchFinalize<T, decltype(tag)::value, kWeighted, kIndexed, false>(input, weights, ids, pairs, shared, output,
                                                                          tokens, hidden, topk, stream, tile);
    }
  };
  if (topk == 1)
    launch(std::integral_constant<int, 1>{});
  else if (topk == 3)
    launch(std::integral_constant<int, 3>{});
  else if (topk == 6)
    launch(std::integral_constant<int, 6>{});
  else
    launch(std::integral_constant<int, 0>{});
}
}  // namespace

template <typename T>
void InvokeHummingMoeFinalize(const T* input, const float* weights, const int32_t* ids, const int32_t* pairs,
                              const T* shared, T* output, int tokens, int hidden, int topk, bool is_ep,
                              cudaStream_t stream) {
  if (weights != nullptr && pairs != nullptr) {
    throw std::invalid_argument("Humming MoE finalize weights and pair indices are mutually exclusive");
  }
  if (tokens == 0) return;
  if (tokens < 0 || hidden <= 0 || hidden % (16 / sizeof(T)) != 0 || topk <= 0 || topk > 16 || input == nullptr ||
      output == nullptr || (is_ep && pairs == nullptr && ids == nullptr) ||
      (reinterpret_cast<uintptr_t>(input) & 15u) || (reinterpret_cast<uintptr_t>(output) & 15u) ||
      (shared != nullptr && (reinterpret_cast<uintptr_t>(shared) & 15u))) {
    throw std::invalid_argument("Invalid Humming MoE finalize arguments");
  }
  // Wider top-k=6 CTAs help medium prefill batches; sparse EP uses fewer rows.
  const bool wide_prefill = topk == 6 && tokens >= 256 && tokens <= (is_ep ? 512 : 4096);
  const int tile = weights != nullptr ? (wide_prefill ? 4 : 2) : (tokens <= 16 ? 1 : (tokens <= 256 ? 2 : 4));
  if (weights == nullptr && pairs == nullptr && topk == 1 && !is_ep) {
    const size_t vectors = static_cast<size_t>(tokens) * hidden / (16 / sizeof(T));
    auto launch = [&](auto tag) {
      constexpr int kThreads = 64 * decltype(tag)::value;
      constexpr auto kernel = HummingMoeAddKernel<T, kThreads>;
      LAUNCH_KERNEL_WITH_PDL(kernel, (vectors + kThreads - 1) / kThreads, kThreads, 0, stream, input, shared, output,
                             vectors);
    };
    if (tokens >= 64 && tokens <= 256)
      launch(std::integral_constant<int, 4>{});
    else
      launch(std::integral_constant<int, 2>{});
    return;
  }
  if (weights != nullptr)
    DispatchFinalize<T, true, false>(input, weights, ids, pairs, shared, output, tokens, hidden, topk, is_ep, stream,
                                     tile);
  else if (pairs != nullptr)
    DispatchFinalize<T, false, true>(input, weights, ids, pairs, shared, output, tokens, hidden, topk, is_ep, stream,
                                     tile);
  else
    DispatchFinalize<T, false, false>(input, weights, ids, pairs, shared, output, tokens, hidden, topk, is_ep, stream,
                                      tile);
}

#define INSTANTIATE_FINALIZE(T)                                                                                        \
  template void InvokeHummingMoeFinalize<T>(const T*, const float*, const int32_t*, const int32_t*, const T*, T*, int, \
                                            int, int, bool, cudaStream_t)
INSTANTIATE_FINALIZE(__nv_bfloat16);
INSTANTIATE_FINALIZE(__half);
INSTANTIATE_FINALIZE(float);
#undef INSTANTIATE_FINALIZE

}  // namespace llm_kernels::nvidia::moe
