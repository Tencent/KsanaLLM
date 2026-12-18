/*
 * Copyright 2023-2024 SGLang Team
 * Copyright 2026 Tencent Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * 改编自 sgl-project/sglang 的 python/sglang/kernels/jit/csrc/elementwise/activation.cuh，
 * 版本 ec3365de18ace08c42d3f518d0f8c71be256f0a7，原文件 SHA256：
 * 1f2274f0fab1538a632869ab2f857a6ddc42dfbd8ba56bf5c26adbeb6289a0f3。
 * 本地仅保留 BF16 SiLU-and-multiply、向量布局和两次 BF16 舍入，
 * 删除其他激活、MoE、PDL、clamp、输入复用与 TVM host 接口；使用 C++17 CUDA 类型。
 */
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#define SGL_DEVICE __forceinline__ __device__
namespace llm_kernels {
namespace nvidia {
namespace sglang_vision {
using bf16_t = __nv_bfloat16;
using fp32_t = float;
namespace device {
inline constexpr std::size_t kMaxVecBytes = 16;
template <typename T, std::size_t N>
struct alignas(sizeof(T) * N) AlignedVector {
  T data[N];
  SGL_DEVICE T& operator[](std::size_t i) { return data[i]; }
  SGL_DEVICE T operator[](std::size_t i) const { return data[i]; }
};
template <typename To, typename From>
SGL_DEVICE To cast(const From& value) {
  if constexpr (std::is_same_v<To, bf16_t> && std::is_same_v<From, float>)
    return __float2bfloat16_rn(value);
  else if constexpr (std::is_same_v<To, float> && std::is_same_v<From, bf16_t>)
    return __bfloat162float(value);
  else
    return static_cast<To>(value);
}
template <typename T>
SGL_DEVICE T load_as(const void* p, int64_t i = 0) {
  return static_cast<const T*>(p)[i];
}
template <typename T>
SGL_DEVICE void store_as(void* p, T value, int64_t i = 0) {
  static_cast<T*>(p)[i] = value;
}
}  // namespace device
struct ActivationParams {
  const void* __restrict__ input;
  void* __restrict__ out;
  uint32_t hidden_dim;
  uint32_t num_tokens;
};

template <typename T>
__global__ void act_and_mul_kernel(const __grid_constant__ ActivationParams params) {
  using namespace device;
  constexpr auto kVecSize = kMaxVecBytes / sizeof(T);
  using vec_t = AlignedVector<T, kMaxVecBytes / sizeof(T)>;
  const auto num_vecs = params.hidden_dim / kVecSize;  // per token
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  const auto token_id = tid / num_vecs;

  if (token_id >= params.num_tokens) return;
  const auto offset = tid % num_vecs;
  const auto input_offset = token_id * (num_vecs * 2) + offset;
  const auto output_offset = tid;
  const auto gate = device::load_as<vec_t>(params.input, input_offset);
  const auto up = device::load_as<vec_t>(params.input, input_offset + num_vecs);
  vec_t out;
#pragma unroll
  for (int i = 0; i < kVecSize; ++i) {
    float gate_f32 = device::cast<fp32_t>(gate[i]);
    float up_f32 = device::cast<fp32_t>(up[i]);
    // SiLU 先舍入到 BF16，再与 up 相乘并再次舍入，保持 eager BF16 的数值语义。
    const T activated = device::cast<T>(gate_f32 / (1.0f + expf(-gate_f32)));
    out[i] = device::cast<T>(device::cast<fp32_t>(activated) * up_f32);
  }
  device::store_as<vec_t>(params.out, out, output_offset);
}

}  // namespace sglang_vision
}  // namespace nvidia
}  // namespace llm_kernels

#undef SGL_DEVICE
