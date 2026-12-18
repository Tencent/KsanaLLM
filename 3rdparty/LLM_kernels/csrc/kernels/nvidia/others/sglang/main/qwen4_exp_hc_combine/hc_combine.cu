/*
 * Adapted from
 * https://github.com/sgl-project/sglang/blob/36497_qwen3.8_next_flash/python/sglang/kernels/jit/csrc/elementwise/hc_combine.cuh
 *
 * Copyright 2023-2026 SGLang Team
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
 */

// Port note (2026-09-07):
// The upstream sglang implementation depends on the sgl_kernel utility library
// (sgl_kernel::packed_t / AlignedVector / warp::reduce_sum / math::exp /
// TensorMatcher / LaunchKernel) plus tvm::ffi::TensorView. To avoid pulling in
// dlpack + tvm + the entire sgl_kernel tree (~7k lines of unrelated utilities),
// the sgl_kernel primitives are replaced with equivalent stock CUDA:
//   packed_t<Float>       → __half2 / __nv_bfloat162
//   AlignedVector<...,4>  → uint4-cast 16-byte load/store (8 elements)
//   warp::reduce_sum(x)   → __shfl_xor_sync warp reduction
//   math::exp(x)          → expf(x)
//   PDLWait/Trigger       → (dropped; unused in KsanaLLM launch path)
//   TensorMatcher/tvm     → runtime asserts in the C++ wrapper
// The math is preserved line-for-line from hc_combine_kernel<> (see comments).

#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_hc_combine/hc_combine.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cassert>
#include <cstdint>

namespace llm_kernels {
namespace nvidia {
namespace qwen4_exp {

namespace {

// Element pair helper — matches sglang's `packed_t<Float>` (fp16x2 / bf16x2).
template <typename T>
struct Pack2;
template <>
struct Pack2<__half> {
  using type = __half2;
};
template <>
struct Pack2<__nv_bfloat16> {
  using type = __nv_bfloat162;
};

// 16-byte vector of 8 fp16/bf16 elements — matches sglang's
// `AlignedVector<Pack2, 4>`. Loaded/stored as a single uint4.
template <typename T>
struct alignas(16) Vec8 {
  using Pack = typename Pack2<T>::type;
  Pack v[4];  // 8 elements total

  __device__ static Vec8 load(const T* base, uint32_t vec_idx) {
    Vec8 out;
    const uint4* p = reinterpret_cast<const uint4*>(base) + vec_idx;
    *reinterpret_cast<uint4*>(&out) = *p;
    return out;
  }

  __device__ void store(T* base, uint32_t vec_idx) const {
    uint4* p = reinterpret_cast<uint4*>(base) + vec_idx;
    *p = *reinterpret_cast<const uint4*>(this);
  }
};

// fp32 pair helpers — sglang uses `fp32x2_t{x, y} = cast<fp32x2_t>(Pack2)` for
// mixed-precision math. `__half22float2` / `__bfloat1622float2` are the
// standard-library equivalents.
__device__ inline float2 to_fp32x2(__half2 h) { return __half22float2(h); }
__device__ inline float2 to_fp32x2(__nv_bfloat162 b) { return __bfloat1622float2(b); }

__device__ inline __half2 from_fp32x2(float2 f, __half* /*tag*/) {
  return __float22half2_rn(f);
}
__device__ inline __nv_bfloat162 from_fp32x2(float2 f, __nv_bfloat16* /*tag*/) {
  return __float22bfloat162_rn(f);
}

// Warp reduction — matches sglang's `warp::reduce_sum(x)`.
__device__ inline float warp_reduce_sum(float x) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, mask);
  }
  return x;
}

// The upstream kernel launch bounds are 256 threads (kNumThreads).
// One CTA handles one token row; Phase 1 reduces HC dot products in fp32
// across the CTA, Phase 2 streams the output row with 16B vectors.
template <int kHcCount, int kHiddenSize, typename T>
__global__ __launch_bounds__(256) void hc_combine_kernel(const T* block_output,      //
                                                         const T* residual,          //
                                                         const T* normed_residual,   //
                                                         const T* inject_weight,     //
                                                         T* output) {
  constexpr uint32_t kVecLen = 8;
  constexpr uint32_t kNumThreads = 256;
  constexpr int kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;              // 1280 for 4x2560
  constexpr uint32_t kVecsPerThread = kVecsPerRow / kNumThreads;    // 5 for 4x2560
  constexpr uint32_t kVecsPerBranch = kHiddenSize / kVecLen;        // 320 for hs=2560
  constexpr uint32_t kWarpThreads = 32;
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;

  static_assert(kRowSize % (kNumThreads * kVecLen) == 0,
                "HC*H must be a multiple of kNumThreads*kVecLen (2048)");
  static_assert(kHiddenSize % kVecLen == 0, "H must be a multiple of 8");

  const uint32_t m = blockIdx.x;
  const T* y_ptr = block_output + static_cast<int64_t>(m) * kHiddenSize;
  const T* r_ptr = residual + static_cast<int64_t>(m) * kRowSize;
  const T* n_ptr = normed_residual + static_cast<int64_t>(m) * kRowSize;
  const T* w_ptr = inject_weight;
  T* out_ptr = output + static_cast<int64_t>(m) * kRowSize;

  // Phase 1: gate values a_c = 2 * sigmoid(dot(N[m, :], W[c, :]) / HC), fp32.
  // Each thread strides kVecsPerThread vectors across the HC*H row and
  // accumulates against all kHcCount weight rows; partials are warp-reduced.
  Vec8<T> n_vec[kVecsPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    n_vec[j] = Vec8<T>::load(n_ptr, threadIdx.x + j * kNumThreads);
  }

  float acc[kHcCount];
#pragma unroll
  for (int c = 0; c < kHcCount; ++c) {
    const T* wc_ptr = w_ptr + static_cast<int64_t>(c) * kRowSize;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecsPerThread; ++j) {
      Vec8<T> w_vec = Vec8<T>::load(wc_ptr, threadIdx.x + j * kNumThreads);
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        float2 n_f = to_fp32x2(n_vec[j].v[i]);
        float2 w_f = to_fp32x2(w_vec.v[i]);
        sum += n_f.x * w_f.x + n_f.y * w_f.y;
      }
    }
    acc[c] = warp_reduce_sum(sum);
  }

  __shared__ float smem[kHcCount][kNumWarps];
  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < kHcCount; ++c) {
      smem[c][warp_id] = acc[c];
    }
  }
  __syncthreads();

  __shared__ float a_shared[kHcCount];
  if (threadIdx.x < static_cast<uint32_t>(kHcCount)) {
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      total += smem[threadIdx.x][w];
    }
    // a_c = 2 * sigmoid(total / HC) = 2 / (1 + exp(-total / HC))
    a_shared[threadIdx.x] = 2.0f / (1.0f + expf(-total / static_cast<float>(kHcCount)));
  }
  __syncthreads();

  // Phase 2: stream the output row. Vector `vec_idx` lies entirely inside
  // branch `vec_idx / kVecsPerBranch` (H is a multiple of kVecLen).
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    const uint32_t vec_idx = threadIdx.x + j * kNumThreads;
    const uint32_t branch = vec_idx / kVecsPerBranch;
    const uint32_t col_in_branch = (vec_idx % kVecsPerBranch);  // in vec units
    const float a = a_shared[branch];

    Vec8<T> r_vec = Vec8<T>::load(r_ptr, vec_idx);
    Vec8<T> y_vec = Vec8<T>::load(y_ptr, col_in_branch);
    Vec8<T> out_vec;
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      float2 r_f = to_fp32x2(r_vec.v[i]);
      float2 y_f = to_fp32x2(y_vec.v[i]);
      float2 o_f;
      o_f.x = r_f.x + a * y_f.x;
      o_f.y = r_f.y + a * y_f.y;
      out_vec.v[i] = from_fp32x2(o_f, static_cast<T*>(nullptr));
    }
    out_vec.store(out_ptr, vec_idx);
  }
}

// Dispatch (hc, hs) → templated instantiation. Only shapes matching the
// sglang `_jit_combine_ok` predicate (HC*H % 2048 == 0, H % 8 == 0) are
// instantiated; other shapes must fall back to the unfused path in the
// caller (see sglang GatedResidual._combine_compute).
template <typename T>
bool try_launch(int hc, int hs, dim3 grid, cudaStream_t stream, const T* y, const T* r, const T* n_,
                const T* w, T* o) {
  if (hc == 4 && hs == 2560) {
    hc_combine_kernel<4, 2560, T><<<grid, 256, 0, stream>>>(y, r, n_, w, o);
    return true;
  }
  return false;
}

}  // namespace

template <typename T>
void hc_combine(const T* block_output, const T* residual, const T* normed_residual, const T* inject_weight,
                T* output, int num_tokens, int hc_count, int hidden_size, cudaStream_t stream) {
  assert(hc_count > 0 && "hc_count must be positive");
  assert(hidden_size > 0 && (hidden_size % 8) == 0 && "hidden_size must be a positive multiple of 8");
  assert(((hc_count * hidden_size) % 2048) == 0 &&
         "hc_count * hidden_size must be a multiple of 2048 (matches sglang _jit_combine_ok predicate); "
         "other shapes must use the unfused fallback path in the caller");
  if (num_tokens <= 0) return;

  dim3 grid(static_cast<uint32_t>(num_tokens));
  const bool ok = try_launch<T>(hc_count, hidden_size, grid, stream, block_output, residual, normed_residual,
                                 inject_weight, output);
  assert(ok && "hc_combine: unsupported (hc_count, hidden_size); add a template instantiation in try_launch");
  (void)ok;
}

// Explicit instantiations — the two dtypes Qwen4-Exp cares about.
template void hc_combine<__half>(const __half*, const __half*, const __half*, const __half*, __half*, int, int, int,
                                  cudaStream_t);
template void hc_combine<__nv_bfloat16>(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
                                        const __nv_bfloat16*, __nv_bfloat16*, int, int, int, cudaStream_t);

}  // namespace qwen4_exp
}  // namespace nvidia
}  // namespace llm_kernels
