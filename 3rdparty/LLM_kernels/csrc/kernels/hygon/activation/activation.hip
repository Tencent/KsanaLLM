/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "activation.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstdint>

namespace llm_kernels {
namespace hygon {

namespace {
__device__ inline float ToFloat(float x) { return x; }
__device__ inline float ToFloat(__half x) { return __half2float(x); }
__device__ inline float ToFloat(hip_bfloat16 x) { return static_cast<float>(x); }

__device__ inline void FromFloat(float v, float& out) { out = v; }
__device__ inline void FromFloat(float v, __half& out) { out = __float2half(v); }
__device__ inline void FromFloat(float v, hip_bfloat16& out) { out = hip_bfloat16(v); }

__device__ inline float Silu(float x) {
  // __expf -> __ocml_native_exp_f32 (hardware v_exp_f32) on AMD GCN; ~1 cycle
  // vs ~tens-of-cycles for the libm-style expf. The bf16/fp16 paths cast
  // through float anyway so the precision delta is dominated by the dtype.
  return x / (1.0f + __expf(-x));
}
}  // namespace

template <typename T>
__global__ void SiluMulKernel(T* __restrict__ output, const T* __restrict__ input, uint32_t intermediate_size) {
  const size_t in_row = static_cast<size_t>(blockIdx.x) * 2 * intermediate_size;
  const size_t out_row = static_cast<size_t>(blockIdx.x) * intermediate_size;
  for (uint32_t h = threadIdx.x; h < intermediate_size; h += blockDim.x) {
    const float gate = ToFloat(input[in_row + h]);
    const float up = ToFloat(input[in_row + intermediate_size + h]);
    const float v = Silu(gate) * up;
    T out_v;
    FromFloat(v, out_v);
    output[out_row + h] = out_v;
  }
}

// Vectorized variant: 1D grid, each thread processes one VEC-wide chunk
// (16 bytes / sizeof(T) elements) using 128-bit GMEM transactions. Designed
// to saturate CU occupancy at small num_tokens (decode batch=1) where the
// per-row scalar kernel above grid-bound to a single CU.
template <typename T>
__global__ void SiluMulVectorizedKernel(T* __restrict__ output, const T* __restrict__ input, size_t total_vecs,
                                        uint32_t intermediate_size, uint32_t vecs_per_row) {
  using LoadT = uint4;  // 16 bytes per thread per load.
  constexpr int VEC = sizeof(LoadT) / sizeof(T);

  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total_vecs;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t token = i / vecs_per_row;
    const size_t v_in_row = i % vecs_per_row;
    const size_t row_in_base = token * 2 * intermediate_size;
    const size_t off = v_in_row * VEC;

    const LoadT g_v = *reinterpret_cast<const LoadT*>(input + row_in_base + off);
    const LoadT u_v = *reinterpret_cast<const LoadT*>(input + row_in_base + intermediate_size + off);

    LoadT o_v;
    const T* g = reinterpret_cast<const T*>(&g_v);
    const T* u = reinterpret_cast<const T*>(&u_v);
    T* o = reinterpret_cast<T*>(&o_v);

#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      const float gf = ToFloat(g[k]);
      const float uf = ToFloat(u[k]);
      FromFloat(Silu(gf) * uf, o[k]);
    }
    *reinterpret_cast<LoadT*>(output + token * intermediate_size + off) = o_v;
  }
}

template <typename T>
__global__ void SiluMulSeparateVectorizedKernel(T* output, const T* gate, const T* up, size_t total_vecs,
                                                uint32_t intermediate_size, uint32_t vecs_per_row) {
  using LoadT = uint4;
  constexpr int VEC = sizeof(LoadT) / sizeof(T);

  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total_vecs;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t token = i / vecs_per_row;
    const size_t v_in_row = i % vecs_per_row;
    const size_t row_base = token * intermediate_size;
    const size_t off = v_in_row * VEC;

    const LoadT g_v = *reinterpret_cast<const LoadT*>(gate + row_base + off);
    const LoadT u_v = *reinterpret_cast<const LoadT*>(up + row_base + off);

    LoadT o_v;
    const T* g = reinterpret_cast<const T*>(&g_v);
    const T* u = reinterpret_cast<const T*>(&u_v);
    T* o = reinterpret_cast<T*>(&o_v);

#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      const float gf = ToFloat(g[k]);
      const float uf = ToFloat(u[k]);
      FromFloat(Silu(gf) * uf, o[k]);
    }
    *reinterpret_cast<LoadT*>(output + row_base + off) = o_v;
  }
}

namespace {

// Returns true if the {input, output} pointers and intermediate_size all
// satisfy 16-byte alignment so we can issue uint4 loads/stores safely.
template <typename T>
inline bool CanUseVectorized(const void* in_a, const void* in_b, const void* out, uint32_t intermediate_size) {
  constexpr int VEC = 16 / sizeof(T);
  if ((intermediate_size % VEC) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(in_a) & 0xFu) != 0u) return false;
  if (in_b != nullptr && (reinterpret_cast<uintptr_t>(in_b) & 0xFu) != 0u) return false;
  if ((reinterpret_cast<uintptr_t>(out) & 0xFu) != 0u) return false;
  return true;
}

// For small batches (decode-like), the per-row kernel grid (num_tokens blocks)
// underutilizes the device — switch to vectorized so work spreads across more
// blocks. For large batches (prefill), the per-row scalar kernel already fills
// the CUs, and the extra uint4 unpack overhead can regress compute-bound dtypes
// (notably fp32). Threshold chosen at 64 ≈ DCU CU count.
constexpr int kVectorizedNumTokensThreshold = 64;

}  // namespace

template <typename T>
void InvokeSiluMul(T* output, const T* input, int32_t num_tokens, uint32_t intermediate_size, hipStream_t stream) {
  if (num_tokens <= 0) return;
  constexpr int VEC = 16 / sizeof(T);

  if (num_tokens < kVectorizedNumTokensThreshold && CanUseVectorized<T>(input, nullptr, output, intermediate_size)) {
    const uint32_t vecs_per_row = intermediate_size / VEC;
    const size_t total_vecs = static_cast<size_t>(num_tokens) * vecs_per_row;
    const uint32_t threads = 256u;
    const size_t blocks_needed = (total_vecs + threads - 1) / threads;
    const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>(blocks_needed, 65535u));
    SiluMulVectorizedKernel<T>
        <<<blocks, threads, 0, stream>>>(output, input, total_vecs, intermediate_size, vecs_per_row);
    return;
  }

  // Fallback / large-batch path: per-row scalar kernel.
  const uint32_t threads = intermediate_size < 256u ? intermediate_size : 256u;
  const dim3 grid(static_cast<unsigned>(num_tokens));
  const dim3 block(threads > 0 ? threads : 1);
  SiluMulKernel<T><<<grid, block, 0, stream>>>(output, input, intermediate_size);
}

#define INSTANTIATE_SILU_MUL(T)                                                                              \
  template void InvokeSiluMul<T>(T * output, const T* input, int32_t num_tokens, uint32_t intermediate_size, \
                                 hipStream_t stream);

INSTANTIATE_SILU_MUL(float)
INSTANTIATE_SILU_MUL(__half)
INSTANTIATE_SILU_MUL(hip_bfloat16)

#undef INSTANTIATE_SILU_MUL

template <typename T>
__global__ void SiluMulSeparateKernel(T* output, const T* gate, const T* up, uint32_t intermediate_size) {
  const size_t row = static_cast<size_t>(blockIdx.x) * intermediate_size;
  for (uint32_t h = threadIdx.x; h < intermediate_size; h += blockDim.x) {
    const float g = ToFloat(gate[row + h]);
    const float u = ToFloat(up[row + h]);
    const float v = Silu(g) * u;
    T out_v;
    FromFloat(v, out_v);
    output[row + h] = out_v;
  }
}

template <typename T>
void InvokeSiluMulSeparate(T* output, const T* gate, const T* up, int32_t num_tokens, uint32_t intermediate_size,
                           hipStream_t stream) {
  if (num_tokens <= 0) return;
  constexpr int VEC = 16 / sizeof(T);

  if (num_tokens < kVectorizedNumTokensThreshold && CanUseVectorized<T>(gate, up, output, intermediate_size)) {
    const uint32_t vecs_per_row = intermediate_size / VEC;
    const size_t total_vecs = static_cast<size_t>(num_tokens) * vecs_per_row;
    const uint32_t threads = 256u;
    const size_t blocks_needed = (total_vecs + threads - 1) / threads;
    const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>(blocks_needed, 65535u));
    SiluMulSeparateVectorizedKernel<T>
        <<<blocks, threads, 0, stream>>>(output, gate, up, total_vecs, intermediate_size, vecs_per_row);
    return;
  }

  const uint32_t threads = intermediate_size < 256u ? intermediate_size : 256u;
  const dim3 grid(static_cast<unsigned>(num_tokens));
  const dim3 block(threads > 0 ? threads : 1);
  SiluMulSeparateKernel<T><<<grid, block, 0, stream>>>(output, gate, up, intermediate_size);
}

#define INSTANTIATE_SILU_MUL_SEP(T)                                                                  \
  template void InvokeSiluMulSeparate<T>(T * output, const T* gate, const T* up, int32_t num_tokens, \
                                         uint32_t intermediate_size, hipStream_t stream);

INSTANTIATE_SILU_MUL_SEP(float)
INSTANTIATE_SILU_MUL_SEP(__half)
INSTANTIATE_SILU_MUL_SEP(hip_bfloat16)

#undef INSTANTIATE_SILU_MUL_SEP
template <typename T>
__global__ void SigmoidGateKernel(T* __restrict__ output, const T* __restrict__ input, const T* __restrict__ gate,
                                  size_t num_elements) {
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < num_elements;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float x = ToFloat(input[idx]);
    const float g = ToFloat(gate[idx]);
    T value;
    FromFloat(x / (1.0f + __expf(-g)), value);
    output[idx] = value;
  }
}

template <typename T>
void InvokeSigmoidGate(T* output, const T* input, const T* gate, size_t num_elements, hipStream_t stream) {
  if (num_elements == 0) return;
  constexpr uint32_t threads = 256;
  const size_t blocks_needed = (num_elements + threads - 1) / threads;
  const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>(blocks_needed, 65535u));
  SigmoidGateKernel<T><<<blocks, threads, 0, stream>>>(output, input, gate, num_elements);
}

#define INSTANTIATE_SIGMOID_GATE(T) template void InvokeSigmoidGate<T>(T*, const T*, const T*, size_t, hipStream_t);

INSTANTIATE_SIGMOID_GATE(float)
INSTANTIATE_SIGMOID_GATE(__half)
INSTANTIATE_SIGMOID_GATE(hip_bfloat16)

#undef INSTANTIATE_SIGMOID_GATE

template <typename T>
__global__ void SigmoidKernel(T* inout, size_t num_elements) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_elements; i += stride) {
    FromFloat(1.0f / (1.0f + expf(-ToFloat(inout[i]))), inout[i]);
  }
}

template <typename T>
void InvokeSigmoid(T* inout, size_t num_elements, hipStream_t stream) {
  if (num_elements == 0) return;
  constexpr uint32_t threads = 256;
  const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((num_elements + threads - 1) / threads, 65535u));
  SigmoidKernel<T><<<blocks, threads, 0, stream>>>(inout, num_elements);
}

template void InvokeSigmoid<float>(float*, size_t, hipStream_t);
template void InvokeSigmoid<__half>(__half*, size_t, hipStream_t);
template void InvokeSigmoid<hip_bfloat16>(hip_bfloat16*, size_t, hipStream_t);

}  // namespace hygon
}  // namespace llm_kernels
