/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "skinny_gemm.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace llm_kernels {
namespace hygon {

namespace {

__device__ inline float ToFloat(float x) { return x; }
__device__ inline float ToFloat(__half x) { return __half2float(x); }
__device__ inline float ToFloat(hip_bfloat16 x) { return static_cast<float>(x); }

__device__ inline void FromFloat(float v, float& out) { out = v; }
__device__ inline void FromFloat(float v, __half& out) { out = __float2half(v); }
__device__ inline void FromFloat(float v, hip_bfloat16& out) { out = hip_bfloat16(v); }

// Skinny GEMM for M ≤ 8, fp16/bf16 row-major: C[M,N] = A[M,K] × B[K,N].
//
// Each block handles one or more VEC-wide column tiles. Within a block the 64
// threads of the wave partition the K dimension; after the K loop each thread
// holds a partial M×VEC sum that we wave-reduce with __shfl_xor, and lane 0
// writes the M×VEC output tile.
//
// gridDim.x is clamped so very large N (e.g. lmhead's 152064) doesn't launch
// tens of thousands of trivial blocks. When N/VEC exceeds the cap, each block
// strides through multiple VEC tiles, amortizing wave-reduction cost and
// keeping A in cache across consecutive tiles.
template <typename T, int M_TILE>
__global__ void SkinnyGemmKernel(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C, int K, int N) {
  using Vec = uint4;
  constexpr int VEC = sizeof(Vec) / sizeof(T);  // 8 for fp16/bf16
  constexpr int WAVE = 64;                      // gfx9 wavefront

  const int tid = threadIdx.x;
  const int n_vec_total = N / VEC;

  for (int n_vec = blockIdx.x; n_vec < n_vec_total; n_vec += gridDim.x) {
    const int n_base = n_vec * VEC;

    float acc[M_TILE][VEC];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
      for (int v = 0; v < VEC; ++v) {
        acc[m][v] = 0.0f;
      }
    }

    for (int k = tid; k < K; k += WAVE) {
      float a_vals[M_TILE];
#pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        a_vals[m] = ToFloat(A[static_cast<size_t>(m) * K + k]);
      }

      const Vec b_pack = *reinterpret_cast<const Vec*>(B + static_cast<size_t>(k) * N + n_base);
      const T* b = reinterpret_cast<const T*>(&b_pack);

#pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
        for (int v = 0; v < VEC; ++v) {
          acc[m][v] += a_vals[m] * ToFloat(b[v]);
        }
      }
    }

#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
      for (int v = 0; v < VEC; ++v) {
        float val = acc[m][v];
#pragma unroll
        for (int offset = WAVE / 2; offset > 0; offset /= 2) {
          val += __shfl_xor(val, offset);
        }
        acc[m][v] = val;
      }
    }

    if (tid == 0) {
#pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        Vec out_pack;
        T* out = reinterpret_cast<T*>(&out_pack);
#pragma unroll
        for (int v = 0; v < VEC; ++v) {
          FromFloat(acc[m][v], out[v]);
        }
        *reinterpret_cast<Vec*>(C + static_cast<size_t>(m) * N + n_base) = out_pack;
      }
    }
  }
}

template <typename T>
constexpr bool SkinnyDtypeOk() {
  return std::is_same<T, __half>::value || std::is_same<T, hip_bfloat16>::value;
}

template <typename T, int M_TILE>
void LaunchKernel(const T* A, const T* B, T* C, int K, int N, hipStream_t stream) {
  constexpr int VEC = sizeof(uint4) / sizeof(T);
  constexpr int kThreads = 64;      // one wave on gfx9
  constexpr int kMaxBlocks = 1024;  // ~16 waves per CU on a 64-CU part
  const int n_vec_total = (N + VEC - 1) / VEC;
  const int blocks = n_vec_total < kMaxBlocks ? n_vec_total : kMaxBlocks;
  SkinnyGemmKernel<T, M_TILE><<<blocks, kThreads, 0, stream>>>(A, B, C, K, N);
}

}  // namespace

bool SkinnyGemmEnabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("KSANA_HYGON_NO_SKINNY_GEMM");
    return !(v && v[0] == '1' && v[1] == '\0');
  }();
  return enabled;
}

template <typename T>
bool TryInvokeSkinnyGemm(int m, int n, int k, const T* A, const T* B, T* C, hipStream_t stream) {
  if (!SkinnyDtypeOk<T>()) return false;
  constexpr int VEC = sizeof(uint4) / sizeof(T);
  if (n % VEC != 0) return false;
  if (k <= 0 || n <= 0) return false;

  // Heuristic: skinny only beats hipBLASLt when K is large relative to N.
  // For K-modest shapes (e.g. Qwen2 gateup/lmhead at K=3584, N=37888/152064)
  // hipBLASLt's tile-based caching wins by a wide margin; the wave-shuffle
  // reduction overhead in our kernel grows linearly with the number of N
  // tiles, which dominates when N is huge.
  if (static_cast<int64_t>(k) < 2 * static_cast<int64_t>(n)) return false;
  if (A == nullptr || B == nullptr || C == nullptr || reinterpret_cast<uintptr_t>(A) % alignof(uint4) != 0 ||
      reinterpret_cast<uintptr_t>(B) % alignof(uint4) != 0 || reinterpret_cast<uintptr_t>(C) % alignof(uint4) != 0)
    return false;
  // This reduction is valid only for wave64. Let the general GEMM handle other devices.
  int device = 0;
  int wave_size = 0;
  if (hipGetDevice(&device) != hipSuccess ||
      hipDeviceGetAttribute(&wave_size, hipDeviceAttributeWarpSize, device) != hipSuccess || wave_size != 64) {
    return false;
  }

  switch (m) {
    case 1:
      LaunchKernel<T, 1>(A, B, C, k, n, stream);
      return true;
    case 2:
      LaunchKernel<T, 2>(A, B, C, k, n, stream);
      return true;
    case 4:
      LaunchKernel<T, 4>(A, B, C, k, n, stream);
      return true;
    case 8:
      LaunchKernel<T, 8>(A, B, C, k, n, stream);
      return true;
    default:
      return false;
  }
}

template bool TryInvokeSkinnyGemm<__half>(int, int, int, const __half*, const __half*, __half*, hipStream_t);
template bool TryInvokeSkinnyGemm<hip_bfloat16>(int, int, int, const hip_bfloat16*, const hip_bfloat16*, hip_bfloat16*,
                                                hipStream_t);

}  // namespace hygon
}  // namespace llm_kernels
