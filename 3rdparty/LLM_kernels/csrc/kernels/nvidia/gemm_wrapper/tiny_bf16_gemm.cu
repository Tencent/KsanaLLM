/*
 * Adapted from
 * https://github.com/sgl-project/sglang/blob/d62a635/python/sglang/kernels/jit/csrc/gemm/tiny_gemm/simt.cuh
 * https://github.com/sgl-project/sglang/blob/d62a635/python/sglang/kernels/jit/csrc/gemm/tiny_gemm/mma.cuh
 *
 * Copyright 2023-2024 SGLang Team
 * Copyright (c) 2026, Tencent Inc.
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

// CUDA kernels retain the original SIMT/MMA accumulation order; host launch uses
// raw pointers and fixed measured schedules, without TVM/JIT dependencies.

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "tiny_bf16_gemm.h"

namespace llm_kernels::nvidia {

namespace {

using bf16_t = __nv_bfloat16;

struct TinyGEMMParams {
  const bf16_t* x;
  const void* w;
  void* out;
  int64_t stride_x;
  uint32_t num_tokens;
};

template <typename T, size_t N>
struct alignas(16) AlignedVector {
  T data[N];

  __device__ __forceinline__ T& operator[](size_t i) { return data[i]; }

  __device__ __forceinline__ const T& operator[](size_t i) const { return data[i]; }

  __device__ __forceinline__ void load(const void* ptr, size_t i = 0) {
    *this = reinterpret_cast<const AlignedVector*>(ptr)[i];
  }

  __device__ __forceinline__ void store(void* ptr, size_t i) const { reinterpret_cast<AlignedVector*>(ptr)[i] = *this; }
};

namespace device {

constexpr uint32_t kWarpThreads = 32, kMaxVecBytes = 16;
using bf16x2_t = __nv_bfloat162;

template <typename T>
__device__ __forceinline__ T cast(float value) {
  return static_cast<T>(value);
}

template <>
__device__ __forceinline__ bf16_t cast(float value) {
  return __float2bfloat16_rn(value);
}

template <bool Enabled>
__device__ __forceinline__ void PDLWaitPrimary() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (Enabled) asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <bool Enabled>
__device__ __forceinline__ void PDLTriggerSecondary() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (Enabled) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

namespace warp {

template <uint32_t Width = 32>
__device__ __forceinline__ float reduce_sum(float value) {
#pragma unroll
  for (uint32_t mask = Width / 2; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, Width);
  return value;
}

}  // namespace warp

template <size_t N>
__device__ __forceinline__ void dot_product_vec(AlignedVector<bf16x2_t, N> a, AlignedVector<bf16x2_t, N> b,
                                                float& acc) {
#pragma unroll
  for (uint32_t i = 0; i < N; ++i) {
    const float2 av = __bfloat1622float2(a[i]), bv = __bfloat1622float2(b[i]);
    acc += av.x * bv.x;
    acc += av.y * bv.y;
  }
}

namespace ptx {

__device__ __forceinline__ uint32_t to_shared(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* p, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(to_shared(p)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* p, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(to_shared(p)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* p, uint32_t parity) {
  asm volatile(
      "{ .reg .pred ready; WAIT_%=: mbarrier.try_wait.parity.shared.b64 ready, [%0], %1;"
      " @!ready bra WAIT_%=; }" ::"r"(to_shared(p)),
      "r"(parity)
      : "memory");
}

}  // namespace ptx

}  // namespace device

namespace host {

constexpr uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

}  // namespace host

template <uint32_t N_, uint32_t K_, uint32_t kNTile_, uint32_t kMaxMTile_, uint32_t kRowsPerLane_>
struct SIMTTrait {
  static constexpr uint32_t N = N_;
  static constexpr uint32_t K = K_;
  static constexpr uint32_t kNTile = kNTile_;              // rows of w per CTA
  static constexpr uint32_t kMaxMTile = kMaxMTile_;        // rows of x per CTA
  static constexpr uint32_t kRowsPerLane = kRowsPerLane_;  // rows of w per lane group
  static constexpr uint32_t kElems = 16;                   // elements of x per lane and row of x
  static_assert(K % kElems == 0, "K must be a multiple of 16");
  static constexpr uint32_t kLanes = K / kElems;  // lanes covering one row of w
  static constexpr bool kCrossWarp = kLanes > 32;
  static_assert(kCrossWarp ? kLanes % 32 == 0 : 32 % kLanes == 0, "K / 16 must divide or be a multiple of 32");
  static_assert(kNTile % kRowsPerLane == 0, "N_TILE must be a multiple of the rows per lane group");
  static constexpr uint32_t kGroups = kNTile / kRowsPerLane;
  static constexpr uint32_t kBlockSize = kGroups * kLanes;
  static_assert(N % kNTile == 0, "N must be a multiple of N_TILE");
  static_assert(kBlockSize % 32 == 0 && kBlockSize <= 1024, "block size must be whole warps, at most 1024");
  static_assert(!kCrossWarp || kRowsPerLane * kMaxMTile <= kLanes, "one thread of a group finishes one output");
  static constexpr uint32_t kNumBlocks = N / kNTile;
  // The widest vector of w; x follows its element count. Lane l reads vectors l, l + L, ... of a row.
  static constexpr uint32_t kVecSize = device::kMaxVecBytes / sizeof(bf16_t);
  static constexpr uint32_t kUnroll = kElems / kVecSize;
};

// M_TILE rows of x per CTA, tiled over blockIdx.y; clamp tail reads and mask tail stores.
template <typename Trait, uint32_t M_TILE, typename Out, bool kUsePDL>
__global__ __launch_bounds__(Trait::kBlockSize, 1) void tiny_simt_kernel(const TinyGEMMParams params) {
  using namespace device;
  constexpr uint32_t N = Trait::N;
  constexpr uint32_t K = Trait::K;
  constexpr uint32_t kLanes = Trait::kLanes;
  constexpr uint32_t kRows = Trait::kRowsPerLane;
  constexpr uint32_t kVecSize = Trait::kVecSize;
  constexpr uint32_t kUnroll = Trait::kUnroll;
  constexpr uint32_t kOutputs = M_TILE * kRows;  // per lane group
  using vec_t = AlignedVector<bf16x2_t, kVecSize / 2>;

  const uint32_t lane = threadIdx.x % kLanes;
  const uint32_t group = threadIdx.x / kLanes;
  const uint32_t n_begin = blockIdx.x * Trait::kNTile + group * kRows;
  const uint32_t m_begin = blockIdx.y * M_TILE;
  const auto w_tile = static_cast<const bf16_t*>(params.w) + n_begin * K;

  // The weight does not depend on the producer: load it before the PDL wait.
  vec_t wv[kRows][kUnroll];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      wv[r][u].load(w_tile + r * K, lane + u * kLanes);
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const auto x_tile = params.x + m_begin * params.stride_x;
  vec_t xv[M_TILE][kUnroll];
#pragma unroll
  for (uint32_t m = 0; m < M_TILE; ++m) {
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      xv[m][u].load(x_tile + min(m, params.num_tokens - m_begin - 1) * params.stride_x, lane + u * kLanes);
    }
  }

  const auto out = static_cast<Out*>(params.out);
  const auto store = [&](uint32_t o, float value) {
    if (m_begin + o / kRows < params.num_tokens)
      out[(m_begin + o / kRows) * N + n_begin + o % kRows] = cast<Out>(value);
  };
  if constexpr (!Trait::kCrossWarp) {
#pragma unroll
    for (uint32_t o = 0; o < kOutputs; ++o) {
      float acc = 0.0f;
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        dot_product_vec(xv[o / kRows][u], wv[o % kRows][u], acc);
      }
      const auto sum = warp::reduce_sum<kLanes>(acc);
      // Every lane holds the sum; the lanes of a group take turns storing.
      if (lane == o % kLanes) store(o, sum);
    }
    PDLTriggerSecondary<kUsePDL>();
  } else {
    constexpr uint32_t kGroupWarps = kLanes / kWarpThreads;
    __shared__ float s_acc[Trait::kGroups][kGroupWarps][kOutputs];
    const uint32_t group_warp = lane / kWarpThreads;
#pragma unroll
    for (uint32_t o = 0; o < kOutputs; ++o) {
      float acc = 0.0f;
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        dot_product_vec(xv[o / kRows][u], wv[o % kRows][u], acc);
      }
      s_acc[group][group_warp][o] = warp::reduce_sum(acc);
    }
    PDLTriggerSecondary<kUsePDL>();
    __syncthreads();

    // Lane o of a group sums the group's output o over its warps, in order.
    if (lane < kOutputs) {
      float acc[kGroupWarps];
#pragma unroll
      for (uint32_t i = 0; i < kGroupWarps; ++i) {
        acc[i] = s_acc[group][i][lane];
      }
#pragma unroll
      for (uint32_t i = 1; i < kGroupWarps; ++i) {
        acc[0] += acc[i];
      }
      store(lane, acc[0]);
    }
  }
}

namespace device::ptx {

// D += A * B on the tensor cores: m16n8k16, bf16 operands, fp32 accumulator.
__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

// Publishes the mbarrier init to the cluster; the relaxed cluster arrive after it needs no ordering of its own.
__device__ __forceinline__ void fence_mbarrier_init_release_cluster() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t out;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(addr), "r"(rank));
  return out;
}

__device__ __forceinline__ void st_async_b32(uint32_t dst, float value, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(dst), "f"(value),
               "r"(bar)
               : "memory");
}

}  // namespace device::ptx

namespace device::tiny_gemm {

template <uint32_t kBytes>
using RegVec = AlignedVector<uint32_t, kBytes / sizeof(uint32_t)>;

// Word `j` of a row of registers loaded as `kNum` vectors.
template <std::size_t N, std::size_t kNum>
__device__ __forceinline__ uint32_t word(const AlignedVector<uint32_t, N> (&v)[kNum], uint32_t j) {
  return v[j / N][j % N];
}

// sums[i] += x[token tile i] . w over one 64-element chunk. A lane holds the same 16 elements of the chunk
// (MMATrait::kGroup) for rows g and g + 8 of w and for row g of each token tile of x; every k-step reads the
// same positions of both, so the MMA sees one permutation of K for A and B.
template <typename Trait, uint32_t kMTiles>
__device__ __forceinline__ void mma_chunk(float (&sums)[kMTiles][4],
                                          const RegVec<Trait::kVecBytes> (&w)[2][Trait::kVecsPerRow],
                                          const RegVec<Trait::kVecBytes> (&x)[kMTiles][Trait::kVecsPerRow]) {
  // k-step s takes bf16 pairs 2 s and 2 s + 1.
#pragma unroll
  for (uint32_t s = 0; s < 4; ++s) {
    const uint32_t a[4] = {word(w[0], 2 * s), word(w[1], 2 * s), word(w[0], 2 * s + 1), word(w[1], 2 * s + 1)};
#pragma unroll
    for (uint32_t i = 0; i < kMTiles; ++i) {
      const uint32_t b[2] = {word(x[i], 2 * s), word(x[i], 2 * s + 1)};
      ptx::mma_bf16_m16n8k16(sums[i], a, b);
    }
  }
}

}  // namespace device::tiny_gemm

template <uint32_t N_, uint32_t K_, uint32_t kNumWarps_, uint32_t kClusterSize_>
struct MMATrait {
  static constexpr uint32_t N = N_;
  static constexpr uint32_t K = K_;
  static constexpr uint32_t kNumWarps = kNumWarps_;
  static constexpr uint32_t kClusterSize = kClusterSize_;
  static constexpr uint32_t kBlockSize = kNumWarps * device::kWarpThreads;
  // A lane quad covers a 64-element chunk of K, 16 elements per lane.
  static constexpr uint32_t kTileN = 16;
  static constexpr uint32_t kTileM = 8;
  static constexpr uint32_t kChunkK = 64;
  static constexpr uint32_t kNumTiles = N / kTileN;
  static constexpr uint32_t kNumChunks = K / kChunkK;
  static constexpr uint32_t kNumSplits = kNumWarps * kClusterSize;
  static constexpr uint32_t kMaxChunks = host::div_ceil(kNumChunks, kNumSplits);
  static constexpr bool kEvenSplit = kNumChunks % kNumSplits == 0;
  // A lane's 16 elements (32 bytes) of a chunk, of w and of x alike, are groups of kGroup consecutive elements
  // (one vector load), lane t's group at t * kGroup of every 4 * kGroup, so that each load instruction covers
  // whole 32-byte sectors.
  static constexpr uint32_t kVecBytes = std::min<uint32_t>(32, device::kMaxVecBytes);
  static constexpr uint32_t kVecsPerRow = 32 / kVecBytes;
  static constexpr uint32_t kGroup = kVecBytes / sizeof(bf16_t);

  // Two CTAs per SM keep clusters of 4 and 8 co-resident (one CTA per SM fits only 15 clusters of 8 on B200
  // and H200). CTAs above 8 warps are only scheduled with clusters of at most 2, which always fit one wave.
  static constexpr uint32_t kCTAsPerSM = kBlockSize <= 256 ? 2 : 1;
  // A wave holds a second CTA per SM only when the CTAs' weight slices are small: the SM's weight bytes are the
  // bound.
  static constexpr uint32_t kWaveCTAsPerSM = kTileN * K / kClusterSize * sizeof(bf16_t) <= 32 * 1024 ? kCTAsPerSM : 1;

  static_assert(N % kTileN == 0 && K % kChunkK == 0);
  static_assert(kNumSplits <= kNumChunks, "every warp needs at least one chunk");
  static_assert(kClusterSize >= 1 && kClusterSize <= 8, "portable cluster sizes only");
  static_assert(kNumWarps <= 8 || kClusterSize <= 2, "large CTAs need small clusters to stay co-resident");
};

template <typename Trait, uint32_t kMTiles, typename Out, bool kUsePDL>
__global__ __launch_bounds__(Trait::kBlockSize,
                             Trait::kCTAsPerSM) void tiny_mma_kernel(const __grid_constant__ TinyGEMMParams params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  using namespace device;
  using namespace device::tiny_gemm;
  constexpr uint32_t K = Trait::K;
  constexpr uint32_t kNumWarps = Trait::kNumWarps;
  constexpr uint32_t kClusterSize = Trait::kClusterSize;
  constexpr uint32_t kMaxChunks = Trait::kMaxChunks;
  constexpr uint32_t kNumTokens = kMTiles * Trait::kTileM;
  // A CTA's tile of outputs, kNumTokens x 16; each CTA of the cluster finishes a slice of it.
  constexpr uint32_t kNumOutputs = kNumTokens * Trait::kTileN;
  // Contiguous slices of kSlice outputs; with a cluster size that does not divide kNumOutputs the last is shorter.
  constexpr uint32_t kSlice = host::div_ceil(kNumOutputs, kClusterSize);

  // Partial sums in MMA fragment order: output o = (tile i, lane, r) at (i * 32 + lane) * 4 + r.
  alignas(16) __shared__ float s_partial[kNumWarps][kNumOutputs];
  __shared__ float s_inbox[kClusterSize][kClusterSize > 1 ? kSlice : 1];
  alignas(8) __shared__ uint64_t s_bar;

  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const uint32_t lane_id = threadIdx.x % kWarpThreads;
  const uint32_t g = lane_id / 4;  // MMA group: a row of w (expert) and a row of x (token)
  const uint32_t t = lane_id % 4;  // owns 16 elements of every 64-element chunk, see kGroup
  const uint32_t rank = blockIdx.x % kClusterSize;
  const uint32_t tile = blockIdx.x / kClusterSize;
  const uint32_t token_begin = blockIdx.y * kNumTokens;
  const uint32_t split = rank * kNumWarps + warp_id;
  const uint32_t chunk_begin = split * Trait::kNumChunks / Trait::kNumSplits;
  const uint32_t num_chunks = (split + 1) * Trait::kNumChunks / Trait::kNumSplits - chunk_begin;

  // The weight does not depend on the producer: load all of it before the wait.
  constexpr uint32_t kGroup = Trait::kGroup;
  constexpr auto offset = [](uint32_t e) { return e / kGroup * 4 * kGroup + e % kGroup; };
  const auto w_row =
      static_cast<const bf16_t*>(params.w) + (tile * Trait::kTileN + g) * K + chunk_begin * 64 + t * kGroup;
  RegVec<Trait::kVecBytes> w_reg[kMaxChunks][2][Trait::kVecsPerRow];
#  pragma unroll
  for (uint32_t c = 0; c < kMaxChunks; ++c) {
    if (Trait::kEvenSplit || c < num_chunks) {
#  pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
#  pragma unroll
        for (uint32_t v = 0; v < Trait::kVecsPerRow; ++v) {
          w_reg[c][h][v].load(w_row + h * 8 * K + c * 64 + offset(v * kGroup));
        }
      }
    }
  }

  if constexpr (kClusterSize > 1) {
    if (threadIdx.x == 0) {
      ptx::mbar_init(&s_bar, 1);
      ptx::fence_mbarrier_init_release_cluster();
      const uint32_t slice = std::min(kSlice, kNumOutputs - rank * kSlice);
      ptx::mbar_arrive_expect_tx(&s_bar, kClusterSize * slice * sizeof(float));
    }
    ptx::cluster_arrive_relaxed();
  }

  PDLWaitPrimary<kUsePDL>();

  const bf16_t* x_row[kMTiles];
#  pragma unroll
  for (uint32_t i = 0; i < kMTiles; ++i) {
    const auto m = std::min(token_begin + i * 8 + g, params.num_tokens - 1);
    x_row[i] = params.x + m * params.stride_x + chunk_begin * 64 + t * kGroup;
  }

  float acc[kMTiles][4];
#  pragma unroll
  for (uint32_t c = 0; c < kMaxChunks; ++c) {
    if (Trait::kEvenSplit || c < num_chunks) {
      RegVec<Trait::kVecBytes> x_reg[kMTiles][Trait::kVecsPerRow];
#  pragma unroll
      for (uint32_t i = 0; i < kMTiles; ++i) {
#  pragma unroll
        for (uint32_t v = 0; v < Trait::kVecsPerRow; ++v) {
          x_reg[i][v].load(x_row[i] + c * 64 + offset(v * kGroup));
        }
      }
      // The tensor cores truncate while accumulating: keep their sums to one chunk and add the chunks in fp32.
      float chunk_acc[kMTiles][4] = {};
      mma_chunk<Trait>(chunk_acc, w_reg[c], x_reg);
#  pragma unroll
      for (uint32_t i = 0; i < kMTiles; ++i) {
#  pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
          // Start from the first chunk, not from 0: one dependent FADD less.
          acc[i][r] = c == 0 ? chunk_acc[i][r] : acc[i][r] + chunk_acc[i][r];
        }
      }
    }
  }

  const auto out = static_cast<Out*>(params.out) + tile * Trait::kTileN;
  // acc[i] = {(row g, token 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1)} of token tile i.
  const auto store = [&](uint32_t o, float value) {
    const uint32_t lane = o / 4 % kWarpThreads;
    const uint32_t token = token_begin + o / 128 * 8 + lane % 4 * 2 + o % 2;
    const uint32_t row = lane / 4 + o % 4 / 2 * 8;
    if (token < params.num_tokens) out[token * Trait::N + row] = cast<Out>(value);
  };
  if constexpr (kNumWarps == 1 && kClusterSize == 1) {
    PDLTriggerSecondary<kUsePDL>();
#  pragma unroll
    for (uint32_t i = 0; i < kMTiles; ++i) {
#  pragma unroll
      for (uint32_t r = 0; r < 4; ++r) {
        store((i * kWarpThreads + lane_id) * 4 + r, acc[i][r]);
      }
    }
    return;
  }

#  pragma unroll
  for (uint32_t i = 0; i < kMTiles; ++i) {
    AlignedVector<float, 4> frag;
#  pragma unroll
    for (uint32_t r = 0; r < 4; ++r) {
      frag[r] = acc[i][r];
    }
    frag.store(s_partial[warp_id], i * kWarpThreads + lane_id);
  }
  __syncthreads();

  const auto cta_sum = [&](uint32_t o) {
    float sum = s_partial[0][o];
#  pragma unroll
    for (uint32_t w = 1; w < kNumWarps; ++w) {
      sum += s_partial[w][o];
    }
    return sum;
  };

  if constexpr (kClusterSize == 1) {
    PDLTriggerSecondary<kUsePDL>();
    for (uint32_t o = threadIdx.x; o < kNumOutputs; o += Trait::kBlockSize) {
      store(o, cta_sum(o));
    }
  } else {
    ptx::cluster_wait();  // the peers' mbarriers are initialized
    const uint32_t inbox = ptx::to_shared(&s_inbox[rank][0]);
    const uint32_t bar = ptx::to_shared(&s_bar);
    for (uint32_t o = threadIdx.x; o < kNumOutputs; o += Trait::kBlockSize) {
      const uint32_t dst = o / kSlice;
      const uint32_t byte_offset = (o % kSlice) * sizeof(float);
      ptx::st_async_b32(ptx::mapa(inbox + byte_offset, dst), cta_sum(o), ptx::mapa(bar, dst));
    }
    ptx::mbar_wait_parity(&s_bar, 0);
    PDLTriggerSecondary<kUsePDL>();
    const uint32_t slice = std::min(kSlice, kNumOutputs - rank * kSlice);
    for (uint32_t o = threadIdx.x; o < slice; o += Trait::kBlockSize) {
      float sum = s_inbox[0][o];
#  pragma unroll
      for (uint32_t r = 1; r < kClusterSize; ++r) {
        sum += s_inbox[r][o];
      }
      store(rank * kSlice + o, sum);
    }
  }
#endif
}

template <int N, int K, typename Out, int Warps, int Cluster>
struct MmaLaunch {
  using Trait = MMATrait<N, K, Warps, Cluster>;
  using Kernel = void (*)(TinyGEMMParams);

  template <size_t... I>
  static constexpr auto MakeTable(std::index_sequence<I...>) {
    return std::array<Kernel, sizeof...(I)>{tiny_mma_kernel<Trait, I + 1, Out, true>...};
  }
  static constexpr auto table = MakeTable(std::make_index_sequence<8>{});

  static int WaveRows(bool initialize) {
    static std::mutex mutex;
    static std::unordered_map<int, int> cache;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(device);
    if (it != cache.end()) return it->second;
    if (!initialize) return 0;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {Cluster, 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(Trait::kNumTiles * Cluster);
    config.blockDim = dim3(Trait::kBlockSize);
    config.attrs = &attr;
    config.numAttrs = 1;
    int clusters = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess || prop.major != 9 ||
        cudaOccupancyMaxActiveClusters(&clusters, table.back(), &config) != cudaSuccess)
      return 0;
    const int wave_ctas =
        std::min(clusters * Cluster, prop.multiProcessorCount * static_cast<int>(Trait::kWaveCTAsPerSM));
    return cache[device] = wave_ctas / (Trait::kNumTiles * Cluster);
  }

  static cudaError_t Run(cudaStream_t stream, TinyGEMMParams params) {
    const int wave_rows = WaveRows(false);
    if (wave_rows == 0) return cudaErrorNotSupported;
    const uint32_t tiles = host::div_ceil(params.num_tokens, 8);
    const uint32_t rows = std::max(host::div_ceil(tiles, 8), std::min(tiles, static_cast<uint32_t>(wave_rows)));
    const uint32_t m_tiles = host::div_ceil(tiles, rows);
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {Cluster, 1, 1};
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(Trait::kNumTiles * Cluster, host::div_ceil(tiles, m_tiles));
    config.blockDim = dim3(Trait::kBlockSize);
    config.stream = stream;
    config.attrs = attrs;
    config.numAttrs = 2;
    return cudaLaunchKernelEx(&config, table[m_tiles - 1], params);
  }
};

template <int N, int K, typename Out, int NTile, int MaxM, int Rows>
cudaError_t RunSimt(cudaStream_t stream, TinyGEMMParams params) {
  using Trait = SIMTTrait<N, K, NTile, MaxM, Rows>;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(Trait::kNumBlocks, host::div_ceil(params.num_tokens, MaxM));
  config.blockDim = dim3(Trait::kBlockSize);
  config.stream = stream;
  config.attrs = &attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, tiny_simt_kernel<Trait, MaxM, Out, true>, params);
}

template <typename Out>
cudaError_t Dispatch(cudaStream_t stream, int n, int k, TinyGEMMParams params) {
  // SIMT only for M=1 on long-K projections; wk switches to MMA above 16.
  if (n == 384 && k == 5120) {
    if (params.num_tokens == 1) {
      if (MmaLaunch<384, 5120, Out, 8, 5>::WaveRows(false) == 0) return cudaErrorNotSupported;
      return RunSimt<384, 5120, Out, 6, 1, 6>(stream, params);
    }
    // H20: seven token tiles favor six warps.
    if (params.num_tokens > 48 && params.num_tokens <= 56) {
      return MmaLaunch<384, 5120, Out, 6, 5>::Run(stream, params);
    }
    return MmaLaunch<384, 5120, Out, 8, 5>::Run(stream, params);
  }
  if (n == 128 && k == 5120) {
    if (params.num_tokens == 1) {
      if (MmaLaunch<128, 5120, Out, 5, 8>::WaveRows(false) == 0) return cudaErrorNotSupported;
      return RunSimt<128, 5120, Out, 2, 1, 2>(stream, params);
    }
    // Five-CTA clusters keep the larger draft batches in one wave on H20.
    if (params.num_tokens > 64) {
      return MmaLaunch<128, 5120, Out, 8, 5>::Run(stream, params);
    }
    return MmaLaunch<128, 5120, Out, 5, 8>::Run(stream, params);
  }
  if (n == 32 && k == 5120) {
    if (params.num_tokens == 1) {
      if (MmaLaunch<32, 5120, Out, 5, 8>::WaveRows(false) == 0) return cudaErrorNotSupported;
      return RunSimt<32, 5120, Out, 1, 1, 1>(stream, params);
    }
    return MmaLaunch<32, 5120, Out, 5, 8>::Run(stream, params);
  }
  if (n == 128 && k == 512) {
    if (params.num_tokens <= 16) {
      if (MmaLaunch<128, 512, Out, 1, 4>::WaveRows(false) == 0) return cudaErrorNotSupported;
      switch (params.num_tokens) {
        case 1:
          return RunSimt<128, 512, Out, 4, 1, 1>(stream, params);
        case 2:
          return RunSimt<128, 512, Out, 4, 2, 1>(stream, params);
        case 3:
          return RunSimt<128, 512, Out, 4, 3, 1>(stream, params);
        default:
          return RunSimt<128, 512, Out, 4, 4, 1>(stream, params);
      }
    }
    return MmaLaunch<128, 512, Out, 1, 4>::Run(stream, params);
  }
  return cudaErrorNotSupported;
}

template <typename Out>
bool InitShape(int n, int k) {
  if (n == 384 && k == 5120) {
    MmaLaunch<384, 5120, Out, 6, 5>::WaveRows(true);
    return MmaLaunch<384, 5120, Out, 8, 5>::WaveRows(true) > 0;
  }
  if (n == 128 && k == 5120) {
    MmaLaunch<128, 5120, Out, 8, 5>::WaveRows(true);
    return MmaLaunch<128, 5120, Out, 5, 8>::WaveRows(true) > 0;
  }
  if (n == 32 && k == 5120) return MmaLaunch<32, 5120, Out, 5, 8>::WaveRows(true) > 0;
  if (n == 128 && k == 512) return MmaLaunch<128, 512, Out, 1, 4>::WaveRows(true) > 0;
  return false;
}

}  // namespace

cudaError_t InitTinyBf16Gemm(int n, int k) {
  return InitShape<bf16_t>(n, k) && InitShape<float>(n, k) ? cudaSuccess : cudaErrorNotSupported;
}

cudaError_t InvokeTinyBf16Gemm(cudaStream_t stream, int m, int n, int k, const void* x, const void* weight,
                               void* output, bool fp32_output) {
  if (m <= 0 || m > GetTinyBf16GemmMaxM(n, k) || x == nullptr || weight == nullptr || output == nullptr ||
      reinterpret_cast<uintptr_t>(x) % 16 || reinterpret_cast<uintptr_t>(weight) % 16 ||
      reinterpret_cast<uintptr_t>(output) % (fp32_output ? sizeof(float) : sizeof(bf16_t))) {
    return cudaErrorNotSupported;
  }
  TinyGEMMParams params{static_cast<const bf16_t*>(x), weight, output, k, static_cast<uint32_t>(m)};
  return fp32_output ? Dispatch<float>(stream, n, k, params) : Dispatch<bf16_t>(stream, n, k, params);
}

}  // namespace llm_kernels::nvidia
