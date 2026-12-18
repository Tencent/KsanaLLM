/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

/*
 * Adapted from
 * https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh
 *
 * Copyright 2023-2024 SGLang Team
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

// Ksana-local port of sglang's topk_v2.cuh.
//
// Modifications vs. the original:
//   * Replaced sgl_kernel / TVM / dlpack includes with repo-relative compat headers.
//   * Replaced `namespace sglang {}` with `namespace llm_kernels::nvidia::topk {}`.
//   * PDL helpers come from sgl_kernel/pdl_compat.cuh (no `device::` namespace).
//   * TopKPagedParams is renamed TopKLaunchParams and extended with batch_indices /
//     extend_len: Ksana's prefill expands one request into many query-token rows
//     that share a page-table row, so work rows map onto batch rows.
//   * The TVM-FFI host layer (TopKKernel::plan/transform_paged) is replaced by the
//     plain-CUDA launch_topk_v2() below; its dispatch mirrors transform_paged.
//   * The cluster-16 path (SGL_TOPK_V2_MAX_C16_OCC1) and the B200 candidate table
//     are dropped: SM90a-only build, and non-portable cluster widths need a device
//     probe Ksana does not perform.
//   * The ragged/packed kernels (ROCm DSA layouts) are not ported; Ksana has no
//     callers for them.

#pragma once

#include <cooperative_groups.h>

#include "sgl_kernel/deepseek_v4/topk_impl.cuh"

#include "csrc/kernels/nvidia/others/sglang/main/topk/topk_wrapper.h"
#include "csrc/utils/nvidia/assert.h"
#include "csrc/utils/nvidia/cuda_utils.h"

#include <cassert>
#include <climits>
#include <cstdint>

namespace llm_kernels::nvidia::topk {

namespace impl = device::topk;
using impl::TopKProblem;

enum class TopKMode {
  INDICES,      ///< raw selected indices into `out`; `page_table` unused
  PAGE_TABLE,   ///< page-table-transformed indices into `out`
  DUAL_OUTPUT,  ///< page-table-transformed indices into `out` and raw indices into `raw_indices`
};

using Register2 = impl::TopKRegister<2>;  // <= 8192, register-resident, 1 read
using Register4 = impl::TopKRegister<4>;  // <= 16384, register-resident, 1 read
using Streaming = impl::TopKStreaming;

constexpr uint32_t kBlockSize = impl::TopKConfig::kBlockSize;
constexpr uint32_t kOccupancy = impl::TopKConfig::kOccupancy;
constexpr uint32_t kReg2MaxSeqLen = Register2::kMaxSeqLen;  // 8192
constexpr uint32_t kReg4MaxSeqLen = Register4::kMaxSeqLen;  // 16384

#define TOPK_KERNEL __global__ __launch_bounds__(kBlockSize, kOccupancy)

/// Metadata tensor rows (each 8 B / 2 int32). Row 0 is the global plan result;
/// rows 1..N are the (batch_id, seq_len) of items routed to the cluster pool.
struct alignas(8) GlobalMetadata {
  uint32_t cluster_threshold;
  uint32_t num_cluster_items;  // N = number of items routed to the cluster pool
};
struct alignas(8) PlanItem {
  uint32_t batch_id;
  uint32_t seq_len;
};
static_assert(sizeof(GlobalMetadata) == 2 * sizeof(int32_t) && sizeof(PlanItem) == sizeof(GlobalMetadata));

// Layout name kept for topk_wrapper.cu (declared in topk_wrapper.h as `Metadata`).
using Metadata = PlanItem;

struct PageTransform {
  const int32_t* __restrict__ page_table;
  uint32_t page_bits;
  int32_t* __restrict__ raw_out;  // the row's raw output, written in DUAL_OUTPUT only

  SGL_DEVICE int32_t page_to_indices(uint32_t i) const {
    const uint32_t mask = (1u << page_bits) - 1u;
    return (page_table[i >> page_bits] << page_bits) | (i & mask);
  }
};

struct TopKLaunchParams {
  const float* __restrict__ scores;
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ page_table;
  int32_t* __restrict__ page_indices;
  int32_t* __restrict__ raw_indices;          // DUAL_OUTPUT only, nullptr otherwise
  const PlanItem* __restrict__ metadata;      // [0]=GlobalMetadata, [1+i]=PlanItem
  const int32_t* __restrict__ batch_indices;  // [num_works] work_id -> batch_id for page_table; nullptr => decode
  int64_t score_stride;
  int64_t page_table_stride;
  uint32_t topk;
  uint32_t page_bits;
  uint32_t cluster_floor;  // seq_len > this routes to the cluster path (batch-aware, host-set)
  uint32_t batch_size;
  uint32_t
      extend_len;  // decode: tokens per batch (work_id / extend_len => batch_id); ignored if batch_indices != nullptr

  SGL_DEVICE const GlobalMetadata& global() const { return *reinterpret_cast<const GlobalMetadata*>(metadata); }
  SGL_DEVICE uint32_t cluster_threshold() const { return global().cluster_threshold; }
  SGL_DEVICE const PlanItem& item(uint32_t i) const { return metadata[1 + i]; }
  SGL_DEVICE int32_t* get_output_ptr(uint32_t work_id) const {
    return page_indices + work_id * static_cast<int64_t>(topk);
  }
  // work_id -> batch_id: batch_indices lookup (prefill) or work_id/extend_len (decode).
  SGL_DEVICE uint32_t get_batch_id(uint32_t work_id) const {
    if (batch_indices != nullptr) {
      return static_cast<uint32_t>(batch_indices[work_id]);
    }
    return (extend_len > 0) ? (work_id / extend_len) : work_id;
  }
  SGL_DEVICE PageTransform get_transform(uint32_t work_id) const {
    const auto bid = get_batch_id(work_id);
    return {
        page_table == nullptr ? nullptr : page_table + bid * page_table_stride,
        page_bits,
        raw_indices == nullptr ? nullptr : raw_indices + work_id * static_cast<int64_t>(topk),
    };
  }
  SGL_DEVICE TopKProblem problem(uint32_t work_id, uint32_t seq_len) const {
    return TopKProblem{
        .in = scores + work_id * score_stride,
        .out = get_output_ptr(work_id),
        .topk = topk,
        .seq_len = seq_len,
    };
  }
  SGL_DEVICE TopKProblem problem(uint32_t work_id) const {
    return this->problem(work_id, static_cast<uint32_t>(seq_lens[work_id]));
  }
};

template <typename F>
SGL_DEVICE void for_each_item(uint32_t topk, const F& f) {
  static_assert(kMaxTopK % kBlockSize == 0);
  constexpr uint32_t kNumElems = kMaxTopK / kBlockSize;
#pragma unroll
  for (uint32_t i = 0; i < kNumElems; ++i) {
    if (const auto tx = i * kBlockSize + threadIdx.x; tx < topk) {
      __builtin_assume(tx < kMaxTopK);
      f(tx, i);
    }
  }
}

template <bool kPDL, TopKMode kMode>
SGL_DEVICE void trivial_transform(const TopKProblem& problem, const PageTransform& transform) {
  PDLWaitPrimary<kPDL>();
  PDLTriggerSecondary<kPDL>();
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t) {
    if constexpr (kMode == TopKMode::INDICES) {
      problem.out[tx] = tx < problem.seq_len ? static_cast<int32_t>(tx) : -1;
    } else {
      problem.out[tx] = tx < problem.seq_len ? transform.page_to_indices(tx) : -1;
      if constexpr (kMode == TopKMode::DUAL_OUTPUT) {
        transform.raw_out[tx] = tx < problem.seq_len ? static_cast<int32_t>(tx) : -1;
      }
    }
  });
}

template <TopKMode kMode>
SGL_DEVICE void paged_transform(const TopKProblem& problem, int32_t* out, const PageTransform& transform) {
  static_assert(kMode != TopKMode::INDICES, "paged_transform requires page-table output");
  static_assert(kMaxTopK % kBlockSize == 0);
  constexpr uint32_t kNumElems = kMaxTopK / kBlockSize;
  int32_t indices[kNumElems];
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t i) {
    // load into register at once
    indices[i] = problem.out[tx];
  });
  for_each_item(problem.topk, [&](uint32_t tx, uint32_t i) {
    // safe write to output
    out[tx] = indices[i] >= 0 ? transform.page_to_indices(indices[i]) : -1;
    if constexpr (kMode == TopKMode::DUAL_OUTPUT) transform.raw_out[tx] = indices[i];
  });
}

/**
 * \brief Main kernel for the short items and epilogue of long items.
 * \tparam kPDL whether to use PDL to synchronize with the cluster kernel (if any)
 * \tparam kLevel:
 * - Level 0: max_seq_len <= 8192           -> trivial + register<2>
 * - Level 1: max_seq_len <= 16384          -> trivial + register<4>
 * - Level 2: max_seq_len <= cluster_floor  -> trivial + register<4> + streaming
 * - Level 3: max_seq_len > cluster_floor   -> + epilogue process of cluster path
 */
template <bool kPDL, int kLevel, TopKMode kMode>
TOPK_KERNEL void topk_main_kernel(const __grid_constant__ TopKLaunchParams params) {
  ::device::topk::enable_smem_spilling();
  constexpr bool kNeedStaging = kMode != TopKMode::INDICES;
  constexpr bool kHandleCluster = (kLevel == 3);
  // Only the cluster path consumes the cluster kernel's output, so only it waits
  // on that kernel (kPDLFinal). Every other path waits at most on the indexer
  // (kPDLEarly) and must not be held on an SM slot until the long-running
  // persistent pool retires -- that would serialize the short items behind it.
  constexpr bool kPDLEarly = kPDL && !kHandleCluster;
  constexpr bool kPDLFinal = kPDL && kHandleCluster;
  __shared__ impl::MaxSmem<Register2::Smem, Register4::Smem, Streaming::Smem> smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];

  const auto bx = blockIdx.x;
  auto problem = params.problem(bx);
  if (problem.seq_len <= problem.topk) {
    return trivial_transform<kPDLEarly, kMode>(problem, params.get_transform(bx));
  }
  if constexpr (kNeedStaging) {
    problem.out = s_topk_indices;  // write into stage buffer in smem first
  }

  // non-trivial path: dispatch based on level and seq_len
  if constexpr (kLevel == 0) {
    __builtin_assume(problem.seq_len <= kReg2MaxSeqLen);
    Register2::forward<kPDL>(problem, &smem);
  } else if constexpr (kLevel == 1) {
    __builtin_assume(problem.seq_len <= kReg4MaxSeqLen);
    Register4::forward<kPDL>(problem, &smem);  // max_seq_len <= 16384 guarantees seq <= 16384
  } else {
    const auto cluster_threshold = kHandleCluster ? params.cluster_threshold() : UINT_MAX;
    static_assert(kLevel == 2 || kLevel == 3, "we only support level = 0,1,2,3 now");
    if (problem.seq_len <= kReg4MaxSeqLen) {
      Register4::forward<kPDLEarly>(problem, &smem);
    } else if (problem.seq_len <= cluster_threshold) {
      Streaming::forward<kPDLEarly>(problem, &smem);
    } else {
      // Cluster path: the pool already selected into our output row; the only
      // work left is the epilogue, so this is the one path that waits for it.
      if constexpr (kNeedStaging) {
        PDLWaitPrimary<kPDLFinal>();
        problem.out = params.get_output_ptr(bx);  // in-place transform
        PDLTriggerSecondary<kPDL>();
        return paged_transform<kMode>(problem, problem.out, params.get_transform(bx));
      } else {
        return PDLTriggerSecondary<kPDL>();
      }
    }
  }

  PDLTriggerSecondary<kPDL>();
  if constexpr (kNeedStaging) {
    __syncthreads();
    paged_transform<kMode>(problem, params.get_output_ptr(bx), params.get_transform(bx));
  }
}

#if SUPPORT_CLUSTER

// Upstream tunes this per arch via SGL_TOPK_V2_MAX_C8_OCC2 (33 on B200, 30 on
// H200); Ksana builds SM90a only, where 15 clusters * occupancy 2 = 30.
constexpr uint32_t kNumPersistentClusters = 15 * kOccupancy;
constexpr uint32_t kClusterMaxBatch = 512;
#  define CLUSTER_TOPK_KERNEL TOPK_KERNEL __cluster_dims__(1, kClusterSize, 1)

/**
 * \brief Persistent cluster kernel for the items the plan routed to the pool;
 * topk_main_kernel handles the rest.
 */
template <bool kPDL, uint32_t kClusterSize>
CLUSTER_TOPK_KERNEL void topk_persistent_cluster_kernel(const __grid_constant__ TopKLaunchParams params) {
  ::device::topk::enable_smem_spilling();
  using ClusterN = impl::TopKCluster<kClusterSize>;
  __shared__ impl::MaxSmem<typename ClusterN::Smem> smem;
  const auto bx = blockIdx.x;
  const auto num_cluster_items = params.global().num_cluster_items;
  PDLWaitPrimary<kPDL>();
  if (bx >= params.batch_size) return;
  PDLTriggerSecondary<kPDL>();
  auto idx = static_cast<int32_t>(num_cluster_items - 1 - bx);
#  pragma unroll 1
  while (idx >= 0) {
    const auto it = params.item(idx);
    const auto problem = params.problem(it.batch_id, it.seq_len);
    ClusterN::template forward<false>(problem, &smem);
    idx -= kNumPersistentClusters;
    if (idx >= 0) __syncthreads();
  }
}

template <bool kPDL, TopKMode kMode, uint32_t kClusterSize, uint32_t kOccupancy>
CLUSTER_TOPK_KERNEL void topk_small_batch_cluster_kernel(const __grid_constant__ TopKLaunchParams params) {
  ::device::topk::enable_smem_spilling();
  constexpr bool kNeedStaging = kMode != TopKMode::INDICES;
  const auto bx = blockIdx.x;
  const auto by = blockIdx.y;
  auto problem = params.problem(bx);
  __shared__ int32_t s_topk_indices[kMaxTopK];
  using ClusterN = impl::TopKCluster<kClusterSize>;
  __shared__ impl::MaxSmem<Register4::Smem, Streaming::Smem, typename ClusterN::Smem> smem;

  // randomly elect one worker rank to avoid workload imbalance
  const auto worker_rank = bx % kClusterSize;
  if (problem.seq_len <= problem.topk) {
    if (by != worker_rank) return;
    return trivial_transform<kPDL, kMode>(problem, params.get_transform(bx));
  }

  if constexpr (kNeedStaging) {
    problem.out = s_topk_indices;  // write into stage buffer in smem first
  }
  // for small batch, we will fuse in the cluster case
  if (problem.seq_len <= kReg4MaxSeqLen) {
    if (by != worker_rank) return;
    Register4::forward<kPDL>(problem, &smem);
  } else if (problem.seq_len <= params.cluster_floor) {
    if (by != worker_rank) return;
    Streaming::forward<kPDL>(problem, &smem);
  } else {
    auto cluster = cooperative_groups::this_cluster();
    if constexpr (kNeedStaging) {
      problem.out = cluster.map_shared_rank(s_topk_indices, 0);
    }
    ClusterN::forward<kPDL>(problem, &smem);
    if constexpr (kNeedStaging) {
      PDLTriggerSecondary<kPDL>();
      cluster.sync();
      if (by != 0) return;
      problem.out = s_topk_indices;
      return paged_transform<kMode>(problem, params.get_output_ptr(bx), params.get_transform(bx));
    } else {
      return PDLTriggerSecondary<kPDL>();
    }
  }

  PDLTriggerSecondary<kPDL>();
  if constexpr (kNeedStaging) {
    __syncthreads();
    paged_transform<kMode>(problem, params.get_output_ptr(bx), params.get_transform(bx));
  }
}

// --- Plan: choose cluster_threshold from the seq_len distribution -----------
__global__ __launch_bounds__(kBlockSize, 1) void topk_plan_cluster(
    const uint32_t* __restrict__ seq_lens,
    PlanItem* __restrict__ metadata,  // [0]=GlobalMetadata, [1+i]=PlanItem
    const uint32_t batch_size, const int32_t static_cluster_threshold) {
  // Candidate (threshold T_j, cap_j) pairs, T strictly increasing. The plan lowers
  // cluster_threshold to T_j while #(items with seq_len > T_j) <= cap_j, so cap_j
  // bounds how many long items go to the persistent pool. The pool runs N items in
  // ceil(N / kNumPersistentClusters) waves; the longer the seq the more waves pay
  // off (streaming a single block over a long item is very slow), so cap_j is the
  // measured cluster-vs-streaming crossover (B200, occ2) and GROWS with T -- a flat
  // cap = pool size only fits the shortest (~98K, one-wave) bucket. (Plan is tunable.)
  struct Pair {
    uint32_t threshold;
    uint32_t max_batch_size;
  };
  constexpr Pair kCandidates[] = {
      {65536, 30},    // (65536,98304]
      {98304, 45},    // (98304,131072]
      {131072, 60},   // (131072,196608]
      {196608, 80},   // (196608,262144]
      {262144, 112},  // (262144,393216]
      {393216, 128},  // (393216,inf): longest -- worth many pool waves; this
                      // threshold lets overloaded ~280-393K batches still stream
  };
  constexpr uint32_t kNumCandidates = sizeof(kCandidates) / sizeof(kCandidates[0]);

  __shared__ uint32_t s_counts[kNumCandidates];
  __shared__ uint32_t s_threshold;
  __shared__ uint32_t s_count;

  const auto tx = threadIdx.x;
  if (tx < kNumCandidates) s_counts[tx] = 0;
  if (tx == 0) s_count = 0;
  __syncthreads();

  if (static_cluster_threshold >= 0) {
    if (tx == 0) s_threshold = static_cluster_threshold;
  } else {
    for (uint32_t i = tx; i < batch_size; i += kBlockSize) {
      const uint32_t seq_len = seq_lens[i];
      uint32_t count = 0;
#  pragma unroll
      for (uint32_t j = 0; j < kNumCandidates; ++j) {
        count += (seq_len > kCandidates[j].threshold ? 1 : 0);
      }
      if (count > 0) atomicAdd(&s_counts[count - 1], 1);
    }
    __syncthreads();
    if (tx == 0) {
      uint32_t accum = 0;
      uint32_t chosen = kCandidates[kNumCandidates - 1].threshold;
#  pragma unroll
      for (uint32_t i = 0; i < kNumCandidates; ++i) {
        const auto j = kNumCandidates - 1 - i;
        accum += s_counts[j];  // # items with seq_len > kCandidates[j].threshold
        if (accum > kCandidates[j].max_batch_size) break;
        chosen = kCandidates[j].threshold;
      }
      s_threshold = chosen;
    }
  }
  __syncthreads();

  constexpr uint32_t kClusterFloor = 32768;  // a very loose lower bound on threshold
  const auto cluster_threshold = max(s_threshold, kClusterFloor);

  // Compact items with seq_len > threshold into metadata[1..N]: their batch ids
  // are the work list the persistent cluster pool fetches.
  for (uint32_t i = tx; i < batch_size; i += kBlockSize) {
    const uint32_t seq_len = seq_lens[i];
    assert(static_cast<int32_t>(seq_len) >= 0 && "negative seq_len detected");
    if (seq_len > cluster_threshold) {
      const auto pos = atomicAdd(&s_count, 1);
      metadata[1 + pos] = {i, seq_len};
    }
  }
  __syncthreads();
  if (tx == 0) {
    auto* g = reinterpret_cast<GlobalMetadata*>(metadata);
    *g = {.cluster_threshold = cluster_threshold, .num_cluster_items = s_count};
  }
}

#endif  // SUPPORT_CLUSTER

// ---------------------------------------------------------------------------
// Host launcher.
//
// Layout notes:
//   - `metadata` must have room for (batch_size + 1) PlanItem entries (i.e.
//     (batch_size + 1) * 2 int32_t). Row 0 is written by topk_plan_cluster as
//     GlobalMetadata; rows 1..N are the compacted long-item work list.
//   - `page_size` must be a power of two.
//   - `topk` must be in (0, kMaxTopK].
//   - `score_stride` must be a multiple of 4 (16 B vectorized load).
//   - `raw_indices` is optional; pass nullptr to skip the raw-index output.
//   - `batch_indices` is optional; pass nullptr to fall back to
//     `work_id / extend_len` (decode). When non-null it maps each work row
//     directly to its batch (prefill).
//   - `static_cluster_threshold`: -1 = auto-select.
// ---------------------------------------------------------------------------
template <TopKMode kMode>
inline void launch_topk_v2_dispatch(const TopKLaunchParams& params, const uint32_t* seq_lens, PlanItem* metadata,
                                    uint32_t batch_size, uint32_t max_seq_len, int32_t static_cluster_threshold,
                                    bool use_cluster, cudaStream_t stream) {
  constexpr bool kUsePDL = true;

#if SUPPORT_CLUSTER
  if (use_cluster) {
    if (batch_size <= kNumPersistentClusters) {
      constexpr uint32_t kClusterSize = 8;
      LAUNCH_KERNEL_WITH_PDL((topk_small_batch_cluster_kernel<kUsePDL, kMode, kClusterSize, 2>),
                             dim3(batch_size, kClusterSize), kBlockSize, 0, stream, params);
      return;
    }
    constexpr uint32_t kClusterSize = 8;
    const uint32_t num_clusters = batch_size < kNumPersistentClusters ? batch_size : kNumPersistentClusters;
    // topk_plan_cluster writes cluster_threshold + compacts the long items.
    topk_plan_cluster<<<1, kBlockSize, 0, stream>>>(seq_lens, metadata, batch_size, static_cluster_threshold);
    LAUNCH_KERNEL_WITH_PDL((topk_persistent_cluster_kernel<kUsePDL, kClusterSize>), dim3(num_clusters, kClusterSize),
                           kBlockSize, 0, stream, params);
    LAUNCH_KERNEL_WITH_PDL((topk_main_kernel<kUsePDL, /*kLevel=*/3, kMode>), batch_size, kBlockSize, 0, stream, params);
    return;
  }
#endif
  if (max_seq_len <= kReg2MaxSeqLen) {
    LAUNCH_KERNEL_WITH_PDL((topk_main_kernel<kUsePDL, /*kLevel=*/0, kMode>), batch_size, kBlockSize, 0, stream, params);
    return;
  }
  if (max_seq_len <= kReg4MaxSeqLen) {
    LAUNCH_KERNEL_WITH_PDL((topk_main_kernel<kUsePDL, /*kLevel=*/1, kMode>), batch_size, kBlockSize, 0, stream, params);
    return;
  }
  LAUNCH_KERNEL_WITH_PDL((topk_main_kernel<kUsePDL, /*kLevel=*/2, kMode>), batch_size, kBlockSize, 0, stream, params);
}

inline void launch_topk_v2(const uint32_t* seq_lens, const float* scores, const int32_t* page_table,
                           int32_t* page_indices, int32_t* raw_indices, int64_t score_stride, int64_t page_table_stride,
                           PlanItem* metadata, uint32_t batch_size, uint32_t topk, uint32_t page_size,
                           uint32_t max_seq_len, int32_t static_cluster_threshold, const int32_t* batch_indices,
                           uint32_t extend_len, cudaStream_t stream) {
  // sanity checks.
  // is_pow2 is a manual replacement for std::has_single_bit (C++20); ctz_u32 replaces std::countr_zero.
  const auto is_pow2 = [](uint32_t v) -> bool { return v != 0 && (v & (v - 1)) == 0; };
  const auto ctz_u32 = [](uint32_t v) -> uint32_t {
    // page_size is guaranteed pow-of-2 non-zero above; __builtin_ctz is well-defined.
    return static_cast<uint32_t>(__builtin_ctz(v));
  };
  KLLM_KERNEL_CHECK_WITH_INFO(is_pow2(page_size), "launch_topk_v2: page_size (%u) must be a power of 2", page_size);
  KLLM_KERNEL_CHECK_WITH_INFO(score_stride % 4 == 0,
                              "launch_topk_v2: score_stride (%lld) must be a multiple of 4 (16 B vectorized loads)",
                              static_cast<long long>(score_stride));
  KLLM_KERNEL_CHECK_WITH_INFO(topk > 0 && topk <= kMaxTopK, "launch_topk_v2: topk (%u) must be in (0, %u]", topk,
                              kMaxTopK);

  const auto page_bits = ctz_u32(page_size);

  // NOTE: 15 is exactly 0.5 wave which saturates all cluster-8 SMs on Hopper.
  const auto get_static_cluster_floor = [](uint32_t batch_size) -> uint32_t {
    return batch_size <= 15 ? 32768 : 65536;
  };

  const TopKLaunchParams params = {
      .scores = scores,
      .seq_lens = reinterpret_cast<const int32_t*>(seq_lens),
      .page_table = page_table,
      .page_indices = page_indices,
      .raw_indices = raw_indices,
      .metadata = metadata,
      .batch_indices = batch_indices,
      .score_stride = score_stride,
      .page_table_stride = page_table_stride,
      .topk = topk,
      .page_bits = page_bits,
      .cluster_floor = get_static_cluster_floor(batch_size),
      .batch_size = batch_size,
      .extend_len = extend_len,
  };

  // Detect cluster support at runtime on top of the build-time SUPPORT_CLUSTER:
  // non-cluster builds (and non-cluster GPUs) fall through to the streaming path.
#if SUPPORT_CLUSTER
  static const bool has_cluster = (llm_kernels::utils::GetSMVersion() >= 90);
  const bool use_cluster = has_cluster && (max_seq_len > params.cluster_floor) && (batch_size <= kClusterMaxBatch);
#else
  constexpr bool use_cluster = false;
#endif

  // Dispatch on the page-table contract: absent page_table means "no transform"
  // (raw indices out), matching upstream's TopKMode selection.
  if (raw_indices != nullptr) {
    return launch_topk_v2_dispatch<TopKMode::DUAL_OUTPUT>(params, seq_lens, metadata, batch_size, max_seq_len,
                                                          static_cluster_threshold, use_cluster, stream);
  }
  if (page_table != nullptr) {
    return launch_topk_v2_dispatch<TopKMode::PAGE_TABLE>(params, seq_lens, metadata, batch_size, max_seq_len,
                                                         static_cluster_threshold, use_cluster, stream);
  }
  return launch_topk_v2_dispatch<TopKMode::INDICES>(params, seq_lens, metadata, batch_size, max_seq_len,
                                                    static_cluster_threshold, use_cluster, stream);
}

}  // namespace llm_kernels::nvidia::topk
