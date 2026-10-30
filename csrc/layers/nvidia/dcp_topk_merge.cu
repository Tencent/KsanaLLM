/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/nvidia/dcp_topk_merge.h"

#include <cfloat>

#include <fmt/format.h>

#include "device/nvidia/cuda_utils.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

__global__ void GatherTopKScoresKernel(const float* __restrict__ scores, const int32_t* __restrict__ raw_indices,
                                       float* __restrict__ out_scores, int64_t score_stride, int topk) {
  const int row = blockIdx.x;
  for (int k = threadIdx.x; k < topk; k += blockDim.x) {
    const int64_t slot = static_cast<int64_t>(row) * topk + k;
    const int32_t idx = raw_indices[slot];
    out_scores[slot] = (idx >= 0) ? scores[static_cast<int64_t>(row) * score_stride + idx] : -FLT_MAX;
  }
}

// One block per row. Loads this row's dcp_size*topk AllGathered (score, originating-rank-local-
// index) candidates into shared memory, converting each to (score, GLOBAL position) as it loads
// (position = local_idx * dcp_size + rank, using the candidate's own originating rank; -1/-FLT_MAX
// stays -1/-FLT_MAX). Pads with -FLT_MAX/-1 up to the next power of two so padding entries always
// sort last, sorts ascending by score with a standard XOR-based bitonic sort (position carried along
// as the sort's value), then writes the last `topk` entries (largest scores) in reverse as this
// row's merged global top-K.
__global__ void MergeDcpTopKKernel(const float* __restrict__ gathered_scores,
                                   const int32_t* __restrict__ gathered_raw_indices,
                                   int32_t* __restrict__ out_positions, int num_rows, int dcp_size, int topk,
                                   int n_pow2) {
  extern __shared__ unsigned char smem_raw[];
  float* s_score = reinterpret_cast<float*>(smem_raw);
  int32_t* s_pos = reinterpret_cast<int32_t*>(smem_raw + static_cast<size_t>(n_pow2) * sizeof(float));

  const int row = blockIdx.x;
  const int n = dcp_size * topk;

  for (int idx = threadIdx.x; idx < n_pow2; idx += blockDim.x) {
    if (idx < n) {
      const int rank = idx / topk;
      const int k = idx % topk;
      const int64_t gidx = (static_cast<int64_t>(rank) * num_rows + row) * topk + k;
      const int32_t local_idx = gathered_raw_indices[gidx];
      if (local_idx >= 0) {
        s_score[idx] = gathered_scores[gidx];
        s_pos[idx] = local_idx * dcp_size + rank;
      } else {
        s_score[idx] = -FLT_MAX;
        s_pos[idx] = -1;
      }
    } else {
      s_score[idx] = -FLT_MAX;
      s_pos[idx] = -1;
    }
  }
  __syncthreads();

  // Standard ascending bitonic sort by score (key), carrying position (value) along.
  for (int size = 2; size <= n_pow2; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = threadIdx.x; i < n_pow2; i += blockDim.x) {
        const int ixj = i ^ stride;
        if (ixj > i) {
          const bool ascending_subblock = ((i & size) == 0);
          const bool should_swap = ascending_subblock ? (s_score[i] > s_score[ixj]) : (s_score[i] < s_score[ixj]);
          if (should_swap) {
            const float tmp_s = s_score[i];
            s_score[i] = s_score[ixj];
            s_score[ixj] = tmp_s;
            const int32_t tmp_p = s_pos[i];
            s_pos[i] = s_pos[ixj];
            s_pos[ixj] = tmp_p;
          }
        }
      }
      __syncthreads();
    }
  }

  // s_score/s_pos are now fully ascending; the largest-score entries -- this row's merged top-K --
  // are the last `topk` slots, read out in reverse (largest first).
  for (int k = threadIdx.x; k < topk; k += blockDim.x) {
    out_positions[static_cast<int64_t>(row) * topk + k] = s_pos[n_pow2 - 1 - k];
  }
}

__global__ void FilterDcpTopKKernel(const int32_t* __restrict__ global_positions,
                                    const int32_t* __restrict__ block_table, int32_t* __restrict__ out_local_indices,
                                    int32_t* __restrict__ out_topk_length, int64_t block_table_stride, int topk,
                                    int dcp_size, int dcp_rank, int page_bits,
                                    const int32_t* __restrict__ batch_indices) {
  extern __shared__ int s_count[];
  if (threadIdx.x == 0) {
    s_count[0] = 0;
  }
  __syncthreads();

  const int row = blockIdx.x;
  const int32_t mask = (1 << page_bits) - 1;
  const int table_row = (batch_indices != nullptr) ? batch_indices[row] : row;
  const int32_t* row_block_table = block_table + static_cast<int64_t>(table_row) * block_table_stride;

  for (int k = threadIdx.x; k < topk; k += blockDim.x) {
    const int32_t global_pos = global_positions[static_cast<int64_t>(row) * topk + k];
    if (global_pos >= 0 && global_pos % dcp_size == dcp_rank) {
      const int32_t local_idx = global_pos / dcp_size;
      const int32_t block_id = row_block_table[local_idx >> page_bits];
      const int32_t physical_slot = (block_id << page_bits) | (local_idx & mask);
      const int pos = atomicAdd(&s_count[0], 1);
      out_local_indices[static_cast<int64_t>(row) * topk + pos] = physical_slot;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    out_topk_length[row] = s_count[0];
  }
}

int NextPowerOfTwo(int n) {
  int p = 1;
  while (p < n) {
    p <<= 1;
  }
  return p;
}

}  // namespace

void InvokeGatherTopKScores(const float* scores, const int32_t* raw_indices, float* out_scores, int64_t score_stride,
                            int num_rows, int topk, cudaStream_t stream) {
  if (num_rows <= 0 || topk <= 0) {
    return;
  }
  const int block = topk < 256 ? topk : 256;
  GatherTopKScoresKernel<<<num_rows, block, 0, stream>>>(scores, raw_indices, out_scores, score_stride, topk);
  CUDA_CHECK_LAST_ERROR(cudaGetLastError());
}

void InvokeMergeDcpTopKCandidates(const float* gathered_scores, const int32_t* gathered_raw_indices,
                                  int32_t* out_global_positions, int num_rows, int dcp_size, int topk,
                                  cudaStream_t stream) {
  if (num_rows <= 0 || topk <= 0 || dcp_size <= 1) {
    return;
  }
  const int n = dcp_size * topk;
  const int n_pow2 = NextPowerOfTwo(n);
  constexpr int kMaxCandidates = 8192;
  KLLM_CHECK_WITH_INFO(n_pow2 <= kMaxCandidates,
                       fmt::format("DCP indexer top-K merge: dcp_size({}) * index_topk({}) padded to {} exceeds the "
                                   "supported candidate cap {} (shared-memory bitonic sort)",
                                   dcp_size, topk, n_pow2, kMaxCandidates));

  const size_t smem_bytes = static_cast<size_t>(n_pow2) * (sizeof(float) + sizeof(int32_t));
  if (smem_bytes > 48 * 1024) {
    static bool attribute_set = false;
    if (!attribute_set) {
      CUDA_CHECK_LAST_ERROR(
          cudaFuncSetAttribute(MergeDcpTopKKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
      attribute_set = true;
    }
  }

  const int block = n_pow2 < 256 ? n_pow2 : 256;
  MergeDcpTopKKernel<<<num_rows, block, smem_bytes, stream>>>(gathered_scores, gathered_raw_indices,
                                                              out_global_positions, num_rows, dcp_size, topk, n_pow2);
  CUDA_CHECK_LAST_ERROR(cudaGetLastError());
}

void InvokeFilterDcpTopKToLocalSlots(const int32_t* global_positions, const int32_t* block_table,
                                     int32_t* out_local_indices, int32_t* out_topk_length, int64_t block_table_stride,
                                     int num_rows, int topk, int dcp_size, int dcp_rank, int page_bits,
                                     cudaStream_t stream, const int32_t* batch_indices) {
  if (num_rows <= 0 || topk <= 0) {
    return;
  }
  const int block = topk < 256 ? topk : 256;
  FilterDcpTopKKernel<<<num_rows, block, sizeof(int), stream>>>(global_positions, block_table, out_local_indices,
                                                                out_topk_length, block_table_stride, topk, dcp_size,
                                                                dcp_rank, page_bits, batch_indices);
  CUDA_CHECK_LAST_ERROR(cudaGetLastError());
}

}  // namespace ksana_llm
