/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "csrc/kernels/nvidia/dsv4_sparse_idx/dsv4_sparse_idx.h"

#include <cooperative_groups.h>

namespace llm_kernels {
namespace nvidia {

namespace {

// One warp per token row: cooperatively scan the row, build a compaction map
// in registers via ballot, then write the compacted prefix back in place.
// Row layout in: right-aligned window with -1 gaps (head) and -1 padding
// (missing tokens). Both kinds of -1 must drop; remaining entries keep their
// relative (chronological) order.
__global__ void ConvertSwaIndicesKernel(int32_t* __restrict__ indices, const int token_num, const int width,
                                        int32_t* __restrict__ lengths) {
  namespace cg = cooperative_groups;
  const int row = blockIdx.x;
  if (row >= token_num) return;
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(cg::this_thread_block());
  const int tid = static_cast<int>(threadIdx.x);

  int32_t* row_ptr = indices + static_cast<size_t>(row) * width;

  // Vote validity per 32-wide chunk; compact valid entries to the row head
  // while preserving chronological order. In-place: the write index of any
  // element never exceeds its read index.
  int running = 0;
  for (int base = 0; base < width; base += 32) {
    const int i = base + tid;
    // Capture values before any lane writes into another lane's source slot.
    const int32_t value = i < width ? row_ptr[i] : -1;
    const bool valid = value >= 0;
    const unsigned mask = warp.ballot(valid);
    const int prefix = __popc(mask & ((1u << tid) - 1u));
    const int chunk_valid = __popc(mask);
    warp.sync();
    if (valid) {
      row_ptr[running + prefix] = value;
    }
    warp.sync();
    running += chunk_valid;
  }
  warp.sync();
  if (tid == 0) {
    lengths[row] = running;
    // Poison the tail so stale data is never consumed as a candidate.
    for (int i = running; i < width; ++i) {
      row_ptr[i] = -1;
    }
  }
}

// One warp per row; count leading valid entries (rows are prefix-valid by
// construction, so the first -1 ends the valid region).
__global__ void ComputeLengthsKernel(const int32_t* __restrict__ indices, const int token_num, const int width,
                                     int32_t* __restrict__ lengths) {
  namespace cg = cooperative_groups;
  const int row = blockIdx.x;
  if (row >= token_num) return;
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(cg::this_thread_block());
  const int tid = static_cast<int>(threadIdx.x);

  const int32_t* row_ptr = indices + static_cast<size_t>(row) * width;
  int running = 0;
  for (int base = 0; base < width; base += 32) {
    const int i = base + tid;
    const bool valid = (i < width) && (row_ptr[i] >= 0);
    const unsigned mask = warp.ballot(valid);
    // Contiguous valid lanes from lane 0 = position of the first zero bit.
    const unsigned inv = ~mask;
    const int first_zero = __ffs(inv);  // 1-based, 0 when mask is all ones
    const int lead = first_zero == 0 ? 32 : first_zero - 1;
    running += lead;
    if (lead < 32) break;  // first -1 seen; rest is padding
  }
  if (tid == 0) {
    lengths[row] = running;
  }
}

}  // namespace

void ConvertSwaIndicesToPrefixValid(int32_t* swa_indices, int token_num, int width, int32_t* topk_lengths,
                                    cudaStream_t stream) {
  // width is the SWA window (128, or 192 with DSpark padding); one warp/row.
  ConvertSwaIndicesKernel<<<token_num, 32, 0, stream>>>(swa_indices, token_num, width, topk_lengths);
}

void ComputePrefixValidLengths(const int32_t* indices, int token_num, int width, int32_t* topk_lengths,
                               cudaStream_t stream) {
  ComputeLengthsKernel<<<token_num, 32, 0, stream>>>(indices, token_num, width, topk_lengths);
}

}  // namespace nvidia
}  // namespace llm_kernels
