/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <cuda_runtime.h>
#include <fmt/format.h>

#include <cstdint>
#include <utility>

#include "csrc/kernels/nvidia/others/sglang/main/topk/topk_wrapper.h"
#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/singleton.h"
#include "utils/status.h"

namespace ksana_llm {

struct CandidateFilterArgs {
  float* logits = nullptr;              // [rows, width]; source mode overwrites it with block scores after top-k
  const int32_t* seq_lens = nullptr;    // [rows]
  int32_t* candidate_blocks = nullptr;  // [rows, topk_blocks]
  // Source-only inputs.
  const int32_t* row_lens = nullptr;  // [rows] ceil(seq_lens / block_size)
  // Consumer-only inputs.
  uint8_t* flags = nullptr;  // [rows, ceil(width / block_size) + 1]
  // Source-only scratch: topk_v2 plan metadata, >= (rows + 1) * 2 int32.
  int32_t* metadata = nullptr;

  int rows = 0;
  int width = 0;
  uint32_t block_size = 0;   // candidate block size (positions per block)
  uint32_t topk_blocks = 0;  // level-one top-k over blocks, must be 2048
  bool is_source = false;    // publish the table (true) or consume it (false)
  const IndexerCandidateKernels* candidate_kernels = nullptr;
  cudaStream_t stream = nullptr;
};

// Runs one level of the hierarchical sparse indexer over a logits tile.
inline Status ApplyCandidateFilter(const CandidateFilterArgs& args) {
  const int group = static_cast<int>(args.block_size);
  const int num_blocks = (args.width + group - 1) / group;
  KLLM_CHECK_WITH_INFO(args.width % 4 == 0,
                       fmt::format("ApplyCandidateFilter: width={} must be a multiple of 4 (topk_v2's 16 B vectorized "
                                   "score loads over the in-row block scores)",
                                   args.width));
  auto triton = Singleton<TritonWrapper>::GetInstance();

  if (args.is_source) {
    // Level one: reduce every candidate block of the (already consumed)
    // logits tile to its best position score in place (newest visible block
    // pinned to +inf).
    CUDA_CHECK_LAST_ERROR(
        triton->InvokeCandidateBlockScoresKernel(args.logits, args.seq_lens, args.rows, args.width, args.width, group,
                                                 args.stream));

    // Top `topk_blocks` blocks by score over the meta-prepared search domain
    // [0, row_lens), written directly into the shared table.
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::topk::TopKWrapper<float, int32_t>::TransformV2(
        args.row_lens, args.logits,
        /*page_table=*/nullptr, args.candidate_blocks, /*raw_indices_out=*/nullptr, args.metadata,
        /*score_stride=*/args.width, /*page_table_stride=*/0, static_cast<uint32_t>(args.rows), /*page_bits=*/0,
        /*max_seq_len=*/static_cast<uint32_t>(num_blocks),
        /*static_cluster_threshold=*/-1, /*batch_indices=*/nullptr, /*extend_len=*/1, args.topk_blocks, args.stream));
    if (args.candidate_kernels != nullptr) {
      TritonWrapper::SortIndexerCandidates(*args.candidate_kernels, args.candidate_blocks, args.row_lens, args.rows,
                                           args.stream);
    }
  } else {
    // Level two: score with our own weights, but only inside the source's
    // candidate blocks.
    CUDA_CHECK_LAST_ERROR(
        triton->InvokeCandidateFlagsKernel(args.candidate_blocks, args.flags, args.rows, args.topk_blocks, num_blocks,
                                           static_cast<int>(args.topk_blocks), args.width, group, args.stream));
    CUDA_CHECK_LAST_ERROR(triton->InvokeCandidateMaskKernel(args.logits, args.seq_lens, args.flags, args.rows,
                                                            args.width, args.width, num_blocks, group, args.stream));
  }
  return Status();
}

// Consumers restrict the search domain first; sources publish only after raw scores have been consumed.
template <typename Select>
inline Status SelectTopKWithCandidateFilter(const CandidateFilterArgs& args, Select&& select) {
  if (!args.is_source) {
    STATUS_CHECK_RETURN(ApplyCandidateFilter(args));
  }
  STATUS_CHECK_RETURN(std::forward<Select>(select)());
  if (args.is_source) {
    STATUS_CHECK_RETURN(ApplyCandidateFilter(args));
  }
  return Status();
}

}  // namespace ksana_llm
