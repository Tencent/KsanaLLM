/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "csrc/kernels/nvidia/others/sglang/main/topk/topk.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/singleton.h"
#include "utils/status.h"

namespace ksana_llm {

struct CandidateFilterArgs {
  float* logits = nullptr;              // [rows, width]
  const int32_t* seq_lens = nullptr;    // [rows]
  int32_t* candidate_blocks = nullptr;  // [rows, topk_blocks]
  // Source-only inputs.
  const int32_t* row_starts = nullptr;  // [rows] all-zero search starts
  float* block_scores = nullptr;        // [rows, ceil(width / block_size)]
  const int32_t* row_lens = nullptr;    // [rows] ceil(seq_lens / block_size)
  // Consumer-only inputs.
  uint8_t* flags = nullptr;  // [rows, ceil(width / block_size) + 1]

  int rows = 0;
  int width = 0;
  uint32_t block_size = 0;   // candidate block size (positions per block)
  uint32_t topk_blocks = 0;  // level-one top-k over blocks, must be 2048
  bool is_source = false;    // publish the table (true) or consume it (false)
  cudaStream_t stream = nullptr;
};

// Runs one level of the hierarchical sparse indexer over a logits tile:
inline Status ApplyCandidateFilter(const CandidateFilterArgs& args) {
  const int group = static_cast<int>(args.block_size);
  const int num_blocks = (args.width + group - 1) / group;
  auto triton = Singleton<TritonWrapper>::GetInstance();

  if (args.is_source) {
    // Level one: causal-mask the logits in place and reduce every candidate
    // block to its best position score (newest visible block pinned to +inf).
    triton->InvokeCandidateBlockScoresKernel(args.logits, args.seq_lens, args.logits, args.block_scores, args.rows,
                                             args.width, args.width, group, args.stream);

    // Top `topk_blocks` blocks by score over the meta-prepared search domain
    // [row_starts, row_lens), written directly into the shared table.
    llm_kernels::nvidia::topk::launch_topk2048(args.block_scores, args.row_starts, args.row_lens,
                                               /*page_table=*/nullptr, args.candidate_blocks, nullptr, num_blocks, 0,
                                               args.rows, 0, nullptr, 1, args.stream);
  } else {
    // Level two: score with our own weights, but only inside the source's
    // candidate blocks.
    triton->InvokeCandidateFlagsKernel(args.candidate_blocks, args.flags, args.rows, args.topk_blocks, num_blocks,
                                       static_cast<int>(args.topk_blocks), args.width, group, args.stream);
    triton->InvokeCandidateMaskKernel(args.logits, args.seq_lens, args.flags, args.rows, args.width, args.width,
                                      num_blocks, group, args.stream);
  }
  return Status();
}

}  // namespace ksana_llm
