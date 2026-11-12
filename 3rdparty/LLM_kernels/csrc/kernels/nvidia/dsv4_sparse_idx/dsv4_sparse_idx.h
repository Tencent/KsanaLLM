/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace llm_kernels {
namespace nvidia {

// Stage B adapter kernels: convert KsanaLLM DSv4 sparse index formats into the
// "prefix-valid" row layout the vendored flashinfer SM120 sparse MLA kernels
// expect (candidates [0, len) valid, tail ignored/masked; per-token len).
//
// Three pools with different upstream formats:
//
// 1. SWA pool (primary): swa_block_indices rows are RIGHT-aligned windows
//    [prefix_tail slots | current-token slots] with -1 gaps at the row head
//    for short sequences (prepare_dsv4_mqa_meta.cu RunSwaPath). The flashinfer
//    kernel consumes left-aligned rows + per-token topk_length. Rows also
//    contain -1 entries for padding tokens (raw_out_loc == -1).
//    ConvertSwaIndicesToPrefixValid compacts each row and emits lengths.
//
// 2. C4 extra pool: c4_block_indices rows from the C4 indexer are already
//    prefix-valid with -1 tail padding (topk_v2 trivial_transform /
//    tie_handle_transform), and indices are already physical token positions
//    (page_to_indices). Only the per-token length tensor is missing.
//    ComputePrefixValidLengths derives it by counting leading non-negative
//    entries.
//
// 3. C128 extra pool: c128_block_indices rows are prefix-valid by construction
//    (RunC128Path writes -1 past c128_len) and c128_topk_lengths is per
//    REQUEST, not per token. ComputePrefixValidLengths scans each token row
//    to derive the token-accurate count from its -1 tail padding.

// SWA: one row per token. In: [token_num, width] (right-aligned window, -1
// gaps). Out: same buffer compacted to prefix-valid + lengths[token_num].
// width must be a multiple of 32 and <= 1024. Compaction is a stable left
// shift preserving the window's chronological order.
void ConvertSwaIndicesToPrefixValid(int32_t* swa_indices, int token_num, int width, int32_t* topk_lengths,
                                    cudaStream_t stream);

// C4 / C128: derive per-token lengths from prefix-valid rows by counting
// leading entries >= 0. width <= 2048, one warp per row.
void ComputePrefixValidLengths(const int32_t* indices, int token_num, int width, int32_t* topk_lengths,
                               cudaStream_t stream);

}  // namespace nvidia
}  // namespace llm_kernels
