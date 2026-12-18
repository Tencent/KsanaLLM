/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "utils/status.h"

namespace ksana_llm {

// Splits sequences across context-parallel ranks.
//
// "in-seq-split" (contiguous) strategy: each sequence is cut into cp_size contiguous segments and
// rank r owns segment r of every sequence. The zigzag strategy is layered on later (Layer 5) and
// produces the same output structure, so callers do not change when the strategy is swapped.
class CpCoordinator {
 public:
  // seq_lens: length of every sequence in the batch.
  // split_list: size of every segment, flattened as [seq0_seg0, seq0_seg1, ..., seq1_seg0, ...].
  // cp_reverse_index: maps gathered rank-major blocks back to the global (sequence-major) order.
  // per_rank_logical_token: per-rank token count before padding.
  // per_rank_actual_token: per-rank token count after padding to a common length.
  static Status Partition(const std::vector<int>& seq_lens, int cp_size, int cp_rank, std::vector<int>& split_list,
                          std::vector<int>& cp_reverse_index, std::vector<int>& per_rank_logical_token,
                          std::vector<int>& per_rank_actual_token);

  // Indices into split_list of the segments owned by cp_rank, ordered as they appear after
  // all-gather (sequence-major within the rank). Used to build the rank-local token subset.
  static std::vector<int> LocalSegmentIndices(int batch_size, int cp_size, int cp_rank);

  // Zigzag split for context-parallel prefill. Each sequence is cut into 2*cp_size contiguous
  // chunks (remainder tokens go to the lowest-indexed chunks first); rank r owns chunk r and the
  // mirrored chunk (2*cp_size-1-r), concatenated low-chunk-then-high-chunk. Pairing chunk r with
  // its mirror keeps the causal-mask workload balanced across ranks, unlike Partition's plain
  // contiguous split where low ranks would compute mostly-masked tiles (vLLM's zigzag convention).
  //
  // split_list/per_rank_logical_token/per_rank_actual_token keep the same meaning as in Partition:
  // split_list[s * cp_size + r] is rank r's total local token count for sequence s (the sum of its
  // two chunks), so every downstream consumer of Partition's output shape works unmodified.
  //
  // cp_reverse_index differs from Partition's version in granularity: because each rank's local
  // buffer is two non-adjacent chunks rather than one contiguous segment, restoring global order
  // requires a per-token index (length = total token count across all sequences), not a per-
  // (sequence, rank) block index. output[k] = gathered[cp_reverse_index[k]] restores every
  // sequence's tokens to absolute ascending order, where `gathered` is the raw all-gather output
  // (rank-major, each rank padded to per_rank_actual_token, sequence-major then
  // low-chunk-then-high-chunk within each rank's slice).
  //
  // local_abs_positions is specific to cp_rank: the 0-based position, within its own sequence, of
  // every local token owned by cp_rank, concatenated across sequences in batch order and, within a
  // sequence, chunk r before chunk (2*cp_size-1-r). Callers need this because local tokens are no
  // longer a contiguous range, so RoPE positions can no longer be derived from a single per-request
  // offset with std::iota.
  static Status PartitionZigzag(const std::vector<int>& seq_lens, int cp_size, int cp_rank,
                                std::vector<int>& split_list, std::vector<int>& cp_reverse_index,
                                std::vector<int>& per_rank_logical_token, std::vector<int>& per_rank_actual_token,
                                std::vector<int>& local_abs_positions);

  // Per-chunk geometry for a single sequence's two zigzag chunks (low_chunk = cp_rank, high_chunk =
  // 2*cp_size-1-cp_rank), using the same chunk formula PartitionZigzag uses internally. PartitionZigzag's
  // split_list only exposes their sum (the total local token count) because most callers only need that;
  // callers that must treat the two chunks as separate causal-attention slots (e.g. chunked-prefill kv
  // packing) use this instead.
  // *_causal_len is the chunk's end offset in the sequence (number of kv rows visible to it, since the
  // sequence is processed causally from position 0).
  static void ZigzagChunkGeometry(int seq_len, int cp_size, int cp_rank, int& low_chunk_size, int& high_chunk_size,
                                  int& low_causal_len, int& high_causal_len);
};

}  // namespace ksana_llm
