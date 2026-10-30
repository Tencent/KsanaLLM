/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/base/cp_coordinator.h"

#include <algorithm>

#include "utils/ret_code.h"

namespace ksana_llm {

Status CpCoordinator::Partition(const std::vector<int>& seq_lens, int cp_size, int cp_rank,
                                std::vector<int>& split_list, std::vector<int>& cp_reverse_index,
                                std::vector<int>& per_rank_logical_token, std::vector<int>& per_rank_actual_token) {
  split_list.clear();
  cp_reverse_index.clear();
  per_rank_logical_token.clear();
  per_rank_actual_token.clear();

  if (cp_size <= 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "cp_size must be positive");
  }
  if (cp_rank < 0 || cp_rank >= cp_size) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "cp_rank is out of range for the given cp_size");
  }

  const int batch_size = static_cast<int>(seq_lens.size());
  per_rank_logical_token.assign(cp_size, 0);
  for (const int seq_len : seq_lens) {
    if (seq_len < 0) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "sequence length must not be negative");
    }
    // Longer segments go to the lower ranks so the remainder is spread deterministically.
    const int base = seq_len / cp_size;
    const int rem = seq_len % cp_size;
    for (int r = 0; r < cp_size; ++r) {
      const int seg_size = base + (r < rem ? 1 : 0);
      split_list.push_back(seg_size);
      per_rank_logical_token[r] += seg_size;
    }
  }

  // All-gather transfers equally sized blocks, so every rank is padded to the largest one.
  const int max_rank_token = *std::max_element(per_rank_logical_token.begin(), per_rank_logical_token.end());
  per_rank_actual_token.assign(cp_size, max_rank_token);

  // After gathering, blocks are rank-major: [rank0 segs][rank1 segs]... with sequence-major order
  // inside each rank. Restore the global order (sequence-major, segments ascending by rank).
  cp_reverse_index.reserve(static_cast<size_t>(batch_size) * cp_size);
  for (int s = 0; s < batch_size; ++s) {
    for (int r = 0; r < cp_size; ++r) {
      cp_reverse_index.push_back(r * batch_size + s);
    }
  }
  return Status();
}

std::vector<int> CpCoordinator::LocalSegmentIndices(int batch_size, int cp_size, int cp_rank) {
  std::vector<int> indices;
  if (batch_size <= 0 || cp_size <= 0 || cp_rank < 0 || cp_rank >= cp_size) {
    return indices;
  }
  indices.reserve(batch_size);
  for (int s = 0; s < batch_size; ++s) {
    indices.push_back(s * cp_size + cp_rank);
  }
  return indices;
}

Status CpCoordinator::PartitionZigzag(const std::vector<int>& seq_lens, int cp_size, int cp_rank,
                                      std::vector<int>& split_list, std::vector<int>& cp_reverse_index,
                                      std::vector<int>& per_rank_logical_token, std::vector<int>& per_rank_actual_token,
                                      std::vector<int>& local_abs_positions) {
  split_list.clear();
  cp_reverse_index.clear();
  per_rank_logical_token.clear();
  per_rank_actual_token.clear();
  local_abs_positions.clear();

  if (cp_size <= 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "cp_size must be positive");
  }
  if (cp_rank < 0 || cp_rank >= cp_size) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "cp_rank is out of range for the given cp_size");
  }
  for (const int seq_len : seq_lens) {
    if (seq_len < 0) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "sequence length must not be negative");
    }
  }

  const int num_chunks = 2 * cp_size;

  // cp_reverse_index is expressed in the all-gathered buffer's coordinate space, whose per-rank
  // stride is max_rank_token (every rank is padded to the largest one). That stride is only known
  // after every sequence's per-rank token count has been totalled, so per_rank_logical_token needs
  // a pass of its own before the chunk offsets below can be turned into gathered-buffer positions.
  per_rank_logical_token.assign(cp_size, 0);
  for (const int seq_len : seq_lens) {
    const int base = seq_len / num_chunks;
    const int rem = seq_len % num_chunks;
    for (int r = 0; r < cp_size; ++r) {
      const int high_chunk = num_chunks - 1 - r;
      const int low_size = base + (r < rem ? 1 : 0);
      const int high_size = base + (high_chunk < rem ? 1 : 0);
      per_rank_logical_token[r] += low_size + high_size;
    }
  }
  const int max_rank_token = *std::max_element(per_rank_logical_token.begin(), per_rank_logical_token.end());
  per_rank_actual_token.assign(cp_size, max_rank_token);

  // rank_cursor[r] tracks rank r's running write offset within its own (sequence-major) local
  // buffer, i.e. the all-gather layout before the max_rank_token stride is applied.
  std::vector<int> rank_cursor(cp_size, 0);
  std::vector<int> chunk_size(num_chunks);
  std::vector<int> chunk_start(num_chunks);
  // local_abs_positions is consumed as GLOBAL row indices into the whole batch's request-concatenated
  // tensor (see CpCommunicator::ScatterToLocal / FlashAttentionMeta::local_abs_positions_dev), not
  // indices within any one sequence -- so each sequence's positions must be offset by every earlier
  // sequence's length, or the 2nd+ request in a multi-request batch aliases onto the 1st request's
  // rows (chunk_start alone resets to 0 every iteration).
  int global_seq_offset = 0;
  for (const int seq_len : seq_lens) {
    // Remainder tokens go to the lowest-indexed chunks so the split is spread deterministically;
    // chunk_start holds the prefix sum, i.e. each chunk's absolute offset within the sequence.
    const int base = seq_len / num_chunks;
    const int rem = seq_len % num_chunks;
    int running = 0;
    for (int c = 0; c < num_chunks; ++c) {
      chunk_size[c] = base + (c < rem ? 1 : 0);
      chunk_start[c] = running;
      running += chunk_size[c];
    }

    for (int r = 0; r < cp_size; ++r) {
      const int high_chunk = num_chunks - 1 - r;
      split_list.push_back(chunk_size[r] + chunk_size[high_chunk]);

      if (r == cp_rank) {
        for (int i = 0; i < chunk_size[r]; ++i) {
          local_abs_positions.push_back(global_seq_offset + chunk_start[r] + i);
        }
        for (int i = 0; i < chunk_size[high_chunk]; ++i) {
          local_abs_positions.push_back(global_seq_offset + chunk_start[high_chunk] + i);
        }
      }
    }

    // After all-gather, rank r's slice holds [its low chunk][its high chunk] at
    // rank_cursor[r]..+local_len, offset by r*max_rank_token. Chunk c (0..num_chunks-1) is owned,
    // as a low chunk, by rank c when c < cp_size, otherwise as a high chunk by rank
    // (num_chunks-1-c). Walking chunks in that absolute order and reading off each owner's
    // gathered position gives, for this sequence, exactly the entries cp_reverse_index needs to
    // restore sequence-major absolute order: output[k] = gathered[cp_reverse_index[k]].
    for (int c = 0; c < num_chunks; ++c) {
      const bool is_low = c < cp_size;
      const int owner = is_low ? c : (num_chunks - 1 - c);
      const int local_off = rank_cursor[owner] + (is_low ? 0 : chunk_size[owner]);
      const int gathered_base = owner * max_rank_token + local_off;
      for (int i = 0; i < chunk_size[c]; ++i) {
        cp_reverse_index.push_back(gathered_base + i);
      }
    }

    for (int r = 0; r < cp_size; ++r) {
      rank_cursor[r] += chunk_size[r] + chunk_size[num_chunks - 1 - r];
    }
    global_seq_offset += seq_len;
  }
  return Status();
}

void CpCoordinator::ZigzagChunkGeometry(int seq_len, int cp_size, int cp_rank, int& low_chunk_size,
                                        int& high_chunk_size, int& low_causal_len, int& high_causal_len) {
  const int num_chunks = 2 * cp_size;
  const int base = seq_len / num_chunks;
  const int rem = seq_len % num_chunks;
  const int low_chunk = cp_rank;
  const int high_chunk = num_chunks - 1 - cp_rank;
  low_chunk_size = base + (low_chunk < rem ? 1 : 0);
  high_chunk_size = base + (high_chunk < rem ? 1 : 0);
  // A chunk's causal length is its end offset: the sum of every chunk's size up to and including it.
  auto chunk_end = [base, rem](int c) { return base * (c + 1) + std::min(c + 1, rem); };
  low_causal_len = chunk_end(low_chunk);
  high_causal_len = chunk_end(high_chunk);
}

}  // namespace ksana_llm
