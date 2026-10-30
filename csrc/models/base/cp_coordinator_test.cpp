/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/base/cp_coordinator.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>

namespace ksana_llm {

namespace {

struct PartitionOutput {
  std::vector<int> split_list;
  std::vector<int> cp_reverse_index;
  std::vector<int> per_rank_logical_token;
  std::vector<int> per_rank_actual_token;
};

PartitionOutput RunPartition(const std::vector<int>& seq_lens, int cp_size, int cp_rank) {
  PartitionOutput out;
  EXPECT_TRUE(CpCoordinator::Partition(seq_lens, cp_size, cp_rank, out.split_list, out.cp_reverse_index,
                                       out.per_rank_logical_token, out.per_rank_actual_token)
                  .OK());
  return out;
}

struct ZigzagOutput {
  std::vector<int> split_list;
  std::vector<int> cp_reverse_index;
  std::vector<int> per_rank_logical_token;
  std::vector<int> per_rank_actual_token;
  std::vector<int> local_abs_positions;
};

ZigzagOutput RunPartitionZigzag(const std::vector<int>& seq_lens, int cp_size, int cp_rank) {
  ZigzagOutput out;
  EXPECT_TRUE(CpCoordinator::PartitionZigzag(seq_lens, cp_size, cp_rank, out.split_list, out.cp_reverse_index,
                                             out.per_rank_logical_token, out.per_rank_actual_token,
                                             out.local_abs_positions)
                  .OK());
  return out;
}

}  // namespace

TEST(CpCoordinatorTest, ContiguousSplitEvenSequence) {
  auto out = RunPartition({8}, /*cp_size=*/2, /*cp_rank=*/0);
  EXPECT_EQ(out.split_list, (std::vector<int>{4, 4}));
  EXPECT_EQ(out.per_rank_logical_token, (std::vector<int>{4, 4}));
  EXPECT_EQ(out.per_rank_actual_token, (std::vector<int>{4, 4}));
  EXPECT_EQ(out.cp_reverse_index, (std::vector<int>{0, 1}));
}

// len=5, cp=2 -> base=2, rem=1 -> segments [3, 2]; the remainder goes to the lower rank.
TEST(CpCoordinatorTest, ContiguousSplitRemainderGoesToLowerRank) {
  auto out = RunPartition({5}, /*cp_size=*/2, /*cp_rank=*/0);
  EXPECT_EQ(out.split_list, (std::vector<int>{3, 2}));
  EXPECT_EQ(out.per_rank_logical_token, (std::vector<int>{3, 2}));
  // Padded to the largest rank so all-gather blocks are equal sized.
  EXPECT_EQ(out.per_rank_actual_token, (std::vector<int>{3, 3}));
}

// Gathered blocks are rank-major; the reverse index restores sequence-major global order.
TEST(CpCoordinatorTest, ReverseIndexRestoresGlobalOrderTwoSequences) {
  auto out = RunPartition({10, 20}, /*cp_size=*/2, /*cp_rank=*/0);
  EXPECT_EQ(out.split_list, (std::vector<int>{5, 5, 10, 10}));
  EXPECT_EQ(out.per_rank_logical_token, (std::vector<int>{15, 15}));
  EXPECT_EQ(out.cp_reverse_index, (std::vector<int>{0, 2, 1, 3}));
}

TEST(CpCoordinatorTest, LocalSegmentIndicesSelectOwnedSegments) {
  EXPECT_EQ(CpCoordinator::LocalSegmentIndices(2, 2, 0), (std::vector<int>{0, 2}));
  EXPECT_EQ(CpCoordinator::LocalSegmentIndices(2, 2, 1), (std::vector<int>{1, 3}));
}

// Segments must partition the sequence exactly, for any cp_size.
TEST(CpCoordinatorTest, SegmentsSumToSequenceLengths) {
  const std::vector<int> seq_lens = {7, 13};
  const int total = std::accumulate(seq_lens.begin(), seq_lens.end(), 0);
  for (int cp_size : {1, 2, 3, 4}) {
    auto out = RunPartition(seq_lens, cp_size, /*cp_rank=*/0);
    EXPECT_EQ(std::accumulate(out.split_list.begin(), out.split_list.end(), 0), total);
    EXPECT_EQ(static_cast<int>(out.split_list.size()), cp_size * static_cast<int>(seq_lens.size()));
  }
}

TEST(CpCoordinatorTest, InvalidArgumentsAreRejected) {
  std::vector<int> split_list, reverse, logical, actual;
  EXPECT_FALSE(CpCoordinator::Partition({8}, 0, 0, split_list, reverse, logical, actual).OK());
  EXPECT_FALSE(CpCoordinator::Partition({8}, 2, 2, split_list, reverse, logical, actual).OK());
  EXPECT_FALSE(CpCoordinator::Partition({8}, 2, -1, split_list, reverse, logical, actual).OK());
  EXPECT_FALSE(CpCoordinator::Partition({-1}, 2, 0, split_list, reverse, logical, actual).OK());
  EXPECT_TRUE(CpCoordinator::LocalSegmentIndices(2, 2, 2).empty());
}

// len=8, cp=2 -> 4 chunks of 2. rank r owns chunk r and mirror chunk (3-r); rank0 gets the head
// and tail chunks, rank1 gets the two middle chunks.
TEST(CpCoordinatorTest, ZigzagEvenSplitPairsHeadAndTailChunks) {
  auto rank0 = RunPartitionZigzag({8}, /*cp_size=*/2, /*cp_rank=*/0);
  EXPECT_EQ(rank0.split_list, (std::vector<int>{4, 4}));
  EXPECT_EQ(rank0.per_rank_logical_token, (std::vector<int>{4, 4}));
  EXPECT_EQ(rank0.per_rank_actual_token, (std::vector<int>{4, 4}));
  EXPECT_EQ(rank0.local_abs_positions, (std::vector<int>{0, 1, 6, 7}));

  auto rank1 = RunPartitionZigzag({8}, /*cp_size=*/2, /*cp_rank=*/1);
  EXPECT_EQ(rank1.local_abs_positions, (std::vector<int>{2, 3, 4, 5}));
}

// len=12, cp=3 -> 6 chunks of 2; verifies the pairing generalizes past cp_size=2.
TEST(CpCoordinatorTest, ZigzagOddCpSizeGeneralizesChunkPairing) {
  auto rank0 = RunPartitionZigzag({12}, /*cp_size=*/3, /*cp_rank=*/0);
  EXPECT_EQ(rank0.split_list, (std::vector<int>{4, 4, 4}));
  EXPECT_EQ(rank0.local_abs_positions, (std::vector<int>{0, 1, 10, 11}));

  auto rank1 = RunPartitionZigzag({12}, /*cp_size=*/3, /*cp_rank=*/1);
  EXPECT_EQ(rank1.local_abs_positions, (std::vector<int>{2, 3, 8, 9}));

  auto rank2 = RunPartitionZigzag({12}, /*cp_size=*/3, /*cp_rank=*/2);
  EXPECT_EQ(rank2.local_abs_positions, (std::vector<int>{4, 5, 6, 7}));
}

// len=7, cp=2 -> 4 chunks from base=1, rem=3: sizes [2,2,2,1]. Uneven pairing (rank0: 2+1=3,
// rank1: 2+2=4) must still be padded to the largest rank for a uniform all-gather block size.
TEST(CpCoordinatorTest, ZigzagRemainderProducesUnevenRankSizes) {
  auto rank0 = RunPartitionZigzag({7}, /*cp_size=*/2, /*cp_rank=*/0);
  EXPECT_EQ(rank0.split_list, (std::vector<int>{3, 4}));
  EXPECT_EQ(rank0.per_rank_logical_token, (std::vector<int>{3, 4}));
  EXPECT_EQ(rank0.per_rank_actual_token, (std::vector<int>{4, 4}));
  EXPECT_EQ(rank0.local_abs_positions, (std::vector<int>{0, 1, 6}));

  auto rank1 = RunPartitionZigzag({7}, /*cp_size=*/2, /*cp_rank=*/1);
  EXPECT_EQ(rank1.local_abs_positions, (std::vector<int>{2, 3, 4, 5}));
}

// Regression test for a real bug: local_abs_positions is consumed as GLOBAL row indices into the
// whole batch's request-concatenated tensor (CpCommunicator::ScatterToLocal), not indices within any
// one sequence. seq_lens={8,7}, cp_size=2: reuses the per-sequence numbers already verified standalone
// by ZigzagEvenSplitPairsHeadAndTailChunks({8}) and ZigzagRemainderProducesUnevenRankSizes({7}), but
// the second sequence's positions must be shifted by the first sequence's length (8) -- without that
// shift (the bug, as originally shipped) rank0's second-sequence contribution would wrongly repeat
// {0,1,6} instead of {8,9,14}, aliasing onto the first request's rows.
TEST(CpCoordinatorTest, ZigzagMultiSequenceLocalAbsPositionsUseGlobalOffset) {
  auto rank0 = RunPartitionZigzag({8, 7}, /*cp_size=*/2, /*cp_rank=*/0);
  EXPECT_EQ(rank0.local_abs_positions, (std::vector<int>{0, 1, 6, 7, 8, 9, 14}));

  auto rank1 = RunPartitionZigzag({8, 7}, /*cp_size=*/2, /*cp_rank=*/1);
  EXPECT_EQ(rank1.local_abs_positions, (std::vector<int>{2, 3, 4, 5, 10, 11, 12, 13}));
}

// cp_size=1 must degenerate to the identity split: one rank owning every token in order.
TEST(CpCoordinatorTest, ZigzagCpSizeOneIsIdentity) {
  auto out = RunPartitionZigzag({5}, /*cp_size=*/1, /*cp_rank=*/0);
  EXPECT_EQ(out.split_list, (std::vector<int>{5}));
  EXPECT_EQ(out.local_abs_positions, (std::vector<int>{0, 1, 2, 3, 4}));
}

// Segments must partition the sequence exactly for every rank, for any cp_size.
TEST(CpCoordinatorTest, ZigzagSegmentsSumToSequenceLengths) {
  const std::vector<int> seq_lens = {7, 13};
  const int total = std::accumulate(seq_lens.begin(), seq_lens.end(), 0);
  for (int cp_size : {1, 2, 3, 4}) {
    auto out = RunPartitionZigzag(seq_lens, cp_size, /*cp_rank=*/0);
    EXPECT_EQ(std::accumulate(out.split_list.begin(), out.split_list.end(), 0), total);
    EXPECT_EQ(static_cast<int>(out.split_list.size()), cp_size * static_cast<int>(seq_lens.size()));
  }
}

TEST(CpCoordinatorTest, ZigzagInvalidArgumentsAreRejected) {
  std::vector<int> split_list, reverse, logical, actual, positions;
  EXPECT_FALSE(CpCoordinator::PartitionZigzag({8}, 0, 0, split_list, reverse, logical, actual, positions).OK());
  EXPECT_FALSE(CpCoordinator::PartitionZigzag({8}, 2, 2, split_list, reverse, logical, actual, positions).OK());
  EXPECT_FALSE(CpCoordinator::PartitionZigzag({8}, 2, -1, split_list, reverse, logical, actual, positions).OK());
  EXPECT_FALSE(CpCoordinator::PartitionZigzag({-1}, 2, 0, split_list, reverse, logical, actual, positions).OK());
}

// len=8, cp=2 -> 4 chunks of 2, chunk_start=[0,2,4,6]. rank0 local buffer (low-then-high) holds
// absolute positions [0,1,6,7]; rank1 holds [2,3,4,5]. All-gather concatenates rank-major with no
// padding needed (both ranks already hold 4 tokens), so gathered = [0,1,6,7,2,3,4,5]. Verifies the
// reverse index against that layout directly, guarding the PartitionZigzag bug where it used to
// reuse Partition's per-(sequence,rank) formula instead of a per-token one.
TEST(CpCoordinatorTest, ZigzagReverseIndexRestoresGlobalOrderSingleSequence) {
  auto out = RunPartitionZigzag({8}, /*cp_size=*/2, /*cp_rank=*/0);
  EXPECT_EQ(out.cp_reverse_index, (std::vector<int>{0, 1, 4, 5, 6, 7, 2, 3}));

  const std::vector<int> gathered = {0, 1, 6, 7, 2, 3, 4, 5};
  std::vector<int> restored(out.cp_reverse_index.size());
  for (size_t k = 0; k < out.cp_reverse_index.size(); ++k) {
    restored[k] = gathered[out.cp_reverse_index[k]];
  }
  EXPECT_EQ(restored, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}));
}

// Multi-sequence + remainder ({8, 7}, cp_size=2): independently simulates what the raw NCCL
// all-gather buffer looks like (rank-major, each rank padded to per_rank_actual_token, and within
// a rank: sequence-major, low chunk then high chunk per sequence) using global token ids (0..14,
// sequence-major) as placeholder values, then checks that applying cp_reverse_index to that
// simulated buffer reconstructs strict global sequence-major order. This does not depend on the
// hand-derived numbers above, only on the layout PartitionZigzag documents.
TEST(CpCoordinatorTest, ZigzagReverseIndexRestoresGlobalOrderMultiSequenceWithRemainder) {
  const std::vector<int> seq_lens = {8, 7};
  const int cp_size = 2;
  const int num_chunks = 2 * cp_size;
  constexpr int kPad = -1;

  std::vector<int> global_offset(seq_lens.size());
  int running_global = 0;
  for (size_t s = 0; s < seq_lens.size(); ++s) {
    global_offset[s] = running_global;
    running_global += seq_lens[s];
  }
  const int total = running_global;

  std::vector<std::vector<int>> rank_local(cp_size);
  for (size_t s = 0; s < seq_lens.size(); ++s) {
    const int seq_len = seq_lens[s];
    const int base = seq_len / num_chunks;
    const int rem = seq_len % num_chunks;
    std::vector<int> chunk_size(num_chunks), chunk_start(num_chunks);
    int running = 0;
    for (int c = 0; c < num_chunks; ++c) {
      chunk_size[c] = base + (c < rem ? 1 : 0);
      chunk_start[c] = running;
      running += chunk_size[c];
    }
    for (int r = 0; r < cp_size; ++r) {
      for (int i = 0; i < chunk_size[r]; ++i) {
        rank_local[r].push_back(global_offset[s] + chunk_start[r] + i);
      }
      const int high_chunk = num_chunks - 1 - r;
      for (int i = 0; i < chunk_size[high_chunk]; ++i) {
        rank_local[r].push_back(global_offset[s] + chunk_start[high_chunk] + i);
      }
    }
  }
  const size_t max_rank_token =
      std::max_element(rank_local.begin(), rank_local.end(), [](const auto& a, const auto& b) {
        return a.size() < b.size();
      })->size();

  std::vector<int> gathered;
  for (int r = 0; r < cp_size; ++r) {
    gathered.insert(gathered.end(), rank_local[r].begin(), rank_local[r].end());
    gathered.insert(gathered.end(), max_rank_token - rank_local[r].size(), kPad);
  }

  auto out = RunPartitionZigzag(seq_lens, cp_size, /*cp_rank=*/0);
  ASSERT_EQ(out.cp_reverse_index.size(), static_cast<size_t>(total));
  std::vector<int> restored(total);
  for (int k = 0; k < total; ++k) {
    restored[k] = gathered[out.cp_reverse_index[k]];
  }
  std::vector<int> expected(total);
  std::iota(expected.begin(), expected.end(), 0);
  EXPECT_EQ(restored, expected);
}

// ZigzagChunkGeometry must agree with PartitionZigzag: the two chunk sizes sum to split_list's entry, and
// each chunk's causal_len is one past the last position PartitionZigzag placed in local_abs_positions.
TEST(CpCoordinatorTest, ZigzagChunkGeometryMatchesPartitionEvenSplit) {
  int low_size = 0, high_size = 0, low_causal = 0, high_causal = 0;
  CpCoordinator::ZigzagChunkGeometry(/*seq_len=*/8, /*cp_size=*/2, /*cp_rank=*/0, low_size, high_size, low_causal,
                                     high_causal);
  EXPECT_EQ(low_size, 2);
  EXPECT_EQ(high_size, 2);
  EXPECT_EQ(low_causal, 2);
  EXPECT_EQ(high_causal, 8);
  EXPECT_EQ(low_size + high_size, RunPartitionZigzag({8}, 2, 0).split_list[0]);

  CpCoordinator::ZigzagChunkGeometry(8, 2, /*cp_rank=*/1, low_size, high_size, low_causal, high_causal);
  EXPECT_EQ(low_causal, 4);
  EXPECT_EQ(high_causal, 6);
  EXPECT_EQ(low_size + high_size, RunPartitionZigzag({8}, 2, 1).split_list[1]);
}

// len=7, cp=2 -> chunk sizes [2,2,2,1] (remainder to lowest-indexed chunks): rank0 owns chunks 0,3 (sizes
// 2,1; causal 2,7), rank1 owns chunks 1,2 (sizes 2,2; causal 4,6). Cross-checks the remainder path against
// the local_abs_positions already verified by ZigzagRemainderProducesUnevenRankSizes.
TEST(CpCoordinatorTest, ZigzagChunkGeometryMatchesPartitionRemainderSplit) {
  int low_size = 0, high_size = 0, low_causal = 0, high_causal = 0;
  CpCoordinator::ZigzagChunkGeometry(7, 2, 0, low_size, high_size, low_causal, high_causal);
  EXPECT_EQ(low_size, 2);
  EXPECT_EQ(high_size, 1);
  EXPECT_EQ(low_causal, 2);
  EXPECT_EQ(high_causal, 7);
  EXPECT_EQ(low_size + high_size, RunPartitionZigzag({7}, 2, 0).split_list[0]);

  CpCoordinator::ZigzagChunkGeometry(7, 2, 1, low_size, high_size, low_causal, high_causal);
  EXPECT_EQ(low_size, 2);
  EXPECT_EQ(high_size, 2);
  EXPECT_EQ(low_causal, 4);
  EXPECT_EQ(high_causal, 6);
  EXPECT_EQ(low_size + high_size, RunPartitionZigzag({7}, 2, 1).split_list[1]);
}

}  // namespace ksana_llm
