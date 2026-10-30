/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/base/attention_meta/paged_attention_meta_builder.h"

#include "tests/test.h"

namespace ksana_llm {

// ComputeDcpLocalDenseLen(global_len, dcp_size, dcp_rank) must equal the number of positions p in
// [0, global_len) with p % dcp_size == dcp_rank -- i.e. a brute-force count over every position is
// the independent reference these tests check the closed-form formula against.
int BruteForceDcpLocalDenseLen(int global_len, int dcp_size, int dcp_rank) {
  int count = 0;
  for (int p = 0; p < global_len; ++p) {
    if (p % dcp_size == dcp_rank) {
      ++count;
    }
  }
  return count;
}

TEST(ComputeDcpLocalDenseLenTest, MatchesBruteForceAcrossBoundaries) {
  for (int dcp_size = 1; dcp_size <= 8; ++dcp_size) {
    for (int dcp_rank = 0; dcp_rank < dcp_size; ++dcp_rank) {
      // Covers several full dcp_size cycles plus every partial-cycle remainder.
      for (int global_len = 0; global_len <= 3 * dcp_size + 1; ++global_len) {
        EXPECT_EQ(ComputeDcpLocalDenseLen(global_len, dcp_size, dcp_rank),
                  BruteForceDcpLocalDenseLen(global_len, dcp_size, dcp_rank))
            << "global_len=" << global_len << " dcp_size=" << dcp_size << " dcp_rank=" << dcp_rank;
      }
    }
  }
}

TEST(ComputeDcpLocalDenseLenTest, EveryRankLengthSumsToGlobalLen) {
  // Every position belongs to exactly one rank, so summing each rank's local dense length must
  // reconstruct the request's true (global) length -- a cross-check independent of the brute-force
  // per-rank count above.
  for (int dcp_size = 1; dcp_size <= 8; ++dcp_size) {
    for (int global_len = 0; global_len <= 3 * dcp_size + 1; ++global_len) {
      int total = 0;
      for (int dcp_rank = 0; dcp_rank < dcp_size; ++dcp_rank) {
        total += ComputeDcpLocalDenseLen(global_len, dcp_size, dcp_rank);
      }
      EXPECT_EQ(total, global_len) << "global_len=" << global_len << " dcp_size=" << dcp_size;
    }
  }
}

TEST(ComputeDcpLocalDenseLenTest, GrowsByExactlyOneOnlyForTheOwningRank) {
  // Stepping global_len -> global_len + 1 (decoding one more token) must increment exactly one
  // rank's local dense length by 1 (the token's owner, global_len % dcp_size) and leave every other
  // rank's length unchanged -- this is the invariant the write/read split in
  // PagedMlaAttentionLayer::ForwardT relies on to know which rank may write this step.
  constexpr int kDcpSize = 4;
  for (int global_len = 0; global_len <= 20; ++global_len) {
    const int owner = global_len % kDcpSize;
    for (int dcp_rank = 0; dcp_rank < kDcpSize; ++dcp_rank) {
      const int before = ComputeDcpLocalDenseLen(global_len, kDcpSize, dcp_rank);
      const int after = ComputeDcpLocalDenseLen(global_len + 1, kDcpSize, dcp_rank);
      EXPECT_EQ(after - before, dcp_rank == owner ? 1 : 0)
          << "global_len=" << global_len << " dcp_rank=" << dcp_rank << " owner=" << owner;
    }
  }
}

}  // namespace ksana_llm
