/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder.h"

#include <cstdint>
#include <vector>

#include "test.h"

using namespace ksana_llm;

namespace {

constexpr int kBlockTokenNum = 256;

}  // namespace

// The SWA slot mapping is relative to the first bound FA block, so binding the replay-window block
// is what puts the floor at the replay start: every position below it resolves to -1 and positions
// at or above it resolve to the request's own SWA rows.
TEST(DeepSeekV41MqaBuilderTest, ReplayWindowFloorFollowsFirstBoundBlock) {
  const std::vector<int> block_ids = {5, 6};
  const std::vector<size_t> offsets = {3, 4};

  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 767, kBlockTokenNum), -1);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 768, kBlockTokenNum), 5 * kBlockTokenNum);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 1023, kBlockTokenNum), 5 * kBlockTokenNum + 255);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 1024, kBlockTokenNum), 6 * kBlockTokenNum);
}

// Without the replay-window block bound, the whole cached prefix stays invalid — the behaviour this
// feature removes.
TEST(DeepSeekV41MqaBuilderTest, SharedPrefixWithoutBoundWindowIsInvalid) {
  const std::vector<int> block_ids = {7};
  const std::vector<size_t> offsets = {4};

  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 1023, kBlockTokenNum), -1);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 1024, kBlockTokenNum), 7 * kBlockTokenNum);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 1279, kBlockTokenNum), 7 * kBlockTokenNum + 255);
}

TEST(DeepSeekV41MqaBuilderTest, DegenerateInputsReturnInvalid) {
  const std::vector<int> block_ids = {1, 2};
  const std::vector<size_t> offsets = {0, 1};

  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, -1, kBlockTokenNum), -1);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, {}, 0, kBlockTokenNum), -1);
  EXPECT_EQ(V41SwaPoolTokenPos({}, offsets, 0, kBlockTokenNum), -1);
  // Position beyond the bound range (local index past the last bound block).
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 2 * kBlockTokenNum, kBlockTokenNum), -1);
}

// A multi-block replay window (window >= block size) binds several blocks: every block in the bound
// range maps into its own SWA block, and the floor still sits at the first bound block.
TEST(DeepSeekV41MqaBuilderTest, MultiBlockWindowMapsEachBlock) {
  const std::vector<int> block_ids = {11, 12, 13};
  const std::vector<size_t> offsets = {3, 4, 5};

  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 3 * kBlockTokenNum - 1, kBlockTokenNum), -1);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 3 * kBlockTokenNum, kBlockTokenNum), 11 * kBlockTokenNum);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 4 * kBlockTokenNum, kBlockTokenNum), 12 * kBlockTokenNum);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 5 * kBlockTokenNum + 7, kBlockTokenNum), 13 * kBlockTokenNum + 7);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 6 * kBlockTokenNum, kBlockTokenNum), -1);
}

// The mapping is relative to the block token size the caller passes, not a hardcoded 256.
TEST(DeepSeekV41MqaBuilderTest, SmallerBlockTokenNum) {
  constexpr int kSmallBlock = 16;
  const std::vector<int> block_ids = {2, 3};
  const std::vector<size_t> offsets = {56, 57};

  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 56 * kSmallBlock - 1, kSmallBlock), -1);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 56 * kSmallBlock, kSmallBlock), 2 * kSmallBlock);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 57 * kSmallBlock + 15, kSmallBlock), 3 * kSmallBlock + 15);
}

// Regression anchor for a non-contiguous window (offsets[i] == offsets[0] + i does not hold, e.g. the
// non-contiguous SWA mode): V41SwaPoolTokenPos shifts silently instead of failing. The current mapping
// is pinned here so the blast radius of ever supporting that mode stays visible; the mode itself is
// rejected by PrepareV41OutLoc's KLLM_CHECK before any meta is built.
TEST(DeepSeekV41MqaBuilderTest, NonContiguousOffsetsShiftMapping) {
  const std::vector<int> block_ids = {10, 11, 12};
  const std::vector<size_t> offsets = {3, 5, 6};  // index 4 missing: not contiguous

  // Block 4 resolves through local index 1, i.e. it reads block_ids[1] instead of the block 4 entry.
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 4 * kBlockTokenNum, kBlockTokenNum), 11 * kBlockTokenNum);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 3 * kBlockTokenNum - 1, kBlockTokenNum), -1);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 5 * kBlockTokenNum + 9, kBlockTokenNum), 12 * kBlockTokenNum + 9);
  EXPECT_EQ(V41SwaPoolTokenPos(block_ids, offsets, 6 * kBlockTokenNum, kBlockTokenNum), -1);
}
