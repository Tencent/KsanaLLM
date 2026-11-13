/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"
#include "test.h"

using namespace ksana_llm;

namespace {

constexpr int kBlockTokenNum = 256;

}  // namespace

TEST(DeepSeekV41MqaBuilderTest, DecodeMergeRestoresUnevenGroupsAndReusesStorage) {
  for (uint32_t group_num : {2u, 4u, 8u}) {
    std::vector<int> offsets(group_num);
    std::vector<int> indices;
    indices.reserve(32);
    const int* storage = indices.data();
    size_t max_tokens = 0;
    std::vector<ForwardRequest> requests;
    auto append = [&](uint32_t group, size_t tokens, bool decode) {
      ForwardRequest request;
      request.attn_dp_group_id = group;
      request.forwarding_tokens = std::make_shared<std::vector<int>>(tokens + (decode ? 10 : 0), 233);
      request.kv_cached_token_num = decode ? 10 : 0;
      request.kv_from_remote = decode;
      requests.push_back(std::move(request));
    };
    append(group_num - 1, 7, false);
    append(group_num - 1, 3, true);
    append(0, 1, true);
    append(group_num - 1, 2, true);
    ASSERT_TRUE(
        attention_meta_builder_detail::BuildDecodeGroupMergeHost(requests, 32, offsets, indices, max_tokens).OK());
    EXPECT_EQ(max_tokens, 5u);
    EXPECT_EQ(indices,
              (std::vector<int>{0, static_cast<int>((group_num - 1) * 5), static_cast<int>((group_num - 1) * 5 + 1),
                                static_cast<int>((group_num - 1) * 5 + 2), static_cast<int>((group_num - 1) * 5 + 3),
                                static_cast<int>((group_num - 1) * 5 + 4)}));
    EXPECT_EQ(offsets.front(), 0);
    for (size_t group = 1; group < offsets.size(); ++group) EXPECT_EQ(offsets[group], 1);
    EXPECT_EQ(indices.data(), storage);
    requests.clear();
    append(0, 4, false);
    ASSERT_TRUE(
        attention_meta_builder_detail::BuildDecodeGroupMergeHost(requests, 32, offsets, indices, max_tokens).OK());
    EXPECT_TRUE(indices.empty());
    EXPECT_EQ(max_tokens, 0u);
    EXPECT_EQ(indices.data(), storage);
    EXPECT_EQ(offsets, std::vector<int>(group_num, 0));
  }
}

TEST(DeepSeekV41MqaBuilderTest, DecodeMergeRejectsInvalidGroupsAndInsufficientCapacity) {
  ForwardRequest request;
  request.attn_dp_group_id = 2;
  request.forwarding_tokens = std::make_shared<std::vector<int>>(12, 233);
  request.kv_cached_token_num = 10;
  request.kv_from_remote = true;
  std::vector<int> offsets(2);
  std::vector<int> indices;
  indices.reserve(1);
  size_t max_tokens = 0;
  EXPECT_FALSE(
      attention_meta_builder_detail::BuildDecodeGroupMergeHost({request}, 1, offsets, indices, max_tokens).OK());
  request.attn_dp_group_id = 0;
  EXPECT_FALSE(
      attention_meta_builder_detail::BuildDecodeGroupMergeHost({request}, 1, offsets, indices, max_tokens).OK());
  offsets.clear();
  EXPECT_FALSE(
      attention_meta_builder_detail::BuildDecodeGroupMergeHost({request}, 1, offsets, indices, max_tokens).OK());
}

TEST(DeepSeekV41MqaBuilderTest, DecodeMergeHonorsLogicalCapacityBeyondHostReservation) {
  ForwardRequest request;
  request.attn_dp_group_id = 0;
  request.forwarding_tokens = std::make_shared<std::vector<int>>(12, 233);
  request.kv_cached_token_num = 10;
  request.kv_from_remote = true;
  std::vector<int> offsets(4);
  std::vector<int> indices;
  indices.reserve(32);
  const int* storage = indices.data();
  size_t max_tokens = 0;
  EXPECT_FALSE(
      attention_meta_builder_detail::BuildDecodeGroupMergeHost({request}, 1, offsets, indices, max_tokens).OK());
  EXPECT_TRUE(indices.empty());
  EXPECT_EQ(indices.data(), storage);
  ASSERT_TRUE(
      attention_meta_builder_detail::BuildDecodeGroupMergeHost({request}, 2, offsets, indices, max_tokens).OK());
  EXPECT_EQ(indices, (std::vector<int>{0, 1}));
  EXPECT_EQ(offsets, (std::vector<int>{0, 2, 2, 2}));
  EXPECT_EQ(max_tokens, 2u);
  EXPECT_EQ(indices.data(), storage);
}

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

TEST(DeepSeekV41MqaBuilderTest, DecoderTailFloorMasksEarlierTokensInTheSameBoundPage) {
  const std::vector<int> block_ids = {5, 6};
  const std::vector<size_t> offsets = {3, 4};
  // The physical page starts at 768, but this late layer computed only 900..1027.
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 899, kBlockTokenNum, 900), -1);
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 900, kBlockTokenNum, 900),
            5 * kBlockTokenNum + 132);
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 1024, kBlockTokenNum, 900),
            6 * kBlockTokenNum);
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 1028, kBlockTokenNum, 900),
            6 * kBlockTokenNum + 4);
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 1028, kBlockTokenNum, 1100), -1);
  EXPECT_EQ(V41SwaPoolTokenPosWithFloor(block_ids, offsets, 899, kBlockTokenNum, 0),
            V41SwaPoolTokenPos(block_ids, offsets, 899, kBlockTokenNum));
}

TEST(DeepSeekV41MqaBuilderTest, TailPayloadFloorsEveryQueryAndKeepsPhysicalWriteSlots) {
  ForwardRequest req;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(1028, 0);
  req.prefix_cache_len = 700;
  req.swa_kv_cache_blocks = {5, 6};
  req.swa_kv_cache_block_idx_offsets = {3, 4};
  std::vector<ForwardRequest*> reqs{&req};
  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  ASSERT_EQ(layout.swa_floors[0], 900);
  std::vector<int32_t> writes;
  std::vector<int32_t> indices;
  ASSERT_TRUE(BuildMqaV41TailHost(reqs, layout, kBlockTokenNum, writes, indices).OK());
  ASSERT_EQ(writes.size(), 128u);
  ASSERT_EQ(indices.size(), 128u * 128u);
  for (int t = 0; t < 128; ++t) {
    const int pos = 900 + t;
    EXPECT_EQ(writes[t], V41SwaPoolTokenPos(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets,
                                          pos, kBlockTokenNum));
    for (int col = 0; col < 128; ++col) {
      const int kv_pos = pos - 127 + col;
      const int expected = kv_pos < 900 ? -1 : V41SwaPoolTokenPos(
          req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets, kv_pos, kBlockTokenNum);
      EXPECT_EQ(indices[t * 128 + col], expected);
    }
  }
  EXPECT_EQ(req.prefix_cache_len, 700u);
  EXPECT_EQ(req.swa_kv_cache_blocks, (std::vector<int>{5, 6}));
}

TEST(DeepSeekV41MqaBuilderTest, ShortLastChunkWritesOnlyNewRowsAndLeavesDecodeWindowCovered) {
  ForwardRequest req;
  req.swa_kv_cache_blocks = {5, 6, 7};
  req.swa_kv_cache_block_idx_offsets = {0, 1, 2};
  std::vector<ForwardRequest*> reqs{&req};
  std::vector<bool> written(529, false);
  size_t previous_end = 0;
  for (size_t end : {size_t{256}, size_t{512}, size_t{529}}) {
    req.forwarding_tokens = std::make_shared<std::vector<int>>(end, 0);
    req.prefix_cache_len = previous_end;
    LateLayerTailLayout layout;
    ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
    std::vector<int32_t> writes;
    std::vector<int32_t> indices;
    ASSERT_TRUE(BuildMqaV41TailHost(reqs, layout, kBlockTokenNum, writes, indices).OK());
    const size_t count = std::min(end - previous_end, size_t{128});
    ASSERT_EQ(writes.size(), count);
    EXPECT_EQ(indices[126], -1);
    for (size_t t = 0; t < count; ++t) {
      const size_t position = end - count + t;
      EXPECT_EQ(writes[t], V41SwaPoolTokenPos(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets,
                                            position, kBlockTokenNum));
      written[position] = true;
    }
    previous_end = end;
  }
  for (int position = 401; position < 529; ++position) {
    EXPECT_TRUE(written[position]) << position;
    EXPECT_GE(V41SwaPoolTokenPos(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets,
                                position, kBlockTokenNum), 0);
  }
}

TEST(DeepSeekV41MqaBuilderTest, TailPayloadKeepsPerRequestFloorsAndRejectsNoncontiguousOffsets) {
  ForwardRequest a;
  a.forwarding_tokens = std::make_shared<std::vector<int>>(300, 0);
  a.kv_cached_token_num = 298;
  a.swa_kv_cache_blocks = {7};
  a.swa_kv_cache_block_idx_offsets = {1};
  ForwardRequest b;
  b.forwarding_tokens = std::make_shared<std::vector<int>>(5, 0);
  b.swa_kv_cache_blocks = {9};
  b.swa_kv_cache_block_idx_offsets = {0};
  std::vector<ForwardRequest*> reqs{&a, &b};
  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  std::vector<int32_t> writes;
  std::vector<int32_t> indices;
  ASSERT_TRUE(BuildMqaV41TailHost(reqs, layout, kBlockTokenNum, writes, indices).OK());
  ASSERT_EQ(writes.size(), 7u);
  EXPECT_EQ(indices[126], -1);
  EXPECT_EQ(indices[127], 7 * 256 + 42);
  EXPECT_EQ(indices[128 + 126], 7 * 256 + 42);
  EXPECT_EQ(indices[2 * 128 + 126], -1);
  EXPECT_EQ(indices[2 * 128 + 127], 9 * 256);
  b.swa_kv_cache_blocks.clear();
  b.swa_kv_cache_block_idx_offsets.clear();
  EXPECT_FALSE(BuildMqaV41TailHost(reqs, layout, kBlockTokenNum, writes, indices).OK());
  EXPECT_TRUE(writes.empty());
  EXPECT_TRUE(indices.empty());
  b.swa_kv_cache_blocks = {9};
  b.swa_kv_cache_block_idx_offsets = {0};
  a.swa_kv_cache_blocks = {7, 8};
  a.swa_kv_cache_block_idx_offsets = {1, 3};
  EXPECT_FALSE(BuildMqaV41TailHost(reqs, layout, kBlockTokenNum, writes, indices).OK());
  EXPECT_TRUE(writes.empty());
  EXPECT_TRUE(indices.empty());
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
