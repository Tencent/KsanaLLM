/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder.h"

#include <cstdint>
#include <vector>

#include "test.h"

using namespace ksana_llm;

namespace {

constexpr int kBlockTokenNum = 256;
// atb_kv_cache_base_blk_ids is indexed by the *global* FA block index, so the vector must cover every
// block the tested positions fall into. Identity ids keep the expected ratio-1 slot equal to the token
// position, which makes the assertions below readable.
const std::vector<int32_t> kBlockIds = {0, 1, 2, 3, 4, 5};

}  // namespace

// Encoder replay must not rewrite the rows of the shared prefix blocks: the store slot of every
// token below fa_cached resolves to -1 (the kernels skip the store while still publishing the
// latent and parking the ratio-2 ring state).
TEST(DeepSeekV41CompressorBuilderTest, StoreLocSkipsFaCachedRows) {
  constexpr uint32_t kFaCached = 1024;

  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 768, 1, kBlockTokenNum, kFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1023, 1, kBlockTokenNum, kFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1024, 1, kBlockTokenNum, kFaCached), 1024);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1030, 1, kBlockTokenNum, kFaCached), 1030);

  // Ratio 2 packs a pair into one row: block_ids[pos / 256] * 128 + (pos / 2) % 128.
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1023, 2, kBlockTokenNum, kFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1025, 2, kBlockTokenNum, kFaCached), 512);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1281, 2, kBlockTokenNum, kFaCached), 640);
}

// Without a replay boundary the mapping is exactly the pre-existing one.
TEST(DeepSeekV41CompressorBuilderTest, StoreLocWithoutFaCachedMatchesPlainMapping) {
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 768, 1, kBlockTokenNum, /*fa_cached=*/0), 768);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1023, 1, kBlockTokenNum, /*fa_cached=*/0), 1023);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1024, 1, kBlockTokenNum, /*fa_cached=*/0), 1024);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1025, 2, kBlockTokenNum, /*fa_cached=*/0), 512);
}

// The boundary itself is a new token: only positions strictly below fa_cached are filtered, and an odd
// boundary still filters purely by position (the caller keeps the ratio-2 pair gate).
TEST(DeepSeekV41CompressorBuilderTest, StoreLocOddFaCachedBoundary) {
  constexpr uint32_t kOddFaCached = 1023;

  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1022, 1, kBlockTokenNum, kOddFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1023, 1, kBlockTokenNum, kOddFaCached), 1023);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1024, 1, kBlockTokenNum, kOddFaCached), 1024);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1025, 2, kBlockTokenNum, kOddFaCached), 512);
}

// A cached boundary that covers the whole extend filters every row (the extend is pure replay), while a
// boundary beyond the sequence is equally harmless.
TEST(DeepSeekV41CompressorBuilderTest, StoreLocFiltersWholeExtend) {
  constexpr uint32_t kFaCached = 1280;  // == end of the tested positions

  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1024, 1, kBlockTokenNum, kFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1279, 1, kBlockTokenNum, kFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1280, 1, kBlockTokenNum, kFaCached), 1280);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1281, 2, kBlockTokenNum, kFaCached), 640);
}

// Block boundaries and the invalid-position path.
TEST(DeepSeekV41CompressorBuilderTest, StoreLocBlockBoundariesAndInvalidPos) {
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, -1, 1, kBlockTokenNum, /*fa_cached=*/0), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, -1, 1, kBlockTokenNum, /*fa_cached=*/512), -1);
  // 512 = first row of block 2 → block_ids[2] * 256 + 0.
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 512, 1, kBlockTokenNum, /*fa_cached=*/0), 512);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 512, 2, kBlockTokenNum, /*fa_cached=*/0), 256);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 255, 1, kBlockTokenNum, /*fa_cached=*/0), 255);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 256, 1, kBlockTokenNum, /*fa_cached=*/0), 256);
}

// ratio 2 pools token pairs, so even positions never store regardless of the FA boundary; the odd
// positions follow the replay filter. PrepareV41Tokens builds the c2 array through exactly this helper.
TEST(DeepSeekV41CompressorBuilderTest, C2StoreLocPairGateAndReplayFilter) {
  // Even positions are always -1, both outside and inside the FA boundary.
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 0, kBlockTokenNum, /*fa_cached=*/0), -1);
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 1024, kBlockTokenNum, /*fa_cached=*/0), -1);
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 1024, kBlockTokenNum, /*fa_cached=*/512), -1);

  // Odd positions follow ResolveV41StoreLoc: filtered below the boundary, mapped above it.
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 511, kBlockTokenNum, /*fa_cached=*/512), -1);
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 513, kBlockTokenNum, /*fa_cached=*/512), 513 / 2);
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 1025, kBlockTokenNum, /*fa_cached=*/0), 1025 / 2);

  // Whole-extend sweep: every even position stays -1; odd positions are filtered exactly below fa_cached.
  for (int pos = 0; pos < 2048; ++pos) {
    const int32_t loc = ResolveV41C2StoreLoc(kBlockIds, pos, kBlockTokenNum, /*fa_cached=*/128);
    if ((pos & 1) == 0) {
      EXPECT_EQ(loc, -1) << "even position " << pos << " must never store";
    } else {
      EXPECT_EQ(loc < 0, pos < 128) << "odd position " << pos << " replay filter mismatch";
    }
  }
}
