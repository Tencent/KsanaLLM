/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "test.h"
#include "utils/logger.h"

using namespace ksana_llm;

namespace {

// A fresh prefill request: `len` forwarding tokens, nothing cached, so
// GetInputIdsLength() == len.
ForwardRequest MakePrefillRequest(size_t len) {
  ForwardRequest req;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(len, 0);
  req.kv_cached_token_num = 0;
  req.prefix_cache_len = 0;
  return req;
}

}  // namespace

// Covers the row layout of the reserved decoder SWA bounded replay interface. The layout is
// the part that does not depend on the attention internals, so it is pinned here before the
// runtime flag is ever allowed on.
class DeepSeekV41LateLayerTailTest : public testing::Test {
 protected:
  void SetUp() override { InitLoguru(); }
};

// A prompt that fits in the window keeps every row and starts at row 0.
TEST_F(DeepSeekV41LateLayerTailTest, ShortPromptKeepsAllRows) {
  std::vector<ForwardRequest> reqs{MakePrefillRequest(5)};

  LateLayerTailLayout layout;
  const Status status = BuildLateLayerTailLayout(reqs, 128, layout);
  ASSERT_TRUE(status.OK()) << status.ToString();

  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{5}));
  EXPECT_EQ(layout.tail_starts, (std::vector<int32_t>{0}));
  EXPECT_EQ(layout.token_indices, (std::vector<int64_t>{0, 1, 2, 3, 4}));
  EXPECT_EQ(layout.total_tail_tokens, 5u);
  EXPECT_FALSE(layout.Empty());
}

// A prompt longer than the window keeps only its last `window` rows, and tail_starts carries
// the window lower bound so the SWA page-index build does not replay from row 0.
TEST_F(DeepSeekV41LateLayerTailTest, LongPromptKeepsSlidingWindowTail) {
  std::vector<ForwardRequest> reqs{MakePrefillRequest(300)};

  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());

  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{128}));
  EXPECT_EQ(layout.tail_starts, (std::vector<int32_t>{172}));
  ASSERT_EQ(layout.token_indices.size(), 128u);
  EXPECT_EQ(layout.total_tail_tokens, 128u);
  // Rows are the tail of the request, and stay absolute (no rebasing to 0).
  EXPECT_EQ(layout.token_indices.front(), 172);
  EXPECT_EQ(layout.token_indices.back(), 299);
}

// Requests are packed back to back, so a request that is fully kept shifts the next one's
// offsets: the tail of a request is absolute within the batch, not within the request.
TEST_F(DeepSeekV41LateLayerTailTest, BatchedRequestsKeepPerRequestTail) {
  std::vector<ForwardRequest> reqs{MakePrefillRequest(5), MakePrefillRequest(300)};

  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());

  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{5, 128}));
  EXPECT_EQ(layout.tail_starts, (std::vector<int32_t>{0, 172}));
  EXPECT_EQ(layout.total_tail_tokens, 133u);
  ASSERT_EQ(layout.token_indices.size(), 133u);
  // First request: all 5 rows.
  EXPECT_EQ(layout.token_indices.front(), 0);
  EXPECT_EQ(layout.token_indices[4], 4);
  // Second request starts at row 5 of the batch; its tail therefore starts at 5 + 172.
  EXPECT_EQ(layout.token_indices[5], 177);
  EXPECT_EQ(layout.token_indices.back(), 5 + 299);
}

// A zero window would make every request contribute nothing, which is never a valid request.
TEST_F(DeepSeekV41LateLayerTailTest, ZeroWindowIsRejected) {
  std::vector<ForwardRequest> reqs{MakePrefillRequest(5)};

  LateLayerTailLayout layout;
  const Status status = BuildLateLayerTailLayout(reqs, 0, layout);
  EXPECT_FALSE(status.OK());
  EXPECT_TRUE(layout.Empty());
}

// Reusing a layout must not leave the previous batch's rows behind.
TEST_F(DeepSeekV41LateLayerTailTest, RebuildClearsPreviousLayout) {
  LateLayerTailLayout layout;
  std::vector<ForwardRequest> long_reqs{MakePrefillRequest(300)};
  ASSERT_TRUE(BuildLateLayerTailLayout(long_reqs, 128, layout).OK());
  ASSERT_EQ(layout.total_tail_tokens, 128u);

  std::vector<ForwardRequest> short_reqs{MakePrefillRequest(3)};
  ASSERT_TRUE(BuildLateLayerTailLayout(short_reqs, 128, layout).OK());

  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{3}));
  EXPECT_EQ(layout.tail_starts, (std::vector<int32_t>{0}));
  EXPECT_EQ(layout.token_indices, (std::vector<int64_t>{0, 1, 2}));
  EXPECT_EQ(layout.total_tail_tokens, 3u);
}

// No requests is a no-op, not a failure: a step can legitimately have no prefill batch.
TEST_F(DeepSeekV41LateLayerTailTest, EmptyBatchProducesEmptyLayout) {
  std::vector<ForwardRequest> reqs;

  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  EXPECT_TRUE(layout.Empty());
  EXPECT_EQ(layout.total_tail_tokens, 0u);
}
