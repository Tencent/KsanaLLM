/* Copyright 2026 Tencent Inc. All rights reserved. */
#ifdef ENABLE_DCU
#  include "modules/attention/hygon/hygon_attention_graph_runner.h"
#  include <algorithm>
#  include <cstring>
#  include <limits>
#  include <vector>
#  include "gtest/gtest.h"

namespace ksana_llm {
TEST(DcuAttentionGraphEagerRunnerTest, UsesActualRowsClearsTailAndReusesStableViews) {
  std::vector<float> input(24), output(24, std::numeric_limits<float>::quiet_NaN());
  for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(i);
  Tensor in(MemoryLocation::LOCATION_HOST, TYPE_FP32, {8, 3}, input.data());
  Tensor out(MemoryLocation::LOCATION_HOST, TYPE_FP32, {8, 3}, output.data());
  int attention_calls = 0, clears = 0;
  DcuAttentionGraphEagerRunner runner(
      in, out, 3 * sizeof(float),
      [&](Tensor& x, Tensor& y) {
        EXPECT_EQ(x.GetPtr<void>(), input.data());
        EXPECT_EQ(y.GetPtr<void>(), output.data());
        for (size_t i = 0; i < x.shape[0] * 3; ++i) y.GetPtr<float>()[i] = x.GetPtr<float>()[i] * 2;
        ++attention_calls;
        return Status();
      },
      [&](void* pointer, size_t bytes, const GraphRuntimeContext& context) {
        EXPECT_EQ(pointer, output.data() + context.actual_tokens * 3);
        EXPECT_EQ(bytes, (context.bucket_tokens - context.actual_tokens) * 3 * sizeof(float));
        std::memset(pointer, 0, bytes);
        ++clears;
        return Status();
      });
  for (const size_t actual : {size_t{5}, size_t{7}, size_t{3}, size_t{8}}) {
    std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
    ASSERT_TRUE(runner.Run({actual, 8, nullptr}).OK());
    for (size_t i = 0; i < output.size(); ++i) EXPECT_EQ(output[i], i < actual * 3 ? input[i] * 2 : 0);
    EXPECT_EQ(in.shape, (std::vector<size_t>{8, 3}));  // runner updates its owned view only
  }
  EXPECT_EQ(attention_calls, 4);
  EXPECT_EQ(clears, 3);
}

TEST(DcuAttentionGraphEagerRunnerTest, InvalidContextDoesNotInvokeAttention) {
  std::vector<float> storage(8);
  Tensor tensor(MemoryLocation::LOCATION_HOST, TYPE_FP32, {8, 1}, storage.data());
  int calls = 0;
  DcuAttentionGraphEagerRunner runner(
      tensor, tensor, sizeof(float),
      [&](Tensor&, Tensor&) {
        ++calls;
        return Status();
      },
      [](void*, size_t, const GraphRuntimeContext&) { return Status(); });
  EXPECT_FALSE(runner.Run({0, 8, nullptr}).OK());
  EXPECT_FALSE(runner.Run({9, 8, nullptr}).OK());
  EXPECT_FALSE(runner.Run({8, 16, nullptr}).OK());
  EXPECT_EQ(calls, 0);
}

TEST(DcuAttentionGraphEagerRunnerTest, AttentionAndTailFailuresPropagateWithoutFurtherWork) {
  std::vector<float> storage(8);
  Tensor tensor(MemoryLocation::LOCATION_HOST, TYPE_FP32, {8, 1}, storage.data());
  int clears = 0;
  DcuAttentionGraphEagerRunner bad_attention(
      tensor, tensor, sizeof(float), [](Tensor&, Tensor&) { return Status(RET_INFER_FAILED, "attention failure"); },
      [&](void*, size_t, const GraphRuntimeContext&) {
        ++clears;
        return Status();
      });
  EXPECT_EQ(bad_attention.Run({5, 8, nullptr}).GetCode(), RET_INFER_FAILED);
  EXPECT_EQ(clears, 0);
  DcuAttentionGraphEagerRunner bad_tail(
      tensor, tensor, sizeof(float), [](Tensor&, Tensor&) { return Status(); },
      [](void*, size_t, const GraphRuntimeContext&) { return Status(RET_RUNTIME_FAILED, "tail failure"); });
  EXPECT_EQ(bad_tail.Run({5, 8, nullptr}).GetCode(), RET_RUNTIME_FAILED);
}
}  // namespace ksana_llm
#endif
