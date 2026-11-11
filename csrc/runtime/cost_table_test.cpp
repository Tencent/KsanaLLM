/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/cost_table.h"

#include <gtest/gtest.h>

#include <atomic>
#include <limits>
#include <thread>

namespace ksana_llm {
namespace {

TEST(CostTableTest, RejectsInvalidEntriesWithoutChangingExistingCosts) {
  CostTable costs;
  ASSERT_TRUE(costs.Put(2, 2, 100).OK());
  EXPECT_EQ(costs.PutEncoded(0, 100).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(costs.Put(0, 2, 100).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(costs.Put(3, 2, 100).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(costs.Put(size_t{UINT32_MAX} + 1, size_t{UINT32_MAX} + 1, 100).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(costs.Put(1, size_t{UINT32_MAX} + 1, 100).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(costs.PutEncoded((size_t{4} << 32) | 1, 100).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(costs.PutEncoded(size_t{4} << 32, 100).GetCode(), RET_INVALID_ARGUMENT);
  for (const int64_t invalid_ns : {0, -100}) {
    EXPECT_EQ(costs.PutEncoded(1, invalid_ns).GetCode(), RET_INVALID_ARGUMENT);
    EXPECT_EQ(costs.Put(2, 2, invalid_ns).GetCode(), RET_INVALID_ARGUMENT);
    EXPECT_EQ(costs.PutEncoded((size_t{2} << 32) | 2, invalid_ns).GetCode(), RET_INVALID_ARGUMENT);
  }
  EXPECT_EQ(costs.Values().size(), 1);
  int64_t ns = 0;
  ASSERT_TRUE(costs.Get(2, 2, ns));
  EXPECT_EQ(ns, 100);
}

TEST(CostTableTest, LegacyQueriesValidateShapesBeforeFallback) {
  CostTable legacy;
  legacy.PutEncoded(2, 100);
  int64_t ns = 0;
  ASSERT_TRUE(legacy.Get(2, 2, ns));
  EXPECT_EQ(ns, 100);
  EXPECT_FALSE(legacy.Get(0, 2, ns));
  EXPECT_FALSE(legacy.Get(3, 2, ns));
  EXPECT_FALSE(legacy.Get(size_t{UINT32_MAX} + 1, 2, ns));
  EXPECT_FALSE(legacy.Get(1, size_t{UINT32_MAX} + 1, ns));
  EXPECT_FALSE(legacy.Get(1, 3, ns));
}

TEST(CostTableTest, EqualWidthEndpointQueriesDoNotRoundOutsideTheCurve) {
  CostTable costs;
  costs.Put(7, 7, 100);
  costs.Put(7, 29, 200);
  costs.Put(21, 21, 300);
  costs.Put(21, 87, 500);
  int64_t ns = 0;
  ASSERT_TRUE(costs.Get(14, 58, ns));
  EXPECT_EQ(ns, 350);
  ASSERT_TRUE(costs.Get(14, 14, ns));
  EXPECT_EQ(ns, 200);
  EXPECT_FALSE(costs.Get(14, 59, ns));
  EXPECT_FALSE(costs.Get(14, 13, ns));
}

TEST(CostTableTest, InterpolatesFractionalTokenCoordinatesAtEqualWidth) {
  CostTable costs;
  costs.Put(2, 2, 100);
  costs.Put(2, 4, 160);
  costs.Put(4, 4, 300);
  costs.Put(4, 8, 500);
  int64_t ns = 0;
  ASSERT_TRUE(costs.Get(3, 6, ns));
  EXPECT_EQ(ns, 330);
  ASSERT_TRUE(costs.Get(3, 4, ns));
  EXPECT_EQ(ns, 244);  // Each interpolation stage rounds to integer nanoseconds.
  EXPECT_FALSE(costs.Get(5, 5, ns));
  EXPECT_FALSE(costs.Get(3, 7, ns));
}

TEST(CostTableTest, TokenScalingSupportsTheFullShapeRange) {
  CostTable costs;
  const size_t max_shape = UINT32_MAX;
  costs.Put(max_shape - 2, max_shape - 2, 100);
  costs.Put(max_shape, max_shape, 300);
  int64_t ns = 0;
  ASSERT_TRUE(costs.Get(max_shape - 1, max_shape - 1, ns));
  EXPECT_EQ(ns, 200);
  // The requested width is just above one and must not be rounded down to it.
  EXPECT_FALSE(costs.Get(max_shape - 1, max_shape, ns));
}

TEST(CostTableTest, InterpolationPreservesLargePositiveLatencies) {
  CostTable costs;
  const int64_t max_ns = std::numeric_limits<int64_t>::max();
  costs.Put(1, 1, 1);
  costs.Put(1, 3, max_ns);
  int64_t ns = 0;
  ASSERT_TRUE(costs.Get(1, 2, ns));
  EXPECT_EQ(ns, max_ns / 2 + 1);
  costs.Put(1, 1, max_ns - 10);
  ASSERT_TRUE(costs.Get(1, 2, ns));
  EXPECT_EQ(ns, max_ns - 5);
}

TEST(CostTableTest, EncodedEntriesRoundTripBothTableFormats) {
  for (const bool legacy : {false, true}) {
    CostTable original;
    if (legacy) {
      ASSERT_TRUE(original.PutEncoded(2, 100).OK());
      ASSERT_TRUE(original.PutEncoded(3, 200).OK());
    } else {
      original.Put(2, 2, 100);
      original.Put(2, 4, 200);
      original.Put(4, 4, 300);
      original.Put(4, 8, 500);
    }
    CostTable received;
    for (const auto& [key, value] : original.Values()) ASSERT_TRUE(received.PutEncoded(key, value).OK());
    EXPECT_EQ(received.Values(), original.Values());
    int64_t expected_ns = 0, received_ns = 0;
    ASSERT_TRUE(original.Get(2, 3, expected_ns));
    ASSERT_TRUE(received.Get(2, 3, received_ns));
    EXPECT_EQ(received_ns, expected_ns);
  }
}

TEST(CostTableStoreTest, PublishingKeepsEarlierSnapshotsAlive) {
  const auto saved = DSparkCostTableStore::Get();
  CostTable first;
  first.Put(1, 1, 100);
  DSparkCostTableStore::Publish(std::move(first));
  const auto earlier = DSparkCostTableStore::Get();
  CostTable second;
  second.Put(1, 1, 200);
  DSparkCostTableStore::Publish(std::move(second));
  const auto current = DSparkCostTableStore::Get();
  int64_t ns = 0;
  EXPECT_NE(earlier, current);
  EXPECT_TRUE(earlier->Get(1, 1, ns));
  EXPECT_EQ(ns, 100);
  EXPECT_TRUE(current->Get(1, 1, ns));
  EXPECT_EQ(ns, 200);
  DSparkCostTableStore::Publish(*saved);
}

TEST(CostTableStoreTest, ConcurrentReadersObserveCompleteSnapshots) {
  const auto saved = DSparkCostTableStore::Get();
  const auto publish = [](int64_t ns) {
    CostTable costs;
    costs.Put(1, 1, ns);
    costs.Put(1, 2, ns * 2);
    DSparkCostTableStore::Publish(std::move(costs));
  };
  publish(100);
  std::atomic<bool> start{false};
  std::atomic<bool> valid{true};
  const auto read = [&] {
    while (!start.load()) std::this_thread::yield();
    for (size_t i = 0; i < 1000; ++i) {
      const auto snapshot = DSparkCostTableStore::Get();
      int64_t base = 0, full = 0;
      if (!snapshot->Get(1, 1, base) || !snapshot->Get(1, 2, full) || full != base * 2) valid.store(false);
    }
  };
  std::thread reader1(read), reader2(read);
  start.store(true);
  for (int64_t i = 100; i < 300; ++i) publish(i);
  reader1.join();
  reader2.join();
  EXPECT_TRUE(valid.load());
  DSparkCostTableStore::Publish(*saved);
}

}  // namespace
}  // namespace ksana_llm
