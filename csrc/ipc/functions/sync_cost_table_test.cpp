/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ipc/functions/sync_cost_table.h"

#include <gtest/gtest.h>

#include <memory>
#include <utility>

#include "runtime/cost_table.h"

namespace ksana_llm {
namespace {

class SyncCostTableTest : public ::testing::Test {
 protected:
  void SetUp() override {
    saved_ = DSparkCostTableStore::Get();
    CostTable costs;
    ASSERT_TRUE(costs.Put(2, 2, 100).OK());
    DSparkCostTableStore::Publish(std::move(costs));
    previous_ = DSparkCostTableStore::Get();
  }

  void TearDown() override { DSparkCostTableStore::Publish(*saved_); }

  Status Sync(const SyncCostTableRequest& request) { return callable_.Call(&request, &response_, &context_); }

  void ExpectPreviousTable() {
    const auto current = DSparkCostTableStore::Get();
    EXPECT_EQ(current, previous_);
    EXPECT_EQ(current->Values(), previous_->Values());
    int64_t ns = 0;
    ASSERT_TRUE(current->Get(2, 2, ns));
    EXPECT_EQ(ns, 100);
  }

  std::shared_ptr<const CostTable> saved_;
  std::shared_ptr<const CostTable> previous_;
  SyncCostTableCallable callable_;
  SyncCostTableResponse response_;
  IpcContext context_{};
};

TEST_F(SyncCostTableTest, RejectsMismatchedCountsAndPreservesPreviousTable) {
  SyncCostTableRequest request;
  request.keys = {1, 2};
  request.values = {200};
  EXPECT_EQ(Sync(request).GetCode(), RET_INVALID_ARGUMENT);
  ExpectPreviousTable();

  request.keys = {1};
  request.values = {200, 300};
  EXPECT_EQ(Sync(request).GetCode(), RET_INVALID_ARGUMENT);
  ExpectPreviousTable();
}

TEST_F(SyncCostTableTest, RejectsInvalidEntriesWithoutPublishingPartialTable) {
  for (const auto& [key, ns] : {std::pair<size_t, int64_t>{0, 100},
                                {size_t{4} << 32, 100},
                                {(size_t{4} << 32) | 1, 100},
                                {1, 0},
                                {1, -100},
                                {(size_t{2} << 32) | 2, 0},
                                {(size_t{2} << 32) | 2, -100}}) {
    SyncCostTableRequest request;
    // Process a valid replacement before the invalid entry to test whole-sync rejection.
    request.keys = {(size_t{2} << 32) | 2, key};
    request.values = {200, ns};
    EXPECT_EQ(Sync(request).GetCode(), RET_INVALID_ARGUMENT);
    ExpectPreviousTable();
  }
}

TEST_F(SyncCostTableTest, ValidSyncAfterRejectionPublishesBothTableFormats) {
  SyncCostTableRequest request;
  request.keys = {0};
  request.values = {100};
  EXPECT_EQ(Sync(request).GetCode(), RET_INVALID_ARGUMENT);

  for (const bool legacy : {false, true}) {
    request.keys =
        legacy ? std::vector<size_t>{2, 4} : std::vector<size_t>{(size_t{2} << 32) | 2, (size_t{2} << 32) | 4};
    request.values = {200, 400};
    ASSERT_TRUE(Sync(request).OK());
    const auto current = DSparkCostTableStore::Get();
    EXPECT_NE(current, previous_);
    EXPECT_EQ(current->Values().size(), 2);
    int64_t ns = 0;
    ASSERT_TRUE(current->Get(2, 2, ns));
    EXPECT_EQ(ns, 200);
    ASSERT_TRUE(current->Get(2, 4, ns));
    EXPECT_EQ(ns, 400);
  }
}

}  // namespace
}  // namespace ksana_llm
