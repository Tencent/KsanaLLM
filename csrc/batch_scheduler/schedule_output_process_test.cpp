/* Copyright 2026 Tencent Inc.
==============================================================================*/

#include "batch_scheduler/schedule_output_process.h"

#include <vector>

#include "runtime/schedule_output.h"
#include "test.h"

namespace ksana_llm {
namespace {

TEST(MergeScheduleInfoForWorkers, FlattensNestedFinishIdsPerDp) {
  ScheduleOutput dp0;
  ScheduleOutput dp1;
  ScheduleOutput merged;

  dp0.finish_req_ids = {{10, 11}};
  dp1.finish_req_ids = {{}, {20, 21}};
  dp1.recompute_req_ids = {{}, {30}};

  MergeScheduleInfoForWorkers({&dp0, &dp1}, merged);

  ASSERT_EQ(merged.finish_req_ids.size(), 2u);
  EXPECT_EQ(merged.finish_req_ids[0], (std::vector<int64_t>{10, 11}));
  EXPECT_EQ(merged.finish_req_ids[1], (std::vector<int64_t>{20, 21}));
  ASSERT_EQ(merged.recompute_req_ids.size(), 2u);
  EXPECT_TRUE(merged.recompute_req_ids[0].empty());
  EXPECT_EQ(merged.recompute_req_ids[1], (std::vector<int64_t>{30}));
  EXPECT_TRUE(dp0.finish_req_ids.empty());
  EXPECT_TRUE(dp1.finish_req_ids.empty());
  EXPECT_TRUE(dp1.recompute_req_ids.empty());
}

}  // namespace
}  // namespace ksana_llm
