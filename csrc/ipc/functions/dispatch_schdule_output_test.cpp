/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include "ipc/functions/dispatch_schdule_output.h"

#include <memory>

#include "test.h"
#include "utils/blocking_queue.h"

namespace ksana_llm {
namespace {

TEST(DispatchScheduleOutputCallableTest, RoutesFullAndCompactMessagesToSeparateQueues) {
  auto schedule_queue = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  auto handoff_queue = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  DispatchScheduleOutputCallable callable;
  callable.SetRecvQueues(schedule_queue, handoff_queue);

  DispatchScheduleOutputRequest full_request;
  full_request.schedule_output = std::make_shared<ScheduleOutput>();
  full_request.schedule_output->schedule_id = 10;
  EXPECT_TRUE(callable.Call(&full_request, nullptr, nullptr).OK());
  EXPECT_EQ(schedule_queue->Get(), full_request.schedule_output);
  EXPECT_TRUE(handoff_queue->Empty());

  DispatchScheduleOutputRequest compact_request;
  compact_request.schedule_output = std::make_shared<ScheduleOutput>();
  compact_request.schedule_output->schedule_id = 11;
  compact_request.schedule_output->build_ahead_tokens = {{42, 7}};
  EXPECT_TRUE(callable.Call(&compact_request, nullptr, nullptr).OK());
  EXPECT_EQ(handoff_queue->Get(), compact_request.schedule_output);
  EXPECT_TRUE(schedule_queue->Empty());
}

}  // namespace
}  // namespace ksana_llm
