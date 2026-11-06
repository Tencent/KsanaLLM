/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "batch_scheduler/request_finish_checker.h"

#include <chrono>
#include <future>
#include <memory>
#include <mutex>

#include "gtest/gtest.h"

#include "runtime/infer_request.h"
#include "utils/request.h"

namespace ksana_llm {
// 输出线程持有快照锁时，结束原因写入必须等待同一把锁。
TEST(RequestFinishCheckerTest, FinishReasonWriteWaitsForOutputSnapshot) {
  auto input = std::make_shared<KsanaPythonInput>();
  input->input_tokens = {10, 11};
  input->sampling_config.max_new_tokens = 1;
  auto request = std::make_shared<Request>(input, nullptr);
  auto req = std::make_shared<InferRequest>(request, 0);
  req->output_tokens.push_back(12);
  BatchSchedulerConfig config;
  config.max_token_len = 20;
  std::unique_lock<std::mutex> reader_lock(req->output_mutex);
  std::promise<void> started;
  auto writer = std::async(std::launch::async, [&] {
    started.set_value();
    return IsRequestFinished(req, config);
  });
  started.get_future().wait();
  const auto state = writer.wait_for(std::chrono::milliseconds(50));
  reader_lock.unlock();
  EXPECT_EQ(state, std::future_status::timeout);
  EXPECT_TRUE(writer.get());
  EXPECT_EQ(req->finish_reason, "length");
}

}  // namespace ksana_llm
