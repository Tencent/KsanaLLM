/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "batch_scheduler/request_finish_checker.h"

#include <chrono>
#include <future>
#include <memory>
#include <mutex>

#include "gtest/gtest.h"

#include "runtime/executor_infer_request.h"
#include "runtime/infer_request.h"
#include "runtime/speculative/common/draft_generator_interface.h"
#include "utils/request.h"

namespace ksana_llm {

TEST(RequestFinishCheckerTest, CompactAndOrdinaryScorePlaceholdersRetireWithTheSameTokenAccounting) {
  for (int eos : {0, 7}) {
    for (size_t placeholder_count : {size_t{1}, size_t{3}}) {
      auto input = std::make_shared<KsanaPythonInput>();
      input->input_tokens = {1, 2, 3, 4};
      input->sampling_config.max_new_tokens = 1;
      input->sampling_config.stop_token_ids = {eos};
      TargetDescribe target;
      target.slice_pos = {{0, 2}};
      target.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
      input->request_target["logits"] = target;
      auto request = std::make_shared<Request>(input, nullptr);
      auto req = std::make_shared<InferRequest>(request, 0);
      req->ResetPrefillingTokens();
      auto workload = req->GetRemainingWorkload();
      req->SetPlanningWorkload(workload);
      req->SetPlanningTask();
      req->LaunchPlanningTask();

      auto sampled = std::make_shared<ExecutorInferRequest>();
      sampled->logits_custom_length = req->logits_custom_length;
      sampled->sampling_result_tokens.assign(placeholder_count, 0);
      ASSERT_EQ(DefaultFilterDraftTokens(sampled), 0u);
      ASSERT_EQ(sampled->generated_tokens, (std::vector<int>{0}));
      req->generated_tokens = sampled->generated_tokens;
      EXPECT_TRUE(req->UpdateAfterInflightTaskFinished());
      req->ResetInflightTask();
      BatchSchedulerConfig config;
      config.max_token_len = 64;
      EXPECT_TRUE(IsRequestFinished(req, config));
      EXPECT_EQ(req->finish_reason, eos == 0 ? "stop" : "length");
      EXPECT_EQ(req->output_tokens.size() - req->input_tokens.size(), 1u);
      EXPECT_EQ(req->GetRemainingWorkload().prefill_token_num, 0u);
      EXPECT_EQ(req->GetRemainingWorkload().generated_token_num, 1u);
      EXPECT_FALSE(req->HasInflightTask());
    }
  }
}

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
