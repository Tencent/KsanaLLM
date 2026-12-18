/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include "runtime/prompt_score.h"

#include <gtest/gtest.h>

namespace ksana_llm {

TEST(PromptScoreTest, CompactScoresRequireDefaultScheduler) {
  BatchSchedulerConfig scheduler;
  scheduler.scheduler_type = SchedulerType::DEFAULT;
  scheduler.split_fuse_token_num = 0;
  scheduler.ptp_step_num = 0;
  scheduler.max_token_len = 64;
  scheduler.max_step_token_num = 8192;
  RuntimeConfig runtime;
  runtime.parallel_basic_config.tensor_parallel_size = 1;
  runtime.mtp_step_num = 0;
  runtime.enable_speculative_decoding = false;

  EXPECT_EQ(CanUseCompactTokenId(scheduler, runtime), GetPromptScoreKernels() != nullptr);
  scheduler.scheduler_type = SchedulerType::EVENT_DRIVEN;
  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime));
}

TEST(PromptScoreTest, OptionalOperationsKeepOrdinaryLogitsWhenAbsent) {
  BatchSchedulerConfig scheduler;
  scheduler.scheduler_type = SchedulerType::DEFAULT;
  scheduler.split_fuse_token_num = 0;
  scheduler.ptp_step_num = 0;
  scheduler.max_token_len = 64;
  scheduler.max_step_token_num = 8192;
  RuntimeConfig runtime;
  runtime.parallel_basic_config.tensor_parallel_size = 1;
  runtime.mtp_step_num = 0;
  runtime.enable_speculative_decoding = false;

  TargetDescribe target;
  target.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  target.slice_pos = {{0, 0}};
  target.cutoff_layer.clear();
  const std::unordered_map<std::string, TargetDescribe> targets{{"logits", target}};
  SamplingConfig sampling;
  sampling.max_new_tokens = 1;
  ASSERT_TRUE(CanUseCompactPromptScore(targets, &sampling, true));

  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime, nullptr));
  EXPECT_FALSE(CanUseCompactPromptScore(targets, &sampling, CanUseCompactTokenId(scheduler, runtime, nullptr)));
  const PromptScoreKernels incomplete{PromptScoreProbabilities, nullptr};
  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime, &incomplete));

  const PromptScoreKernels* kernels = GetPromptScoreKernels();
  if (kernels != nullptr) {
    EXPECT_EQ(kernels->probabilities, PromptScoreProbabilities);
    EXPECT_EQ(kernels->expand, PromptScoreExpand);
  }
  EXPECT_EQ(CanUseCompactPromptScore(targets, &sampling, CanUseCompactTokenId(scheduler, runtime)), kernels != nullptr);
}

TEST(PromptScoreTest, UnsupportedRuntimesKeepOrdinaryLogits) {
  BatchSchedulerConfig scheduler;
  scheduler.scheduler_type = SchedulerType::DEFAULT;
  scheduler.split_fuse_token_num = 0;
  scheduler.ptp_step_num = 0;
  scheduler.max_token_len = 64;
  scheduler.max_step_token_num = 8192;
  RuntimeConfig runtime;
  runtime.parallel_basic_config.tensor_parallel_size = 1;
  runtime.mtp_step_num = 0;
  runtime.enable_speculative_decoding = false;

  runtime.parallel_basic_config.tensor_parallel_size = 2;
  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime));
  runtime.parallel_basic_config.tensor_parallel_size = 1;
  runtime.mtp_step_num = 3;
  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime));
  runtime.mtp_step_num = 0;
  runtime.enable_speculative_decoding = true;
  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime));
  runtime.enable_speculative_decoding = false;
  scheduler.split_fuse_token_num = 32;
  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime));
  scheduler.split_fuse_token_num = 0;
  scheduler.ptp_step_num = 1;
  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime));
  scheduler.ptp_step_num = 0;
  scheduler.max_token_len = scheduler.max_step_token_num + 1;
  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime));
}

}  // namespace ksana_llm
