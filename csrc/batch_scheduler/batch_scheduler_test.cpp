/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "batch_scheduler/batch_scheduler_test.h"

#include <exception>
#include <memory>
#include <thread>

#include "profiler/timer.h"
#include "runtime/prompt_score.h"
#include "utils/logger.h"
#include "utils/singleton.h"

using namespace ksana_llm;

TEST(PromptScoreModeTest, RecognizesCompactTokenIdRequest) {
  SamplingConfig config;
  config.max_new_tokens = 1;
  TargetDescribe target;
  target.cutoff_layer.clear();
  target.slice_pos = {{0, 28}};
  target.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  std::unordered_map<std::string, TargetDescribe> targets{{"logits", target}};
  EXPECT_TRUE(CanUseCompactPromptScore(targets, &config));
}

TEST(PromptScoreModeTest, PreservesNonDefaultSamplingAndAdditionalTargets) {
  SamplingConfig config;
  config.max_new_tokens = 1;
  TargetDescribe target;
  target.cutoff_layer.clear();
  target.slice_pos = {{0, 28}};
  target.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  std::unordered_map<std::string, TargetDescribe> targets{{"logits", target}};
  for (int choice = 0; choice < 6; ++choice) {
    auto modified = config;
    if (choice == 0) modified.temperature = 0.8f;
    if (choice == 1) modified.repetition_penalty = 1.1f;
    if (choice == 2) modified.max_new_tokens = 2;
    if (choice == 3) modified.no_repeat_ngram_size = 2;
    if (choice == 4) modified.enable_structured_output = true;
    if (choice == 5) modified.num_beams = 2;
    EXPECT_FALSE(CanUseCompactPromptScore(targets, &modified));
  }
  targets["logits"].input_top_logprobs_num = 1;
  EXPECT_FALSE(CanUseCompactPromptScore(targets, &config));
  targets["logits"].input_top_logprobs_num = 0;
  targets["logits"].cutoff_layer = {0};
  EXPECT_FALSE(CanUseCompactPromptScore(targets, &config));
  targets["logits"].cutoff_layer.clear();
  targets["layernorm"] = target;
  EXPECT_FALSE(CanUseCompactPromptScore(targets, &config));
}

TEST(PromptScoreModeTest, PreservesLegacyPathForSplitCapableInputLimits) {
  BatchSchedulerConfig scheduler;
  RuntimeConfig runtime{};
  runtime.parallel_basic_config.tensor_parallel_size = 1;
  runtime.mtp_step_num = 0;
  runtime.enable_speculative_decoding = false;
  scheduler.split_fuse_token_num = 0;
  scheduler.ptp_step_num = 0;
  scheduler.max_step_token_num = 8192;
  scheduler.max_token_len = 8193;
  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime));
  scheduler.max_token_len = 64;
  EXPECT_EQ(CanUseCompactTokenId(scheduler, runtime), GetPromptScoreKernels() != nullptr);
  scheduler.ptp_step_num = 1;
  EXPECT_FALSE(CanUseCompactTokenId(scheduler, runtime));
}

TEST(PromptScoreModeTest, IncompatibleLayoutsRetainTheOrdinaryPath) {
  BatchSchedulerConfig scheduler;
  scheduler.max_token_len = scheduler.max_step_token_num = 64;
  RuntimeConfig runtime{};
  const bool available = CanUseCompactTokenId(scheduler, runtime);
  EXPECT_EQ(available, GetPromptScoreKernels() != nullptr);
  for (int feature = 0; feature < 7; ++feature) {
    auto incompatible = runtime;
    if (feature == 0) incompatible.enable_prefix_caching = true;
    if (feature == 1) incompatible.enable_flexible_caching = true;
    if (feature == 2) incompatible.linear_attn_snapshot_enabled = true;
    if (feature == 3) incompatible.parallel_basic_config.attn_data_parallel_size = 2;
    if (feature == 4) incompatible.parallel_basic_config.attn_cp_size = 2;
    if (feature == 5) incompatible.parallel_basic_config.dcp_size = 2;
    if (feature == 6) incompatible.separate_prefill_decode = true;
    EXPECT_FALSE(CanUseCompactTokenId(scheduler, incompatible)) << feature;
  }
}

TEST(PromptScoreModeTest, RefitRetainsTheOrdinaryPathWithoutChangingTheRequestedReduction) {
  SamplingConfig config;
  config.max_new_tokens = 1;
  config.length_penalty = 2.0f;  // Beam scoring does not run for this single prefill score.
  TargetDescribe target;
  target.cutoff_layer.clear();
  target.slice_pos = {{0, 1}};
  target.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  std::unordered_map<std::string, TargetDescribe> targets{{"logits", target}};
  EmbeddingSlice refit;
  EXPECT_TRUE(CanUseCompactPromptScore(targets, &config, true, &refit));
  refit.pos = {0};
  EXPECT_FALSE(CanUseCompactPromptScore(targets, &config, true, &refit));
  EXPECT_EQ(targets.at("logits").token_reduce_mode, TokenReduceMode::GATHER_TOKEN_ID);
}

TEST(PromptScoreModeTest, TargetTokensPreserveOrdinaryColumnZeroMapping) {
  const std::vector<int> input{1, 7, -1, 8, 99};
  EXPECT_EQ(PromptScoreTargetToken(input, 0, 8), 7);
  for (size_t position : {size_t{1}, size_t{2}, size_t{3}, size_t{4}, size_t{5}}) {
    EXPECT_EQ(PromptScoreTargetToken(input, position, 8), 0) << position;
  }
  EXPECT_EQ(PromptScoreTargetToken({}, 0, 8), 0);
}

class BatchSchedulerTest : public BaseSchedulerTest {
 protected:
  void InitScheduleProcessor() override {
    auto batch_scheduler =
        std::make_shared<BatchScheduler>(batch_scheduler_config_, runtime_config_, schedule_output_pool_);
    batch_scheduler->SetCacheManager(cache_manager, 0);
    schedule_processor_ = std::make_shared<ScheduleProcessor>(batch_scheduler_config_.enable_async,
                                                              batch_scheduler_config_.max_pp_batch_num);
    schedule_processor_->Initialize(batch_scheduler);
  }
};

#ifdef ENABLE_DCU
TEST(PromptScoreAdmissionTest, CompactPromptScoreIsNotLimitedByRequestBatchSize) {
  // A single request can ask for one prompt-score per input transition even
  // when max_batch_size is smaller than 29. The chunked DCU LM head never
  // retains those 29 full-vocabulary rows simultaneously.
  BatchSchedulerConfig config;
  config.max_batch_size = 8;
  config.max_token_len = 64;
  config.max_step_token_num = 64;
  config.max_waiting_queue_len = 8;
  RuntimeConfig runtime;
  runtime.parallel_basic_config.tensor_parallel_size = 1;
  runtime.parallel_basic_config.attn_data_parallel_size = 1;
  BatchScheduler scheduler(config, runtime, std::make_shared<ScheduleOutputPool>());

  SamplingConfig sampling_config;
  sampling_config.max_new_tokens = 1;
  auto request = std::make_shared<Request>(123, std::vector<int>(30, 1), sampling_config);
  request->logits_custom_length = 29;
  TargetDescribe target;
  target.cutoff_layer.clear();
  target.slice_pos = {{0, 28}};
  target.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  request->request_target["logits"] = target;

  auto infer_request = std::make_shared<InferRequest>(request, 0);
  std::vector<std::shared_ptr<InferRequest>> group{infer_request};
  const auto status = scheduler.AddInferRequest(group);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
}
#endif

TEST_F(BatchSchedulerTest, SwaBasicTokenGenerationTest) {
  // SWA enabled, prefix cache disabled.
  // DefaultResultCheckHook uses GenerateFakeTokens with sliding_window_size_, which mirrors
  // the SWA-aware token generation in RunAStep, so output correctness is fully verified.
  sliding_window_size_ = 12;  // = 2 * block_token_num (block_token_num=6)
  enable_prefix_cache_ = false;
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;
  ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
  hooks.push_back(&default_hook);

  // Run requests one by one
  int request_num = 30;
  int client_num = 1;
  int max_expect_output_num = 100;
  int max_input_num = 400;
  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, 1, max_expect_output_num, 1, max_input_num, req_list);
  tester.InitRequestInfoListByDefault(req_list);
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks);
}

TEST_F(BatchSchedulerTest, SwaPrefixCacheBasicTokenGenerationTest) {
  // SWA enabled, prefix cache enabled.
  // Verify that all requests complete with both SWA and prefix caching.
  sliding_window_size_ = 12;  // = 2 * block_token_num (block_token_num=6)
  enable_prefix_cache_ = true;
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;
  ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
  hooks.push_back(&default_hook);

  // Run requests one by one
  int request_num = 30;
  int client_num = 1;
  int max_expect_output_num = 100;
  int max_input_num = 400;
  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, 1, max_expect_output_num, 1, max_input_num, req_list);
  tester.InitRequestInfoListByDefault(req_list);
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks);
}

TEST_F(BatchSchedulerTest, SwaPrefixCacheNoCachePressureTest) {
  // SWA enabled, prefix cache enabled, parallel requests.
  // Verify that all requests complete and no recompute is triggered.
  sliding_window_size_ = 12;  // = 2 * block_token_num (block_token_num=6)
  enable_prefix_cache_ = true;
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;
  ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
  hooks.push_back(&default_hook);

  // Run requests in parallel; input and max output token are limited so recompute is not triggered.
  int request_num = 100;
  int client_num = 10;
  int max_expect_output_num = 40;
  int max_input_num = 60;
  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, 1, max_expect_output_num, 1, max_input_num, req_list);
  tester.InitRequestInfoListByDefault(req_list);
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks);
}

TEST_F(BatchSchedulerTest, SwaNoCachePressureTest) {
  // SWA enabled, prefix cache disabled, parallel requests.
  // Verify that all requests complete and no recompute is triggered.
  sliding_window_size_ = 12;  // = 2 * block_token_num (block_token_num=6)
  enable_prefix_cache_ = false;
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;
  ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
  hooks.push_back(&default_hook);

  // Run requests in parallel; input and max output token are limited so recompute is not triggered.
  int request_num = 100;
  int client_num = 10;
  int max_expect_output_num = 40;
  int max_input_num = 60;
  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, 1, max_expect_output_num, 1, max_input_num, req_list);
  tester.InitRequestInfoListByDefault(req_list);
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks);
}

TEST_F(BatchSchedulerTest, BasicTokenGenerationTest) {
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;
  ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
  hooks.push_back(&default_hook);

  // Run requests one by one
  int request_num = 30;
  int client_num = 1;
  int max_expect_output_num = 100;
  int max_input_num = 400;
  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, 1, max_expect_output_num, 1, max_input_num, req_list);
  tester.InitRequestInfoListByDefault(req_list);
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks);
}

TEST_F(BatchSchedulerTest, NoCachePressurePressTest) {
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;
  ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
  hooks.push_back(&default_hook);

  // Run requests in parallel
  // input and max output token are limited, recompute is not triggered.
  int request_num = 100;
  int client_num = 10;
  int max_expect_output_num = 40;
  int max_input_num = 60;
  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, 1, max_expect_output_num, 1, max_input_num, req_list);
  tester.InitRequestInfoListByDefault(req_list);
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks);
}

TEST_F(BatchSchedulerTest, RecomputeTriggeredPressTest) {
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;
  ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
  hooks.push_back(&default_hook);

  // Run requests in parallel; cache pressure triggers recompute (recompute used).
  int request_num = 10;
  int client_num = 10;
  int min_expect_output_num = 1;
  int max_expect_output_num = 50;
  int min_input_num = 230;
  int max_input_num = 300;
  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, min_expect_output_num, max_expect_output_num, min_input_num, max_input_num,
                          req_list);
  tester.InitRequestInfoListByDefault(req_list);
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks, 60);
}

TEST_F(BatchSchedulerTest, SplitFuseWithoutPrefixCacheTest) {
  KLLM_LOG_INFO << "SplitFuseWithoutPrefixCacheTest start";
  enable_prefix_cache_ = false;
  split_fuse_token_num_ = 16;
  CommonSetUp();

  EXPECT_FALSE(cache_manager_config.enable_prefix_caching);
  EXPECT_FALSE(cache_manager->IsPrefixCachingEnabled());
  EXPECT_TRUE(runtime_config_.enable_prefix_caching);

  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;
  ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
  ParallelTester::SplitFuseCheckHook split_fuse_check_hook(split_fuse_token_num_);
  hooks.push_back(&default_hook);
  hooks.push_back(&split_fuse_check_hook);

  int request_num = 10;
  int client_num = 10;
  int min_expect_output_num = 1;
  int max_expect_output_num = 40;
  int min_input_num = 17;
  int max_input_num = 60;
  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, min_expect_output_num, max_expect_output_num, min_input_num, max_input_num,
                          req_list);
  tester.InitRequestInfoListByDefault(req_list);
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks, 60);
}

TEST_F(BatchSchedulerTest, SplitFusePressTest) {
  KLLM_LOG_INFO << "SplitFusePressTest start";
  split_fuse_token_num_ = 16;
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;
  ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
  ParallelTester::SplitFuseCheckHook split_fuse_check_hook(split_fuse_token_num_);
  hooks.push_back(&default_hook);
  hooks.push_back(&split_fuse_check_hook);

  // Run requests in parallel
  // max output token are large, recompute will be triggered when there are multiple requests.
  // exceed cache size, not exceed_batch size and max_step_size
  int request_num = 10;
  int client_num = 10;
  int min_expect_output_num = 1;
  int max_expect_output_num = 40;
  int min_input_num = 17;
  int max_input_num = 60;
  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, min_expect_output_num, max_expect_output_num, min_input_num, max_input_num,
                          req_list);
  tester.InitRequestInfoListByDefault(req_list);
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks, 60);
}

TEST_F(BatchSchedulerTest, FixPrefixCacheNoCachePressureTest) {
  enable_prefix_cache_ = true;
  CommonSetUp();

  int prefix_block_num = 3;
  int block_token_num = 6;
  int device_num = 4;
  FixPrefixTestCase test_case(prefix_block_num, block_token_num, device_num, split_fuse_token_num_, true, false);
  test_case.SetScheduleProcessor(schedule_processor_);
  test_case.SetEnvSimulator(env_simulator_);
  test_case.RunTestNoCachePressure();
}

TEST_F(BatchSchedulerTest, AsyncFixPrefixCacheNoCachePressureTest) {
  enable_prefix_cache_ = true;
  enable_async_ = true;
  CommonSetUp();

  int prefix_block_num = 3;
  int block_token_num = 6;
  int device_num = 4;
  FixPrefixTestCase test_case(prefix_block_num, block_token_num, device_num, split_fuse_token_num_, true, false);
  test_case.SetScheduleProcessor(schedule_processor_);
  test_case.SetEnvSimulator(env_simulator_);
  test_case.RunTestNoCachePressure();
}

TEST_F(BatchSchedulerTest, FixPrefixCacheNoCachePressureSplitfuseTest) {
  enable_prefix_cache_ = true;
  split_fuse_token_num_ = 6;
  CommonSetUp();

  int prefix_block_num = 3;
  int block_token_num = 6;
  int device_num = 4;
  FixPrefixTestCase test_case(prefix_block_num, block_token_num, device_num, split_fuse_token_num_, true, false);
  test_case.SetScheduleProcessor(schedule_processor_);
  test_case.SetEnvSimulator(env_simulator_);
  test_case.RunTestNoCachePressure();
}

TEST_F(BatchSchedulerTest, FixPrefixCacheRecomputeTriggeredTest) {
  enable_prefix_cache_ = true;
  FixPrefixCacheBlockLimitTriggeredTest();
}

TEST_F(BatchSchedulerTest, AsyncFixPrefixCacheRecomputeTriggeredTest) {
  enable_async_ = true;
  enable_prefix_cache_ = true;
  FixPrefixCacheBlockLimitTriggeredTest();
}

TEST_F(BatchSchedulerTest, MultiBatchFixPrefixCacheRecomputeTriggeredTest) {
  enable_prefix_cache_ = true;
  max_pp_batch_num_ = 2;
  FixPrefixCacheBlockLimitTriggeredTest();
}

TEST_F(BatchSchedulerTest, MultiBatchAsyncFixPrefixCacheRecomputeTriggeredTest) {
  enable_async_ = true;
  enable_prefix_cache_ = true;
  max_pp_batch_num_ = 2;
  FixPrefixCacheBlockLimitTriggeredTest();
}

TEST_F(BatchSchedulerTest, CheckRequestTimeoutTest) {
  waiting_timeout_in_ms_ = 1000;
  CommonSetUp();
  size_t timeout_in_ms = waiting_timeout_in_ms_;
  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;

  class TimeoutHook : public ParallelTester::ExeHookInterface {
   public:
    explicit TimeoutHook(size_t timeout_in_ms, size_t step_req_num)
        : timeout_in_ms_(timeout_in_ms), step_req_num_(step_req_num) {}
    ~TimeoutHook() {
      KLLM_LOG_INFO << "~TimeoutHook, after_exe_num=" << after_exe_num;
      EXPECT_GT(before_step_num, 0);
      EXPECT_EQ(req_steps_.size(), step_req_num_);
    }

    void CheckRequestsBeforeAStep(const std::vector<std::shared_ptr<InferRequest>>& reqs) {
      before_step_num++;
      std::this_thread::sleep_for(std::chrono::milliseconds(timeout_in_ms_));
      for (auto& req : reqs) {
        req_steps_[req->req_id]++;
      }
    }

   private:
    size_t timeout_in_ms_;
    size_t step_req_num_;
    std::unordered_map<int, int> req_steps_;
  };
  TimeoutHook timeout_hook(timeout_in_ms + 10, 1);
  hooks.push_back(&timeout_hook);

  // Run requests one by one
  int request_num = 2;
  int client_num = 1;
  int max_expect_output_num = 100;
  int max_input_num = 400;
  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, 1, max_expect_output_num, 0, max_input_num, req_list);
  tester.InitRequestInfoListByDefault(req_list);

  req_list[0].infer_req_group[0]->timestamp_in_us = 1;  // will timeout in waiting queue
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks, 3);

  EXPECT_EQ(req_list[0].req->finish_status.GetCode(), RET_REQUEST_TIMEOUT);
}

TEST_F(BatchSchedulerTest, FlexibleCacheTaskTest) {
  enable_prefix_cache_ = true;
  enable_flexible_cache_ = true;

  int dp_num = 1;
  int tp_num = 1;
  int ep_world_size = 1;
  CommonSetUp(dp_num, tp_num, ep_world_size);
  ParallelTester tester(schedule_processor_, env_simulator_);

  std::vector<ParallelTester::ExeHookInterface*> hooks;
  ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
  hooks.push_back(&default_hook);

  // Init two requests with similar input tokens, request 1 will reuse caches from request 0 because client_num=1.
  int request_num = 2;
  int client_num = 1;
  int max_expect_output_num = 2;
  int input_num = 300;
  int del_token_idx = 40;
  std::vector<int> input_tokens(input_num);
  std::iota(input_tokens.begin(), input_tokens.end(), 1);

  std::vector<ParallelTester::RequestInfo> req_list;
  tester.GenerateRequests(request_num, 1, max_expect_output_num, input_num, input_num + 1, req_list);
  tester.InitRequestInfoListByDefault(req_list);

  const auto& req_0 = req_list[0].infer_req_group[0];
  req_0->input_tokens.assign(input_tokens.begin(), input_tokens.end());
  req_0->return_cache_stat = true;

  const auto& req_1 = req_list[1].infer_req_group[0];
  req_1->input_tokens.assign(input_tokens.begin(), input_tokens.end());
  req_1->input_tokens.erase(req_1->input_tokens.begin() + del_token_idx);
  req_1->return_cache_stat = true;
  tester.DoParallelRequestAndCheck(client_num, req_list, hooks);

  std::vector<std::pair<size_t, size_t>> cache_stat_0{{0, 0}};
  EXPECT_EQ(req_0->cache_stat, cache_stat_0);

  size_t prefix_tokens =
      DivRoundDown(del_token_idx, cache_manager_config.block_token_num) * cache_manager_config.block_token_num;
  size_t flexible_tokens = input_num - /* del token */ 1 - prefix_tokens - cache_manager_config.block_token_num;
  EXPECT_EQ(req_1->flexible_cache_len, flexible_tokens);
  std::vector<std::pair<size_t, size_t>> cache_stat_1{{prefix_tokens, prefix_tokens},
                                                      {prefix_tokens, prefix_tokens + flexible_tokens}};
  EXPECT_EQ(req_1->cache_stat, cache_stat_1);
}

/*
TEST_F(BatchSchedulerTest, CreateMockRequest) {
  KLLM_LOG_INFO << "BatchSchedulerTest: CreateMockRequest";

  int dp_num = 1;
  int tp_num = 1;
  int ep_world_size = 2;
  CommonSetUp(dp_num, tp_num, ep_world_size);
  BatchScheduler* batch_scheduler = static_cast<BatchScheduler*>(batch_scheduler_.get());
  EXPECT_EQ(batch_scheduler->GetMockRequest().size(), 1);

  std::shared_ptr<ScheduleOutputGroup> schedule_output_group = batch_scheduler->Schedule(0);
  EXPECT_EQ(schedule_output_group->RunningSize(), 0);

  schedule_output_group = batch_scheduler->Schedule(0);
  EXPECT_EQ(schedule_output_group->RunningSize(), 1);

  auto mock_requests = batch_scheduler->GetMockRequest();
  auto mock_req = mock_requests[0];

  RuntimeConfig runtime_config;
  Singleton<Environment>::GetInstance()->GetRuntimeConfig(runtime_config);
  const size_t mock_request_length = runtime_config.mtp_step_num + 1 + 1;

  // Verify initial state after MockRequest creation
  EXPECT_TRUE(mock_req->kv_cache_blocks.empty());
  EXPECT_EQ(mock_req->infer_stage, InferStage::kContext);
  EXPECT_EQ(mock_req->step, 0);
  EXPECT_EQ(mock_req->kv_cached_token_num, 0);
  EXPECT_FALSE(mock_req->finished);
  EXPECT_TRUE(mock_req->finish_status.OK());

  // Verify tokens size is reasonable
  EXPECT_LE(mock_req->output_tokens.size(), mock_request_length + 10);
}

// Test MockRequest continuous scheduling cycle
TEST_F(BatchSchedulerTest, MockRequestContinuousSchedulingTest) {
  KLLM_LOG_INFO << "BatchSchedulerTest: MockRequestContinuousSchedulingTest";

  int dp_num = 1;
  int tp_num = 1;
  int ep_world_size = 2;
  CommonSetUp(dp_num, tp_num, ep_world_size);

  BatchScheduler* batch_scheduler = static_cast<BatchScheduler*>(batch_scheduler_.get());

  // First schedule - no running requests
  auto schedule_output1 = batch_scheduler->Schedule(0);
  EXPECT_EQ(schedule_output1->RunningSize(), 0);

  // Second schedule - MockRequest should be scheduled
  auto schedule_output2 = batch_scheduler->Schedule(0);
  EXPECT_EQ(schedule_output2->RunningSize(), 1);

  // Get the scheduled mock request
  ASSERT_GT(schedule_output2->outputs.size(), 0);
  auto& running_reqs = schedule_output2->outputs[0]->running_reqs;
  ASSERT_EQ(running_reqs.size(), 1);
  auto scheduled_mock_req = running_reqs[0];
  EXPECT_TRUE(scheduled_mock_req->is_mock_req);

  // Simulate inference completion by marking as finished
  scheduled_mock_req->finished = true;
  RuntimeConfig runtime_config;
  Singleton<Environment>::GetInstance()->GetRuntimeConfig(runtime_config);
  const size_t mock_request_length = runtime_config.mtp_step_num + 1 + 1;

  for (size_t i = 0; i < mock_request_length; i++) {
    scheduled_mock_req->output_tokens.push_back(i);
  }

  // Update with generation result
  GenerationOutputGroup gen_output;
  gen_output.BuildFromScheduleOutputGroup(*schedule_output2);
  batch_scheduler->UpdateWithGenerationResult(0, gen_output);

  // Third schedule - MockRequest should be rescheduled after recompute
  auto schedule_output3 = batch_scheduler->Schedule(0);

  // Verify MockRequest can be scheduled again (not stuck due to finished flag)
  // This verifies the fix in continuous_batching.cpp:107-109
  int schedule_attempts = 0;
  const int max_attempts = 10;
  bool mock_req_rescheduled = false;

  while (schedule_attempts < max_attempts) {
    auto output = batch_scheduler->Schedule(0);
    if (output->RunningSize() > 0) {
      for (const auto& sched_out : output->outputs) {
        if (sched_out != nullptr) {
          for (const auto& req : sched_out->running_reqs) {
            if (req->is_mock_req) {
              mock_req_rescheduled = true;
              break;
            }
          }
        }
      }
      if (mock_req_rescheduled) break;
    }
    schedule_attempts++;
  }

  EXPECT_TRUE(mock_req_rescheduled)
      << "MockRequest should be reschedulable after recompute, verifying finished flag reset";
}*/
