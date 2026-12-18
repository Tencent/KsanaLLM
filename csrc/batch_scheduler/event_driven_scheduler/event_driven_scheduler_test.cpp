/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <exception>
#include <memory>
#include <optional>
#include <thread>

#include "batch_scheduler/batch_scheduler_test.h"

#include "batch_scheduler/event_driven_scheduler/continuous_batching_backend.h"
#include "batch_scheduler/event_driven_scheduler/event_driven_schedule_processor.h"
#include "batch_scheduler/event_driven_scheduler/schedule_hook_manager.h"
#include "batch_scheduler/event_driven_scheduler/workload_balance/basic_workload_balancer.h"

#include "profiler/timer.h"
#include "utils/logger.h"
#include "utils/singleton.h"

using namespace ksana_llm;

namespace {

// Checks the decode-only window per DP on every launched step, mirroring ContinuousBatchingBackend. The window is
// global: a step that admits prefill on some DP arms it for the next interval steps unless some DP is held by it.
// Inside the window a DP with at least threshold decode requests is held and must not admit prefill. The window is
// cancelled when no DP is held, and a window that holds prefill back is never re-armed.
class PrefillDecodeIntervalCheckHook : public ParallelTester::ExeHookInterface {
 public:
  PrefillDecodeIntervalCheckHook(size_t interval, size_t min_bs)
      : interval_(interval), threshold_(std::max<size_t>(min_bs, 1)) {}

  ~PrefillDecodeIntervalCheckHook() {
    KLLM_LOG_INFO << "~PrefillDecodeIntervalCheckHook, before_step_num=" << before_step_num
                  << ", window_hold_step_num=" << window_hold_step_num_ << ", window_cancel_num=" << window_cancel_num_
                  << ", max_window_len=" << max_window_len_;
    // The window must have held prefill back at least once, otherwise this test does not exercise it.
    EXPECT_GT(window_hold_step_num_, 0);
    EXPECT_LE(max_window_len_, interval_);
  }

  void CheckScheduleResult(const std::shared_ptr<ScheduleResult>& schedule_result) override {
    const size_t step = static_cast<size_t>(before_step_num++);
    // Per-DP view of this step. A request whose prompt is not fully cached yet is still prefilling.
    const auto& dp_reqs_list = schedule_result->generation_output_group.reqs;
    std::vector<size_t> decode_nums(dp_reqs_list.size(), 0);
    std::vector<bool> has_prefills(dp_reqs_list.size(), false);
    for (size_t dp = 0; dp < dp_reqs_list.size(); ++dp) {
      for (const auto& req : dp_reqs_list[dp]) {
        if (req->kv_cached_token_num < req->input_tokens.size()) {
          has_prefills[dp] = true;
        } else {
          ++decode_nums[dp];
        }
      }
    }

    const bool in_window = last_prefill_step_.has_value() && step - *last_prefill_step_ <= interval_;
    bool any_held = false;
    bool any_prefill = false;
    for (size_t dp = 0; dp < dp_reqs_list.size(); ++dp) {
      any_prefill = any_prefill || has_prefills[dp];
      if (in_window && decode_nums[dp] >= threshold_) {
        any_held = true;
        if (has_prefills[dp]) {
          ADD_FAILURE() << "prefill admitted on a held DP inside the decode-only window, step=" << step
                        << ", last_prefill_step=" << *last_prefill_step_ << ", dp=" << dp
                        << ", decode_num=" << decode_nums[dp];
        }
      }
    }

    if (!in_window) {
      window_len_ = 0;
    } else if (any_held) {
      ++window_hold_step_num_;
      ++window_len_;
      max_window_len_ = std::max(max_window_len_, window_len_);
    } else {
      // No DP is held, so the scheduler cancels the window.
      ++window_cancel_num_;
      last_prefill_step_.reset();
      window_len_ = 0;
    }
    // Only a step with no held DP may arm the window; the window then covers the following interval steps.
    if (!any_held && any_prefill) {
      last_prefill_step_ = step;
      window_len_ = 0;
    }
  }

 private:
  size_t interval_;
  size_t threshold_;
  std::optional<size_t> last_prefill_step_;
  size_t window_hold_step_num_ = 0;
  size_t window_cancel_num_ = 0;
  size_t window_len_ = 0;
  size_t max_window_len_ = 0;
};

}  // namespace

class EventDrivenSchedulerTest : public BaseSchedulerTest {
 protected:
  void InitScheduleProcessor() override {
    const size_t attn_dp_size = dp_num_;
    auto event_driven_schedule_processor = std::make_shared<EventDrivenScheduleProcessor>(
        attn_dp_size, /*pipeline_stage_count=*/1, batch_scheduler_config_.max_pp_batch_num,
        batch_scheduler_config_.enable_executor_build_ahead);

    batch_scheduler_config_.prefill_decode_interval = prefill_decode_interval_;
    batch_scheduler_config_.prefill_decode_interval_min_bs = prefill_decode_interval_min_bs_;
    // The scheduler divides by the attention block size, so the fixture must set it as the real config does.
    runtime_config_.attn_backend_config.block_token_num = block_manager_config_.device_allocator_config.block_token_num;
    event_driven_schedule_processor->SetScheduleBackend(
        std::make_shared<ContinuousBatchingBackend>(batch_scheduler_config_, runtime_config_));

    // Every DP slot shares one cache manager: InitializeCachedBlocks takes all free device blocks, so a second manager
    // on the same allocator group would start with none, and the simulator checks KV contents through that one group.
    std::vector<std::shared_ptr<CacheManagerInterface>> dp_cache_managers(attn_dp_size, cache_manager);
    event_driven_schedule_processor->SetCacheManagers(dp_cache_managers);
    event_driven_schedule_processor->SetScheduleHookManager(std::make_shared<ScheduleHookManager>());

    event_driven_schedule_processor->SetWorkloadBalancer(std::make_shared<BasicWorkloadBalancer>(
        attn_dp_size, static_cast<size_t>(batch_scheduler_config_.max_batch_size),
        static_cast<size_t>(batch_scheduler_config_.max_decode_tokens_per_req),
        static_cast<size_t>(batch_scheduler_config_.max_step_token_num)));

    schedule_processor_ = event_driven_schedule_processor;
    schedule_processor_->Initialize(nullptr);
  }

  // Decode-only window knobs fed to the backend by InitScheduleProcessor; 0 keeps the window disabled.
  size_t prefill_decode_interval_ = 0;
  size_t prefill_decode_interval_min_bs_ = 0;
  // attn_data_parallel_size used by InitScheduleProcessor and CommonSetUp.
  size_t dp_num_ = 1;

  void RunPrefillDecodeIntervalCheck(size_t interval, size_t min_bs, int dp_num = 1) {
    prefill_decode_interval_ = interval;
    prefill_decode_interval_min_bs_ = min_bs;
    dp_num_ = static_cast<size_t>(dp_num);
    split_fuse_token_num_ = 16;
    enable_prefix_cache_ = false;
    CommonSetUp(dp_num);

    ParallelTester tester(schedule_processor_, env_simulator_);
    std::vector<ParallelTester::ExeHookInterface*> hooks;
    ParallelTester::DefaultResultCheckHook default_hook(env_simulator_);
    PrefillDecodeIntervalCheckHook interval_hook(interval, min_bs);
    hooks.push_back(&default_hook);
    hooks.push_back(&interval_hook);

    int request_num = 10;
    int client_num = 10;
    std::vector<ParallelTester::RequestInfo> req_list;
    tester.GenerateRequests(request_num, /*min_expect_output_num=*/1, /*max_expect_output_num=*/40,
                            /*min_input_num=*/17, /*max_input_num=*/60, req_list);
    tester.InitRequestInfoListByDefault(req_list);
    tester.DoParallelRequestAndCheck(client_num, req_list, hooks, 60);
  }
};

TEST_F(EventDrivenSchedulerTest, PrefillDecodeIntervalTest) {
  KLLM_LOG_INFO << "PrefillDecodeIntervalTest start";
  RunPrefillDecodeIntervalCheck(/*interval=*/2, /*min_bs=*/0);
}

TEST_F(EventDrivenSchedulerTest, PrefillDecodeIntervalMinBsTest) {
  KLLM_LOG_INFO << "PrefillDecodeIntervalMinBsTest start";
  RunPrefillDecodeIntervalCheck(/*interval=*/2, /*min_bs=*/2);
}

// Multi-DP: the window is global but hold is per DP. Prefill admitted on one DP must not re-arm the window
// indefinitely while another DP is held; the same interval/length invariants must hold across DPs.
TEST_F(EventDrivenSchedulerTest, PrefillDecodeIntervalMultiDpTest) {
  KLLM_LOG_INFO << "PrefillDecodeIntervalMultiDpTest start";
  RunPrefillDecodeIntervalCheck(/*interval=*/2, /*min_bs=*/0, /*dp_num=*/2);
}

TEST_F(EventDrivenSchedulerTest, PrefillDecodeIntervalMultiDpMinBsTest) {
  KLLM_LOG_INFO << "PrefillDecodeIntervalMultiDpMinBsTest start";
  RunPrefillDecodeIntervalCheck(/*interval=*/2, /*min_bs=*/2, /*dp_num=*/2);
}

TEST_F(EventDrivenSchedulerTest, SwaBasicTokenGenerationTest) {
  // SWA enabled, prefix cache disabled.
  // In SWA mode RunAStep generates tokens from combined (full KV + SWA window) contents,
  // so DefaultResultCheckHook (which uses GenerateFakeTokens on input_tokens only) is not
  // applicable here. We verify that all requests complete and no recompute is triggered.
  sliding_window_size_ = 12;  // = 2 * block_token_num (block_token_num=6)
  enable_prefix_cache_ = false;
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  // No result-check hook: correctness of SWA token generation is verified inside RunAStep
  // via EXPECT_EQ on swa_contents vs forwarding_tokens.
  std::vector<ParallelTester::ExeHookInterface*> hooks;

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

TEST_F(EventDrivenSchedulerTest, SwaPrefixCacheBasicTokenGenerationTest) {
  // SWA enabled, prefix cache enabled.
  // In SWA mode RunAStep generates tokens from combined (full KV + SWA window) contents,
  // so DefaultResultCheckHook (which uses GenerateFakeTokens on input_tokens only) is not
  // applicable here. We verify that all requests complete and no recompute is triggered.
  sliding_window_size_ = 12;  // = 2 * block_token_num (block_token_num=6)
  enable_prefix_cache_ = true;
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  // No result-check hook: correctness of SWA token generation is verified inside RunAStep
  // via EXPECT_EQ on swa_contents vs forwarding_tokens.
  std::vector<ParallelTester::ExeHookInterface*> hooks;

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

TEST_F(EventDrivenSchedulerTest, SwaPrefixCacheNoCachePressureTest) {
  // SWA enabled, prefix cache enabled, parallel requests.
  // Verify that all requests complete and no recompute is triggered.
  sliding_window_size_ = 12;  // = 2 * block_token_num (block_token_num=6)
  enable_prefix_cache_ = true;
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  // No result-check hook: correctness of SWA token generation is verified inside RunAStep.
  std::vector<ParallelTester::ExeHookInterface*> hooks;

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

TEST_F(EventDrivenSchedulerTest, SwaNoCachePressureTest) {
  // SWA enabled, prefix cache disabled, parallel requests.
  // Verify that all requests complete and no recompute is triggered.
  sliding_window_size_ = 12;  // = 2 * block_token_num (block_token_num=6)
  enable_prefix_cache_ = false;
  CommonSetUp();
  ParallelTester tester(schedule_processor_, env_simulator_);

  // No result-check hook: correctness of SWA token generation is verified inside RunAStep.
  std::vector<ParallelTester::ExeHookInterface*> hooks;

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

TEST_F(EventDrivenSchedulerTest, BasicTokenGenerationTest) {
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

TEST_F(EventDrivenSchedulerTest, NoCachePressurePressTest) {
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

TEST_F(EventDrivenSchedulerTest, RecomputeTriggeredPressTest) {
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

TEST_F(EventDrivenSchedulerTest, SplitFuseWithoutPrefixCacheTest) {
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

TEST_F(EventDrivenSchedulerTest, SplitFusePressTest) {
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

TEST_F(EventDrivenSchedulerTest, FixPrefixCacheNoCachePressureTest) {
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

TEST_F(EventDrivenSchedulerTest, FixPrefixCacheNoCachePressureSplitfuseTest) {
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

TEST_F(EventDrivenSchedulerTest, FixPrefixCacheRecomputeTriggeredTest) {
  enable_prefix_cache_ = true;
  FixPrefixCacheBlockLimitTriggeredTest();
}

TEST_F(EventDrivenSchedulerTest, CheckRequestTimeoutTest) {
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

TEST_F(EventDrivenSchedulerTest, FlexibleCacheTaskTest) {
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
  size_t flexible_tokens = input_num - 1 - prefix_tokens - cache_manager_config.block_token_num;
  EXPECT_EQ(req_1->flexible_cache_len, flexible_tokens);
  std::vector<std::pair<size_t, size_t>> cache_stat_1{{prefix_tokens, prefix_tokens},
                                                      {prefix_tokens, prefix_tokens + flexible_tokens}};
  EXPECT_EQ(req_1->cache_stat, cache_stat_1);
}
