/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "batch_scheduler/schedule_processor.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include "batch_scheduler/batch_scheduler_interface.h"
#include "cache_manager/cache_manager_interface.h"
#include "runtime/fast_path_controller.h"
#include "runtime/infer_request.h"
#include "runtime/prompt_score.h"
#include "runtime/schedule_output.h"
#include "utils/logger.h"
#include "utils/request.h"

#include "test.h"

namespace ksana_llm {

namespace {

// ---------- Fake BatchScheduler: global capacity, per-slot blocking and stopped-request injection. ----------
// It takes the same backend mutex as production, so a recursive Lock() in the processor deadlocks the test.
class FakeBatchScheduler : public BatchSchedulerInterface {
 public:
  bool launch_ok = false;
  std::vector<std::shared_ptr<InferRequest>> stop_on_launch;
  int launch_call_count = 0;
  size_t depth = 0;                         // launched but not yet fed back.
  size_t capacity = 2;                      // global pipeline depth limit.
  std::set<size_t> blocked_slots;           // slots whose plan has a per-request dependency.
  std::vector<size_t> launched_slots;       // slot of every successful launch, in order.
  std::function<void()> on_launch_entered;  // runs inside TryToLaunch, before it decides anything.

  bool TryToLaunchPlannedScheduleOutput(size_t mb, ScheduleOutput& output,
                                        std::vector<std::shared_ptr<InferRequest>>& stopped_reqs) override {
    if (on_launch_entered) on_launch_entered();
    std::lock_guard<std::mutex> lock(schedule_mutex_);
    ++launch_call_count;
    stopped_reqs.clear();
    // Like the real backend, stopped requests are dropped before the global capacity check.
    for (auto& r : stop_on_launch) {
      stopped_reqs.push_back(r);
      RemoveRequestFromQueue(output.running_reqs, r);
    }
    if (!launch_ok) return false;
    if (output.running_reqs.empty()) return true;
    if (blocked_slots.count(mb) || depth >= capacity) return false;
    ++depth;
    launched_slots.push_back(mb);
    return true;
  }

  // Only the thread-driven tests set this; the others never call Schedule().
  std::function<std::shared_ptr<ScheduleOutputGroup>(size_t)> on_schedule;
  bool idle = true;
  std::shared_ptr<ScheduleOutputGroup> Schedule(size_t mb) override { return on_schedule ? on_schedule(mb) : nullptr; }
  void UpdateWithGenerationResult(size_t, const GenerationOutputGroup&) override {
    std::lock_guard<std::mutex> lock(schedule_mutex_);
    if (depth > 0) --depth;
  }
  Status AddInferRequest(std::vector<std::shared_ptr<InferRequest>>&) override { return Status(); }
  void SetCacheManager(std::shared_ptr<CacheManagerInterface>, int) override {}
  std::shared_ptr<CacheManagerInterface>& GetCacheManager(int) override { return null_cache_; }
  bool IsIdle(size_t) override { return idle; }
  void WaitUntilHaveReqs(size_t) override {}
  std::function<void()> on_stop;
  void Stop() override {
    if (on_stop) on_stop();
  }

 private:
  std::shared_ptr<CacheManagerInterface> null_cache_;
};

// Each prepared output is returned once. Further Schedule calls block until Stop,
// so tests can observe entry into Schedule without spinning or submitting work.
class PromptScoreScheduleSource {
 public:
  explicit PromptScoreScheduleSource(const std::vector<std::shared_ptr<InferRequest>>& requests)
      : outputs_(requests.size()) {
    for (size_t i = 0; i < requests.size(); ++i) {
      outputs_[i].running_reqs = {requests[i]};
      auto group = std::make_shared<ScheduleOutputGroup>();
      group->outputs[0] = &outputs_[i];
      groups_.push_back(std::move(group));
    }
  }

  std::shared_ptr<ScheduleOutputGroup> Schedule() {
    std::unique_lock<std::mutex> lock(mutex_);
    const size_t call = ++calls_;
    cv_.notify_all();
    if (call <= groups_.size()) return groups_[call - 1];
    cv_.wait(lock, [this]() { return stopped_; });
    return std::make_shared<ScheduleOutputGroup>();
  }

  bool WaitForCalls(size_t count, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [this, count]() { return calls_ >= count; });
  }

  void Stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    stopped_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  size_t calls_ = 0;
  bool stopped_ = false;
  std::vector<ScheduleOutput> outputs_;
  std::vector<std::shared_ptr<ScheduleOutputGroup>> groups_;
};

class PromptScoreProcessorRun {
 public:
  PromptScoreProcessorRun(ScheduleProcessor& processor, FakeBatchScheduler& scheduler,
                          PromptScoreScheduleSource& source)
      : processor_(processor) {
    scheduler.launch_ok = true;
    scheduler.on_schedule = [&source](size_t) { return source.Schedule(); };
    scheduler.on_stop = [&source]() { source.Stop(); };
    processor_.sched_threads_.emplace_back([this]() { processor_.AsyncScheduleThread(0); });
  }
  ~PromptScoreProcessorRun() { processor_.Stop(); }

 private:
  ScheduleProcessor& processor_;
};

class ScheduleProcessorTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    fake_ = std::make_shared<FakeBatchScheduler>();
    FastPathController::GetInstance().ResetForTesting();
  }
  void EnableBuildAhead() {
    BatchSchedulerConfig sched;
    sched.enable_async = true;
    sched.enable_executor_build_ahead = true;
    sched.enable_xgrammar = false;
    RuntimeConfig runtime;
    runtime.max_pp_batch_num = 2;
    runtime.enable_prefix_caching = false;
    FastPathController::GetInstance().InitializeAtStartup(sched, runtime, "qwen3");
    ASSERT_TRUE(FastPathController::GetInstance().IsEnabledAtStartup())
        << FastPathController::GetInstance().DisableReason();
  }
  void TearDown() override {
    FastPathController::GetInstance().ResetForTesting();
    alive_requests_.clear();
    alive_inputs_.clear();
  }

  // Wire batch_scheduler_ and resize planning_sched_results_ without spawning
  // any scheduling thread.
  void SetupWithoutThreads(ScheduleProcessor& p) {
    p.batch_scheduler_ = fake_;
    p.planning_sched_results_.assign(p.max_pp_batch_num_, nullptr);
    p.sync_generating_finished_.assign(p.max_pp_batch_num_, true);
  }

  std::shared_ptr<InferRequest> MakeReq(int64_t req_id) {
    auto input = std::make_shared<KsanaPythonInput>();
    input->input_tokens = {1};
    auto ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
    auto request = std::make_shared<Request>(input, ctx);
    alive_requests_.push_back(request);
    auto req = std::make_shared<InferRequest>(request, 0);
    req->req_id = req_id;
    req->attn_dp_group_id = 0;
    return req;
  }

  // Oldest inflight is a chunk-mid prefill step: prefilling_tokens_ has `total`
  // tokens, planning workload covers only `chunk` (< total).
  std::shared_ptr<InferRequest> MakeChunkMidInflightReq(int64_t req_id, size_t total = 10, size_t chunk = 4) {
    auto req = MakeReq(req_id);
    req->output_tokens.clear();
    for (size_t i = 0; i < total; ++i) req->output_tokens.push_back(static_cast<int>(i));
    req->ResetPrefillingTokens();

    ScheduleTaskWorkload wl;
    wl.prefill_token_num = total;
    wl.prefill_start_offset = 0;
    wl.sampling_token_num = 1;
    req->SetRemainingWorkload(wl);

    ScheduleTaskWorkload planned;
    planned.prefill_token_num = chunk;
    planned.prefill_start_offset = 0;
    planned.sampling_token_num = 1;
    req->SetPlanningWorkload(planned);
    req->SetPlanningTask();
    req->LaunchPlanningTask();
    return req;
  }

  std::shared_ptr<InferRequest> MakePipelineReq(int64_t req_id, bool prompt_score) {
    auto input = std::make_shared<KsanaPythonInput>();
    input->input_tokens = {1, 2};
    input->sampling_config.max_new_tokens = prompt_score ? 1 : 2;
    if (prompt_score) {
      input->request_target["logits"].token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
      input->request_target["logits"].slice_pos = {{0, 0}};
      input->request_target["logits"].cutoff_layer.clear();
    }
    // Request keeps target/embedding references into the Python input.
    alive_inputs_.push_back(input);
    auto context = std::make_shared<std::unordered_map<std::string, std::string>>();
    auto request = std::make_shared<Request>(input, context);
    alive_requests_.push_back(request);
    auto req = std::make_shared<InferRequest>(request, 0);
    req->req_id = req_id;
    req->attn_dp_group_id = 0;
    ScheduleTaskWorkload remaining;
    remaining.sampling_token_num = 1;
    req->SetRemainingWorkload(remaining);
    return req;
  }

  std::shared_ptr<InferRequest> MakePromptScoreReq(int64_t req_id) {
    return MakePipelineReq(req_id, /*prompt_score=*/true);
  }

  void SetupPromptScorePipeline(ScheduleProcessor& processor, std::chrono::microseconds late_freeze_wait) {
    SetupWithoutThreads(processor);
    // Exercise the common scheduling protocol without requiring a device runtime.
    processor.prompt_score_pipeline_available_ = true;
    processor.prompt_score_pipeline_depth_.assign(processor.max_pp_batch_num_, 0);
    processor.prompt_score_late_freeze_wait_ = late_freeze_wait;
    // Match the JSON packer's final-logits target rather than TargetDescribe's
    // default cutoff_layer={0}; otherwise these are ordinary serial requests.
    ScheduleOutput eligible;
    eligible.running_reqs = {MakePromptScoreReq(0)};
    const auto& req = eligible.running_reqs.front();
    ASSERT_EQ(req->logits_custom_length, 1u);
    ASSERT_EQ(req->request_target.size(), 1u);
    ASSERT_TRUE(req->request_target.at("logits").cutoff_layer.empty());
    ASSERT_TRUE(CanUseCompactPromptScore(req->request_target, &req->sampling_config));
    ASSERT_TRUE(processor.IsPromptScorePipelineBatch(eligible));
  }

  size_t PromptScoreDepth(ScheduleProcessor& processor) {
    std::lock_guard<std::mutex> lock(processor.schedule_guard_);
    return processor.prompt_score_pipeline_depth_[0];
  }

  std::shared_ptr<ScheduleResult> MakeResult(std::vector<std::shared_ptr<InferRequest>> running) {
    auto r = std::make_shared<ScheduleResult>();
    r->schedule_output = std::make_shared<ScheduleOutput>();
    r->schedule_output->running_reqs = std::move(running);
    r->generation_output_group.reqs = {r->schedule_output->running_reqs};  // attn_dp_group_id=0 slot.
    return r;
  }

  // Register a plan through the same entry the producer thread uses.
  void Register(ScheduleProcessor& p, size_t mb, std::shared_ptr<ScheduleResult> plan) { p.RegisterAndPump(mb, plan); }

  void Feedback(ScheduleProcessor& p, size_t mb) {
    GenerationOutputGroup generation;
    generation.multi_batch_id = mb;
    p.UpdateWithGenerationResult(generation);
  }

  std::vector<std::shared_ptr<KsanaPythonInput>> alive_inputs_;
  std::shared_ptr<FakeBatchScheduler> fake_;
  std::vector<std::shared_ptr<Request>> alive_requests_;
};

TEST_F(ScheduleProcessorTest, PromptScoreDepthTracksLaunchAndRetirement) {
  ScheduleProcessor processor(/*enable_async=*/true, /*max_pp_batch_num=*/1);
  SetupPromptScorePipeline(processor, std::chrono::microseconds(0));
  auto first = MakeResult({MakePromptScoreReq(1)});
  auto second = MakeResult({MakePromptScoreReq(2)});
  first->generation_output_group.prompt_score_pipeline_batch = true;
  second->generation_output_group.prompt_score_pipeline_batch = true;

  EXPECT_EQ(PromptScoreDepth(processor), 0u);
  processor.MarkPromptScoreBatchLaunched(0, *first);
  EXPECT_EQ(PromptScoreDepth(processor), 1u);
  processor.MarkPromptScoreBatchLaunched(0, *second);
  EXPECT_EQ(PromptScoreDepth(processor), 2u);
  processor.MarkPromptScoreBatchRetired(first->generation_output_group);
  EXPECT_EQ(PromptScoreDepth(processor), 1u);
  processor.MarkPromptScoreBatchRetired(second->generation_output_group);
  EXPECT_EQ(PromptScoreDepth(processor), 0u);
}

TEST_F(ScheduleProcessorTest, PromptScoreDepthBlocksThirdScheduleBeforeFreezingItsPlan) {
  ScheduleProcessor processor(/*enable_async=*/true, /*max_pp_batch_num=*/1);
  SetupPromptScorePipeline(processor, std::chrono::microseconds(0));
  PromptScoreScheduleSource source({MakePromptScoreReq(1), MakePromptScoreReq(2)});
  PromptScoreProcessorRun run(processor, *fake_, source);
  auto first = processor.sched_result_queue_.Get(1000);
  auto second = processor.sched_result_queue_.Get(1000);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_TRUE(first->generation_output_group.prompt_score_pipeline_batch);
  ASSERT_TRUE(second->generation_output_group.prompt_score_pipeline_batch);
  EXPECT_EQ(PromptScoreDepth(processor), 2u);
  EXPECT_FALSE(source.WaitForCalls(3, std::chrono::milliseconds(100)));

  processor.UpdateWithGenerationResult(first->generation_output_group);
  EXPECT_TRUE(source.WaitForCalls(3, std::chrono::seconds(1)));
  // The fake holds the third call: retirement frees depth before any new launch.
  EXPECT_EQ(PromptScoreDepth(processor), 1u);
  processor.UpdateWithGenerationResult(second->generation_output_group);
  EXPECT_EQ(PromptScoreDepth(processor), 0u);
}

TEST_F(ScheduleProcessorTest, OrdinaryArrivalWakesPromptScoreLateFreeze) {
  ScheduleProcessor processor(/*enable_async=*/true, /*max_pp_batch_num=*/1);
  // A long sentinel deadline tests notification, not the deployed 500us duration.
  SetupPromptScorePipeline(processor, std::chrono::seconds(30));
  PromptScoreScheduleSource source({MakePromptScoreReq(1), MakePromptScoreReq(2)});
  PromptScoreProcessorRun run(processor, *fake_, source);
  ASSERT_NE(processor.sched_result_queue_.Get(1000), nullptr);
  EXPECT_FALSE(source.WaitForCalls(2, std::chrono::milliseconds(100)));

  std::vector<std::shared_ptr<InferRequest>> another_score = {MakePromptScoreReq(3)};
  ASSERT_TRUE(processor.AddInferRequest(another_score).OK());
  EXPECT_FALSE(source.WaitForCalls(2, std::chrono::milliseconds(100)));
  std::vector<std::shared_ptr<InferRequest>> ordinary = {MakePipelineReq(4, /*prompt_score=*/false)};
  ASSERT_TRUE(ordinary.front()->request_target.empty());
  ASSERT_FALSE(CanUseCompactPromptScore(ordinary.front()->request_target, &ordinary.front()->sampling_config));
  ASSERT_TRUE(processor.AddInferRequest(ordinary).OK());

  EXPECT_TRUE(source.WaitForCalls(2, std::chrono::seconds(1)));
  EXPECT_NE(processor.sched_result_queue_.Get(1000), nullptr);
}

TEST_F(ScheduleProcessorTest, RetirementWakesPromptScoreLateFreeze) {
  ScheduleProcessor processor(/*enable_async=*/true, /*max_pp_batch_num=*/1);
  SetupPromptScorePipeline(processor, std::chrono::seconds(30));
  PromptScoreScheduleSource source({MakePromptScoreReq(1), MakePromptScoreReq(2)});
  PromptScoreProcessorRun run(processor, *fake_, source);
  auto first = processor.sched_result_queue_.Get(1000);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(PromptScoreDepth(processor), 1u);
  EXPECT_FALSE(source.WaitForCalls(2, std::chrono::milliseconds(100)));

  processor.UpdateWithGenerationResult(first->generation_output_group);

  EXPECT_TRUE(source.WaitForCalls(2, std::chrono::seconds(1)));
  EXPECT_NE(processor.sched_result_queue_.Get(1000), nullptr);
  EXPECT_EQ(PromptScoreDepth(processor), 1u);
}

TEST_F(ScheduleProcessorTest, StopWakesPromptScoreLateFreezeWithoutAnotherSchedule) {
  ScheduleProcessor processor(/*enable_async=*/true, /*max_pp_batch_num=*/1);
  SetupPromptScorePipeline(processor, std::chrono::seconds(30));
  PromptScoreScheduleSource source({MakePromptScoreReq(1)});
  PromptScoreProcessorRun run(processor, *fake_, source);
  ASSERT_NE(processor.sched_result_queue_.Get(1000), nullptr);
  EXPECT_FALSE(source.WaitForCalls(2, std::chrono::milliseconds(100)));

  auto stopped = std::async(std::launch::async, [&processor]() { processor.Stop(); });
  const auto status = stopped.wait_for(std::chrono::seconds(1));
  if (status != std::future_status::ready) processor.schedule_guard_cv_.notify_all();
  EXPECT_EQ(status, std::future_status::ready);
  stopped.get();
  EXPECT_FALSE(source.WaitForCalls(2, std::chrono::milliseconds(0)));
}

// ---------- TryConsumeScheduleResult ----------

TEST_F(ScheduleProcessorTest, AdmissionDuringScheduleDoesNotLoseWakeup) {
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/1);
  SetupWithoutThreads(proc);
  fake_->idle = false;
  int calls = 0;
  fake_->on_schedule = [&](size_t) {
    if (++calls <= 10) {
      std::vector<std::shared_ptr<InferRequest>> requests;
      EXPECT_TRUE(proc.AddInferRequest(requests).OK());
    } else {
      proc.terminated_ = true;
    }
    return std::make_shared<ScheduleOutputGroup>();
  };
  auto scheduled = std::async(std::launch::async, [&] { return proc.Schedule(0); });
  // Ten lost notifications would incur ten 100ms polling intervals. Leave
  // ample headroom for thread dispatch without depending on a single short wait.
  EXPECT_EQ(scheduled.wait_for(std::chrono::milliseconds(500)), std::future_status::ready);
  proc.Stop();
  EXPECT_EQ(scheduled.get(), nullptr);
  EXPECT_EQ(calls, 11);
}

TEST_F(ScheduleProcessorTest, FeedbackDuringScheduleDoesNotLoseWakeup) {
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/1);
  SetupWithoutThreads(proc);
  fake_->idle = false;
  int calls = 0;
  fake_->on_schedule = [&](size_t) {
    if (++calls <= 10) {
      Feedback(proc, 0);
    } else {
      proc.terminated_ = true;
    }
    return std::make_shared<ScheduleOutputGroup>();
  };
  auto scheduled = std::async(std::launch::async, [&] { return proc.Schedule(0); });
  EXPECT_EQ(scheduled.wait_for(std::chrono::milliseconds(500)), std::future_status::ready);
  proc.Stop();
  EXPECT_EQ(scheduled.get(), nullptr);
  EXPECT_EQ(calls, 11);
}

TEST_F(ScheduleProcessorTest, AdmissionFeedbackAndStopWakeExistingWait) {
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/1);
  SetupWithoutThreads(proc);
  for (int event = 0; event < 3; ++event) {
    std::promise<void> entering_wait;
    auto entered = entering_wait.get_future();
    auto awakened = std::async(std::launch::async, [&] {
      std::unique_lock<std::mutex> lock(proc.work_guard_);
      const auto epoch = proc.work_epoch_;
      entering_wait.set_value();
      return proc.work_cv_.wait_for(lock, std::chrono::seconds(2),
                                    [&] { return proc.terminated_.load() || proc.work_epoch_ != epoch; });
    });
    entered.wait();
    if (event == 0) {
      std::vector<std::shared_ptr<InferRequest>> requests;
      EXPECT_TRUE(proc.AddInferRequest(requests).OK());
    } else if (event == 1) {
      Feedback(proc, 0);
    } else {
      proc.Stop();
    }
    EXPECT_TRUE(awakened.get());
  }
}

TEST_F(ScheduleProcessorTest, TryConsume_EmptySlot_ReturnsFalse) {
  ScheduleProcessor proc(/*enable_async=*/false, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  EXPECT_FALSE(proc.TryConsumeScheduleResult(0));
  EXPECT_EQ(fake_->launch_call_count, 0);
}

TEST_F(ScheduleProcessorTest, TryConsume_LaunchStillFails_KeepsParked) {
  ScheduleProcessor proc(/*enable_async=*/false, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  proc.planning_sched_results_[0] = MakeResult({MakeReq(1)});

  fake_->launch_ok = false;
  EXPECT_FALSE(proc.TryConsumeScheduleResult(0));
  EXPECT_NE(proc.planning_sched_results_[0], nullptr);  // still parked for next retry.
  EXPECT_EQ(fake_->launch_call_count, 1);
}

TEST_F(ScheduleProcessorTest, TryConsume_LaunchOk_ClearsSlotAndEnqueues) {
  ScheduleProcessor proc(/*enable_async=*/false, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  auto req = MakeReq(1);
  proc.planning_sched_results_[0] = MakeResult({req});

  fake_->launch_ok = true;
  EXPECT_TRUE(proc.TryConsumeScheduleResult(0));
  EXPECT_EQ(proc.planning_sched_results_[0], nullptr);

  auto delivered = proc.sched_result_queue_.NonBlockingGet();
  ASSERT_NE(delivered, nullptr);
  ASSERT_EQ(delivered->schedule_output->running_reqs.size(), 1u);
  EXPECT_EQ(delivered->schedule_output->running_reqs[0], req);
}

TEST_F(ScheduleProcessorTest, TryConsume_LaunchOk_RemovesStoppedReqsFromGenerationGroup) {
  ScheduleProcessor proc(/*enable_async=*/false, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  auto req = MakeReq(1);
  auto stopped = MakeReq(2);
  auto r = MakeResult({req});
  r->generation_output_group.reqs[0] = {req, stopped};  // both in generation group before launch.
  proc.planning_sched_results_[0] = r;

  fake_->launch_ok = true;
  fake_->stop_on_launch = {stopped};

  EXPECT_TRUE(proc.TryConsumeScheduleResult(0));
  // The stopped req must have been pulled out of the generation group so the
  // engine won't emit a spurious sample for it.
  const auto& reqs0 = r->generation_output_group.reqs[0];
  ASSERT_EQ(reqs0.size(), 1u);
  EXPECT_EQ(reqs0[0]->req_id, 1);
}

// ---------- Build-ahead arbitration ----------

TEST_F(ScheduleProcessorTest, FeedbackFromOneSlotLaunchesPlanParkedInAnotherSlot) {
  EnableBuildAhead();
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  fake_->launch_ok = true;
  fake_->depth = 2;
  auto parked = MakeResult({MakeReq(10)});
  Register(proc, 1, parked);
  ASSERT_EQ(proc.planning_sched_results_[1], parked);

  Feedback(proc, 0);

  EXPECT_EQ(proc.planning_sched_results_[1], nullptr);
  EXPECT_EQ(proc.sched_result_queue_.NonBlockingGet(), parked);
  EXPECT_EQ(fake_->launched_slots, (std::vector<size_t>{1}));
}

TEST_F(ScheduleProcessorTest, PlanRegisteredAfterCapacityReleaseIsStillLaunched) {
  EnableBuildAhead();
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  fake_->launch_ok = true;
  fake_->depth = 2;
  Feedback(proc, 0);
  Feedback(proc, 0);  // pipeline is now completely idle and no further event will come.
  auto plan = MakeResult({MakeReq(10)});

  Register(proc, 1, plan);

  EXPECT_EQ(proc.sched_result_queue_.NonBlockingGet(), plan);
  EXPECT_EQ(proc.planning_sched_results_[1], nullptr);
}

TEST_F(ScheduleProcessorTest, ConcurrentRetriesLaunchAndPublishEachPlanOnce) {
  EnableBuildAhead();
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  fake_->launch_ok = true;
  fake_->capacity = 100;
  proc.planning_sched_results_[1] = MakeResult({MakeReq(1)});
  auto chunk_mid = MakeChunkMidInflightReq(2);
  auto dispatched = std::make_shared<ScheduleOutput>();
  dispatched->running_reqs = {chunk_mid};

  std::promise<void> first_entered;
  std::promise<void> second_started;
  auto first_ready = first_entered.get_future();
  auto second_ready = second_started.get_future();
  std::atomic<int> entered{0};
  fake_->on_launch_entered = [&]() {
    if (entered.fetch_add(1) != 0) return;
    first_entered.set_value();
    // Signal before the second retry takes launch_guard_, not from inside the backend.
    second_ready.wait();
  };

  std::thread feedback([&]() { Feedback(proc, 0); });
  first_ready.wait();
  std::thread retire([&]() {
    second_started.set_value();
    proc.NotifyNextPPMultiBatch(0, dispatched);
  });
  feedback.join();
  retire.join();

  EXPECT_EQ(fake_->launch_call_count, 1);
  EXPECT_EQ(fake_->launched_slots, (std::vector<size_t>{1}));
  EXPECT_EQ(proc.sched_result_queue_.Size(), 1u);
}

TEST_F(ScheduleProcessorTest, NonBuildAheadConcurrentRetriesLaunchAndPublishEachPlanOnce) {
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  fake_->launch_ok = true;
  fake_->capacity = 100;
  auto plan = MakeResult({MakeReq(1)});
  proc.planning_sched_results_[1] = plan;
  auto dispatched = std::make_shared<ScheduleOutput>();
  dispatched->running_reqs = {MakeChunkMidInflightReq(2)};

  std::promise<void> first_entered;
  std::promise<void> second_entered;
  std::promise<void> second_started;
  std::promise<void> release_first;
  auto first_ready = first_entered.get_future();
  auto second_ready = second_entered.get_future();
  auto second_start = second_started.get_future();
  auto release = release_first.get_future();
  std::atomic<int> entered{0};
  fake_->on_launch_entered = [&]() {
    if (entered.fetch_add(1) == 0) {
      first_entered.set_value();
      release.wait();
    } else {
      second_entered.set_value();
    }
  };

  std::thread feedback([&]() { Feedback(proc, 1); });
  first_ready.wait();
  std::thread retire([&]() {
    second_started.set_value();
    proc.NotifyNextPPMultiBatch(0, dispatched);
  });
  second_start.wait();
  const auto second_status = second_ready.wait_for(std::chrono::milliseconds(100));
  release_first.set_value();
  feedback.join();
  retire.join();

  EXPECT_EQ(second_status, std::future_status::timeout);
  EXPECT_EQ(fake_->launch_call_count, 1);
  EXPECT_EQ(fake_->launched_slots, (std::vector<size_t>{1}));
  EXPECT_EQ(proc.sched_result_queue_.NonBlockingGet(), plan);
  EXPECT_EQ(proc.sched_result_queue_.Size(), 0u);
}

TEST_F(ScheduleProcessorTest, StopWakesConsumerWithoutClosingQueue) {
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  std::promise<void> consumer_started;
  auto started = consumer_started.get_future();
  auto consumer = std::async(std::launch::async, [&]() {
    consumer_started.set_value();
    return proc.GetNextScheduleResult();
  });
  started.wait();
  EXPECT_EQ(consumer.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);

  proc.Stop();

  const auto status = consumer.wait_for(std::chrono::seconds(1));
  // Close only on failure so a broken Stop cannot hang test teardown.
  if (status != std::future_status::ready) proc.sched_result_queue_.Stop();
  EXPECT_EQ(status, std::future_status::ready);
  EXPECT_EQ(consumer.get(), nullptr);
}

TEST_F(ScheduleProcessorTest, BlockedSlotDoesNotBlockPeersAndQueueFollowsLaunchOrder) {
  EnableBuildAhead();
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/3);
  SetupWithoutThreads(proc);
  fake_->launch_ok = true;
  fake_->capacity = 3;
  fake_->blocked_slots = {1};
  proc.next_launch_mb_ = 1;
  for (size_t mb = 0; mb < 3; ++mb) proc.planning_sched_results_[mb] = MakeResult({MakeReq(mb)});

  proc.PumpPending();

  EXPECT_EQ(fake_->launched_slots, (std::vector<size_t>{2, 0}));
  EXPECT_EQ(proc.sched_result_queue_.NonBlockingGet()->schedule_output->running_reqs[0]->req_id, 2);
  EXPECT_EQ(proc.sched_result_queue_.NonBlockingGet()->schedule_output->running_reqs[0]->req_id, 0);
  EXPECT_NE(proc.planning_sched_results_[1], nullptr);
}

TEST_F(ScheduleProcessorTest, SaturatedSlotsShareCapacityInRoundRobinOrder) {
  EnableBuildAhead();
  for (size_t slots : {2u, 3u}) {
    ScheduleProcessor proc(/*enable_async=*/true, slots);
    SetupWithoutThreads(proc);
    fake_->launch_ok = true;
    fake_->capacity = 1;
    fake_->depth = 1;
    fake_->launched_slots.clear();
    for (size_t mb = 0; mb < slots; ++mb) Register(proc, mb, MakeResult({MakeReq(mb)}));
    for (size_t i = 0; i < 12; ++i) {
      Feedback(proc, 0);
      ASSERT_EQ(fake_->launched_slots.back(), i % slots);
      ASSERT_NE(proc.sched_result_queue_.NonBlockingGet(), nullptr);
      // The slot that just launched immediately has a new plan ready.
      Register(proc, i % slots, MakeResult({MakeReq(i % slots)}));
    }
  }
}

TEST_F(ScheduleProcessorTest, StoppedRequestsAreRemovedEvenWhenLaunchIsRefused) {
  EnableBuildAhead();
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  fake_->launch_ok = true;
  fake_->depth = 2;  // full
  auto alive = MakeReq(1);
  auto stopped = MakeReq(2);
  auto plan = MakeResult({alive, stopped});
  fake_->stop_on_launch = {stopped};

  Register(proc, 0, plan);

  EXPECT_EQ(plan->generation_output_group.reqs[0], (std::vector<std::shared_ptr<InferRequest>>{alive}));
  EXPECT_EQ(proc.planning_sched_results_[0], plan);
  EXPECT_EQ(proc.sched_result_queue_.Size(), 0u);
}

TEST_F(ScheduleProcessorTest, ProducerThreadsAndFeedbackKeepEverySlotMakingProgress) {
  EnableBuildAhead();
  fake_ = std::make_shared<FakeBatchScheduler>();
  ScheduleProcessor proc(/*enable_async=*/true, /*max_pp_batch_num=*/2);
  std::vector<ScheduleOutput> outputs(2);
  std::vector<std::shared_ptr<ScheduleOutputGroup>> groups;
  std::vector<std::shared_ptr<InferRequest>> reqs;
  for (size_t mb = 0; mb < 2; ++mb) {
    groups.push_back(std::make_shared<ScheduleOutputGroup>());
    groups.back()->outputs[0] = &outputs[mb];
    reqs.push_back(MakeReq(mb));
  }
  fake_->launch_ok = true;
  fake_->capacity = 1;
  fake_->on_schedule = [&](size_t mb) {
    outputs[mb].running_reqs = {reqs[mb]};
    return groups[mb];
  };
  proc.Initialize(fake_);
  auto consumer = std::async(std::launch::async, [&]() {
    std::vector<size_t> completed(2);
    for (int i = 0; i < 100; ++i) {
      auto result = proc.GetNextScheduleResult();
      if (!result) break;
      ++completed[result->generation_output_group.multi_batch_id];
      proc.UpdateWithGenerationResult(result->generation_output_group);
    }
    return completed;
  });
  const auto status = consumer.wait_for(std::chrono::seconds(10));
  // Test cleanup wakes the consumer without changing production Stop semantics.
  proc.sched_result_queue_.Stop();
  proc.Stop();
  ASSERT_EQ(status, std::future_status::ready);
  for (auto n : consumer.get()) EXPECT_GT(n, 0u);
}

TEST_F(ScheduleProcessorTest, NonBuildAheadFeedbackKeepsSlotLocalRetry) {
  for (bool enable_async : {false, true}) {
    for (size_t slots : {1u, 2u}) {
      SCOPED_TRACE(testing::Message() << "enable_async=" << enable_async << ", slots=" << slots);
      ScheduleProcessor proc(enable_async, slots);
      SetupWithoutThreads(proc);
      fake_->launch_ok = true;
      fake_->depth = 2;
      fake_->launched_slots.clear();
      proc.planning_sched_results_[0] = MakeResult({MakeReq(10)});
      if (slots > 1) {
        proc.planning_sched_results_[1] = MakeResult({MakeReq(11)});
      }
      proc.sync_generating_finished_[0] = false;

      Feedback(proc, 0);

      if (enable_async || slots > 1) {
        EXPECT_EQ(fake_->launched_slots, (std::vector<size_t>{0}));
        EXPECT_EQ(proc.planning_sched_results_[0], nullptr);
      } else {
        EXPECT_TRUE(fake_->launched_slots.empty());
        EXPECT_NE(proc.planning_sched_results_[0], nullptr);
      }
      if (slots > 1) {
        EXPECT_NE(proc.planning_sched_results_[1], nullptr);
      }
      if (!enable_async) {
        EXPECT_TRUE(proc.sync_generating_finished_[0]);
      }
    }
  }
}

TEST_F(ScheduleProcessorTest, NonBuildAheadChunkRetireRetriesOnlyNextSlot) {
  ScheduleProcessor proc(/*enable_async=*/false, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);
  fake_->launch_ok = true;
  proc.planning_sched_results_[0] = MakeResult({MakeReq(10)});
  proc.planning_sched_results_[1] = MakeResult({MakeReq(11)});
  auto dispatched = std::make_shared<ScheduleOutput>();
  auto chunk_mid = MakeChunkMidInflightReq(12);
  dispatched->running_reqs = {chunk_mid};

  proc.NotifyNextPPMultiBatch(0, dispatched);

  EXPECT_EQ(chunk_mid->GetInflightCount(), 0u);
  EXPECT_EQ(fake_->launched_slots, (std::vector<size_t>{1}));
  EXPECT_NE(proc.planning_sched_results_[0], nullptr);
  EXPECT_EQ(proc.planning_sched_results_[1], nullptr);
}

// ---------- NotifyNextPPMultiBatch ----------

TEST_F(ScheduleProcessorTest, NotifyNextPP_SinglePP_EarlyReturn) {
  ScheduleProcessor proc(/*enable_async=*/false, /*max_pp_batch_num=*/1);
  auto so = std::make_shared<ScheduleOutput>();
  so->running_reqs.push_back(MakeChunkMidInflightReq(1));
  const size_t before = so->running_reqs[0]->GetInflightCount();

  proc.NotifyNextPPMultiBatch(0, so);

  EXPECT_EQ(so->running_reqs[0]->GetInflightCount(), before);
}

TEST_F(ScheduleProcessorTest, NotifyNextPP_NoChunkMid_NoRetire) {
  ScheduleProcessor proc(/*enable_async=*/false, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);

  auto so = std::make_shared<ScheduleOutput>();
  auto req = MakeReq(1);
  so->running_reqs.push_back(req);
  ASSERT_FALSE(req->HasInflightTask());

  proc.NotifyNextPPMultiBatch(0, so);
  EXPECT_EQ(req->GetInflightCount(), 0u);
}

TEST_F(ScheduleProcessorTest, NotifyNextPP_ChunkMid_RetiresAndTriggersNextMb) {
  ScheduleProcessor proc(/*enable_async=*/false, /*max_pp_batch_num=*/2);
  SetupWithoutThreads(proc);

  auto so = std::make_shared<ScheduleOutput>();
  auto req = MakeChunkMidInflightReq(1);
  so->running_reqs.push_back(req);
  ASSERT_EQ(req->GetInflightCount(), 1u);
  ASSERT_TRUE(req->IsSplitPrefillStep());

  // Park a result on the *next* mb (0 -> next is 1). After NotifyNextPPMultiBatch,
  // it should attempt to consume that slot; make it fail-to-launch so we can
  // simply observe the call count.
  proc.planning_sched_results_[1] = MakeResult({MakeReq(99)});
  fake_->launch_ok = false;

  proc.NotifyNextPPMultiBatch(/*multi_batch_id=*/0, so);

  // Retire happened: oldest inflight was popped, chunk-mid counter bumped.
  EXPECT_EQ(req->GetInflightCount(), 0u);
  EXPECT_FALSE(req->UpdateAfterInflightTaskFinished()) << "chunk-mid counter must skip the next sample update";
  // Consume was attempted on next mb (id 1).
  EXPECT_EQ(fake_->launch_call_count, 1);
}

}  // namespace
}  // namespace ksana_llm
