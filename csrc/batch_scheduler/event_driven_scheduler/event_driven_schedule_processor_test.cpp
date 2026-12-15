/* Copyright 2026 Tencent Inc.  All rights reserved.

 White-box unit tests for EventDrivenScheduleProcessor.

 The existing event_driven_scheduler_test.cpp drives the processor end-to-end
 through ParallelTester (real backend + real hook chain), which only exercises
 the happy path. This file targets the remaining branches — pd_v2 decode
 restart, async hook completion, deferred backend events, hook fail-and-end,
 the cache-put-tracker defer path, and the load snapshot — by driving the
 private handlers directly on a single thread via a friend peer, plus a couple
 of thread-based tests for AsyncSchedulerLoop / Start / Stop.
 ==============================================================================*/

#include "batch_scheduler/event_driven_scheduler/event_driven_schedule_processor.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "batch_scheduler/event_driven_scheduler/continuous_batching_backend.h"
#include "batch_scheduler/event_driven_scheduler/schedule_backend_interface.h"
#include "batch_scheduler/event_driven_scheduler/schedule_hook_manager_interface.h"
#include "batch_scheduler/event_driven_scheduler/workload_balance/pp_batch_distributor.h"
#include "batch_scheduler/global_cache_put_tracker.h"
#include "cache_manager/cache_event_publisher.h"
#include "cache_manager/cache_manager_interface.h"
#include "profiler/timer.h"
#include "runtime/fast_path_controller.h"
#include "runtime/infer_request.h"
#include "runtime/sampling_output.h"
#include "utils/request.h"
#include "utils/waiter.h"

#include "loguru.hpp"
#include "test.h"

namespace ksana_llm {
namespace {

// Bump loguru verbosity so SCHEDULER/INFO lines along the tested paths execute.
class MaxLogVerbosityEnv : public ::testing::Environment {
 public:
  void SetUp() override { loguru::g_stderr_verbosity = loguru::Verbosity_MAX; }
};
static auto* unused_log_env = ::testing::AddGlobalTestEnvironment(new MaxLogVerbosityEnv());

// ----- No-op cache manager (DestroyFinishedRequest is the only call we hit) -----
class NoopCacheManager : public CacheManagerInterface {
 public:
  void InitializeCachedBlocks() override {}
  std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup() const override { return nullptr; }
  // 返回足够大的可用 block 池，让测试聚焦调度流程本身。
  size_t GetUsableBlockNumber() override { return 100000; }
  size_t GetHostFreeBlockNumber() override { return 0; }
  size_t GetUsedBlockNumber() override { return 0; }
  size_t GetRequestStepBlockNumber(int64_t, size_t, size_t) override { return 0; }
  size_t GetRequestStepBlockNumberForOneNextToken(int64_t) override { return 0; }
  size_t GetRequestUsableBlockNumber(int64_t) override { return 0; }
  Status GetRequestPrefixBlockNumber(int64_t, const std::vector<int>&, size_t, size_t&, size_t&, size_t&) override {
    return Status();
  }
  Status GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(int64_t, const std::vector<int>&, size_t, size_t&, size_t&,
                                                             size_t&, size_t&, size_t&, size_t&) override {
    return Status();
  }
  Status AllocateBlocksForRemoteCache(int64_t, std::vector<int>&, size_t, size_t, std::vector<int>&,
                                      std::vector<int>&) override {
    return Status();
  }
  Status ConfirmRemoteCacheLoadingResult(int64_t, const std::vector<int>&, size_t,
                                         const std::vector<size_t>&) override {
    return Status();
  }
  Status AllocateRequestBlocks(int64_t, size_t, std::vector<int>&, std::vector<int>&, std::vector<size_t>&,
                               int&) override {
    return Status();
  }
  void UpdateFlexibleCache(int64_t, const std::vector<int>&, int, std::vector<FlexibleCachedCopyTask>&,
                           size_t&) override {}
  Status UpdateRequestTokens(int64_t, const std::vector<int>&, size_t, std::vector<int>&, bool&, std::vector<int>&,
                             std::vector<size_t>&, bool) override {
    ++update_calls;
    return Status();
  }
  Status DropUnbackedSwaBlocks(int64_t, size_t, std::vector<int>&, std::vector<size_t>&) override { return Status(); }
  void BeginSwaPutHold(int64_t) override {}
  void EndSwaPutHold(int64_t) override {}
  void DestroyFinishedRequest(int64_t req_id) override { destroyed.push_back(req_id); }
  bool IsPrefixCachingEnabled() override { return false; }
  void AddBatchShared(int64_t, const std::vector<int>&, const size_t, const size_t, const size_t,
                      std::vector<int64_t>&) override {}
  void ClearBatchShared() override {}
  bool ClearCacheForEventRecovery() override {
    ++clear_calls;
    return can_clear_cache;
  }

  std::vector<int64_t> destroyed;
  size_t update_calls = 0;
  size_t clear_calls = 0;
  bool can_clear_cache = true;
};

// ----- Controllable hook manager -----
class FakeHookManager : public ScheduleHookManagerInterface {
 public:
  void AddHook(ScheduleHookPtr) override {}

  ReqIdToNextStep Process(const std::vector<InferRequestPtr>& requests, ScheduleContext&) override {
    process_called = true;
    if (set_decode_stage) {
      // pd_v2: hook stages KV from peer Prefill and flips the request to decode.
      for (const auto& r : requests) {
        r->infer_stage = InferStage::kDecode;
      }
    }
    if (use_process_override) {
      return process_result;
    }
    ReqIdToNextStep out;
    for (const auto& r : requests) {
      out[r->req_id] = NextStep{default_action, 0};
    }
    return out;
  }

  ReqIdToNextStep UpdateAsyncResult(const std::vector<AsyncTaskResult>&, ScheduleContext&) override {
    update_async_called = true;
    return async_result;
  }

  void SetAsyncTaskFinishedCallback(AsyncTaskFinishedCallback cb) override { cb_ = std::move(cb); }

  void OnEvent(const HookEvent& event) override {
    switch (event.type) {
      case HookEventType::kBlocksFreed:
        ++notify_blocks_freed_cnt;
        break;
      case HookEventType::kRequestExited:
        exited.push_back(event.req_id);
        break;
      default:
        break;
    }
  }

  // knobs
  NextStepAction default_action = NextStepAction::kContinue;
  bool set_decode_stage = false;
  bool use_process_override = false;
  ReqIdToNextStep process_result;
  ReqIdToNextStep async_result;

  // observations
  bool process_called = false;
  bool update_async_called = false;
  int notify_blocks_freed_cnt = 0;
  std::vector<int64_t> exited;
  AsyncTaskFinishedCallback cb_;
};

// ----- Controllable backend -----
class FakeBackend : public ScheduleBackendInterface {
 public:
  explicit FakeBackend(const BatchSchedulerConfig& cfg) : ScheduleBackendInterface(cfg) {}

  void PreSchedule(const ScheduleContext&, const std::vector<std::shared_ptr<PlanningBatch>>&,
                   std::vector<ScheduleBackendEvent>& events) override {
    for (auto& e : preschedule_events) events.push_back(e);
    preschedule_events.clear();
  }

  void Schedule(const ScheduleContext& context, std::vector<std::shared_ptr<PlanningBatch>>& planning_batches,
                std::vector<ScheduleBackendEvent>& events) override {
    ++schedule_calls;
    observed_schedule_steps.push_back(context.GetScheduleStep());
    observed_execution_slots.push_back(context.GetCurrentMultiBatchId());
    observed_schedule_state_row_indices.push_back(context.GetScheduleStateRowIndex());
    const bool launch_step_matches = !launch_at_specific_step || context.GetScheduleStep() == required_launch_step;
    if (launch_req != nullptr && !launched_once && launch_step_matches) {
      planning_batches[context.GetCurrentMultiBatchId()]->AddRunningReq(0, launch_req);
      launched_once = true;
    } else if (followup_req != nullptr && launched_once &&
               planning_batches[context.GetCurrentMultiBatchId()]->GetRunningReqNum() == 0) {
      planning_batches[context.GetCurrentMultiBatchId()]->AddRunningReq(0, followup_req);
    }
    for (auto& e : schedule_events) events.push_back(e);
    schedule_events.clear();
  }

  void UpdateWithGenerationResult(size_t, const GenerationOutputGroup&, const ScheduleContext&,
                                  std::vector<ScheduleBackendEvent>& events) override {
    for (auto& e : update_events) events.push_back(e);
    update_events.clear();
  }

  void Stop() override { ++stop_calls; }

  std::vector<ScheduleBackendEvent> preschedule_events;
  std::vector<ScheduleBackendEvent> schedule_events;
  std::vector<ScheduleBackendEvent> update_events;
  std::shared_ptr<InferRequest> launch_req = nullptr;
  // Injected on a later Schedule() after launch_req was launched and the cell Reset.
  std::shared_ptr<InferRequest> followup_req = nullptr;
  bool launched_once = false;
  // Optional test gate: inject launch_req only when Schedule() evaluates this logical step.
  bool launch_at_specific_step = false;
  size_t required_launch_step = 0;
  // Logical pipeline-injection step passed to each Schedule() call. It decides
  // whether a request's pipeline dependency has elapsed; build-ahead may inspect a future step.
  std::vector<size_t> observed_schedule_steps;
  // Index in planning_batches_ filled by each Schedule() call. This is a reusable
  // physical execution slot and does not determine which request queue is read.
  std::vector<size_t> observed_execution_slots;
  // First index in schedule_states[row][dp_idx] read by each Schedule() call.
  // It is neither a request's position within a queue nor the physical slot in
  // observed_execution_slots. Default EDS always reads row 0 even while those
  // physical slots rotate.
  std::vector<size_t> observed_schedule_state_row_indices;
  int schedule_calls = 0;
  int stop_calls = 0;
};

// ----- Minimal workload balancer (assigns dp 0; no-op otherwise) -----
class FakeWorkloadBalancer : public WorkloadBalancerInterface {
 public:
  void AddInferRequests(std::vector<InferRequestPtr>& requests, const ScheduleContext&) override {
    add_called = true;
    for (auto& r : requests) r->attn_dp_group_id = 0;
  }
  std::vector<WorkloadQuota> GetDpSchedulingOrderAndQuota(const PlanningBatch&, const ScheduleContext&,
                                                          InferStage) override {
    return scheduling_order;
  }
  void RecordInflightBatch(const PlanningBatch&, const ScheduleContext&) override { record_called = true; }
  bool IsRequestAcceptable(const InferRequestPtr&, const PlanningBatch&, const WorkloadQuota&, size_t,
                           size_t) const override {
    return true;
  }
  bool add_called = false;
  bool record_called = false;
  // DP group and token quota sequence returned to the backend under test.
  std::vector<WorkloadQuota> scheduling_order;
};

// Keep KsanaPythonInput and Request objects alive: Request/InferRequest hold references into them.
std::vector<std::shared_ptr<KsanaPythonInput>> g_alive_inputs;
std::vector<std::shared_ptr<Request>> g_alive_requests;

std::shared_ptr<InferRequest> MakeReq(int64_t req_id, int token_num = 10) {
  auto input = std::make_shared<KsanaPythonInput>();
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, req_ctx);
  g_alive_inputs.push_back(input);
  g_alive_requests.push_back(request);
  auto infer_req = std::make_shared<InferRequest>(request, 0);
  infer_req->req_id = req_id;
  infer_req->infer_stage = InferStage::kContext;
  infer_req->block_token_num = 16;
  infer_req->attn_dp_group_id = 0;
  for (int i = 0; i < token_num; ++i) {
    infer_req->output_tokens.push_back(i + 100);
  }
  infer_req->ResetPrefillingTokens();
  return infer_req;
}

// Force an inflight task so HasInflightTask() == true.
void MakeInflight(const std::shared_ptr<InferRequest>& req) {
  req->ResetPrefillingTokens();
  req->SetPlanningTask();
  req->LaunchPlanningTask();
}

}  // namespace

// Friend peer: exposes private handlers / members for deterministic single-thread testing.
class EventDrivenScheduleProcessorWhiteBox : public testing::Test {
 protected:
  void SetUp() override {
    g_alive_requests.clear();
    g_alive_inputs.clear();
    FastPathController::GetInstance().ResetForTesting();
    cache_ = std::make_shared<NoopCacheManager>();
    hook_ = std::make_shared<FakeHookManager>();
    runtime_config_.attn_backend_config.block_token_num = 16;
    ResetProcessor(/*max_pp_batch_num=*/1);
  }

  void ResetProcessor(size_t max_pp_batch_num, size_t pipeline_stage_count = 1) {
    ResetProcessorWithBuildAhead(max_pp_batch_num, pipeline_stage_count, max_pp_batch_num == pipeline_stage_count + 1);
  }

  void ResetProcessorWithBuildAhead(size_t max_pp_batch_num, size_t pipeline_stage_count,
                                    bool enable_executor_build_ahead) {
    proc_.reset();
    cfg_.max_pp_batch_num = max_pp_batch_num;
    cfg_.enable_executor_build_ahead = enable_executor_build_ahead;
    backend_ = std::make_shared<FakeBackend>(cfg_);
    proc_ = std::make_unique<EventDrivenScheduleProcessor>(/*dp_num=*/1, pipeline_stage_count, max_pp_batch_num,
                                                           enable_executor_build_ahead);
    proc_->SetScheduleHookManager(hook_);
    proc_->SetCacheManagers({cache_});
    proc_->SetScheduleBackend(backend_);
    proc_->Initialize(nullptr);
  }

  void EnablePpOneBuildAhead() {
    BatchSchedulerConfig sched_cfg = cfg_;
    sched_cfg.scheduler_type = SchedulerType::EVENT_DRIVEN;
    sched_cfg.enable_executor_build_ahead = true;
    sched_cfg.enable_xgrammar = false;
    RuntimeConfig runtime_cfg;
    runtime_cfg.max_pp_batch_num = 2;
    FastPathController::GetInstance().InitializeAtStartup(sched_cfg, runtime_cfg, "qwen2");
    ASSERT_TRUE(FastPathController::GetInstance().IsEnabledAtStartup());
  }

  void TearDown() override {
    proc_.reset();
    g_alive_requests.clear();
    g_alive_inputs.clear();
    FastPathController::GetInstance().ResetForTesting();
  }

  // Register a request into the global index + batch index (and optionally a queue).
  void RegisterReq(const std::shared_ptr<InferRequest>& req, size_t dp = 0, size_t batch = 0) {
    auto* st = proc_->GetScheduleState();
    st->req_id_to_req_ptr[req->req_id] = req;
    st->req_to_batch_idx[req->req_id] = batch;
  }

  DpScheduleState& DpState(size_t batch = 0, size_t dp = 0) {
    return proc_->GetScheduleState()->schedule_states[batch][dp];
  }

  // ---- private handler forwarders ----
  size_t Lookup(int64_t id) { return proc_->LookupScheduleStateRowIndex(id, "test"); }
  void HandleStop(const std::shared_ptr<InferRequest>& r, Status s, size_t dp) { proc_->HandleStopRequest(r, s, dp); }
  void HandleFail(const std::shared_ptr<InferRequest>& r, size_t dp, const std::string& why) {
    proc_->HandleHookFailAndEnd(r, dp, why);
  }
  void HandleRecompute(const std::shared_ptr<InferRequest>& r, Status s, size_t dp) {
    proc_->HandleRecomputeRequest(r, s, dp);
  }
  void HandlePdRestart(const std::shared_ptr<InferRequest>& r, size_t dp) { proc_->HandlePdV2DecodeRestart(r, dp); }
  bool Apply(const std::vector<ScheduleBackendEvent>& evs) { return proc_->ApplyBackendEventsToState(evs); }
  bool ProcessDelayed() { return proc_->ProcessDelayedBackendEvents(); }
  void OnAdd(const std::shared_ptr<EventAddRequestInfo>& i) { proc_->OnEventAddRequest(i); }
  void OnUpdate(const std::shared_ptr<EventUpdateAfterGenerationInfo>& i) { proc_->OnEventUpdateAfterGeneration(i); }
  void OnAsync(const std::shared_ptr<EventAsyncTaskFinishedInfo>& i) { proc_->OnEventAsyncTaskFinished(i); }
  void OnGetResult() { proc_->OnEventGetScheduleResult(); }
  void Dispatch(SchedEvent& e) { proc_->DispatchEvent(e); }
  void UpdateAsync(const EventAsyncTaskFinishedInfo& i) { proc_->UpdateAfterAsyncTaskFinished(i); }
  void Enqueue(const EventAsyncTaskFinishedInfo& i) { proc_->EnqueueAsyncTaskFinished(i); }
  bool TryBuild() { return proc_->TryBuildAndLaunchScheduleResult(proc_->schedule_context_); }
  std::shared_ptr<ScheduleResult> TakeResult() { return proc_->result_queue_.Get(); }
  std::shared_ptr<ScheduleResult> PopResult() { return proc_->result_queue_.NonBlockingGet(); }
  void RunSched() { proc_->RunScheduleForBatches(); }
  void SetCurrentSlotAndStep(size_t batch_id, size_t step) {
    proc_->schedule_context_.SetCurrentMultiBatchId(batch_id);
    proc_->schedule_context_.SetScheduleStateRowIndex(0);
    proc_->schedule_context_.SetScheduleStep(step);
  }
  void RecordLatency() { proc_->RecordStepLatency(); }
  bool IsBuildAheadEnabled() const { return proc_->IsBuildAheadEnabled(); }
  void BeginCacheRecovery(CacheEventPublisher& publisher) {
    proc_->SetCacheEventPublisher(&publisher);
    publisher.recovery_.store(CacheEventPublisher::Recovery::Drain);
  }
  void ProcessCacheEvents() { proc_->ProcessCacheEvents(); }

  // ---- private member accessors ----
  std::vector<ScheduleBackendEvent>& Delayed() { return proc_->delayed_backend_events_; }
  size_t& PipelineDepth() { return proc_->pipeline_depth_; }
  bool& Pending() { return proc_->pending_get_schedule_result_; }
  std::vector<std::shared_ptr<PlanningBatch>>& Planning() { return proc_->planning_batches_; }
  int64_t& LastStepLaunchMs() { return proc_->last_step_launch_ms_; }
  uint32_t& LastStepTokenNum() { return proc_->last_step_token_num_; }
  uint32_t StepTokenEwma() { return proc_->step_token_ewma_.load(); }
  size_t LogicalScheduleStep() const { return proc_->schedule_step_; }
  size_t NextExecutionSlotId() const { return proc_->next_execution_slot_id_; }
  const std::vector<bool>& InflightSlots() const { return proc_->execution_slot_inflight_; }
  size_t InflightReqNum() const {
    size_t total = 0;
    for (size_t n : proc_->slot_inflight_req_num_) {
      total += n;
    }
    return total;
  }
  void SetSchedulerCursor(size_t logical_step, size_t execution_slot_id = 0) {
    proc_->schedule_step_ = logical_step;
    proc_->next_execution_slot_id_ = execution_slot_id;
  }

  BatchSchedulerConfig cfg_;
  RuntimeConfig runtime_config_;
  std::shared_ptr<NoopCacheManager> cache_;
  std::shared_ptr<FakeHookManager> hook_;
  std::shared_ptr<FakeBackend> backend_;
  std::unique_ptr<EventDrivenScheduleProcessor> proc_;
};

// NOTE: kept first on purpose. TryBuildAndLaunchScheduleResult's "gated"
// diagnostic block is throttled to ~1/s via a function-static timestamp; only
// the FIRST gated call in the whole process actually enters it. Running this
// test first (with a populated, inflight batch) ensures that single entry
// exercises the inner running_reqs scan instead of an empty-batch gated call.
TEST_F(EventDrivenScheduleProcessorWhiteBox, TryBuildNotLaunchableGated) {
  auto req = MakeReq(1);
  RegisterReq(req);
  Planning()[0]->AddRunningReq(0, req);  // sets planning task
  req->LaunchPlanningTask();             // -> inflight, no capacity -> not launchable

  EXPECT_FALSE(TryBuild());
}

// ========================= schedule-state row lookup =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, LookupScheduleStateRowIndexFoundAndThrow) {
  auto req = MakeReq(1);
  RegisterReq(req, 0, 0);
  EXPECT_EQ(Lookup(1), 0u);
  EXPECT_THROW(Lookup(999), std::exception);
}

// ========================= HandleStopRequest =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleStopRequestNormal) {
  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().in_plan_schedule_ops.stop_req_ids.insert(1);

  HandleStop(req, Status(RET_SUCCESS), 0);

  EXPECT_TRUE(req->IsStopped());
  EXPECT_TRUE(req->finished);
  EXPECT_EQ(DpState().schedule_ops_for_nodes.stopped_req_ids.size(), 1u);
  EXPECT_EQ(cache_->destroyed.size(), 1u);  // DestroyFinishedRequest hit
  EXPECT_EQ(hook_->exited.size(), 1u);      // OnRequestExited hit
  EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(1), 0u);
  EXPECT_EQ(proc_->GetScheduleState()->req_to_batch_idx.count(1), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleStopRequestAlreadyStoppedSkips) {
  auto req = MakeReq(1);
  RegisterReq(req);
  req->Stop();
  HandleStop(req, Status(RET_SUCCESS), 0);
  EXPECT_EQ(cache_->destroyed.size(), 0u);  // early return, nothing destroyed
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleStopRequestDeferredByPutTracker) {
  auto tracker = std::make_shared<GlobalCachePutTracker>(/*device_count=*/1, cache_);
  tracker->SetDpCacheManagers({cache_});
  proc_->SetGlobalCachePutTracker(tracker);

  auto req = MakeReq(1);
  RegisterReq(req);
  // 模拟最后一段 prefill：SetPlanningTask 后 remaining.prefill 已为 0
  ScheduleTaskWorkload last;
  last.prefill_token_num = 0;
  last.prefill_start_offset = req->GetPrefillingTokens().size();
  req->SetRemainingWorkload(last);
  tracker->OnBatchDispatched({req});  // register a pending put -> defer destruction

  HandleStop(req, Status(RET_SUCCESS), 0);

  EXPECT_TRUE(req->finished);
  EXPECT_EQ(cache_->destroyed.size(), 0u);  // destruction deferred, not called inline
  EXPECT_TRUE(tracker->HasDeferredRequests());
}

// Access-log / pd_v2 phase metrics in HandleStopRequest. REPORT_METRIC is a no-op
// without a process profiler; these tests exercise every guarded branch so the
// new lines stay covered under gcov.
TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleStopRequestReportsAccessLogAndPdV2Metrics) {
  auto req = MakeReq(1, /*token_num=*/4);  // 4 output tokens, empty input -> output_token_num=4
  RegisterReq(req);

  // Monotonic timeline (arrive is stamped in InferRequest ctor).
  const uint64_t arrive = req->timestamp_in_us;
  ASSERT_GT(arrive, 0u);
  req->scheduled_time_us.store(arrive + 300);
  req->first_token_time_us.store(arrive + 200);  // first token before decode schedule -> decode_queue
  // finish_time_us is StampOnce'd inside HandleStopRequest.

  // Remote Prefill path: dispatched > 0 enables the pd_v2 block.
  req->pd_v2.prefill_dispatched_time_us.store(arrive + 50);
  req->pd_v2.blocks_allocated_time_us.store(arrive + 40);   // admit_us
  req->pd_v2.prefill_complete_time_us.store(arrive + 180);  // remote_rtt
  req->pd_v2.pf_queue_us.store(20);
  req->pd_v2.pf_compute_us.store(30);
  req->pd_v2.pf_send_us.store(10);  // pf_total=60 < remote_rtt=130 -> kv_transfer

  HandleStop(req, Status(RET_SUCCESS), 0);

  EXPECT_TRUE(req->finished);
  EXPECT_GT(req->finish_time_us.load(), 0u);
  EXPECT_EQ(cache_->destroyed.size(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleStopRequestPdV2SkipsKvTransferWhenPfExceedsRtt) {
  auto req = MakeReq(2, /*token_num=*/3);
  RegisterReq(req);

  const uint64_t arrive = req->timestamp_in_us;
  req->scheduled_time_us.store(arrive + 10);
  req->first_token_time_us.store(arrive + 20);  // scheduled < first_token -> skip decode_queue
  req->pd_v2.prefill_dispatched_time_us.store(arrive + 5);
  req->pd_v2.blocks_allocated_time_us.store(0);            // skip admit (blocks_alloc < arrive)
  req->pd_v2.prefill_complete_time_us.store(arrive + 15);  // remote_rtt = 10
  req->pd_v2.pf_queue_us.store(100);                       // pf_total > remote_rtt -> skip kv_transfer
  req->pd_v2.pf_compute_us.store(0);
  req->pd_v2.pf_send_us.store(0);

  HandleStop(req, Status(RET_SUCCESS), 0);
  EXPECT_TRUE(req->finished);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleStopRequestSkipsMetricsForPrefillDecodeTargets) {
  auto req = MakeReq(3, /*token_num=*/4);
  RegisterReq(req);
  // Prefill-side requests carry a decode topology; metrics gate requires empty.
  req->pd_v2.decode_topology.stages.push_back(pd_v2::DecodeStagePlacementLite{});
  req->pd_v2.prefill_dispatched_time_us.store(12345);

  HandleStop(req, Status(RET_SUCCESS), 0);
  EXPECT_TRUE(req->finished);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleStopRequestSkipsMetricsOnErrorOrNoOutput) {
  // Error status: skip the whole metrics block.
  {
    auto req = MakeReq(4, /*token_num=*/4);
    RegisterReq(req);
    req->pd_v2.prefill_dispatched_time_us.store(1);
    HandleStop(req, Status(RET_RUNTIME_FAILED, "boom"), 0);
    EXPECT_TRUE(req->finished);
  }
  // output_token_num == 0 (output_tokens == input_tokens): also skip.
  {
    auto req = MakeReq(5, /*token_num=*/0);
    req->input_tokens = {1, 2, 3};
    req->output_tokens = req->input_tokens;
    RegisterReq(req);
    req->pd_v2.prefill_dispatched_time_us.store(1);
    HandleStop(req, Status(RET_SUCCESS), 0);
    EXPECT_TRUE(req->finished);
  }
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleStopRequestPdV2SkipsRemoteWhenCompleteBeforeDispatch) {
  auto req = MakeReq(6, /*token_num=*/2);
  RegisterReq(req);

  const uint64_t arrive = req->timestamp_in_us;
  req->scheduled_time_us.store(arrive + 50);
  req->first_token_time_us.store(arrive + 40);
  req->pd_v2.prefill_dispatched_time_us.store(arrive + 100);
  req->pd_v2.blocks_allocated_time_us.store(arrive + 10);
  req->pd_v2.prefill_complete_time_us.store(arrive + 50);  // complete < dispatched -> skip rtt block

  HandleStop(req, Status(RET_SUCCESS), 0);
  EXPECT_TRUE(req->finished);
}

// ========================= HandleHookFailAndEnd =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleHookFailAndEndNullAndStopped) {
  HandleFail(nullptr, 0, "x");  // null -> ERROR + return (no crash)
  auto req = MakeReq(1);
  RegisterReq(req);
  req->Stop();
  HandleFail(req, 0, "x");  // already stopped -> skip
  EXPECT_EQ(cache_->destroyed.size(), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleHookFailAndEndNormalSetsRuntimeFailed) {
  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().prefilling_reqs.push_back(req);
  DpState().preprocessing_reqs[1] = req;

  HandleFail(req, 0, "boom");

  EXPECT_TRUE(req->finished);
  EXPECT_EQ(req->finish_status.GetCode(), RET_RUNTIME_FAILED);
  EXPECT_TRUE(DpState().prefilling_reqs.empty());
  EXPECT_EQ(DpState().preprocessing_reqs.count(1), 0u);
  EXPECT_EQ(hook_->exited.size(), 1u);
  // This path releases the request internally, so the executor must still be told to
  // free its resources (compressor slot included) through the stop list.
  ASSERT_EQ(DpState().schedule_ops_for_nodes.stopped_req_ids.size(), 1u);
  EXPECT_EQ(DpState().schedule_ops_for_nodes.stopped_req_ids[0], 1);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleHookFailAndEndPreservesStatusAndSkipsDoubleNotify) {
  auto req = MakeReq(1);
  RegisterReq(req);
  // Simulate an already-finished, already-status'd request (e.g. timed-out / aborted).
  req->finished = true;
  req->finish_status = Status(RET_REQUEST_TIMEOUT, "timeout");

  HandleFail(req, 0, "boom");

  // Specific status preserved, not overwritten by RET_RUNTIME_FAILED.
  EXPECT_EQ(req->finish_status.GetCode(), RET_REQUEST_TIMEOUT);
}

// pd_v2 Decode: the hook ends a request when the token(s) the peer Prefill sampled already
// complete it. That is a normal completion, so it must keep its OK status — the client sees a
// successful response — even though it leaves through the hook's fail-and-end path.
TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleHookFailAndEndKeepsOkForHookCompletedRequest) {
  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().prefilling_reqs.push_back(req);
  DpState().preprocessing_reqs[1] = req;
  ASSERT_TRUE(req->finish_status.OK());
  req->MarkCompletedBeforeDecode();

  HandleFail(req, 0, "completed before decode");

  EXPECT_TRUE(req->finished);
  EXPECT_TRUE(req->finish_status.OK()) << "a request the hook completed is not a failure";
  EXPECT_TRUE(req->IsCompletedBeforeDecode());
  EXPECT_TRUE(DpState().prefilling_reqs.empty());
  EXPECT_EQ(hook_->exited.size(), 1u);
}

// The contrast case: a genuinely failed hook keeps behaving as a failure. Without the dedicated
// flag this and the case above are indistinguishable, which is why they are asserted together.
TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleHookFailAndEndMarksRuntimeFailedWithoutTheFlag) {
  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().prefilling_reqs.push_back(req);
  ASSERT_FALSE(req->IsCompletedBeforeDecode());

  HandleFail(req, 0, "prefill refused the route");

  EXPECT_EQ(req->finish_status.GetCode(), RET_RUNTIME_FAILED);
}

// ========================= HandleRecomputeRequest =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleRecomputeNullAndStopped) {
  HandleRecompute(nullptr, Status(), 0);  // null -> ERROR + return

  // 已 stopped 且已离场（不在调度索引里）→ 直接丢弃，不重复释放。
  auto gone = MakeReq(2);
  gone->Stop();
  HandleRecompute(gone, Status(), 0);
  EXPECT_EQ(cache_->destroyed.size(), 0u);

  // 客户端 abort（尚未 Stop）但仍被调度器持有 → 必须走停止路径释放，否则 KV block / compressor slot 泄漏。
  auto held = MakeReq(1);
  RegisterReq(held);
  held->aborted = true;
  HandleRecompute(held, Status(), 0);
  EXPECT_EQ(cache_->destroyed.size(), 1u);
  ASSERT_EQ(DpState().schedule_ops_for_nodes.stopped_req_ids.size(), 1u);
  EXPECT_EQ(DpState().schedule_ops_for_nodes.stopped_req_ids[0], 1);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleRecomputeNonPdV2RequeuesPrefill) {
  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().in_plan_schedule_ops.recompute_req_ids.insert(1);

  HandleRecompute(req, Status(), 0);

  EXPECT_FALSE(req->IsStopped());  // Restart() un-stops
  ASSERT_EQ(DpState().prefilling_reqs.size(), 1u);
  EXPECT_EQ(DpState().prefilling_reqs[0]->req_id, 1);
  EXPECT_EQ(DpState().schedule_ops_for_nodes.recomputed_req_ids.size(), 1u);
  EXPECT_EQ(cache_->destroyed.size(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleRecomputeAlreadyInPrefillingNoDuplicate) {
  auto req = MakeReq(1);
  RegisterReq(req);
  // Pre-seed prefilling_reqs so HasReqInQueue() iterates a populated queue and
  // returns true -> recompute must NOT push a duplicate.
  DpState().prefilling_reqs.push_back(req);

  HandleRecompute(req, Status(), 0);

  EXPECT_EQ(DpState().prefilling_reqs.size(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleRecomputeKvFromRemoteGoesToPdRestart) {
  auto req = MakeReq(1);
  RegisterReq(req);
  req->pd_v2.kv_from_remote = true;  // forces HandlePdV2DecodeRestart path

  HandleRecompute(req, Status(), 0);

  // PD restart re-injects as an AddRequest event and re-registers the index.
  EXPECT_FALSE(req->pd_v2.kv_from_remote);
  EXPECT_TRUE(req->pd_v2.restart_resubmit);
  EXPECT_EQ(req->infer_stage, InferStage::kContext);
  EXPECT_EQ(DpState().schedule_ops_for_nodes.recomputed_req_ids.size(), 1u);
  // Not pushed into prefilling_reqs (the non-PD branch is skipped).
  EXPECT_TRUE(DpState().prefilling_reqs.empty());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandleRecomputePdV2DecodeModeGoesToPdRestart) {
  proc_->SetPdV2DecodeMode(true);
  auto req = MakeReq(1);
  RegisterReq(req);

  HandleRecompute(req, Status(), 0);

  EXPECT_TRUE(req->pd_v2.restart_resubmit);
  EXPECT_TRUE(DpState().prefilling_reqs.empty());
}

// ========================= HandlePdV2DecodeRestart =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, HandlePdV2DecodeRestartResetsState) {
  auto req = MakeReq(1);
  RegisterReq(req);
  req->pd_v2.kv_from_remote = true;
  req->pd_v2.awaiting_prefill = true;
  req->pd_v2.pending_stop = true;
  req->kv_cache_blocks = {1, 2, 3};
  req->swa_kv_cache_blocks = {4};
  req->kv_cached_token_num = 5;

  HandlePdRestart(req, 0);

  EXPECT_FALSE(req->pd_v2.kv_from_remote);
  EXPECT_FALSE(req->pd_v2.awaiting_prefill);
  EXPECT_FALSE(req->pd_v2.pending_stop);
  EXPECT_TRUE(req->kv_cache_blocks.empty());
  EXPECT_TRUE(req->swa_kv_cache_blocks.empty());
  EXPECT_EQ(req->kv_cached_token_num, 0u);
  EXPECT_TRUE(req->need_recreate_generator);
  EXPECT_TRUE(req->pd_v2.restart_resubmit);
  EXPECT_EQ(hook_->exited.size(), 1u);
  EXPECT_EQ(cache_->destroyed.size(), 1u);
}

// ========================= ApplyBackendEventsToState =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, ApplyEmptyAndNullReq) {
  EXPECT_FALSE(Apply({}));  // empty -> false

  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kStopRequest;
  ev.req_ptr = nullptr;
  EXPECT_FALSE(Apply({ev}));  // null req skipped, no resource released
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, ApplyMoveToDecode) {
  auto req = MakeReq(1);
  auto other = MakeReq(7);
  RegisterReq(req);
  RegisterReq(other);
  DpState().prefilling_reqs.push_back(req);
  DpState().decoding_reqs.push_back(other);  // populate so HasReqInQueue iterates

  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kMoveToDecode;
  ev.dp_idx = 0;
  ev.req_ptr = req;
  EXPECT_FALSE(Apply({ev}));  // move is not a resource release

  EXPECT_TRUE(DpState().prefilling_reqs.empty());
  ASSERT_EQ(DpState().decoding_reqs.size(), 2u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, ApplyStopImmediate) {
  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().decoding_reqs.push_back(req);

  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kStopRequest;
  ev.dp_idx = 0;
  ev.req_ptr = req;
  ev.status = Status(RET_SUCCESS);

  EXPECT_TRUE(Apply({ev}));                      // resource released
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 1);  // NotifyBlocksFreed fired
  EXPECT_TRUE(req->IsStopped());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, ApplyStopWithNullPlanningBatch) {
  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().decoding_reqs.push_back(req);
  Planning()[0] = nullptr;  // exercise the null planning_batch guard in remove_from_state_and_batches

  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kStopRequest;
  ev.dp_idx = 0;
  ev.req_ptr = req;
  EXPECT_TRUE(Apply({ev}));
  EXPECT_TRUE(req->IsStopped());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, ApplyRecomputeImmediate) {
  auto req = MakeReq(1);
  RegisterReq(req);

  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kRecomputeRequest;
  ev.dp_idx = 0;
  ev.req_ptr = req;

  EXPECT_TRUE(Apply({ev}));
  EXPECT_EQ(DpState().prefilling_reqs.size(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, ApplyWithInflightDefersEvent) {
  auto req = MakeReq(1);
  RegisterReq(req);
  MakeInflight(req);
  ASSERT_TRUE(req->HasInflightTask());

  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kStopRequest;
  ev.dp_idx = 0;
  ev.req_ptr = req;

  EXPECT_FALSE(Apply({ev}));  // deferred, not applied -> no resource released
  EXPECT_EQ(Delayed().size(), 1u);
}

// ========================= ProcessDelayedBackendEvents =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, ProcessDelayedEmpty) { EXPECT_FALSE(ProcessDelayed()); }

TEST_F(EventDrivenScheduleProcessorWhiteBox, ProcessDelayedNullAndStillInflightAndReady) {
  // (1) null req entry -> erased.
  {
    ScheduleBackendEvent ev;
    ev.req_ptr = nullptr;
    Delayed().push_back(ev);
  }
  // (2) still-inflight req -> kept.
  auto busy = MakeReq(2);
  RegisterReq(busy);
  MakeInflight(busy);
  {
    ScheduleBackendEvent ev;
    ev.type = ScheduleBackendEventType::kStopRequest;
    ev.req_ptr = busy;
    Delayed().push_back(ev);
  }
  // (3) ready (no inflight) stop -> applied.
  auto ready = MakeReq(3);
  RegisterReq(ready);
  {
    ScheduleBackendEvent ev;
    ev.type = ScheduleBackendEventType::kStopRequest;
    ev.req_ptr = ready;
    Delayed().push_back(ev);
  }

  EXPECT_TRUE(ProcessDelayed());
  EXPECT_TRUE(ready->IsStopped());
  // null removed + ready removed; busy stays.
  ASSERT_EQ(Delayed().size(), 1u);
  EXPECT_EQ(Delayed()[0].req_ptr->req_id, 2);

  // Now retire busy's inflight and process the recompute-flavored delayed event.
  busy->ResetInflightTask();
  Delayed()[0].type = ScheduleBackendEventType::kRecomputeRequest;
  EXPECT_TRUE(ProcessDelayed());
  EXPECT_TRUE(Delayed().empty());
}

// ========================= OnEventAddRequest =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnAddNullAndEmpty) {
  OnAdd(nullptr);
  auto info = std::make_shared<EventAddRequestInfo>();
  OnAdd(info);  // empty reqs -> early return
  SUCCEED();
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnAddContinueRoutesToPrefilling) {
  auto req = MakeReq(1);
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = {req};
  hook_->default_action = NextStepAction::kContinue;

  OnAdd(info);

  EXPECT_TRUE(hook_->process_called);
  ASSERT_EQ(DpState().prefilling_reqs.size(), 1u);
  EXPECT_EQ(proc_->GetScheduleState()->req_to_batch_idx.at(1), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, PpTwoDefaultsToOneGlobalRequestQueue) {
  ResetProcessor(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/2);
  auto req1 = MakeReq(1);
  auto req2 = MakeReq(2);
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = {req1, req2};

  OnAdd(info);

  EXPECT_EQ(proc_->GetScheduleState()->req_to_batch_idx.at(1), 0u);
  EXPECT_EQ(proc_->GetScheduleState()->req_to_batch_idx.at(2), 0u);
  EXPECT_EQ(DpState(/*batch=*/0).prefilling_reqs.size(), 2u);
  EXPECT_TRUE(DpState(/*batch=*/1).prefilling_reqs.empty());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, ExplicitDistributorRetainsBucketedPath) {
  ResetProcessor(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/2);
  PPMultibatchWBStrategy strategy;
  strategy.enable = true;
  proc_->SetPpBatchDistributor(std::make_shared<PpBatchDistributor>(strategy));
  auto req1 = MakeReq(1);
  auto req2 = MakeReq(2);
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = {req1, req2};

  OnAdd(info);

  EXPECT_EQ(proc_->GetScheduleState()->req_to_batch_idx.at(1), 0u);
  EXPECT_EQ(proc_->GetScheduleState()->req_to_batch_idx.at(2), 1u);
  EXPECT_EQ(DpState(/*batch=*/0).prefilling_reqs.size(), 1u);
  EXPECT_EQ(DpState(/*batch=*/1).prefilling_reqs.size(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, SchedulerPlanCountDoesNotSelectBuildAheadMode) {
  ResetProcessorWithBuildAhead(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/4,
                               /*enable_executor_build_ahead=*/true);
  EXPECT_TRUE(IsBuildAheadEnabled());
  EXPECT_EQ(Planning().size(), 2u);

  ResetProcessorWithBuildAhead(/*max_pp_batch_num=*/5, /*pipeline_stage_count=*/4,
                               /*enable_executor_build_ahead=*/false);
  EXPECT_FALSE(IsBuildAheadEnabled());
  EXPECT_EQ(Planning().size(), 5u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnAddPdV2SkipPrefillRoutesToDecoding) {
  auto req = MakeReq(1);
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = {req};
  hook_->default_action = NextStepAction::kContinue;
  hook_->set_decode_stage = true;  // hook flips infer_stage to kDecode (post ResetPrefillingTokens)

  OnAdd(info);

  ASSERT_EQ(DpState().decoding_reqs.size(), 1u);
  EXPECT_TRUE(DpState().prefilling_reqs.empty());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnAddNoNextStepDefaultsToPrefilling) {
  auto req = MakeReq(1);
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = {req};
  hook_->use_process_override = true;
  hook_->process_result = {};  // no entry for req -> "no next_step" warning branch

  OnAdd(info);

  ASSERT_EQ(DpState().prefilling_reqs.size(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnAddWaitAsyncMovesToPreprocessing) {
  auto req = MakeReq(1);
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = {req};
  hook_->default_action = NextStepAction::kWaitAsyncResult;

  OnAdd(info);

  EXPECT_EQ(DpState().preprocessing_reqs.count(1), 1u);
  EXPECT_TRUE(DpState().prefilling_reqs.empty());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnAddFailAndEndCleansUp) {
  auto req = MakeReq(1);
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = {req};
  hook_->default_action = NextStepAction::kFailAndEnd;

  OnAdd(info);

  EXPECT_TRUE(req->finished);
  EXPECT_EQ(req->finish_status.GetCode(), RET_RUNTIME_FAILED);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnAddKeepsOutputForRestartResubmit) {
  auto req = MakeReq(1, 4);
  req->output_tokens.push_back(777);  // accumulated generated token
  size_t before = req->output_tokens.size();
  req->pd_v2.restart_resubmit = true;
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = {req};

  OnAdd(info);

  // restart_resubmit must NOT reset output_tokens to input_tokens.
  EXPECT_EQ(req->output_tokens.size(), before);
  EXPECT_FALSE(req->pd_v2.restart_resubmit);  // consumed
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnAddWithDistributor) {
  proc_->SetPpBatchDistributor(std::make_shared<PpBatchDistributor>(PPMultibatchWBStrategy{}));
  auto req = MakeReq(1);
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = {req};
  hook_->default_action = NextStepAction::kWaitAsyncResult;  // distributor placed -> moved to preprocessing

  OnAdd(info);

  EXPECT_EQ(DpState().preprocessing_reqs.count(1), 1u);
}

// ========================= UpdateAfterAsyncTaskFinished =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, UpdateAsyncEmptyReturns) {
  EventAsyncTaskFinishedInfo info;  // empty task_results
  UpdateAsync(info);
  SUCCEED();
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, UpdateAsyncContinueToPrefilling) {
  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().preprocessing_reqs[1] = req;
  hook_->async_result = {{1, NextStep{NextStepAction::kContinue, 0}}};

  EventAsyncTaskFinishedInfo info;
  info.task_results.push_back(AsyncTaskResult{});
  UpdateAsync(info);

  ASSERT_EQ(DpState().prefilling_reqs.size(), 1u);
  EXPECT_EQ(DpState().preprocessing_reqs.count(1), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, UpdateAsyncContinueToDecoding) {
  auto req = MakeReq(1);
  req->infer_stage = InferStage::kDecode;
  RegisterReq(req);
  DpState().preprocessing_reqs[1] = req;
  hook_->async_result = {{1, NextStep{NextStepAction::kContinue, 0}}};

  EventAsyncTaskFinishedInfo info;
  info.task_results.push_back(AsyncTaskResult{});
  UpdateAsync(info);

  ASSERT_EQ(DpState().decoding_reqs.size(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, UpdateAsyncContinueOrphanWhenNotPreprocessing) {
  auto req = MakeReq(1);
  RegisterReq(req);
  // NOT in preprocessing_reqs -> orphan ERROR branch.
  hook_->async_result = {{1, NextStep{NextStepAction::kContinue, 0}}};

  EventAsyncTaskFinishedInfo info;
  info.task_results.push_back(AsyncTaskResult{});
  UpdateAsync(info);

  EXPECT_TRUE(DpState().prefilling_reqs.empty());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, UpdateAsyncFailAndEnd) {
  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().preprocessing_reqs[1] = req;
  hook_->async_result = {{1, NextStep{NextStepAction::kFailAndEnd, 0}}};

  EventAsyncTaskFinishedInfo info;
  info.task_results.push_back(AsyncTaskResult{});
  UpdateAsync(info);

  EXPECT_TRUE(req->finished);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, UpdateAsyncWaitDefault) {
  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().preprocessing_reqs[1] = req;
  hook_->async_result = {{1, NextStep{NextStepAction::kWaitAsyncResult, 0}}};

  EventAsyncTaskFinishedInfo info;
  info.task_results.push_back(AsyncTaskResult{});
  UpdateAsync(info);

  EXPECT_EQ(DpState().preprocessing_reqs.count(1), 1u);  // stays
}

// ========================= OnEventAsyncTaskFinished / Enqueue =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnAsyncEmptyAndNonEmpty) {
  OnAsync(nullptr);
  auto info = std::make_shared<EventAsyncTaskFinishedInfo>();
  OnAsync(info);  // empty -> early return

  auto req = MakeReq(1);
  RegisterReq(req);
  DpState().preprocessing_reqs[1] = req;
  hook_->async_result = {{1, NextStep{NextStepAction::kContinue, 0}}};
  info->task_results.push_back(AsyncTaskResult{});
  OnAsync(info);
  EXPECT_EQ(DpState().prefilling_reqs.size(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, EnqueueEmptyAndNonEmpty) {
  EventAsyncTaskFinishedInfo empty;
  Enqueue(empty);  // empty -> no-op
  EventAsyncTaskFinishedInfo info;
  info.task_results.push_back(AsyncTaskResult{});
  Enqueue(info);  // enqueued to event_queue_
  SUCCEED();
}

// ========================= DispatchEvent =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, DispatchAllEventTypes) {
  // EventAddRequest
  {
    auto info = std::make_shared<EventAddRequestInfo>();
    info->reqs = {MakeReq(1)};
    SchedEvent e(info);
    Dispatch(e);
  }
  // EventUpdateAfterGeneration
  {
    auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
    info->gen_results.multi_batch_id = 0;
    SchedEvent e(info);
    Dispatch(e);
  }
  // EventAsyncTaskFinished
  {
    auto info = std::make_shared<EventAsyncTaskFinishedInfo>();
    info->task_results.push_back(AsyncTaskResult{});
    SchedEvent e(info);
    Dispatch(e);
  }
  // EventGetScheduleResult (empty event)
  {
    SchedEvent e;
    Dispatch(e);
  }
  SUCCEED();
}

// ========================= OnEventUpdateAfterGeneration =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnUpdateDecrementsPipelineAndRecordsLatency) {
  PipelineDepth() = 1;
  auto req = MakeReq(1);
  RegisterReq(req);
  // Backend emits a stop event for this request.
  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kStopRequest;
  ev.dp_idx = 0;
  ev.req_ptr = req;
  backend_->update_events = {ev};

  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results.multi_batch_id = 0;
  OnUpdate(info);

  EXPECT_EQ(PipelineDepth(), 0u);
  EXPECT_TRUE(req->IsStopped());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnUpdateUsesFrozenGenerationPayload) {
  auto req = MakeReq(1);
  RegisterReq(req);
  req->generated_tokens = {77};

  GenerationResult result;
  result.generated_tokens = {55};
  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results.multi_batch_id = 0;
  info->gen_results.reqs = {{req}};
  result.SerializeToVector(info->gen_results.serialized_results[req->req_id]);

  OnUpdate(info);

  EXPECT_EQ(req->generated_tokens, std::vector<int>({55}));
}

// ========================= TryBuildAndLaunchScheduleResult =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, TryBuildLaunches) {
  auto req = MakeReq(1);
  RegisterReq(req);
  Planning()[0]->AddRunningReq(0, req);
  DpState().schedule_ops_for_nodes.stopped_req_ids.push_back(42);

  EXPECT_TRUE(TryBuild());
  EXPECT_EQ(PipelineDepth(), 1u);
  EXPECT_FALSE(Pending());
  // schedule_ops_for_nodes reset after build.
  EXPECT_TRUE(DpState().schedule_ops_for_nodes.stopped_req_ids.empty());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, PpOneBuildAheadLaunchesSecondDecodeStep) {
  ResetProcessor(/*max_pp_batch_num=*/2);
  EnablePpOneBuildAhead();
  auto req = MakeReq(1);
  RegisterReq(req);
  Planning()[0]->AddRunningReq(0, req);

  ASSERT_TRUE(TryBuild());
  ASSERT_EQ(req->GetInflightCount(), 1u);

  req->generated_tokens = {88};
  ScheduleTaskWorkload workload;
  workload.generated_token_num = 1;
  workload.sampling_token_num = 1;
  req->SetPlanningWorkload(workload);
  Planning()[1]->AddRunningReq(0, req);
  SetCurrentSlotAndStep(/*batch_id=*/1, /*step=*/1);

  EXPECT_TRUE(TryBuild());
  EXPECT_EQ(req->GetInflightCount(), 2u);
  EXPECT_EQ(req->forwarding_tokens.back(), InferRequest::kFastPathPlaceholderTokenId);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, NotifyRetiresSplitPrefillWithoutWaitingForSampling) {
  ResetProcessor(/*max_pp_batch_num=*/2);
  EnablePpOneBuildAhead();
  auto req = MakeReq(1, /*token_num=*/6);
  RegisterReq(req);
  ScheduleTaskWorkload workload;
  workload.prefill_token_num = 2;
  req->SetPlanningWorkload(workload);
  Planning()[0]->AddRunningReq(0, req);

  ASSERT_TRUE(TryBuild());
  auto result = TakeResult();
  ASSERT_NE(result, nullptr);
  ASSERT_TRUE(req->IsSplitPrefillStep());

  proc_->NotifyNextPPMultiBatch(0, result->schedule_output);

  EXPECT_FALSE(req->HasInflightTask());
  EXPECT_EQ(req->GetPlanningWorkload().prefill_token_num, 4u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, NotifyKeepsSplitPrefillInflightWhenMaxPpIsOne) {
  auto req = MakeReq(1, /*token_num=*/6);
  RegisterReq(req);
  ScheduleTaskWorkload workload;
  workload.prefill_token_num = 2;
  req->SetPlanningWorkload(workload);
  Planning()[0]->AddRunningReq(0, req);

  ASSERT_TRUE(TryBuild());
  auto result = TakeResult();
  ASSERT_NE(result, nullptr);
  ASSERT_TRUE(req->IsSplitPrefillStep());

  proc_->NotifyNextPPMultiBatch(0, result->schedule_output);

  EXPECT_TRUE(req->HasInflightTask());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, MiddlePrefillIsEligibleOnNextLogicalStep) {
  ResetProcessor(/*max_pp_batch_num=*/5, /*pipeline_stage_count=*/4);
  auto req = MakeReq(200, /*token_num=*/6);
  RegisterReq(req);
  DpState().prefilling_reqs.push_back(req);
  ScheduleTaskWorkload workload;
  workload.prefill_token_num = 3;
  workload.sampling_token_num = 1;
  req->SetPlanningWorkload(workload);
  Planning()[2]->AddRunningReq(0, req);
  SetCurrentSlotAndStep(/*batch_id=*/2, /*step=*/7);

  ASSERT_TRUE(TryBuild());
  auto result = PopResult();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(req->GetNextEligibleScheduleStep(), 8u);

  proc_->NotifyNextPPMultiBatch(2, result->schedule_output);
  EXPECT_EQ(proc_->GetScheduleState()->req_to_batch_idx.at(req->req_id), 0u);
  EXPECT_FALSE(req->HasInflightTask());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, FinalPrefillWaitsOnePipelineDepth) {
  ResetProcessor(/*max_pp_batch_num=*/5, /*pipeline_stage_count=*/4);
  auto req = MakeReq(201, /*token_num=*/6);
  RegisterReq(req);
  ScheduleTaskWorkload workload;
  workload.prefill_token_num = 6;
  workload.sampling_token_num = 1;
  req->SetPlanningWorkload(workload);
  Planning()[2]->AddRunningReq(0, req);
  SetCurrentSlotAndStep(/*batch_id=*/2, /*step=*/7);

  ASSERT_TRUE(TryBuild());

  EXPECT_EQ(req->GetNextEligibleScheduleStep(), 11u);
  EXPECT_EQ(proc_->GetScheduleState()->req_to_batch_idx.at(req->req_id), 0u);
  EXPECT_TRUE(req->HasInflightTask());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, TryBuildPipelineFullPending) {
  auto req = MakeReq(1);
  RegisterReq(req);
  Planning()[0]->AddRunningReq(0, req);
  PipelineDepth() = 2;  // == kMaxPipelineDepth

  EXPECT_FALSE(TryBuild());
  EXPECT_TRUE(Pending());  // any_pending -> pending set
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, TryBuildWithPutTrackerOnBatchDispatched) {
  auto tracker = std::make_shared<GlobalCachePutTracker>(1, cache_);
  tracker->SetDpCacheManagers({cache_});
  proc_->SetGlobalCachePutTracker(tracker);

  auto req = MakeReq(1);
  RegisterReq(req);
  Planning()[0]->AddRunningReq(0, req);

  EXPECT_TRUE(TryBuild());  // OnBatchDispatched path executed
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, InflightReqNumTracksLaunchAndGenerationReturn) {
  ResetProcessor(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/2);
  EXPECT_EQ(InflightReqNum(), 0u);

  // Slot 0 launches two requests, slot 1 launches one.
  const std::vector<size_t> reqs_per_slot = {2, 1};
  int64_t next_req_id = 40;
  for (size_t slot = 0; slot < reqs_per_slot.size(); ++slot) {
    for (size_t i = 0; i < reqs_per_slot[slot]; ++i) {
      auto req = MakeReq(next_req_id++);
      RegisterReq(req);
      Planning()[slot]->AddRunningReq(0, req);
    }
    SetCurrentSlotAndStep(slot, slot);
    ASSERT_TRUE(TryBuild());
  }

  // Planned count is cleared on launch, so only the inflight count reflects the launched requests.
  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 0u);
  EXPECT_EQ(Planning()[1]->GetRunningReqNum(), 0u);
  EXPECT_EQ(InflightReqNum(), 3u);

  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results.multi_batch_id = 0;
  OnUpdate(info);
  EXPECT_EQ(InflightReqNum(), 1u);

  info->gen_results.multi_batch_id = 1;
  OnUpdate(info);
  EXPECT_EQ(InflightReqNum(), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, InflightReqNumTracksBucketedLaunch) {
  ResetProcessor(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/2);
  PPMultibatchWBStrategy strategy;
  strategy.enable = true;
  proc_->SetPpBatchDistributor(std::make_shared<PpBatchDistributor>(strategy));
  ASSERT_TRUE(proc_->IsBucketedSchedulingEnabled());

  auto req = MakeReq(50);
  RegisterReq(req, /*dp=*/0, /*batch=*/1);
  Planning()[1]->AddRunningReq(0, req);
  ASSERT_TRUE(TryBuild());
  EXPECT_EQ(InflightReqNum(), 1u);

  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results.multi_batch_id = 1;
  OnUpdate(info);
  EXPECT_EQ(InflightReqNum(), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, InflightReqNumZeroWhenNothingLaunched) {
  auto req = MakeReq(60);
  RegisterReq(req);
  Planning()[0]->AddRunningReq(0, req);
  PipelineDepth() = 1;

  // Pipeline is full, so the planned request is not launched and must not count as inflight.
  EXPECT_FALSE(TryBuild());
  EXPECT_EQ(InflightReqNum(), 0u);
  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 1u);
}

// ========================= RunScheduleForBatches =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, RunScheduleNoEvents) {
  RunSched();  // PreSchedule + Schedule emit nothing -> single pass
  EXPECT_EQ(backend_->schedule_calls, 1);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, RunScheduleWithoutPendingPullKeepsPlan) {
  auto req = MakeReq(1);
  RegisterReq(req);
  backend_->launch_req = req;

  RunSched();

  EXPECT_EQ(backend_->schedule_calls, 1);
  EXPECT_EQ(PopResult(), nullptr);
  EXPECT_TRUE(Planning()[0]->dp_batches[0].IsInBatch(req->req_id));
  RunSched();
  EXPECT_EQ(backend_->schedule_calls, 2);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, RunSchedulePipelineFullKeepsPlanAndResumesSecondPass) {
  auto inflight = MakeReq(1);
  auto planned = MakeReq(2, /*token_num=*/3);
  auto followup = MakeReq(3, /*token_num=*/4);
  for (const auto& req : {inflight, planned, followup}) {
    RegisterReq(req);
  }
  Planning()[0]->AddRunningReq(0, inflight);
  ASSERT_TRUE(TryBuild());
  ASSERT_NE(PopResult(), nullptr);
  SetSchedulerCursor(/*logical_step=*/1);
  backend_->launch_req = planned;
  OnGetResult();

  // M=1 can create a launchable plan while its only execution slot is full.
  // Neither this call nor another poll may enter pass 1 or consume the plan.
  for (int poll = 0; poll < 2; ++poll) {
    RunSched();

    EXPECT_EQ(backend_->schedule_calls, poll + 1);
    EXPECT_EQ(PopResult(), nullptr);
    EXPECT_TRUE(Pending());
    EXPECT_EQ(PipelineDepth(), 1u);
    EXPECT_TRUE(InflightSlots()[0]);
    EXPECT_EQ(LogicalScheduleStep(), 1u);
    EXPECT_EQ(NextExecutionSlotId(), 0u);
    ASSERT_EQ(Planning()[0]->GetRunningReqNum(), 1u);
    EXPECT_TRUE(Planning()[0]->dp_batches[0].IsInBatch(planned->req_id));
    EXPECT_TRUE(Planning()[0]->IsLaunchable(/*max_depth=*/1));
    EXPECT_EQ(Planning()[0]->running_step_token_num, 3u);
    EXPECT_TRUE(planned->HasPlanningTask());
    EXPECT_EQ(planned->GetPlanningTask().workload.prefill_token_num, 3u);
    EXPECT_EQ(planned->GetInflightCount(), 0u);
    EXPECT_FALSE(followup->HasPlanningTask());
  }

  // FakeBackend does not retire tasks, so retire the completed task explicitly.
  inflight->ResetInflightTask();
  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results.multi_batch_id = 0;
  OnUpdate(info);
  ASSERT_EQ(PipelineDepth(), 0u);
  backend_->followup_req = followup;

  RunSched();

  auto result = PopResult();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->schedule_output->running_reqs, std::vector<std::shared_ptr<InferRequest>>({planned}));
  EXPECT_EQ(PopResult(), nullptr);
  EXPECT_FALSE(Pending());
  EXPECT_EQ(PipelineDepth(), 1u);
  EXPECT_EQ(LogicalScheduleStep(), 2u);
  EXPECT_EQ(backend_->observed_schedule_steps, std::vector<size_t>({1, 1, 1, 2}));
  EXPECT_FALSE(planned->HasPlanningTask());
  EXPECT_EQ(planned->GetInflightCount(), 1u);
  ASSERT_EQ(Planning()[0]->GetRunningReqNum(), 1u);
  EXPECT_TRUE(Planning()[0]->dp_batches[0].IsInBatch(followup->req_id));
  EXPECT_EQ(Planning()[0]->running_step_token_num, 4u);

  // The second-pass plan also progresses when the next pull and slot arrive.
  planned->ResetInflightTask();
  OnUpdate(info);
  backend_->followup_req.reset();
  OnGetResult();
  RunSched();

  result = PopResult();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->schedule_output->running_reqs, std::vector<std::shared_ptr<InferRequest>>({followup}));
  EXPECT_EQ(PopResult(), nullptr);
  EXPECT_EQ(LogicalScheduleStep(), 3u);
  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, ExpertParallelMockRequestReusesAfterCompletion) {
  proc_->SetExpertParallelKeepAlive(2, 16);
  Pending() = true;
  ASSERT_TRUE(proc_->InjectMockRequest(0));
  ASSERT_EQ(DpState().prefilling_reqs.size(), 1u);
  auto mock = DpState().prefilling_reqs.front();
  EXPECT_TRUE(mock->is_mock_req);
  EXPECT_EQ(mock->input_tokens, (std::vector<int>{1, 2}));
  EXPECT_EQ(mock->block_token_num, 16u);
  // The Python-input backing storage must still exist after InjectMockRequest
  // returns; Request and InferRequest both borrow this map during IPC transfer.
  EXPECT_TRUE(mock->request_target.empty());
  mock->request_target["logits"].token_id = {1};
  EXPECT_EQ(mock->request_target.at("logits").token_id, (std::vector<int>{1}));
  mock->request_target.clear();
  EXPECT_FALSE(proc_->InjectMockRequest(0));
  EXPECT_EQ(DpState().prefilling_reqs.size(), 1u);

  mock->output_tokens.push_back(3);
  mock->finished = true;
  mock->kv_cache_blocks = {7};
  ScheduleBackendEvent stop;
  stop.type = ScheduleBackendEventType::kStopRequest;
  stop.req_ptr = mock;
  ASSERT_TRUE(Apply({stop}));
  ASSERT_EQ(cache_->destroyed.size(), 1u);
  EXPECT_EQ(cache_->destroyed.front(), mock->req_id);
  EXPECT_TRUE(mock->kv_cache_blocks.empty());
  EXPECT_TRUE(DpState().prefilling_reqs.empty());
  EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(mock->req_id), 0u);

  ASSERT_TRUE(proc_->InjectMockRequest(0));
  EXPECT_EQ(DpState().prefilling_reqs.front(), mock);
  EXPECT_FALSE(mock->finished);
  EXPECT_FALSE(mock->IsStopped());
  EXPECT_EQ(mock->output_tokens, mock->input_tokens);
  EXPECT_EQ(mock->GetPlanningQueryLen(), 2u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, ExpertParallelMockRequestDoesNotReplaceRealWork) {
  Pending() = true;
  EXPECT_FALSE(proc_->InjectMockRequest(0));  // Disabled for ordinary serving.
  proc_->SetExpertParallelKeepAlive(2, 16);
  auto real = MakeReq(42);
  Planning()[0]->AddRunningReq(0, real);
  EXPECT_FALSE(proc_->InjectMockRequest(0));
  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 1u);
  EXPECT_TRUE(DpState().prefilling_reqs.empty());
  Planning()[0]->Reset();
  Pending() = false;
  EXPECT_FALSE(proc_->InjectMockRequest(0));
  Pending() = true;
  ASSERT_TRUE(proc_->InjectMockRequest(0));
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, PpOneReschedulesExistingPlanBeforeLaunch) {
  ResetProcessor(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/1);
  auto decode = MakeReq(1);
  auto prefill = MakeReq(2);
  RegisterReq(decode);
  RegisterReq(prefill);
  decode->infer_stage = InferStage::kDecode;
  Planning()[0]->AddRunningReq(0, decode);
  backend_->launch_req = prefill;
  Pending() = true;

  RunSched();

  auto result = PopResult();
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->schedule_output->running_reqs.size(), 2u);
  EXPECT_NE(
      std::find(result->schedule_output->running_reqs.begin(), result->schedule_output->running_reqs.end(), decode),
      result->schedule_output->running_reqs.end());
  EXPECT_NE(
      std::find(result->schedule_output->running_reqs.begin(), result->schedule_output->running_reqs.end(), prefill),
      result->schedule_output->running_reqs.end());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, RunScheduleResourceReleasedLoops) {
  auto req = MakeReq(1);
  RegisterReq(req);
  // First Schedule() call emits a stop event -> resource released -> loop again.
  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kStopRequest;
  ev.dp_idx = 0;
  ev.req_ptr = req;
  backend_->schedule_events = {ev};

  RunSched();

  EXPECT_GE(backend_->schedule_calls, 2);  // looped at least twice
  EXPECT_TRUE(req->IsStopped());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, M1LookaheadSchedulesFollowupWithoutSecondLaunch) {
  auto first = MakeReq(1);
  auto followup = MakeReq(2);
  RegisterReq(first);
  RegisterReq(followup);
  backend_->launch_req = first;
  Pending() = true;

  RunSched();

  ASSERT_NE(PopResult(), nullptr);
  EXPECT_EQ(PipelineDepth(), 1u);
  EXPECT_EQ(PopResult(), nullptr);

  const int calls_after_launch = backend_->schedule_calls;
  EXPECT_EQ(calls_after_launch, 2);
  backend_->followup_req = followup;
  RunSched();

  EXPECT_EQ(backend_->schedule_calls, calls_after_launch + 1);
  EXPECT_EQ(PopResult(), nullptr);
  EXPECT_EQ(PipelineDepth(), 1u);
  EXPECT_TRUE(Planning()[0]->dp_batches[0].IsInBatch(followup->req_id));
}

// With more than one slot the cursor can be moved by a peer's generation result,
// so a plan grouped into an in-flight cell would stay parked while its requests
// already hold a planning task. Keep multi-PP on the pre-lookahead timing.
TEST_F(EventDrivenScheduleProcessorWhiteBox, MultiPpDoesNotGroupIntoInflightSlotAtMaxDepth) {
  ResetProcessor(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/2);
  for (size_t slot = 0; slot < 2; ++slot) {
    auto req = MakeReq(static_cast<int64_t>(30 + slot));
    RegisterReq(req);
    Planning()[slot]->AddRunningReq(0, req);
    SetCurrentSlotAndStep(slot, slot);
    ASSERT_TRUE(TryBuild());
  }
  ASSERT_EQ(PipelineDepth(), 2u);
  SetSchedulerCursor(/*logical_step=*/2, /*execution_slot_id=*/1);
  Pending() = true;

  const int calls_before = backend_->schedule_calls;
  RunSched();

  EXPECT_EQ(backend_->schedule_calls, calls_before);
  EXPECT_EQ(Planning()[1]->GetRunningReqNum(), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, TryBuildWaitsForGenerationBeforeSecondLaunch) {
  auto req = MakeReq(1);
  RegisterReq(req);
  Planning()[0]->AddRunningReq(0, req);
  PipelineDepth() = 1;

  EXPECT_FALSE(TryBuild());
  EXPECT_TRUE(Pending());

  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results.multi_batch_id = 0;
  OnUpdate(info);
  EXPECT_EQ(PipelineDepth(), 0u);

  RunSched();
  ASSERT_NE(PopResult(), nullptr);
}

// ========================= ContinuousBatchingBackend build-ahead eligibility =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, M1InflightDecodePlansAndWaitsForGeneration) {
  cfg_.mtp_step_num = 2;
  auto backend = std::make_shared<ContinuousBatchingBackend>(cfg_, runtime_config_);
  proc_->SetScheduleBackend(backend);
  auto workload_balancer = std::make_shared<FakeWorkloadBalancer>();
  workload_balancer->scheduling_order = {{0, 4096}};
  backend->SetWorkloadBalancer(workload_balancer);

  auto req = MakeReq(4303, /*token_num=*/3);
  RegisterReq(req);
  MakeInflight(req);
  req->infer_stage = InferStage::kDecode;
  req->sampling_config.max_new_tokens = 100;
  DpState().decoding_reqs.push_back(req);
  SetCurrentSlotAndStep(/*batch_id=*/0, /*step=*/1);
  PipelineDepth() = 1;
  ASSERT_FALSE(FastPathController::GetInstance().IsEnabledAtStartup());

  std::vector<ScheduleBackendEvent> events;
  backend->Schedule(proc_->schedule_context_, Planning(), events);

  ASSERT_TRUE(Planning()[0]->dp_batches[0].IsInBatch(req->req_id));
  EXPECT_EQ(Planning()[0]->running_step_token_num, 3u);
  EXPECT_EQ(req->GetPlanningTask().workload.generated_token_num, 1u);
  EXPECT_EQ(req->GetPlanningTask().workload.draft_token_num, 2u);
  EXPECT_EQ(req->GetInflightCount(), 1u);
  EXPECT_FALSE(Planning()[0]->IsLaunchable(/*max_depth=*/1));
  EXPECT_FALSE(TryBuild());
  EXPECT_EQ(PopResult(), nullptr);

  GenerationResult returned;
  returned.generated_tokens = {55};
  returned.draft_tokens.mtp = {66};
  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results.multi_batch_id = 0;
  info->gen_results.reqs = {{req}};
  returned.SerializeToVector(info->gen_results.serialized_results[req->req_id]);
  OnUpdate(info);

  ASSERT_EQ(req->GetInflightCount(), 0u);
  ASSERT_TRUE(TryBuild());
  ASSERT_NE(PopResult(), nullptr);
  EXPECT_EQ(req->forwarding_tokens, std::vector<int>({100, 101, 102, 55, 66}));
  EXPECT_EQ(req->GetInflightTask().workload.generated_token_num, 1u);
  EXPECT_EQ(req->GetInflightTask().workload.draft_token_num, 1u);
  EXPECT_EQ(req->GetInflightCount(), 1u);
  EXPECT_FALSE(req->HasPlanningTask());
  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, M1InflightDecodePlanRemovedWhenGenerationEnds) {
  cfg_.mtp_step_num = 2;
  auto backend = std::make_shared<ContinuousBatchingBackend>(cfg_, runtime_config_);
  proc_->SetScheduleBackend(backend);
  auto workload_balancer = std::make_shared<FakeWorkloadBalancer>();
  workload_balancer->scheduling_order = {{0, 4096}};
  backend->SetWorkloadBalancer(workload_balancer);

  auto eos = MakeReq(4304, /*token_num=*/3);
  auto limited = MakeReq(4305, /*token_num=*/3);
  for (const auto& req : {eos, limited}) {
    RegisterReq(req);
    MakeInflight(req);
    req->infer_stage = InferStage::kDecode;
    req->sampling_config.max_new_tokens = 100;
    DpState().decoding_reqs.push_back(req);
  }
  eos->sampling_config.stop_token_ids = {55};
  limited->sampling_config.max_new_tokens = 4;
  SetCurrentSlotAndStep(/*batch_id=*/0, /*step=*/1);
  PipelineDepth() = 1;
  std::vector<ScheduleBackendEvent> events;
  backend->Schedule(proc_->schedule_context_, Planning(), events);
  ASSERT_EQ(Planning()[0]->GetRunningReqNum(), 2u);

  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results.multi_batch_id = 0;
  info->gen_results.reqs = {{eos, limited}};
  GenerationResult returned;
  returned.generated_tokens = {55};
  returned.SerializeToVector(info->gen_results.serialized_results[eos->req_id]);
  returned.generated_tokens = {66};
  returned.SerializeToVector(info->gen_results.serialized_results[limited->req_id]);
  OnUpdate(info);

  for (const auto& req : {eos, limited}) {
    EXPECT_TRUE(req->IsStopped());
    EXPECT_FALSE(req->HasPlanningTask());
    EXPECT_EQ(req->GetInflightCount(), 0u);
  }
  EXPECT_TRUE(DpState().decoding_reqs.empty());
  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 0u);
  EXPECT_FALSE(TryBuild());
  EXPECT_EQ(PopResult(), nullptr);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, BackendPendingGenerationResultBlocksBuildAhead) {
  ResetProcessor(/*max_pp_batch_num=*/2);
  EnablePpOneBuildAhead();
  auto workload_balancer = std::make_shared<FakeWorkloadBalancer>();
  workload_balancer->scheduling_order = {{0, 4096}};
  ContinuousBatchingBackend backend(cfg_, runtime_config_);
  backend.SetWorkloadBalancer(workload_balancer);

  auto req = MakeReq(100, 3);
  RegisterReq(req);
  MakeInflight(req);
  req->infer_stage = InferStage::kDecode;
  req->StageGenerationResult();
  DpState().decoding_reqs.push_back(req);
  SetCurrentSlotAndStep(/*batch_id=*/0, /*step=*/0);

  std::vector<ScheduleBackendEvent> events;
  backend.Schedule(proc_->schedule_context_, Planning(), events);
  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 0u);

  req->FinishGenerationResult();
  backend.Schedule(proc_->schedule_context_, Planning(), events);
  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, BackendSkipsBuildAheadAtMaxNewTokensBoundary) {
  ResetProcessor(/*max_pp_batch_num=*/2);
  EnablePpOneBuildAhead();
  auto workload_balancer = std::make_shared<FakeWorkloadBalancer>();
  workload_balancer->scheduling_order = {{0, 4096}};
  BatchSchedulerConfig backend_cfg = cfg_;
  ContinuousBatchingBackend backend(backend_cfg, runtime_config_);
  backend.SetWorkloadBalancer(workload_balancer);

  auto req = MakeReq(101, 3);
  RegisterReq(req);
  MakeInflight(req);
  req->infer_stage = InferStage::kDecode;
  req->sampling_config.max_new_tokens = 4;
  DpState().decoding_reqs.push_back(req);
  SetCurrentSlotAndStep(/*batch_id=*/0, /*step=*/0);

  std::vector<ScheduleBackendEvent> events;
  backend.Schedule(proc_->schedule_context_, Planning(), events);

  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 0u);
  EXPECT_FALSE(req->HasPlanningTask());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, BackendSkipsBuildAheadAtMaxTokenLenBoundary) {
  ResetProcessor(/*max_pp_batch_num=*/2);
  EnablePpOneBuildAhead();
  auto workload_balancer = std::make_shared<FakeWorkloadBalancer>();
  workload_balancer->scheduling_order = {{0, 4096}};
  BatchSchedulerConfig backend_cfg = cfg_;
  backend_cfg.max_token_len = 4;
  ContinuousBatchingBackend backend(backend_cfg, runtime_config_);
  backend.SetWorkloadBalancer(workload_balancer);

  auto req = MakeReq(102, 3);
  RegisterReq(req);
  MakeInflight(req);
  req->infer_stage = InferStage::kDecode;
  req->sampling_config.max_new_tokens = 100;
  DpState().decoding_reqs.push_back(req);
  SetCurrentSlotAndStep(/*batch_id=*/0, /*step=*/0);

  std::vector<ScheduleBackendEvent> events;
  backend.Schedule(proc_->schedule_context_, Planning(), events);

  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 0u);
  EXPECT_FALSE(req->HasPlanningTask());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, LookaheadPrefillAdmitsQueueHeadInflightContinuation) {
  auto inflight_prefill = MakeReq(1, /*token_num=*/6);
  auto later_waiter = MakeReq(2, /*token_num=*/6);
  RegisterReq(inflight_prefill);
  RegisterReq(later_waiter);

  ScheduleTaskWorkload workload;
  workload.prefill_token_num = 2;
  inflight_prefill->SetPlanningWorkload(workload);
  inflight_prefill->SetPlanningTask();
  inflight_prefill->LaunchPlanningTask();
  ASSERT_TRUE(inflight_prefill->HasInflightTask());
  ASSERT_TRUE(inflight_prefill->IsSplitPrefillStep());

  DpState().prefilling_reqs.push_back(inflight_prefill);
  DpState().prefilling_reqs.push_back(later_waiter);

  auto workload_balancer = std::make_shared<FakeWorkloadBalancer>();
  workload_balancer->scheduling_order = {{0, 4096}};
  auto real_backend = std::make_shared<ContinuousBatchingBackend>(cfg_, runtime_config_);
  real_backend->SetWorkloadBalancer(workload_balancer);
  proc_->SetScheduleBackend(real_backend);

  PipelineDepth() = 1;
  RunSched();

  EXPECT_TRUE(Planning()[0]->dp_batches[0].IsInBatch(inflight_prefill->req_id));
  EXPECT_FALSE(Planning()[0]->dp_batches[0].IsInBatch(later_waiter->req_id));
  EXPECT_NE(inflight_prefill->scheduled_time_us.load(), 0u);
  EXPECT_EQ(PopResult(), nullptr);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, MultiPpPrefillStillSkipsInflightContinuation) {
  ResetProcessor(/*max_pp_batch_num=*/2);
  auto inflight_prefill = MakeReq(1, /*token_num=*/6);
  auto later_waiter = MakeReq(2, /*token_num=*/6);
  RegisterReq(inflight_prefill);
  RegisterReq(later_waiter);

  ScheduleTaskWorkload workload;
  workload.prefill_token_num = 2;
  inflight_prefill->SetPlanningWorkload(workload);
  inflight_prefill->SetPlanningTask();
  inflight_prefill->LaunchPlanningTask();
  ASSERT_TRUE(inflight_prefill->HasInflightTask());
  ASSERT_TRUE(inflight_prefill->IsSplitPrefillStep());

  DpState().prefilling_reqs.push_back(inflight_prefill);
  DpState().prefilling_reqs.push_back(later_waiter);

  auto workload_balancer = std::make_shared<FakeWorkloadBalancer>();
  workload_balancer->scheduling_order = {{0, 4096}};
  auto real_backend = std::make_shared<ContinuousBatchingBackend>(cfg_, runtime_config_);
  real_backend->SetWorkloadBalancer(workload_balancer);
  proc_->SetScheduleBackend(real_backend);

  PipelineDepth() = 1;
  RunSched();

  EXPECT_FALSE(Planning()[0]->dp_batches[0].IsInBatch(inflight_prefill->req_id));
  EXPECT_TRUE(Planning()[0]->dp_batches[0].IsInBatch(later_waiter->req_id));
  EXPECT_NE(later_waiter->scheduled_time_us.load(), 0u);
  EXPECT_EQ(PopResult(), nullptr);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, PrefillRejectedWhenLiveCompressorSlotsFull) {
  ResetProcessorWithBuildAhead(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/1,
                               /*enable_executor_build_ahead=*/false);
  cfg_.max_batch_size = 2;
  ContinuousBatchingBackend backend(cfg_, runtime_config_);
  auto workload_balancer = std::make_shared<FakeWorkloadBalancer>();
  workload_balancer->scheduling_order = {{0, 4096}};
  backend.SetWorkloadBalancer(workload_balancer);

  // At M>1 with build-ahead off, inflight decode stays out of the plan but
  // keeps its compressor slots. Three decode reqs and one continuation fill the pool.
  for (int64_t id = 1; id <= 3; ++id) {
    auto decode = MakeReq(id, /*token_num=*/3);
    RegisterReq(decode);
    MakeInflight(decode);
    decode->infer_stage = InferStage::kDecode;
    decode->sampling_config.max_new_tokens = 100;
    DpState().decoding_reqs.push_back(decode);
  }

  // A split-fuse continuation (has KV) and a fresh new prefill (no KV) both wait.
  auto continuation = MakeReq(4, /*token_num=*/6);
  continuation->kv_cache_blocks.push_back(1);
  ASSERT_TRUE(IsEdsSplitFuseSlotHolder(*continuation));
  auto new_prefill = MakeReq(5, /*token_num=*/6);
  ASSERT_FALSE(IsEdsSplitFuseSlotHolder(*new_prefill));
  RegisterReq(continuation);
  RegisterReq(new_prefill);
  ScheduleTaskWorkload workload;
  workload.prefill_token_num = 2;
  continuation->SetPlanningWorkload(workload);
  new_prefill->SetPlanningWorkload(workload);
  DpState().prefilling_reqs.push_back(new_prefill);
  DpState().prefilling_reqs.push_back(continuation);

  SetCurrentSlotAndStep(/*batch_id=*/0, /*step=*/0);
  std::vector<ScheduleBackendEvent> events;
  backend.Schedule(proc_->schedule_context_, Planning(), events);

  // 3 inflight decode + 1 continuation fill max_batch_size * max_pp_batch_num = 4.
  // The new prefill is rejected; the continuation reuses its own slot and still joins.
  EXPECT_FALSE(Planning()[0]->dp_batches[0].IsInBatch(new_prefill->req_id));
  EXPECT_TRUE(Planning()[0]->dp_batches[0].IsInBatch(continuation->req_id));
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, InferenceFailurePreservesStatusAndDoesNotPublishPrefixCache) {
  ContinuousBatchingBackend backend(cfg_, runtime_config_);
  auto req = MakeReq(4300, 3);
  RegisterReq(req);
  ScheduleTaskWorkload plan;
  plan.prefill_token_num = 3;
  plan.sampling_token_num = 1;
  req->SetPlanningWorkload(plan);
  req->SetPlanningTask();
  req->LaunchPlanningTask();
  req->finish_status = Status(RET_INFER_FAILED, "injected Forward failure");
  GenerationOutputGroup output;
  output.reqs = {{req}};
  std::vector<ScheduleBackendEvent> events;
  backend.UpdateWithGenerationResult(0, output, proc_->schedule_context_, events);
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].type, ScheduleBackendEventType::kStopRequest);
  EXPECT_EQ(events[0].status.GetCode(), RET_INFER_FAILED);
  EXPECT_EQ(req->finish_status.GetMessage(), "injected Forward failure");
  EXPECT_EQ(cache_->update_calls, 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, UpdateWithGenerationResultSkipsNotifyStepOnSplitPrefillChunk) {
  ContinuousBatchingBackend backend(cfg_, runtime_config_);

  auto middle = MakeReq(4301, /*token_num=*/6);
  ScheduleTaskWorkload middle_plan;
  middle_plan.prefill_token_num = 2;
  middle_plan.prefill_start_offset = 0;
  middle_plan.sampling_token_num = 1;
  middle->SetPlanningWorkload(middle_plan);
  middle->SetPlanningTask();
  middle->LaunchPlanningTask();
  ASSERT_TRUE(middle->IsSplitPrefillStep());
  ASSERT_EQ(middle->first_token_time_us.load(), 0u);
  ASSERT_EQ(middle->infer_stage, InferStage::kContext);

  GenerationOutputGroup middle_out;
  middle_out.reqs = {{middle}};
  std::vector<ScheduleBackendEvent> events;
  backend.UpdateWithGenerationResult(/*multi_batch_id=*/0, middle_out, proc_->schedule_context_, events);
  EXPECT_EQ(middle->infer_stage, InferStage::kContext);
  EXPECT_EQ(middle->first_token_time_us.load(), 0u);

  auto decode = MakeReq(4302, /*token_num=*/3);
  decode->sampling_config.max_new_tokens = 16;
  decode->sampling_config.stop_token_ids.clear();
  ScheduleTaskWorkload remain;
  remain.prefill_token_num = 0;
  remain.prefill_start_offset = decode->output_tokens.size();
  decode->SetRemainingWorkload(remain);
  decode->forwarding_tokens = decode->output_tokens;
  decode->SetKvCachedTokenNum(3);
  decode->generated_tokens = {11};
  ScheduleTaskWorkload decode_plan;
  decode_plan.generated_token_num = 1;
  decode_plan.sampling_token_num = 1;
  decode->SetPlanningWorkload(decode_plan);
  decode->SetPlanningTask();
  decode->LaunchPlanningTask();
  ASSERT_EQ(decode->first_token_time_us.load(), 0u);

  GenerationOutputGroup decode_out;
  decode_out.reqs = {{decode}};
  backend.UpdateWithGenerationResult(/*multi_batch_id=*/0, decode_out, proc_->schedule_context_, events);
  EXPECT_EQ(decode->infer_stage, InferStage::kDecode);
  EXPECT_NE(decode->first_token_time_us.load(), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, BuildAheadDisabledDoesNotCrossIdleStepsBeforeCompletion) {
  ResetProcessor(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/2);
  auto req = MakeReq(10);
  RegisterReq(req);
  backend_->launch_req = req;
  backend_->launch_at_specific_step = true;
  backend_->required_launch_step = 2;
  SetSchedulerCursor(/*step=*/1);
  Pending() = true;

  RunSched();

  EXPECT_EQ(backend_->observed_schedule_steps, std::vector<size_t>({1}));
  EXPECT_EQ(PopResult(), nullptr);
  EXPECT_EQ(LogicalScheduleStep(), 1u);
  EXPECT_EQ(NextExecutionSlotId(), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, BuildAheadDisabledCompletionAdvancesLogicalClock) {
  ResetProcessor(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/2);
  SetSchedulerCursor(/*step=*/1);
  auto req = MakeReq(10);
  RegisterReq(req);
  req->SetNextEligibleScheduleStep(2);
  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results.reqs = {{req}};

  OnUpdate(info);

  EXPECT_EQ(LogicalScheduleStep(), 2u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OutOfOrderCompletionReleasesItsPhysicalSlot) {
  ResetProcessor(/*max_pp_batch_num=*/3, /*pipeline_stage_count=*/3);
  for (size_t slot = 0; slot < 3; ++slot) {
    auto req = MakeReq(static_cast<int64_t>(20 + slot));
    RegisterReq(req);
    Planning()[slot]->AddRunningReq(0, req);
    SetCurrentSlotAndStep(slot, slot);
    ASSERT_TRUE(TryBuild());
  }
  ASSERT_EQ(PipelineDepth(), 3u);
  ASSERT_TRUE(std::all_of(InflightSlots().begin(), InflightSlots().end(), [](bool inflight) { return inflight; }));
  SetSchedulerCursor(/*step=*/3, /*batch_id=*/0);

  auto info = std::make_shared<EventUpdateAfterGenerationInfo>();
  info->gen_results.multi_batch_id = 1;
  OnUpdate(info);

  EXPECT_EQ(PipelineDepth(), 2u);
  EXPECT_TRUE(InflightSlots()[0]);
  EXPECT_FALSE(InflightSlots()[1]);
  EXPECT_TRUE(InflightSlots()[2]);
  EXPECT_EQ(NextExecutionSlotId(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, BuildAheadCrossesLogicalIdleWithoutBucketingRequests) {
  ResetProcessor(/*max_pp_batch_num=*/3, /*pipeline_stage_count=*/2);
  auto req = MakeReq(11);
  RegisterReq(req);
  backend_->launch_req = req;
  backend_->launch_at_specific_step = true;
  backend_->required_launch_step = 2;
  SetSchedulerCursor(/*step=*/1);
  Pending() = true;

  RunSched();

  ASSERT_GE(backend_->observed_schedule_steps.size(), 2u);
  EXPECT_EQ(backend_->observed_schedule_steps[0], 1u);
  EXPECT_EQ(backend_->observed_schedule_steps[1], 2u);
  EXPECT_EQ(backend_->observed_execution_slots[0], 0u);
  EXPECT_EQ(backend_->observed_execution_slots[1], 0u);
  EXPECT_TRUE(std::all_of(backend_->observed_schedule_state_row_indices.begin(),
                          backend_->observed_schedule_state_row_indices.end(),
                          [](size_t schedule_state_row_index) { return schedule_state_row_index == 0; }));
  auto result = PopResult();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->generation_output_group.multi_batch_id, 0u);
  EXPECT_EQ(PopResult(), nullptr);
  EXPECT_EQ(LogicalScheduleStep(), 3u);
  EXPECT_EQ(NextExecutionSlotId(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, EmptyPollingDoesNotDriftLogicalClock) {
  ResetProcessor(/*max_pp_batch_num=*/3, /*pipeline_stage_count=*/2);
  SetSchedulerCursor(/*step=*/3);
  Pending() = true;

  RunSched();
  RunSched();

  EXPECT_EQ(backend_->observed_schedule_steps, std::vector<size_t>({3, 4, 3, 4}));
  EXPECT_EQ(LogicalScheduleStep(), 3u);
  EXPECT_EQ(NextExecutionSlotId(), 0u);
  EXPECT_EQ(PopResult(), nullptr);
}

// ========================= RecordStepLatency =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, RecordLatencyNoStepReturns) {
  LastStepLaunchMs() = 0;
  RecordLatency();  // early return
  EXPECT_EQ(StepTokenEwma(), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, RecordLatencySeedsThenEwma) {
  LastStepLaunchMs() = ProfileTimer::GetCurrentTimeInMs() - 5;
  LastStepTokenNum() = 100;
  RecordLatency();  // seed
  EXPECT_EQ(StepTokenEwma(), 100u);

  LastStepLaunchMs() = ProfileTimer::GetCurrentTimeInMs() - 5;
  LastStepTokenNum() = 200;
  RecordLatency();  // EWMA: 0.2*200 + 0.8*100 = 120
  EXPECT_EQ(StepTokenEwma(), 120u);
}

// ========================= GetLocalLoad =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, GetLocalLoadAggregates) {
  auto p = MakeReq(1);
  auto d = MakeReq(2);
  RegisterReq(p);
  RegisterReq(d);
  DpState().prefilling_reqs.push_back(p);
  DpState().decoding_reqs.push_back(d);

  // Off the scheduler thread -> takes the lock then aggregates.
  ScheduleLoadStat stat = proc_->GetLocalLoad();
  EXPECT_EQ(stat.waiting_reqs, 1u);
  EXPECT_EQ(stat.running_reqs, 1u);
  EXPECT_GT(stat.pending_prefill_tokens, 0u);
}

// ========================= Thread-based: Start / Stop / AsyncSchedulerLoop =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, StartProcessesAndStops) {
  // Stage a request so the backend makes batch 0 launchable on Schedule().
  auto req = MakeReq(1);
  RegisterReq(req);
  backend_->launch_req = req;

  proc_->Start();

  std::vector<std::shared_ptr<InferRequest>> group;
  auto add = MakeReq(2);
  group.push_back(add);
  proc_->AddInferRequest(group);

  auto result = proc_->GetNextScheduleResult();
  ASSERT_NE(result, nullptr);
  EXPECT_FALSE(result->schedule_output->running_reqs.empty());

  // Feed a generation result back through the loop.
  GenerationOutputGroup gen;
  gen.multi_batch_id = 0;
  proc_->UpdateWithGenerationResult(gen);

  proc_->Stop();
  EXPECT_GE(backend_->stop_calls, 1);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, GetNextScheduleResultUnblocksOnStop) {
  proc_->Start();
  // No launchable batch -> GetNextScheduleResult parks until Stop() pushes nullptr.
  std::shared_ptr<ScheduleResult> result;
  std::thread getter([&] { result = proc_->GetNextScheduleResult(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(120));  // let the pending poll run
  proc_->Stop();
  getter.join();
  EXPECT_EQ(result, nullptr);
}

// ========================= Setters / WorkloadBalancer =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, SetWorkloadBalancerWiresBackend) {
  auto wb = std::make_shared<FakeWorkloadBalancer>();
  proc_->SetWorkloadBalancer(wb);       // backend_ already set -> SetWorkloadBalancer on backend
  proc_->SetScheduleBackend(backend_);  // backend set again with WB present -> other branch
  SUCCEED();
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnAddRunsWorkloadBalancer) {
  auto wb = std::make_shared<FakeWorkloadBalancer>();
  proc_->SetWorkloadBalancer(wb);
  auto req = MakeReq(1);
  auto info = std::make_shared<EventAddRequestInfo>();
  info->reqs = {req};

  OnAdd(info);

  EXPECT_TRUE(wb->add_called);
  EXPECT_EQ(DpState().prefilling_reqs.size(), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, TryBuildRecordsInflightBatch) {
  auto wb = std::make_shared<FakeWorkloadBalancer>();
  proc_->SetWorkloadBalancer(wb);
  auto req = MakeReq(1);
  RegisterReq(req);
  Planning()[0]->AddRunningReq(0, req);

  EXPECT_TRUE(TryBuild());
  EXPECT_TRUE(wb->record_called);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnGetResultLaunchableClearsPending) {
  auto req = MakeReq(1);
  RegisterReq(req);
  Planning()[0]->AddRunningReq(0, req);

  OnGetResult();
  RunSched();
  EXPECT_FALSE(Pending());
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, OnGetResultNotLaunchableSetsPending) {
  OnGetResult();  // nothing launchable -> pending = true
  EXPECT_TRUE(Pending());
}

// ========================= Lock / Unlock =========================

TEST_F(EventDrivenScheduleProcessorWhiteBox, LockUnlock) {
  proc_->Lock();
  proc_->Unlock();
  SUCCEED();
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, AddInferRequestRejectsOverlengthInput) {
  auto req = MakeReq(1);
  req->input_tokens.resize(cfg_.max_token_len + 1);

  std::vector<std::shared_ptr<InferRequest>> group{req};
  Status status = proc_->AddInferRequest(group);

  EXPECT_EQ(status.GetCode(), RET_INPUT_LENGTH_EXCEEDED);
  EXPECT_EQ(req->finish_status.GetCode(), RET_INPUT_LENGTH_EXCEEDED);
  EXPECT_TRUE(req->finished);
  EXPECT_GT(req->finish_time_us.load(), 0u);
  EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(req->req_id), 0u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, AddInferRequestAcceptsInputAtMaxLength) {
  auto req = MakeReq(1);
  req->input_tokens.resize(cfg_.max_token_len);

  std::vector<std::shared_ptr<InferRequest>> group{req};
  Status status = proc_->AddInferRequest(group);

  EXPECT_TRUE(status.OK());
  EXPECT_FALSE(req->finished);
  EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(req->req_id), 1u);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, CacheRecoveryRejectsNewRequestsAndWaitsForAdmittedRequests) {
  CacheEventPublisher publisher("/tmp", 1, {}, 1, 16, [](bool) {});
  auto admitted = MakeReq(1);
  RegisterReq(admitted);
  BeginCacheRecovery(publisher);

  auto rejected = MakeReq(2);
  rejected->waiter = std::make_shared<Waiter>(1);
  std::vector<std::shared_ptr<InferRequest>> group{rejected};
  rejected->SetReqGroup(group);
  const Status status = proc_->AddInferRequest(group);
  EXPECT_EQ(status.GetCode(), RET_SERVICE_TERMINATED);
  EXPECT_TRUE(rejected->finished);
  EXPECT_EQ(rejected->waiter->Cnt(), 0);
  auto& requests = proc_->GetScheduleState()->req_id_to_req_ptr;
  EXPECT_EQ(requests.count(rejected->req_id), 0u);

  ProcessCacheEvents();
  EXPECT_EQ(cache_->clear_calls, 0u);
  EXPECT_EQ(publisher.State(), CacheEventPublisher::Recovery::Drain);

  requests.erase(admitted->req_id);
  ProcessCacheEvents();
  EXPECT_EQ(cache_->clear_calls, 1u);
  EXPECT_EQ(publisher.State(), CacheEventPublisher::Recovery::Cleared);
  ProcessCacheEvents();
  EXPECT_EQ(cache_->clear_calls, 1u);
  proc_->SetCacheEventPublisher(nullptr);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, CacheRecoveryMarksAnUnclearedCacheFailed) {
  CacheEventPublisher publisher("/tmp", 1, {}, 1, 16, [](bool) {});
  cache_->can_clear_cache = false;
  BeginCacheRecovery(publisher);

  ProcessCacheEvents();
  EXPECT_EQ(cache_->clear_calls, 1u);
  EXPECT_EQ(publisher.State(), CacheEventPublisher::Recovery::Failed);
  proc_->SetCacheEventPublisher(nullptr);
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, AddInferRequestRejectNotifiesEachIndependentRequest) {
  auto batch_waiter = std::make_shared<Waiter>(3);
  std::vector<std::shared_ptr<InferRequest>> batch;

  for (int64_t req_id = 1; req_id <= 3; ++req_id) {
    auto req = MakeReq(req_id);
    req->input_tokens.resize(cfg_.max_token_len + 1);
    req->waiter = batch_waiter;

    // Match ModelPerfBackend: every independent Request is a singleton
    // InferRequest group, while all Requests share one batch waiter.
    std::vector<std::shared_ptr<InferRequest>> singleton_group{req};
    req->SetReqGroup(singleton_group);
    batch.push_back(req);
  }

  Status status = proc_->AddInferRequest(batch);

  EXPECT_EQ(status.GetCode(), RET_INPUT_LENGTH_EXCEEDED);
  EXPECT_EQ(batch_waiter->Cnt(), 0);
  for (const auto& req : batch) {
    EXPECT_TRUE(req->finished);
    EXPECT_EQ(req->finish_status.GetCode(), RET_INPUT_LENGTH_EXCEEDED);
    EXPECT_GT(req->finish_time_us.load(), 0u);
    EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(req->req_id), 0u);
  }
}

TEST_F(EventDrivenScheduleProcessorWhiteBox, AddInferRequestRejectNotifiesBeamGroupOnce) {
  constexpr size_t kBeamNum = 3;
  auto input = std::make_shared<KsanaPythonInput>();
  input->sampling_config.num_beams = kBeamNum;
  input->input_tokens.resize(cfg_.max_token_len + 1);
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, req_ctx);
  auto request_waiter = std::make_shared<Waiter>(1);
  request->waiter = request_waiter;
  g_alive_inputs.push_back(input);
  g_alive_requests.push_back(request);

  std::vector<std::shared_ptr<InferRequest>> beam_group;
  for (size_t beam_idx = 0; beam_idx < request->output_group.size(); ++beam_idx) {
    beam_group.push_back(std::make_shared<InferRequest>(request, beam_idx));
  }
  ASSERT_EQ(beam_group.size(), kBeamNum);
  for (auto& req : beam_group) {
    req->SetReqGroup(beam_group);
  }

  Status status = proc_->AddInferRequest(beam_group);

  EXPECT_EQ(status.GetCode(), RET_INPUT_LENGTH_EXCEEDED);
  // A beam group represents one underlying Request, so its Waiter(1) must
  // reach exactly zero rather than being notified once per beam.
  EXPECT_EQ(request_waiter->Cnt(), 0);
  for (const auto& req : beam_group) {
    EXPECT_TRUE(req->finished);
    EXPECT_EQ(req->finish_status.GetCode(), RET_INPUT_LENGTH_EXCEEDED);
    EXPECT_GT(req->finish_time_us.load(), 0u);
    EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(req->req_id), 0u);
  }
}

// ========================= release hold =========================

class EventDrivenScheduleProcessorReleaseHold : public EventDrivenScheduleProcessorWhiteBox {
 protected:
  // Hold only requests whose id is in held_ids_ (stands in for e.g. "has a KV transfer").
  void EnableHold(std::vector<int64_t> held_ids) {
    held_ids_ = std::move(held_ids);
    settle_callback_ = proc_->ConfigureReleaseHold(
        [this](const InferRequest& r) {
          return std::find(held_ids_.begin(), held_ids_.end(), r.req_id) != held_ids_.end();
        },
        [this](uint64_t req_id) { proc_->ClearReleaseHold(static_cast<int64_t>(req_id)); });
  }
  void ClearHold(int64_t req_id) {
    ASSERT_TRUE(settle_callback_);
    settle_callback_(static_cast<uint64_t>(req_id));
    DrainEventQueue();
  }
  void HoldIfNeeded(const std::shared_ptr<InferRequest>& req) { proc_->HoldReleaseIfNeeded(req); }

  // Launch req as the final prefill chunk through the real launch path.
  void Launch(const std::shared_ptr<InferRequest>& req) {
    RegisterReq(req);
    Planning()[0]->AddRunningReq(0, req);
    ASSERT_TRUE(TryBuild());
  }

  // Simulate the executor consuming the launched result so the next launch is allowed.
  std::shared_ptr<ScheduleResult> FinishLaunch() {
    auto result = PopResult();
    PipelineDepth() = 0;
    proc_->execution_slot_inflight_.assign(proc_->execution_slot_inflight_.size(), false);
    return result;
  }

  // Run what the scheduler thread would run for every event queued so far.
  void DrainEventQueue() {
    while (!proc_->event_queue_.Empty()) {
      SchedEvent ev = proc_->event_queue_.NonBlockingGet();
      if (!ev.IsEmpty()) {
        Dispatch(ev);
      }
    }
  }

  // Waiter that records whether InferRequest::Notify reached the client.
  bool* AttachWaiter(const std::shared_ptr<InferRequest>& req) {
    auto flag = std::make_shared<bool>(false);
    flags_.push_back(flag);
    req->waiter = std::make_shared<Waiter>(1, [flag]() { *flag = true; });
    return flag.get();
  }

  std::vector<int64_t> held_ids_;
  EventDrivenScheduleProcessor::ReleaseHoldSettledCallback settle_callback_;
  std::vector<std::shared_ptr<bool>> flags_;
};

TEST_F(EventDrivenScheduleProcessorReleaseHold, StopBeforeClearDefersRelease) {
  EnableHold({1});
  auto req = MakeReq(1);
  bool* notified = AttachWaiter(req);
  Launch(req);
  ASSERT_TRUE(req->release_hold);

  HandleStop(req, Status(RET_SUCCESS), 0);

  EXPECT_TRUE(req->IsStopped());
  EXPECT_TRUE(req->finished);
  EXPECT_TRUE(*notified);
  EXPECT_TRUE(req->release_deferred);
  EXPECT_TRUE(cache_->destroyed.empty());
  EXPECT_TRUE(DpState().schedule_ops_for_nodes.stopped_req_ids.empty());
  EXPECT_TRUE(hook_->exited.empty());
  EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(1), 1u);
  EXPECT_EQ(proc_->GetScheduleState()->req_to_batch_idx.count(1), 1u);

  ClearHold(1);

  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
  EXPECT_EQ(DpState().schedule_ops_for_nodes.stopped_req_ids, std::vector<int64_t>({1}));
  EXPECT_EQ(hook_->exited, std::vector<int64_t>({1}));
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 1);
  EXPECT_FALSE(req->release_hold);
  EXPECT_FALSE(req->release_deferred);
  EXPECT_TRUE(req->kv_cache_blocks.empty());
  EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(1), 0u);
  EXPECT_EQ(proc_->GetScheduleState()->req_to_batch_idx.count(1), 0u);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, ApplyHeldStopReportsBlocksFreedOnlyAfterClear) {
  EnableHold({1});
  auto req = MakeReq(1);
  Launch(req);
  req->ResetInflightTask();

  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kStopRequest;
  ev.dp_idx = 0;
  ev.req_ptr = req;
  ev.status = Status(RET_SUCCESS);

  EXPECT_FALSE(Apply({ev}));
  EXPECT_TRUE(req->release_deferred);
  EXPECT_TRUE(cache_->destroyed.empty());
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 0);

  ClearHold(1);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 1);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, ApplyHeldRecomputeReportsBlocksFreedOnlyAfterClear) {
  EnableHold({1});
  auto req = MakeReq(1);
  Launch(req);
  req->ResetInflightTask();

  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kRecomputeRequest;
  ev.dp_idx = 0;
  ev.req_ptr = req;
  ev.status = Status(RET_RUNTIME_FAILED, "recompute");

  EXPECT_FALSE(Apply({ev}));
  EXPECT_TRUE(req->release_deferred);
  EXPECT_TRUE(cache_->destroyed.empty());
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 0);

  ClearHold(1);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 1);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, ClearBeforeStopReleasesImmediately) {
  EnableHold({1});
  auto req = MakeReq(1);
  Launch(req);
  ASSERT_TRUE(req->release_hold);

  ClearHold(1);
  EXPECT_FALSE(req->release_hold);
  EXPECT_TRUE(cache_->destroyed.empty());

  HandleStop(req, Status(RET_SUCCESS), 0);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
  EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(1), 0u);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, DisabledByDefault) {
  auto req = MakeReq(1);
  Launch(req);
  EXPECT_FALSE(req->release_hold);

  HandleStop(req, Status(RET_SUCCESS), 0);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
  EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(1), 0u);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, ConfigureRequiresPredicateAndSettleCallback) {
  EXPECT_THROW(proc_->ConfigureReleaseHold({}, [](uint64_t) {}), std::runtime_error);
  EXPECT_THROW(proc_->ConfigureReleaseHold([](const InferRequest&) { return true; }, {}), std::runtime_error);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, HoldOnlyFinalPrefillChunkAcceptedByPredicate) {
  EnableHold({2, 3, 4});
  auto rejected = MakeReq(1);
  HoldIfNeeded(rejected);
  EXPECT_FALSE(rejected->release_hold);

  auto middle_chunk = MakeReq(2);
  middle_chunk->is_last_prefill_step = false;
  HoldIfNeeded(middle_chunk);
  EXPECT_FALSE(middle_chunk->release_hold);

  auto decode_step = MakeReq(3);
  decode_step->infer_stage = InferStage::kDecode;
  HoldIfNeeded(decode_step);
  EXPECT_FALSE(decode_step->release_hold);

  auto final_chunk = MakeReq(4);
  HoldIfNeeded(final_chunk);
  EXPECT_TRUE(final_chunk->release_hold);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, ClearedBeforeLaunchNeverHolds) {
  EnableHold({1});
  auto req = MakeReq(1);
  RegisterReq(req);
  ClearHold(1);  // e.g. the reader's timeout fired while the request was still queued
  EXPECT_TRUE(req->release_hold_cleared);

  Planning()[0]->AddRunningReq(0, req);
  ASSERT_TRUE(TryBuild());
  EXPECT_FALSE(req->release_hold);

  HandleStop(req, Status(RET_SUCCESS), 0);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, ClearUnknownReqIsNoop) {
  EnableHold({1});
  ClearHold(999);
  EXPECT_TRUE(cache_->destroyed.empty());
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 0);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, RepeatedClearReleasesOnce) {
  EnableHold({1});
  auto req = MakeReq(1);
  Launch(req);
  HandleStop(req, Status(RET_SUCCESS), 0);

  ClearHold(1);
  ClearHold(1);

  EXPECT_EQ(cache_->destroyed.size(), 1u);
  EXPECT_EQ(hook_->exited.size(), 1u);
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 1);
}

// A held request is already stopped: hook fail-and-end, recompute and a repeated
// Stop must all leave it alone so the deferred release stays the only one.
TEST_F(EventDrivenScheduleProcessorReleaseHold, HeldRequestIgnoredByOtherPaths) {
  EnableHold({1});
  auto req = MakeReq(1);
  Launch(req);
  HandleStop(req, Status(RET_SUCCESS), 0);

  HandleStop(req, Status(RET_SUCCESS), 0);
  HandleFail(req, 0, "late hook failure");
  HandleRecompute(req, Status(RET_SUCCESS), 0);
  EXPECT_TRUE(cache_->destroyed.empty());

  ClearHold(1);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, HeldNotYetStoppedNotFreedByFailPath) {
  EnableHold({1});
  auto req = MakeReq(1);
  req->kv_cache_blocks = {1, 2, 3};
  Launch(req);
  ASSERT_TRUE(req->release_hold);
  ASSERT_FALSE(req->IsStopped());

  HandleFail(req, 0, "hook failed while held");

  EXPECT_TRUE(req->IsStopped());
  EXPECT_TRUE(req->release_deferred);
  EXPECT_TRUE(cache_->destroyed.empty());
  EXPECT_EQ(req->kv_cache_blocks.size(), 3u);

  ClearHold(1);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, BucketedLaunchHolds) {
  ResetProcessor(/*max_pp_batch_num=*/2, /*pipeline_stage_count=*/2);
  PPMultibatchWBStrategy strategy;
  strategy.enable = true;
  proc_->SetPpBatchDistributor(std::make_shared<PpBatchDistributor>(strategy));
  EnableHold({1});
  auto req = MakeReq(1);
  Launch(req);
  ASSERT_TRUE(req->release_hold);

  HandleStop(req, Status(RET_SUCCESS), 0);
  EXPECT_TRUE(cache_->destroyed.empty());

  ClearHold(1);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
}

// The executor frees its per-request resources from ScheduleOutput::finish_req_ids,
// so a held request must not appear there until the hold is cleared.
TEST_F(EventDrivenScheduleProcessorReleaseHold, ExecutorFinishIdsWaitForClear) {
  EnableHold({1});
  auto held = MakeReq(1);
  Launch(held);
  ASSERT_NE(FinishLaunch(), nullptr);
  HandleStop(held, Status(RET_SUCCESS), 0);

  Launch(MakeReq(2));
  auto before_clear = FinishLaunch();
  ASSERT_NE(before_clear, nullptr);
  EXPECT_TRUE(before_clear->schedule_output->finish_req_ids[0].empty());

  ClearHold(1);
  Launch(MakeReq(3));
  auto after_clear = FinishLaunch();
  ASSERT_NE(after_clear, nullptr);
  EXPECT_EQ(after_clear->schedule_output->finish_req_ids[0], std::vector<int64_t>({1}));
}

// Real signal path: the stop is delayed while the step is inflight, applied by
// ProcessDelayedBackendEvents, and the clear arrives through ClearReleaseHold's queue.
TEST_F(EventDrivenScheduleProcessorReleaseHold, DelayedStopThenQueuedClearReleases) {
  EnableHold({1});
  auto req = MakeReq(1);
  Launch(req);
  ASSERT_TRUE(req->release_hold);
  ASSERT_TRUE(req->HasInflightTask());

  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kStopRequest;
  ev.dp_idx = 0;
  ev.req_ptr = req;
  ev.status = Status(RET_SUCCESS);
  Apply({ev});
  EXPECT_FALSE(req->IsStopped());

  req->ResetInflightTask();
  EXPECT_FALSE(ProcessDelayed());
  EXPECT_TRUE(req->IsStopped());
  EXPECT_TRUE(req->release_deferred);
  EXPECT_TRUE(cache_->destroyed.empty());
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 0);

  proc_->ClearReleaseHold(1);
  EXPECT_TRUE(cache_->destroyed.empty());  // only the scheduler thread releases
  DrainEventQueue();
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 1);
  EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(1), 0u);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, ClearsReleaseOnlyTheirOwnRequest) {
  EnableHold({1, 2});
  auto req1 = MakeReq(1);
  auto req2 = MakeReq(2);
  RegisterReq(req1);
  RegisterReq(req2);
  Planning()[0]->AddRunningReq(0, req1);
  Planning()[0]->AddRunningReq(0, req2);
  ASSERT_TRUE(TryBuild());
  HandleStop(req1, Status(RET_SUCCESS), 0);
  HandleStop(req2, Status(RET_SUCCESS), 0);

  ClearHold(2);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({2}));
  EXPECT_TRUE(req1->release_deferred);

  ClearHold(1);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({2, 1}));
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 2);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, BatchedClearFiresBlocksFreedOnce) {
  EnableHold({1, 2});
  auto req1 = MakeReq(1);
  auto req2 = MakeReq(2);
  RegisterReq(req1);
  RegisterReq(req2);
  Planning()[0]->AddRunningReq(0, req1);
  Planning()[0]->AddRunningReq(0, req2);
  ASSERT_TRUE(TryBuild());
  HandleStop(req1, Status(RET_SUCCESS), 0);
  HandleStop(req2, Status(RET_SUCCESS), 0);

  auto info = std::make_shared<EventReleaseHoldClearedInfo>();
  info->req_ids = {1, 2};
  SchedEvent ev(std::move(info));
  Dispatch(ev);

  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1, 2}));
  EXPECT_EQ(hook_->notify_blocks_freed_cnt, 1);
}

// UpdateRequestTokens failure emits kRecomputeRequest directly, bypassing the
// backend's victim scans; the held request must be failed, not recomputed.
TEST_F(EventDrivenScheduleProcessorReleaseHold, RecomputeOnHeldRequestStopsAndDefersRelease) {
  EnableHold({1});
  auto req = MakeReq(1);
  bool* notified = AttachWaiter(req);
  Launch(req);
  req->ResetInflightTask();
  DpState().in_plan_schedule_ops.recompute_req_ids.insert(1);

  ScheduleBackendEvent ev;
  ev.type = ScheduleBackendEventType::kRecomputeRequest;
  ev.dp_idx = 0;
  ev.req_ptr = req;
  ev.status = Status(RET_OUT_OF_DEVICE_MEMORY, "UpdateRequestTokens failed");
  Apply({ev});

  EXPECT_TRUE(req->IsStopped());
  EXPECT_TRUE(*notified);
  EXPECT_EQ(req->finish_status.GetCode(), RET_OUT_OF_DEVICE_MEMORY);
  EXPECT_TRUE(req->release_deferred);
  EXPECT_TRUE(cache_->destroyed.empty());
  EXPECT_TRUE(DpState().prefilling_reqs.empty());
  EXPECT_EQ(DpState().in_plan_schedule_ops.recompute_req_ids.count(1), 0u);

  ClearHold(1);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
  EXPECT_EQ(proc_->GetScheduleState()->req_id_to_req_ptr.count(1), 0u);
}

TEST_F(EventDrivenScheduleProcessorReleaseHold, RecomputeWithOkStatusOnHeldRequestFails) {
  EnableHold({1});
  auto req = MakeReq(1);
  Launch(req);
  req->ResetInflightTask();

  HandleRecompute(req, Status(RET_SUCCESS), 0);
  EXPECT_TRUE(req->IsStopped());
  EXPECT_FALSE(req->finish_status.OK());
  EXPECT_TRUE(cache_->destroyed.empty());
}

// An aborted or failed request takes the same Stop path and must also wait.
TEST_F(EventDrivenScheduleProcessorReleaseHold, FailedStopAlsoDefersRelease) {
  EnableHold({1});
  auto req = MakeReq(1);
  bool* notified = AttachWaiter(req);
  Launch(req);

  HandleStop(req, Status(RET_REQUEST_TERMINATED, "req aborted in running."), 0);
  EXPECT_TRUE(*notified);
  EXPECT_EQ(req->finish_status.GetCode(), RET_REQUEST_TERMINATED);
  EXPECT_TRUE(cache_->destroyed.empty());

  ClearHold(1);
  EXPECT_EQ(cache_->destroyed, std::vector<int64_t>({1}));
}

// After the final prefill chunk the held request may sit in decoding_reqs; the
// backend must not plan another step that would write into the blocks being read.
TEST_F(EventDrivenScheduleProcessorReleaseHold, BackendSkipsHeldDecodeRequest) {
  auto workload_balancer = std::make_shared<FakeWorkloadBalancer>();
  workload_balancer->scheduling_order = {{0, 4096}};
  ContinuousBatchingBackend backend(cfg_, runtime_config_);
  backend.SetWorkloadBalancer(workload_balancer);

  auto req = MakeReq(1, /*token_num=*/3);
  RegisterReq(req);
  req->infer_stage = InferStage::kDecode;
  req->sampling_config.max_new_tokens = 100;
  req->release_hold = true;
  DpState().decoding_reqs.push_back(req);
  SetCurrentSlotAndStep(/*batch_id=*/0, /*step=*/0);

  std::vector<ScheduleBackendEvent> events;
  backend.Schedule(proc_->schedule_context_, Planning(), events);
  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 0u);

  req->release_hold = false;
  backend.Schedule(proc_->schedule_context_, Planning(), events);
  EXPECT_EQ(Planning()[0]->GetRunningReqNum(), 1u);
}

}  // namespace ksana_llm
