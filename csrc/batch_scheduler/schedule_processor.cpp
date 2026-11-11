/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "batch_scheduler/schedule_processor.h"

#include <chrono>

#include "fmt/format.h"

#include "batch_scheduler/schedule_output_process.h"
#include "profiler/profile_event.h"
#include "runtime/fast_path_controller.h"
#include "runtime/infer_request.h"
#include "utils/logger.h"

#include "configure/environment.h"
#include "runtime/prompt_score.h"
#include "utils/singleton.h"

namespace ksana_llm {

void ScheduleProcessor::Initialize(std::shared_ptr<BatchSchedulerInterface> batch_scheduler) {
  batch_scheduler_ = batch_scheduler;
  RuntimeConfig runtime_config;
  BatchSchedulerConfig scheduler_config;
  Singleton<Environment>::GetInstance()->GetRuntimeConfig(runtime_config);
  Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(scheduler_config);
  prompt_score_late_freeze_wait_ = std::chrono::microseconds(scheduler_config.prompt_score_late_freeze_wait_us);
  prompt_score_pipeline_available_ = scheduler_config.enable_prompt_score_pipeline && enable_async_ &&
                                     CanUseCompactTokenId(scheduler_config, runtime_config) &&
                                     !FastPathController::GetInstance().IsEnabledAtStartup();
  planning_sched_results_.resize(max_pp_batch_num_, nullptr);
  if (enable_async_) {
    prompt_score_pipeline_depth_.resize(max_pp_batch_num_, 0);
    for (size_t multi_batch_id = 0; multi_batch_id < max_pp_batch_num_; ++multi_batch_id) {
      sched_threads_.emplace_back(&ScheduleProcessor::AsyncScheduleThread, this, multi_batch_id);
    }
  } else {
    sync_generating_finished_.resize(max_pp_batch_num_, true);
    if (max_pp_batch_num_ > 1) {
      for (size_t multi_batch_id = 0; multi_batch_id < max_pp_batch_num_; ++multi_batch_id) {
        sched_threads_.emplace_back(&ScheduleProcessor::SyncScheduleThread, this, multi_batch_id);
      }
    }
  }

  KLLM_LOG_INFO << "ScheduleProcessor initialized";
}

Status ScheduleProcessor::AddInferRequest(std::vector<std::shared_ptr<InferRequest>>& infer_request_group) {
  const bool is_prompt_score_group =
      prompt_score_pipeline_available_ && !infer_request_group.empty() &&
      std::all_of(infer_request_group.begin(), infer_request_group.end(), [](const auto& req) {
        return req != nullptr &&
               CanUseCompactPromptScore(req->request_target, &req->sampling_config, true, &req->input_refit_embedding);
      });
  const Status status = batch_scheduler_->AddInferRequest(infer_request_group);
  if (status.OK() && prompt_score_pipeline_available_ && !is_prompt_score_group) {
    {
      std::lock_guard<std::mutex> lock(schedule_guard_);
      ++ordinary_request_generation_;
    }
    schedule_guard_cv_.notify_all();
  }
  if (status.OK()) NotifyScheduleWork();
  return status;
}

void ScheduleProcessor::NotifyScheduleWork() {
  {
    std::lock_guard<std::mutex> lock(work_guard_);
    ++work_epoch_;
  }
  work_cv_.notify_all();
}

// The sync mode: call Schedule directly -> check for running requests -> wait or process data
std::shared_ptr<ScheduleResult> ScheduleProcessor::GetNextScheduleResult() {
  if (enable_async_ || max_pp_batch_num_ > 1) {
    return sched_result_queue_.Get();
  }
  return GetScheduleResultInSync(0);
}

bool ScheduleProcessor::IsPromptScorePipelineBatch(const ScheduleOutput& schedule_output) const {
  if (!prompt_score_pipeline_available_ || schedule_output.running_reqs.empty()) {
    return false;
  }
  return std::all_of(schedule_output.running_reqs.begin(), schedule_output.running_reqs.end(), [this](const auto& req) {
    return req->req_id >= 0 && req->internal_warmup == InternalWarmupType::NONE &&
           CanUseCompactPromptScore(req->request_target, &req->sampling_config, prompt_score_pipeline_available_,
                                    &req->input_refit_embedding) &&
           req->GetRemainingWorkload().prefill_token_num == 0;
  });
}

void ScheduleProcessor::MarkPromptScoreBatchLaunched(size_t multi_batch_id, const ScheduleResult& result) {
  if (!result.generation_output_group.prompt_score_pipeline_batch || result.schedule_output->running_reqs.empty()) {
    return;
  }
  size_t depth = 0;
  {
    std::lock_guard<std::mutex> lock(schedule_guard_);
    KLLM_CHECK(prompt_score_pipeline_depth_[multi_batch_id] < 2);
    depth = ++prompt_score_pipeline_depth_[multi_batch_id];
  }
  size_t token_num = 0;
  if (ProfileEvent::IsEnabled() || loguru::current_verbosity_cutoff() >= 1) {
    for (const auto& req : result.schedule_output->running_reqs) {
      token_num += req->GetInflightQueryLen();
    }
  }
  KLLM_LOG_SCHEDULER << "Prompt-score pipeline launch schedule_id=" << result.generation_output_group.schedule_id
                     << ", depth=" << depth << ", bs=" << result.schedule_output->running_reqs.size()
                     << ", tokens=" << token_num;
  const std::string event_name =
      ProfileEvent::IsEnabled()
          ? fmt::format("Sched.PromptScorePipeline.Launch_schedule_id={}_depth={}_bs={}_tokens={}",
                        result.generation_output_group.schedule_id, depth, result.schedule_output->running_reqs.size(),
                        token_num)
          : "Sched.PromptScorePipeline.Launch";
  PROFILE_EVENT_SCOPE(prompt_score_pipeline_launch, event_name);
}

void ScheduleProcessor::MarkPromptScoreBatchRetired(const GenerationOutputGroup& generation_output) {
  if (!generation_output.prompt_score_pipeline_batch) {
    return;
  }
  size_t depth = 0;
  {
    std::lock_guard<std::mutex> lock(schedule_guard_);
    const size_t multi_batch_id = generation_output.multi_batch_id;
    KLLM_CHECK(prompt_score_pipeline_depth_[multi_batch_id] > 0);
    depth = --prompt_score_pipeline_depth_[multi_batch_id];
    KLLM_LOG_SCHEDULER << "Prompt-score pipeline retire schedule_id=" << generation_output.schedule_id
                       << ", depth=" << depth;
  }
  const std::string event_name = ProfileEvent::IsEnabled()
                                     ? fmt::format("Sched.PromptScorePipeline.Retire_schedule_id={}_depth={}",
                                                   generation_output.schedule_id, depth)
                                     : "Sched.PromptScorePipeline.Retire";
  PROFILE_EVENT_SCOPE(prompt_score_pipeline_retire, event_name);
  schedule_guard_cv_.notify_all();
}

void ScheduleProcessor::UpdateWithGenerationResult(const GenerationOutputGroup& generation_output) {
  size_t multi_batch_id = generation_output.multi_batch_id;
  batch_scheduler_->UpdateWithGenerationResult(multi_batch_id, generation_output);
  MarkPromptScoreBatchRetired(generation_output);

  // Check if there are any launchable schedule results.
  if (enable_async_ || max_pp_batch_num_ > 1) {
    if (FastPathController::GetInstance().IsEnabledAtStartup()) {
      PumpPending();
    } else {
      TryConsumeScheduleResult(multi_batch_id);
    }
  }
  if (!enable_async_) {
    {
      std::lock_guard<std::mutex> lock(schedule_guard_);
      KLLM_CHECK(!sync_generating_finished_[multi_batch_id]);
      sync_generating_finished_[multi_batch_id] = true;
    }
    // Notify all waiting SyncScheduleThread that the generation result has been consumed
    schedule_guard_cv_.notify_all();
  }
  NotifyScheduleWork();
}

void ScheduleProcessor::NotifyNextPPMultiBatch(size_t multi_batch_id,
                                               const std::shared_ptr<ScheduleOutput>& schedule_output) {
  // Only meaningful when more than one multi-batch is in flight — otherwise
  // there is no other mb to wake.
  if (max_pp_batch_num_ <= 1) {
    return;
  }

  // Release the inflight task on chunked-mid reqs.
  bool any_freed = false;
  batch_scheduler_->Lock();
  for (auto& req : schedule_output->running_reqs) {
    if (req->HasInflightTask() && req->IsSplitPrefillStep()) {
      req->RetireChunkedReqs();
      any_freed = true;
    }
  }
  batch_scheduler_->Unlock();

  if (any_freed) {
    if (FastPathController::GetInstance().IsEnabledAtStartup()) {
      PumpPending();
    } else {
      // Consume parked results on the next multi-batch.
      TryConsumeScheduleResult((multi_batch_id + 1) % max_pp_batch_num_);
    }
    NotifyScheduleWork();
  }
}

void ScheduleProcessor::Lock() {
  if (batch_scheduler_ != nullptr) {
    batch_scheduler_->Lock();
  }
}

void ScheduleProcessor::Unlock() {
  if (batch_scheduler_ != nullptr) {
    batch_scheduler_->Unlock();
  }
}

void ScheduleProcessor::SyncScheduleThread(size_t multi_batch_id) {
  while (!terminated_) {
    std::shared_ptr<ScheduleResult> result = GetScheduleResultInSync(multi_batch_id);
    if (terminated_) {
      // Wake the consumer on stop.
      sched_result_queue_.Put(nullptr);
      return;
    }
    if (result != nullptr) {
      sched_result_queue_.Put(result);
    }
  }
}

void ScheduleProcessor::AsyncScheduleThread(size_t multi_batch_id) {
  uint64_t observed_ordinary_request_generation = 0;
  while (!terminated_) {
    // Check if there's existing planning result that needs to be consumed first
    if (prompt_score_pipeline_available_) {
      const std::string wait_event_name =
          ProfileEvent::IsEnabled()
              ? fmt::format("Sched.PromptScorePipeline.DepthWait_multi_batch_id={}", multi_batch_id)
              : "Sched.PromptScorePipeline.DepthWait";
      PROFILE_EVENT_SCOPE(prompt_score_pipeline_depth_wait, wait_event_name);
      std::unique_lock<std::mutex> lock(schedule_guard_);
      // Do not call Schedule() while two independent GATHER batches are in
      // flight: otherwise N+2 would freeze the waiting queue too early.
      schedule_guard_cv_.wait(lock, [this, multi_batch_id]() {
        return (planning_sched_results_[multi_batch_id] == nullptr &&
                prompt_score_pipeline_depth_[multi_batch_id] < 2) ||
               terminated_;
      });
    } else {
      std::unique_lock<std::mutex> lock(schedule_guard_);
      schedule_guard_cv_.wait(
          lock, [this, multi_batch_id]() { return planning_sched_results_[multi_batch_id] == nullptr || terminated_; });
    }

    bool should_coalesce = false;
    if (prompt_score_pipeline_available_) {
      std::lock_guard<std::mutex> lock(schedule_guard_);
      should_coalesce = prompt_score_pipeline_depth_[multi_batch_id] == 1 &&
                        ordinary_request_generation_ == observed_ordinary_request_generation;
      observed_ordinary_request_generation = ordinary_request_generation_;
    }
    if (should_coalesce) {
      PROFILE_EVENT_SCOPE(prompt_score_late_freeze_wait, "Sched.PromptScorePipeline.LateFreezeWait");
      std::unique_lock<std::mutex> lock(schedule_guard_);
      using Clock = std::chrono::steady_clock;
      const auto now = Clock::now();
      const auto deadline = now > Clock::time_point::max() - prompt_score_late_freeze_wait_
                                ? Clock::time_point::max()
                                : now + prompt_score_late_freeze_wait_;
      schedule_guard_cv_.wait_until(lock, deadline, [this, multi_batch_id, observed_ordinary_request_generation]() {
        return terminated_ || prompt_score_pipeline_depth_[multi_batch_id] != 1 ||
               ordinary_request_generation_ != observed_ordinary_request_generation;
      });
      observed_ordinary_request_generation = ordinary_request_generation_;
    }

    if (terminated_) {
      break;
    }

    std::shared_ptr<ScheduleResult> result = Schedule(multi_batch_id);
    if (terminated_) {
      return;
    }

    if (FastPathController::GetInstance().IsEnabledAtStartup()) {
      RegisterAndPump(multi_batch_id, result);
      continue;
    }

    std::vector<std::shared_ptr<InferRequest>> stopped_reqs;
    const bool launched =
        batch_scheduler_->TryToLaunchPlannedScheduleOutput(multi_batch_id, *(result->schedule_output), stopped_reqs);
    for (const auto& req : stopped_reqs) {
      RemoveRequestFromQueue(result->generation_output_group.reqs[req->attn_dp_group_id], req);
    }
    if (launched) {
      if (!result->schedule_output->running_reqs.empty()) {
        KLLM_LOG_SCHEDULER << "Put result running_reqs size=" << result->schedule_output->running_reqs.size();
        ProcessScheduleDataInternal(multi_batch_id, *result);
        MarkPromptScoreBatchLaunched(multi_batch_id, *result);
        sched_result_queue_.Put(result);
      } else {
        KLLM_LOG_SCHEDULER << "Drop result because running_reqs is empty";
      }
    } else {
      if (result->schedule_output->running_reqs.size() > 0) {
        std::lock_guard<std::mutex> lock(schedule_guard_);
        assert(planning_sched_results_[multi_batch_id] == nullptr);
        planning_sched_results_[multi_batch_id] = result;
      }
    }
  }
}

std::shared_ptr<ScheduleResult> ScheduleProcessor::GetScheduleResultInSync(size_t multi_batch_id) {
  {
    std::unique_lock<std::mutex> lock(schedule_guard_);
    // Wait until sync_generating_finished_[multi_batch_id] is true or thread is terminated
    schedule_guard_cv_.wait(
        lock, [this, multi_batch_id]() { return sync_generating_finished_[multi_batch_id] || terminated_; });
  }

  // Sync mode
  std::shared_ptr<ScheduleResult> result = Schedule(multi_batch_id);
  if (terminated_) {
    return nullptr;
  }

  std::vector<std::shared_ptr<InferRequest>> stopped_reqs;
  if (!batch_scheduler_->TryToLaunchPlannedScheduleOutput(multi_batch_id, *(result->schedule_output), stopped_reqs)) {
    if (!result->schedule_output->running_reqs.empty()) {
      std::lock_guard<std::mutex> lock(schedule_guard_);
      if (planning_sched_results_[multi_batch_id] != nullptr) {
        // A previous GetScheduleResultInSync parked a result here, and a
        // subsequent TryConsumeScheduleResult (triggered by
        // NotifyNextPPMultiBatch of the neighbor multi-batch) failed to
        // launch it again, leaving the slot occupied.  Now the current
        // SyncScheduleThread was woken by UpdateWithGenerationResult (the
        // generation from an earlier successful launch completed), but the
        // slot is still dirty. Discard the newly-scheduled result and keep
        // the old one parked — TryConsumeScheduleResult will retry it when
        // the neighbor multi-batch dispatches again.
        sync_generating_finished_[multi_batch_id] = false;
        return nullptr;
      }
      planning_sched_results_[multi_batch_id] = result;
      sync_generating_finished_[multi_batch_id] = false;
    }
    return nullptr;
  }

  for (const auto& req : stopped_reqs) {
    RemoveRequestFromQueue(result->generation_output_group.reqs[req->attn_dp_group_id], req);
  }
  ProcessScheduleDataInternal(multi_batch_id, *result);
  {
    std::lock_guard<std::mutex> lock(schedule_guard_);
    sync_generating_finished_[multi_batch_id] = false;
  }
  return result;
}

std::shared_ptr<ScheduleResult> ScheduleProcessor::Schedule(size_t multi_batch_id) {
  std::shared_ptr<ScheduleResult> result;
  std::shared_ptr<ScheduleOutputGroup> schedule_output_group;
  while (!terminated_) {
    uint64_t work_epoch;
    {
      std::lock_guard<std::mutex> lock(work_guard_);
      work_epoch = work_epoch_;
    }
    // 1. Call Schedule directly
    schedule_output_group = batch_scheduler_->Schedule(multi_batch_id);

    // 2. Check if there are any running requests
    if (schedule_output_group->RunningSize() == 0) {
      // No running requests, need to wait
      if (batch_scheduler_->IsIdle(multi_batch_id)) {
        batch_scheduler_->WaitUntilHaveReqs(multi_batch_id);
      } else {
        bool prompt_score_pipeline_inflight = false;
        if (prompt_score_pipeline_available_) {
          std::lock_guard<std::mutex> lock(schedule_guard_);
          prompt_score_pipeline_inflight = prompt_score_pipeline_depth_[multi_batch_id] > 0;
        }
        // A one-shot GATHER request remains in decoding_queue until its CPU
        // response is reported.  Poll promptly for newly arrived independent
        // GATHER work instead of applying the generic 100 ms blocked-request
        // backoff; that backoff creates artificial batches at low QPS.
        const auto retry_delay =
            prompt_score_pipeline_inflight ? std::chrono::milliseconds(1) : std::chrono::milliseconds(100);
        // Admission and generation feedback can make work launchable immediately.
        // Keep the timeout for external cache/transfer state changes without a
        // processor notification, but do not charge a full polling interval to
        // the next request.
        std::unique_lock<std::mutex> lock(work_guard_);
        work_cv_.wait_for(lock, retry_delay, [this, work_epoch] {
          return terminated_.load() || work_epoch_ != work_epoch;
        });
      }
      continue;  // Continue the loop to wait
    }
    break;
  }

  if (terminated_) {
    return nullptr;
  }

  result = std::make_shared<ScheduleResult>();
  result->outputs = schedule_output_group->outputs;

  // 3. Merge schedule results
  result->schedule_output = std::make_shared<ScheduleOutput>();
  MergeScheduleOutputGroupRunningRequests(schedule_output_group, *(result->schedule_output));

  // 4. There are running requests, process the data
  result->generation_output_group.BuildFromScheduleOutputGroup(*schedule_output_group);
  result->generation_output_group.multi_batch_id = multi_batch_id;
  result->generation_output_group.prompt_score_pipeline_batch = IsPromptScorePipelineBatch(*result->schedule_output);
  return result;
}

Status ScheduleProcessor::ProcessScheduleDataInternal(size_t multi_batch_id, ScheduleResult& result) {
  // TODO(robertyuan): deep copy running_reqs to avoid InferRequest changesin async scheduling
  result.running_reqs.clear();
  for (auto& req : result.schedule_output->running_reqs) {
    req->accepted_tokens.clear();
    req->generated_tokens.clear();
    result.running_reqs[req->req_id] = req;
  }
  return Status();
}

void ScheduleProcessor::RegisterAndPump(size_t multi_batch_id, const std::shared_ptr<ScheduleResult>& result) {
  std::lock_guard<std::mutex> launch_lock(launch_guard_);
  if (terminated_) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(schedule_guard_);
    KLLM_CHECK_WITH_INFO(planning_sched_results_[multi_batch_id] == nullptr,
                         fmt::format("build-ahead slot {} is already parked", multi_batch_id));
    planning_sched_results_[multi_batch_id] = result;
  }
  // Retry immediately even if the last capacity release preceded registration.
  PumpPendingLocked();
}

void ScheduleProcessor::PumpPending() {
  PROFILE_EVENT_SCOPE(PumpPending, "ScheduleProcessor.PumpPending");
  std::lock_guard<std::mutex> launch_lock(launch_guard_);
  PumpPendingLocked();
}

// Requires launch_guard_; TryConsume publishes and clears a plan before the next retry can see it.
void ScheduleProcessor::PumpPendingLocked() {
  if (terminated_) {
    return;
  }
  const size_t start = next_launch_mb_;
  for (size_t offset = 0; offset < max_pp_batch_num_; ++offset) {
    const size_t multi_batch_id = (start + offset) % max_pp_batch_num_;
    if (TryConsumeScheduleResult(multi_batch_id)) {
      next_launch_mb_ = (multi_batch_id + 1) % max_pp_batch_num_;
    }
  }
}

bool ScheduleProcessor::TryConsumeScheduleResult(size_t multi_batch_id) {
  std::unique_lock<std::mutex> launch_lock(launch_guard_, std::defer_lock);
  if (!FastPathController::GetInstance().IsEnabledAtStartup()) {
    launch_lock.lock();
  }
  std::shared_ptr<ScheduleResult> result;
  {
    std::lock_guard<std::mutex> lock(schedule_guard_);
    result = planning_sched_results_[multi_batch_id];
    if (result == nullptr) {
      return false;
    }
  }

  std::vector<std::shared_ptr<InferRequest>> stopped_reqs;
  if (!batch_scheduler_->TryToLaunchPlannedScheduleOutput(multi_batch_id, *(result->schedule_output), stopped_reqs)) {
    if (FastPathController::GetInstance().IsEnabledAtStartup()) {
      // Build-ahead first attempts now use this helper; preserve the producer's stopped-request cleanup.
      for (const auto& req : stopped_reqs) {
        RemoveRequestFromQueue(result->generation_output_group.reqs[req->attn_dp_group_id], req);
      }
    }
    // Still not launchable — leave parked.
    return false;
  }

  for (const auto& req : stopped_reqs) {
    RemoveRequestFromQueue(result->generation_output_group.reqs[req->attn_dp_group_id], req);
  }
  if (!result->schedule_output->running_reqs.empty()) {
    KLLM_LOG_SCHEDULER << "Put result running_reqs size=" << result->schedule_output->running_reqs.size();
    ProcessScheduleDataInternal(multi_batch_id, *result);
    MarkPromptScoreBatchLaunched(multi_batch_id, *result);
    sched_result_queue_.Put(result);
  } else {
    KLLM_LOG_SCHEDULER << "Drop result because running_reqs is empty";
  }
  {
    std::lock_guard<std::mutex> lock(schedule_guard_);
    planning_sched_results_[multi_batch_id] = nullptr;
  }

  // Notify that its slot is free again.
  schedule_guard_cv_.notify_all();
  return true;
}

void ScheduleProcessor::Start() {}

void ScheduleProcessor::Stop() {
  terminated_ = true;
  NotifyScheduleWork();

  batch_scheduler_->Stop();

  // Notify all waiting threads to wake up and check terminated_ flag
  schedule_guard_cv_.notify_all();

  // Stop async threads
  for (auto& thread : sched_threads_) {
    if (thread.joinable()) {
      thread.join();
    }
  }
  // A producer can exit before Schedule() without posting a sentinel. The single
  // consumer exits on the first nullptr; any additional sentinels are harmless.
  sched_result_queue_.Put(nullptr);
  KLLM_LOG_INFO << "ScheduleProcessor stopped";
}

}  // namespace ksana_llm
