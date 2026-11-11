/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <chrono>
#include <cstdint>

#include "batch_scheduler/schedule_processor_interface.h"
#include "utils/blocking_queue.h"
#include "utils/status.h"

namespace ksana_llm {

// The schedule processor.
class ScheduleProcessor : public ScheduleProcessorInterface {
 public:
  explicit ScheduleProcessor(const bool enable_async, const size_t max_pp_batch_num = 1)
      : enable_async_(enable_async), max_pp_batch_num_(max_pp_batch_num) {}
  ~ScheduleProcessor() override = default;

  void Initialize(std::shared_ptr<BatchSchedulerInterface> batch_scheduler) override;

  Status AddInferRequest(std::vector<std::shared_ptr<InferRequest>>& infer_request_group) override;

  // The sync mode: call Schedule directly -> check for running requests -> wait or process data
  std::shared_ptr<ScheduleResult> GetNextScheduleResult() override;

  void UpdateWithGenerationResult(const GenerationOutputGroup& generation_output) override;

  // After a ScheduleOutput is dispatched, release the inflight task for
  // every chunked-mid req it carried, then consume any parked
  // ScheduleResult on the next multi-batch that may now be launchable.
  void NotifyNextPPMultiBatch(size_t multi_batch_id, const std::shared_ptr<ScheduleOutput>& schedule_output) override;

  void Lock() override;
  void Unlock() override;

  void Start() override;
  void Stop() override;

 protected:
  void AsyncScheduleThread(size_t multi_batch_id);
  void SyncScheduleThread(size_t multi_batch_id);

  std::shared_ptr<ScheduleResult> GetScheduleResultInSync(size_t multi_batch_id);

  std::shared_ptr<ScheduleResult> Schedule(size_t multi_batch_id);

  // Internal helper method: processes data for next forwarding.
  virtual Status ProcessScheduleDataInternal(size_t multi_batch_id, ScheduleResult& result);

  // Try to consume a parked planning_sched_results_[multi_batch_id]
  // if it is now launchable. With build-ahead enabled, call only under launch_guard_
  // via RegisterAndPump or PumpPending*: do not add retries outside that lock.
  // Without build-ahead, this method acquires launch_guard_ itself to serialize
  // concurrent feedback and chunk-retire retries through publish and clear.
  bool TryConsumeScheduleResult(size_t multi_batch_id);

  // Build-ahead only: register first, then retry all parked plans under launch_guard_.
  void RegisterAndPump(size_t multi_batch_id, const std::shared_ptr<ScheduleResult>& result);
  // Acquires launch_guard_ and retries all parked plans.
  void PumpPending();
  // Caller must hold launch_guard_.
  void PumpPendingLocked();

  bool IsPromptScorePipelineBatch(const ScheduleOutput& schedule_output) const;
  void MarkPromptScoreBatchLaunched(size_t multi_batch_id, const ScheduleResult& result);
  void MarkPromptScoreBatchRetired(const GenerationOutputGroup& generation_output);

  // Wake a producer that found no launchable work. The epoch also catches
  // feedback arriving between Schedule() and entering the wait.
  void NotifyScheduleWork();

 private:
  std::atomic<bool> terminated_{false};

  const bool enable_async_;
  bool prompt_score_pipeline_available_ = false;
  std::chrono::microseconds prompt_score_late_freeze_wait_{500};
  const size_t max_pp_batch_num_;
  std::vector<std::thread> sched_threads_;
  BlockingQueue<std::shared_ptr<ScheduleResult>> sched_result_queue_;

  // Serializes parked-plan consumption through publish/clear. Queue Put must not block.
  std::mutex launch_guard_;
  // Next pump's starting slot; accessed under launch_guard_, advanced only after successful consumption.
  size_t next_launch_mb_ = 0;

  // To guard whether ready to produce next schedule result.
  std::mutex schedule_guard_;
  std::condition_variable schedule_guard_cv_;

  std::mutex work_guard_;
  std::condition_variable work_cv_;
  uint64_t work_epoch_ = 0;

  // To guard schedule results for sync mode.
  std::vector<bool> sync_generating_finished_;

  // To cache planning results for async mode.
  std::vector<std::shared_ptr<ScheduleResult>> planning_sched_results_;

  // Number of independent one-shot GATHER schedule_ids that have launched but
  // not yet completed scheduler update. Protected by schedule_guard_.
  std::vector<size_t> prompt_score_pipeline_depth_;
  size_t ordinary_request_generation_ = 0;
};

}  // namespace ksana_llm
