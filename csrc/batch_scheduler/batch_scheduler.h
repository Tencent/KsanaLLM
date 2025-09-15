/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <chrono>
#include <memory>
#include <mutex>
#include <vector>

#include "batch_scheduler/batch_scheduler_balance_reqs_algo.h"
#include "batch_scheduler/batch_scheduler_interface.h"
#include "batch_scheduler/state/batch_state.h"
#include "batch_scheduler/state/scheduler_shared_counter.h"
#include "batch_scheduler/state/scheduler_tick_tok.h"
#include "batch_scheduler/strategy/strategy_factory.h"
#include "batch_scheduler/workload_balance/pp_multibatch_balancer.h"
#include "data_hub/sampling_output.h"
#include "runtime/infer_request.h"

#include "cache_manager/cache_manager_interface.h"

#include "runtime/threadpool.h"
#include "utils/context.h"
#include "utils/environment.h"
#include "utils/grammar_backend.h"
#include "utils/scheduleoutput_process.h"
#include "utils/status.h"

namespace ksana_llm {

class BatchScheduler : public BatchSchedulerInterface {
 public:
  BatchScheduler(const BatchSchedulerConfig &batch_scheduler_config, const RuntimeConfig &runtime_config,
                 std::vector<std::shared_ptr<ModelInstance>> &model_instances);
  ~BatchScheduler();

  // Get the next infer reqs that ready to run.
  std::shared_ptr<ScheduleOutputGroup> Schedule(size_t multi_batch_id) override;

  // Enqueue a request to waiting queue.
  Status Enqueue(std::shared_ptr<Request> &req);

  Status UpdateSamplingOutput(std::shared_ptr<SamplingOutput> sampling_output);

  std::shared_ptr<ScheduleOutput> Schedule();

  // Add infer request to waiting list.
  Status AddInferRequest(std::vector<std::shared_ptr<InferRequest>> &infer_request_group) override;

  // Set the cache manager instance of batch scheduler.
  void SetCacheManager(std::shared_ptr<CacheManagerInterface> cache_manager, int attn_dp_idx) override;

  void SetMultiBatchController(std::shared_ptr<MultiBatchController> controller) override;

  std::shared_ptr<CacheManagerInterface> &GetCacheManager(int attn_dp_idx) override;

  // Whether the scheduler is idle, that is, waiting buffer and swapped queue is both empty.
  bool IsIdle(size_t multi_batch_id) override;

  void WaitUntilHaveReqs(size_t multi_batch_id) override;

  // Start the batch_scheduler.
  void Start() override;

  // Stop the batch_scheduler.
  void Stop() override;

  // submit the shceduler task
  std::future<ScheduleTaskPtr> SubmitSchedulingTask(size_t multi_batch_id) override;

  // scheduler worker thread
  void SchedulingWorkerLoop();

  void ProcessSchedulingTask(ScheTask &task);

  // Register grammar backend for structured output
  void RegisterGrammar(std::shared_ptr<GrammarBackend> grammar_backend);

  std::vector<std::shared_ptr<InferRequest>> GetMockRequest() { return mock_request_group_; }

 private:
  // Add infer requests to waiting buffer queue, and reject requests if the queue is full.
  Status EnqueueWaitingBufferQueue(std::vector<std::shared_ptr<InferRequest>> &infer_request_group);

  // True if request length exceed the max input length.
  inline bool CheckRequestExceedLength(const std::shared_ptr<InferRequest> req);

  // balance waiting reqs to dp_waiting_reqs_ by batch_state_
  // the output is dp_waiting_reqs_
  void BalanceWaitingReqs();

  void BalancePPMultiBatchReqs(size_t multi_batch_id);

  void ReportBatchState(std::shared_ptr<BatchState> batch_state);

  Status CreateMockReq(const RuntimeConfig &runtime_config,
                       std::vector<std::shared_ptr<InferRequest>> &infer_request_group);

  // report the state of all instance
  void ReportTotalState();

  // grammar compilation
  void ProcessGrammarCompilation(std::shared_ptr<InferRequest> req);

  // ADP Balance related methods
  void BalanceADPRequests(size_t multi_batch_id);
  void CalculatePrefillWorkload(std::vector<float> &workload);
  void DistributeRequestsByToken(
      const std::vector<std::pair<size_t, std::shared_ptr<InferRequest>>> &requests_with_tokens);
  bool IsADPBalanceTimeout();
  void UpdateQPS(size_t request_count);
  size_t GetCurrentPrefillAccumulationMaxSteps();
  size_t GetCurrentPrefillAccumulationMaxTimeMs();

 private:
  // The config of batch scheduler.
  BatchSchedulerConfig batch_scheduler_config_;

  ModelConfig model_config_;
  RuntimeConfig runtime_config_;

  size_t dp_num_;
  size_t pp_batch_num_;

  // The thread pool of batch scheduler.
  std::unique_ptr<ThreadPool> threadpool_ = nullptr;

  // The batch state informations, include some queues and mutexes. [dp_idx, multi_batch_id]
  std::vector<std::vector<std::shared_ptr<BatchState>>> batch_states_;

  // The buffer queue needed be scheduled in strategy.
  std::vector<std::shared_ptr<InferRequest>> waiting_reqs_;
  // Protect the waiting_reqs_.
  std::mutex waiting_reqs_mutex_;

  // The buffer queue needed be scheduled in strategy
  std::vector<std::vector<std::shared_ptr<InferRequest>>> dp_waiting_reqs_;

  // The batch strategy implementations.
  std::vector<std::shared_ptr<BaseScheduleStrategy>> schedule_strategies_;

  // Balance requests algorithm
  std::unique_ptr<BalanceReqsAlgo> balance_reqs_algo_ = nullptr;

  // Balance requests among multiple batchs in pipeline parallel
  std::unique_ptr<PPMultibatchWorkloadBalancer> pp_multibatch_wl_balancer_ = nullptr;

  // NOTE(karlluo, jackyjtang): The thread pool is not thread safe, so we need to be temp variable
  // group of all strategy schedule outputs
  std::shared_ptr<ScheduleOutputGroup> schedule_output_group_;

  std::mutex schedule_mutex_;

  // Make sure Schedule() is blocked until the UpdateSamplingOutput() invoked.
  std::shared_ptr<Waiter> waiter_ = nullptr;

  bool terminating_ = false;
  std::vector<std::shared_ptr<InferRequest>> mock_request_group_;

  // The model name to model instance.
  std::vector<std::shared_ptr<ModelInstance>> model_instances_;

  // To avoid variables destruction， while mock req will reference KsanaPythonInput and Request.
  std::shared_ptr<Request> alias_mock_request_;
  std::shared_ptr<KsanaPythonInput> alias_python_input_;
  // The grammar backend for structured output.
  std::shared_ptr<GrammarBackend> grammar_backend_ = nullptr;

  std::shared_ptr<SchedulerSharedCounter> scheduler_shared_counter_ = nullptr;
  std::shared_ptr<SchedulerTickTok> scheduler_ticktok_ = nullptr;

  // The scheduler threads.
  std::vector<std::unique_ptr<std::thread>> sched_threads_;

  BlockingQueue<ScheTask> task_queue_;

  std::shared_ptr<MultiBatchController> multi_batch_controller_ = nullptr;

  // ADP Balance related members
  size_t adp_balance_waiting_iters_ = 0;
  size_t adp_balance_context_batches_ = 0;
  std::chrono::steady_clock::time_point adp_balance_start_time_;

  // QPS tracking members
  std::chrono::steady_clock::time_point last_qps_update_time_;
  size_t request_count_window_ = 0;
  double current_qps_ = 0.0;
  static constexpr size_t QPS_UPDATE_INTERVAL_SECONDS = 10;
};

}  // namespace ksana_llm
