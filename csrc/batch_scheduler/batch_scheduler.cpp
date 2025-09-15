/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "batch_scheduler/batch_scheduler.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <future>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

#include "profiler/reporter.h"
#include "profiler/sched_event_tracer.h"
#include "runtime/infer_request.h"
#include "runtime/layer_progress_tracker.h"
#include "utils/channel.h"
#include "utils/context.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"
#include "utils/status.h"
#include "utils/string_utils.h"
#include "utils/waiter.h"

namespace ksana_llm {

BatchScheduler::BatchScheduler(const BatchSchedulerConfig& batch_scheduler_config, const RuntimeConfig& runtime_config,
                               std::vector<std::shared_ptr<ModelInstance>>& model_instances)
    : batch_scheduler_config_(batch_scheduler_config),
      dp_num_(runtime_config.parallel_basic_config.attn_data_parallel_size),
      model_instances_(model_instances) {
  runtime_config_ = runtime_config;

  // Config validation.
  KLLM_CHECK_WITH_INFO(batch_scheduler_config_.max_step_token_num >= batch_scheduler_config_.max_token_len,
                       FormatStr("The max_step_token_num must larger or equal than max_token_len, %d vs %d.",
                                 batch_scheduler_config_.max_step_token_num, batch_scheduler_config_.max_token_len));
  pp_batch_num_ = batch_scheduler_config_.max_pp_batch_num > 0 ? batch_scheduler_config_.max_pp_batch_num : 1;

  // max_waiting_queue_len is for each strategy
  waiting_reqs_.reserve(batch_scheduler_config_.max_waiting_queue_len * dp_num_);

  schedule_output_group_ = std::make_shared<ScheduleOutputGroup>(dp_num_);
  KLLM_LOG_DEBUG << "pp_batch_num_=" << pp_batch_num_ << ", batch_scheduler_config_.pp_multibatch_wb_strategy="
                 << batch_scheduler_config_.pp_multibatch_wb_strategy;
  if (batch_scheduler_config_.pp_multibatch_wb_strategy != PPMultibatchWBStrategy::NO_WB) {
    pp_multibatch_wl_balancer_ =
        std::make_unique<PPMultibatchWorkloadBalancer>(batch_scheduler_config_.pp_multibatch_wb_strategy);
  }
  balance_reqs_algo_ = std::make_unique<BalanceReqsAlgo>();
  threadpool_ = std::make_unique<ThreadPool>(dp_num_);
  threadpool_->Start();

  scheduler_shared_counter_ = std::make_shared<SchedulerSharedCounter>(dp_num_);
  scheduler_ticktok_ = std::make_shared<SchedulerTickTok>(dp_num_);

  schedule_strategies_.resize(dp_num_);
  batch_states_.resize(dp_num_);
  dp_waiting_reqs_.resize(dp_num_);

  for (int i = 0; i < dp_num_; i++) {
    schedule_strategies_[i] = ScheduleStrategyFactory::CreateScheduleStrategy(batch_scheduler_config_, runtime_config);
    schedule_strategies_[i]->SetSharedCounter(scheduler_shared_counter_);
    schedule_strategies_[i]->SetSchedulerTickTok(scheduler_ticktok_);
    schedule_strategies_[i]->SetDataParaGroupId(i);

    batch_states_[i].resize(pp_batch_num_);
    for (size_t j = 0; j < pp_batch_num_; j++) {
      batch_states_[i][j] = std::make_shared<BatchState>(j, batch_scheduler_config_);
    }
    dp_waiting_reqs_[i].reserve(batch_scheduler_config_.max_waiting_queue_len);
  }
  // Need different req for every batch?
  std::shared_ptr<Environment> env = Singleton<Environment>::GetInstance();
  ExpertParallelConfig ep_config;
  env->GetExpertParallelConfig(ep_config);

  if (ep_config.expert_world_size > 1) {
    CreateMockReq(runtime_config, mock_request_group_);
    if (mock_request_group_.size() >= 1) {
      for (int i = 0; i < pp_batch_num_; i++) {
        batch_states_[0][i]->mock_queue.push_back(mock_request_group_[0]);
        std::shared_ptr<InferRequest> req = *batch_states_[0][i]->mock_queue.begin();

        KLLM_LOG_DEBUG << "req_id " << req->req_id << ", input_tokens_num " << req->input_tokens.size()
                       << ", output_tokens_num " << req->output_tokens.size() << ", InferRequest addr " << req
                       << ", output_tokens addr" << req->output_tokens.data() << ", input_tokens addr "
                       << req->input_tokens.data();
      }
    }
  }

  STATUS_CHECK_FAILURE(env->GetModelConfig(model_config_));

  // Initialize QPS tracking
  last_qps_update_time_ = std::chrono::steady_clock::now();
  request_count_window_ = 0;
  current_qps_ = 0.0;
}

BatchScheduler::~BatchScheduler() {
  Stop();
  threadpool_->Stop();
}

void BatchScheduler::SetCacheManager(std::shared_ptr<CacheManagerInterface> cache_manager, int dp_idx) {
  KLLM_CHECK_WITH_INFO(dp_idx < dp_num_, FormatStr("dp_idx %d is out of range, dp_num_ %zu.", dp_idx, dp_num_));
  schedule_strategies_.at(dp_idx)->SetCacheManager(cache_manager);
}

void BatchScheduler::SetMultiBatchController(std::shared_ptr<MultiBatchController> controller) {
  multi_batch_controller_ = controller;
}

std::shared_ptr<CacheManagerInterface>& BatchScheduler::GetCacheManager(int dp_idx) {
  KLLM_CHECK_WITH_INFO(dp_idx < dp_num_, FormatStr("dp_idx %d is out of range, dp_num_ %zu.", dp_idx, dp_num_));
  return schedule_strategies_[dp_idx]->GetCacheManager();
}

Status BatchScheduler::Enqueue(std::shared_ptr<Request>& req) {
  KLLM_LOG_DEBUG << "BatchScheduler::Enqueue enqueue req id " << req->req_id;
  KLLM_LOG_DEBUG << "req id:" << req->req_id << ", input_tokens:" << Vector2Str(req->input_tokens);

  // Update `stop_token_ids` based on the config of the requested model.
  std::vector<int>& stop_token_ids = req->sampling_config.stop_token_ids;
  if (req->sampling_config.ignore_eos) {  // Ignore any end ids.
    stop_token_ids.clear();
  } else {  // Supplement the end ids in model config or generation config.
    for (int end_id : model_config_.end_ids) {
      if (std::find(stop_token_ids.begin(), stop_token_ids.end(), end_id) == stop_token_ids.end()) {
        stop_token_ids.push_back(end_id);
      }
    }
  }

  std::vector<std::shared_ptr<InferRequest>> infer_request_group;
  for (size_t i = 0; i < req->output_group.size(); i++) {
    std::shared_ptr<InferRequest> infer_req = std::make_shared<InferRequest>(req, i);
    infer_request_group.push_back(infer_req);
    infer_req->kv_cache_blocks.resize(runtime_config_.parallel_basic_config.attn_tensor_parallel_size);
    infer_req->block_token_num = runtime_config_.attn_backend_config.block_token_num;
    infer_req->infer_stage = InferStage::STAGE_CONTEXT;
    infer_req->step = 0;
    infer_req->kv_cached_token_num = 0;
  }

  for (auto& infer_req : infer_request_group) {
    infer_req->SetReqGroup(infer_request_group);
  }

  Status enqueue_status = AddInferRequest(infer_request_group);
  if (enqueue_status.OK()) {
    KLLM_LOG_DEBUG << "batch scheduler: added req id " << req->req_id << " and "
                   << infer_request_group[0]->input_tokens.size() << " input tokens";
  } else {
    KLLM_LOG_ERROR << "batch scheduler: add req id " << req->req_id << " and "
                   << infer_request_group[0]->input_tokens.size()
                   << " input tokens failed, message: " << enqueue_status.ToString();
    if (req->sampling_config.num_beams > 1) {
      for (auto& infer_req : infer_request_group) {
        infer_req->ClearReqGroup();
      }
    }
  }

  return enqueue_status;
}

ScheduleOutput MergeScheduleOutputGroup(std::shared_ptr<ScheduleOutputGroup>& schedule_output_group) {
  ScheduleOutput merged_schedule_output;
  if (schedule_output_group->outputs.size() == 1) {
    merged_schedule_output = *(schedule_output_group->outputs.at(0));
    merged_schedule_output.multi_batch_id = schedule_output_group->schedule_id;
  } else if (schedule_output_group->outputs.size() == 0) {
    return merged_schedule_output;
  } else {
    // NOTE(karlluo): merge all schedule group outputs into one schedule output instance
    merged_schedule_output.multi_batch_id = schedule_output_group->schedule_id;

    // schedule_output_group->outputs.size() equal to the number of attention data parallelism size
    merged_schedule_output.finish_req_ids.resize(schedule_output_group->outputs.size());
    merged_schedule_output.merged_swapout_req_ids.resize(schedule_output_group->outputs.size());
    merged_schedule_output.merged_swapin_req_ids.resize(schedule_output_group->outputs.size());
    merged_schedule_output.swapout_req_block_ids.resize(schedule_output_group->outputs.size());
    merged_schedule_output.swapin_req_block_ids.resize(schedule_output_group->outputs.size());

    // NOTE(karlluo): calculate reserve vector space
    size_t running_reqs_reserve_size = 0;
    size_t worker_running_reqs_reserve_size = 0;
    for (size_t attn_dp_idx = 0; attn_dp_idx < schedule_output_group->outputs.size(); ++attn_dp_idx) {
      ScheduleOutput* schedule_output = schedule_output_group->outputs.at(attn_dp_idx);
      if (schedule_output == nullptr) {
        continue;
      }

      if (schedule_output->finish_req_ids.size() >= 1) {
        merged_schedule_output.finish_req_ids[attn_dp_idx] = schedule_output->finish_req_ids[0];
      }
      if (schedule_output->merged_swapout_req_ids.size() >= 1) {
        merged_schedule_output.merged_swapout_req_ids[attn_dp_idx] = schedule_output->merged_swapout_req_ids[0];
      }
      if (schedule_output->merged_swapin_req_ids.size() >= 1) {
        merged_schedule_output.merged_swapin_req_ids[attn_dp_idx] = schedule_output->merged_swapin_req_ids[0];
      }
      if (schedule_output->swapout_req_block_ids.size() >= 1) {
        merged_schedule_output.swapout_req_block_ids[attn_dp_idx] = schedule_output->swapout_req_block_ids[0];
      }
      if (schedule_output->swapin_req_block_ids.size() >= 1) {
        merged_schedule_output.swapin_req_block_ids[attn_dp_idx] = schedule_output->swapin_req_block_ids[0];
      }

      running_reqs_reserve_size += schedule_output->running_reqs.size();
      worker_running_reqs_reserve_size += schedule_output->executor_running_reqs.size();
    }

    merged_schedule_output.running_reqs.reserve(running_reqs_reserve_size);
    merged_schedule_output.executor_running_reqs.reserve(worker_running_reqs_reserve_size);

    for (size_t attn_dp_idx = 0; attn_dp_idx < schedule_output_group->outputs.size(); ++attn_dp_idx) {
      ScheduleOutput* schedule_output = schedule_output_group->outputs.at(attn_dp_idx);
      if (schedule_output == nullptr) {
        continue;
      }

      for (auto req = schedule_output->running_reqs.begin(); req != schedule_output->running_reqs.end(); ++req) {
        (*req)->attn_dp_group_id = attn_dp_idx;
      }
      for (auto req = schedule_output->executor_running_reqs.begin();
           req != schedule_output->executor_running_reqs.end(); ++req) {
        (*req)->attn_dp_group_id = attn_dp_idx;
      }

      merged_schedule_output.running_reqs.insert(merged_schedule_output.running_reqs.end(),
                                                 schedule_output->running_reqs.begin(),
                                                 schedule_output->running_reqs.end());
      merged_schedule_output.executor_running_reqs.insert(merged_schedule_output.executor_running_reqs.end(),
                                                          schedule_output->executor_running_reqs.begin(),
                                                          schedule_output->executor_running_reqs.end());
    }
  }

  return merged_schedule_output;
}

Status BatchScheduler::UpdateSamplingOutput(std::shared_ptr<SamplingOutput> sampling_output) {
  KLLM_LOG_INFO << "BatchScheduler::UpdateSamplingOutput invoked.";

  // update schedule state of every dp group.
  for (size_t dp_idx = 0; dp_idx < batch_states_.size(); ++dp_idx) {
    for (auto& req : batch_states_[dp_idx][0]->schedule_output->running_reqs) {
      if (sampling_output->sampling_result.find(req->req_id) != sampling_output->sampling_result.end()) {
        req->generated_token = sampling_output->sampling_result[req->req_id].front();
      }
    }
  }

  // notify schedule.
  if (waiter_) {
    KLLM_LOG_INFO << "BatchScheduler::UpdateSamplingOutput notify Schedule(), waiter:" << waiter_.get()
                  << ", wait_num:" << waiter_->Cnt();
    waiter_->Notify();
  }

  return Status();
}

std::shared_ptr<ScheduleOutput> BatchScheduler::Schedule() {
  KLLM_LOG_INFO << "BatchScheduler::Schedule() invoked.";

  // Wait update.
  if (!waiter_) {
    KLLM_LOG_INFO << "BatchScheduler::Schedule() create waiter.";
    waiter_ = std::make_shared<Waiter>(1);
    KLLM_LOG_INFO << "BatchScheduler::Schedule() first schedule, skip waiter:" << waiter_.get()
                  << ", wait_num:" << waiter_->Cnt();
  } else {
    waiter_->Reset(1);
    KLLM_LOG_INFO << "BatchScheduler::Schedule() start wait, waiter:" << waiter_.get()
                  << ", wait_num:" << waiter_->Cnt();
    waiter_->Wait();
    KLLM_LOG_INFO << "BatchScheduler::Schedule() wait succ, waiter:" << waiter_.get()
                  << ", wait_num:" << waiter_->Cnt();
  }

  std::shared_ptr<ScheduleOutput> schedule_output = nullptr;
  while (true) {
    int multi_batch_id = 0;
    std::shared_ptr<ScheduleOutputGroup> schedule_output_group = Schedule(multi_batch_id);
    KLLM_LOG_INFO << "BatchScheduler::Schedule() schedule_output_group.size:" << schedule_output_group->outputs.size()
                  << ", multi_batch_id:" << schedule_output_group->schedule_id;

    schedule_output = std::make_shared<ScheduleOutput>(MergeScheduleOutputGroup(schedule_output_group));
    if (schedule_output_group->RunningSize() == 0) {
      multi_batch_controller_->NotifyCurrentBatchThreadNotReady(0);
      if (IsIdle(multi_batch_id)) {
        WaitUntilHaveReqs(multi_batch_id);
      } else {
        KLLM_LOG_DEBUG << "multi_batch_id=" << multi_batch_id << " not idle, sleep 100ms";
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
      continue;
    }
    break;
  }
  return schedule_output;
}

Status BatchScheduler::AddInferRequest(std::vector<std::shared_ptr<InferRequest>>& infer_request_group) {
  std::shared_ptr<InferRequest>& infer_request = infer_request_group[0];
  KLLM_LOG_DEBUG << "batch scheduler add infer req " << infer_request->req_id << ", max_new_tokens "
                 << infer_request->sampling_config.max_new_tokens;

  if (CheckRequestExceedLength(infer_request)) {
    KLLM_LOG_ERROR << "req_id: " << infer_request->req_id
                   << "input len or logits_custom_length is too long inference failed.";

    const auto finish_status =
        Status(RET_INPUT_LENGTH_EXCEEDED, "input length or logits_custom_length exceeds the limit.");
    infer_request->finish_status = finish_status;
    for (auto& infer_request : infer_request_group) {
      infer_request->finished = true;
    }
    infer_request->Notify();
    return finish_status;
  }

  // Process grammar compilation for structured output
  for (auto& req : infer_request_group) {
    if (req->sampling_config.enable_structured_output && !req->sampling_config.json_schema.empty()) {
      ProcessGrammarCompilation(req);
    }
  }

  UpdateQPS(infer_request_group.size());  // 更新QPS统计，传入实际请求数量
  return EnqueueWaitingBufferQueue(infer_request_group);
}

bool BatchScheduler::IsIdle(size_t multi_batch_id) {
  bool waiting_buffer_emtpy = false;
  {
    std::lock_guard<std::mutex> guard(waiting_reqs_mutex_);
    waiting_buffer_emtpy = waiting_reqs_.empty();
  }

  bool batch_state_queue_empty = true;
  for (auto& dp_batch_states : batch_states_) {
    auto& batch_state = dp_batch_states[multi_batch_id];
    std::lock_guard<std::mutex> guard(batch_state->queue_mutex);
    batch_state_queue_empty = batch_state_queue_empty && batch_state->swapped_queue.empty() &&
                              batch_state->waiting_queue.empty() && batch_state->transfer_queue.empty();
  }

  return (waiting_buffer_emtpy && batch_state_queue_empty);
}

void BatchScheduler::WaitUntilHaveReqs(size_t multi_batch_id) {
  while (IsIdle(multi_batch_id) && !terminating_) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    {
      std::lock_guard<std::mutex> guard(schedule_mutex_);
      // Update requests in swapin/swapout pending queue
      for (size_t i = 0; i < dp_num_; i++) {
        auto batch_state = batch_states_[i][multi_batch_id];
        if (batch_state->swapin_pending_requests_.empty() && batch_state->swapout_pending_requests_.empty()) {
          continue;
        }
        schedule_strategies_[i]->SetBatchState(batch_state);
        schedule_strategies_[i]->UpdateSwapPendingRequests();
      }
      ReportTotalState();
    }
  }
}

std::future<ScheduleTaskPtr> BatchScheduler::SubmitSchedulingTask(size_t multi_batch_id) {
  std::promise<ScheduleTaskPtr> promise;
  std::future<ScheduleTaskPtr> future = promise.get_future();
  // async get schedule_output
  ScheTask task;
  task.multi_batch_id = multi_batch_id;
  task.promise = std::move(promise);
  task_queue_.Put(std::move(task));
  return future;
}

void BatchScheduler::SchedulingWorkerLoop() {
  while (!terminating_) {
    ScheTask task;
    task = task_queue_.Get();
    ProcessSchedulingTask(task);
  }
}

void BatchScheduler::ProcessSchedulingTask(ScheTask& task) {
  bool find = false;
  size_t multi_batch_id = task.multi_batch_id;
  while (!find && !terminating_) {
    std::shared_ptr<ScheduleOutputGroup> schedule_output_group = Schedule(multi_batch_id);

    auto schedule_output = std::make_shared<ScheduleOutput>();
    MergeScheduleOutputGroup(schedule_output_group, *schedule_output.get());

    if (schedule_output_group->RunningSize() == 0) {
      multi_batch_controller_->NotifyCurrentBatchThreadNotReady(multi_batch_id);
      if (IsIdle(multi_batch_id) && !terminating_) {
        WaitUntilHaveReqs(multi_batch_id);
      } else {
        KLLM_LOG_DEBUG << "multi_batch_id=" << multi_batch_id << " not idle, sleep 100ms";
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
      continue;
    } else {
      find = true;
      RecordRequestSchedEventsWithStartTime(schedule_output->running_reqs, 0, multi_batch_id, 0, "Schedule",
                                            ProfileTimer::GetCurrentTimeInNs());

      schedule_output->multi_batch_id = multi_batch_id;

      // async build
      std::shared_ptr<std::unordered_map<ModelInstance*, std::unordered_map<InferStage, std::vector<ForwardRequest>>>>
          grouped_reqs = std::make_shared<
              std::unordered_map<ModelInstance*, std::unordered_map<InferStage, std::vector<ForwardRequest>>>>();

      std::shared_ptr<std::vector<SamplingRequest>> origin_sampling_reqs =
          std::make_shared<std::vector<SamplingRequest>>();

      // copy forward_request and sampling_request to avoid async append
      for (auto& [model_inst, stage_vec_reqs] : *grouped_reqs) {
        for (auto& [stage, vec_req] : stage_vec_reqs) {
          for (auto& req : vec_req) {
            DeepCopyForwardRequest(req);
          }
        }
      }
      for (auto& req : *origin_sampling_reqs) {
        DeepCopySamplingRequest(req);
      }

      size_t tokens = 0;
      for (size_t i = 0; i < schedule_output->running_reqs.size(); ++i) {
        tokens += schedule_output->running_reqs[i]->forwarding_tokens.size() -
                  schedule_output->running_reqs[i]->kv_cached_token_num;
      }
      schedule_output->hidden_token_num = tokens;
      task.promise.set_value({schedule_output, {grouped_reqs, origin_sampling_reqs}});
    }
  }
  if (terminating_) {
    task.promise.set_value({nullptr, {nullptr, nullptr}});
  }
}

void BatchScheduler::Start() {
  if (batch_scheduler_config_.enable_async) {
    sched_threads_.resize(batch_scheduler_config_.max_pp_batch_num);
    for (size_t multi_batch_id = 0; multi_batch_id < batch_scheduler_config_.max_pp_batch_num; ++multi_batch_id) {
      sched_threads_.push_back(
          std::unique_ptr<std::thread>(new std::thread(&BatchScheduler::SchedulingWorkerLoop, this)));
    }
  }
}

void BatchScheduler::Stop() {
  terminating_ = true;
  task_queue_.Stop();
  if (batch_scheduler_config_.enable_async) {
    for (auto& thread : sched_threads_) {
      if (thread && thread->joinable()) {
        thread->join();
      }
    }
  }
}

Status BatchScheduler::EnqueueWaitingBufferQueue(std::vector<std::shared_ptr<InferRequest>>& infer_request_group) {
  std::lock_guard<std::mutex> guard(waiting_reqs_mutex_);

  if (waiting_reqs_.size() + infer_request_group.size() > batch_scheduler_config_.max_waiting_queue_len) {
    std::shared_ptr<InferRequest>& infer_request = infer_request_group[0];
    KLLM_LOG_ERROR << "waiting queue is full, req " << infer_request << " failed."
                   << " waiting queue size: " << waiting_reqs_.size()
                   << ", max_waiting_queue_len: " << batch_scheduler_config_.max_waiting_queue_len
                   << ", infer_request_group_size: " << infer_request_group.size();

    auto finish_status = Status(RET_EXCEED_CAPACITY, "waiting queue is full.");
    infer_request->finish_status = finish_status;
    for (auto& req : infer_request_group) {
      req->finished = true;
    }
    infer_request->Notify();
    return finish_status;
  }

  for (const auto& infer_request : infer_request_group) {
    KLLM_LOG_DEBUG << "EnqueueWaitingBufferQueue enqueue waiting buffer queue, req " << infer_request->req_id;
    waiting_reqs_.push_back(infer_request);
  }
  return Status();
}

inline bool BatchScheduler::CheckRequestExceedLength(const std::shared_ptr<InferRequest> req) {
  return req->input_tokens.size() > batch_scheduler_config_.max_token_len ||
         req->logits_custom_length > std::min(req->input_tokens.size(), batch_scheduler_config_.max_batch_size);
}

void BatchScheduler::BalanceWaitingReqs() {
  std::vector<std::pair<size_t, std::shared_ptr<InferRequest>>> waiting_reqs_with_index;
  {
    std::lock_guard<std::mutex> guard(waiting_reqs_mutex_);
    // inputs are waiting_reqs_ and batch_states_
    // output is dp_waiting_reqs_
    if (waiting_reqs_.empty()) {
      KLLM_LOG_SCHEDULER << "waiting_reqs_ is empty";
      return;
    }

    if (waiting_reqs_.size() == 1 && dp_waiting_reqs_.size() == 1) {
      dp_waiting_reqs_[0].insert(dp_waiting_reqs_[0].end(), waiting_reqs_.begin(), waiting_reqs_.end());
      waiting_reqs_.clear();
      KLLM_LOG_SCHEDULER << "waiting_reqs_ size is 1";
      return;
    }

    for (auto& req : waiting_reqs_) {
      int64_t tokens_num = 0;
      if (req->forwarding_tokens.size() > 0) {
        tokens_num = req->forwarding_tokens.size() - req->kv_cached_token_num;
      } else {
        // forwarding_tokens is empty at first time
        tokens_num = req->input_tokens.size() - req->kv_cached_token_num;
      }
      tokens_num = tokens_num > 0 ? tokens_num : 1;
      waiting_reqs_with_index.emplace_back(
          std::make_pair<size_t, std::shared_ptr<InferRequest>>(static_cast<size_t>(tokens_num), std::move(req)));
    }
    waiting_reqs_.clear();
  }

  std::vector<float> workload(dp_num_, 0);
  for (size_t i = 0; i < dp_num_; ++i) {
    auto& dp_waiting_reqs = dp_waiting_reqs_[i];
    for (auto& req : dp_waiting_reqs) {
      int64_t tokens_num = 0;
      if (req->forwarding_tokens.size() > 0) {
        tokens_num = req->forwarding_tokens.size() - req->kv_cached_token_num;
      } else {
        // forwarding_tokens is empty at first time
        tokens_num = req->input_tokens.size() - req->kv_cached_token_num;
      }
      tokens_num = tokens_num > 0 ? tokens_num : 1;
      waiting_reqs_with_index.emplace_back(
          std::make_pair<size_t, std::shared_ptr<InferRequest>>(static_cast<size_t>(tokens_num), std::move(req)));
    }
    dp_waiting_reqs.clear();

    size_t running_size = 0;
    size_t swapped_size = 0;
    size_t waiting_size = 0;
    for (int j = 0; j < pp_batch_num_; j++) {
      auto& batch_state = batch_states_[i][j];
      std::lock_guard<std::mutex> guard(batch_state->queue_mutex);

      // Note(TJ): 最好可以使用每个req的tokens总和
      running_size += batch_state->schedule_output->running_reqs.size();
      swapped_size += batch_state->swapped_queue.size();
      waiting_size += batch_state->waiting_queue.size();
    }
    // 计算负载，根据优先级分配不同权重，数值越低，权重越低
    workload[i] = running_size * 0.7f + waiting_size + swapped_size * 1.6f;
  }

  balance_reqs_algo_->BalanceReqs(workload, waiting_reqs_with_index, dp_waiting_reqs_);
}

void BatchScheduler::BalancePPMultiBatchReqs(size_t multi_batch_id) {
  if (!pp_multibatch_wl_balancer_) return;

  for (size_t i = 0; i < dp_num_; ++i) {
    pp_multibatch_wl_balancer_->BalancePPMultiBatchReqs(multi_batch_id, dp_waiting_reqs_[i], batch_states_[i]);
  }
}

void BatchScheduler::ReportBatchState(std::shared_ptr<BatchState> batch_state) {
  size_t batch_size = batch_state->schedule_output->running_reqs.size();
  REPORT_METRIC("batch_scheduler_batch_size", batch_size);
  REPORT_METRIC("batch_scheduler_waiting_size", batch_state->waiting_queue.size());
  REPORT_METRIC("batch_scheduler_swapped_size", batch_state->swapped_queue.size());

  if (batch_size > 0) {
    size_t token_num = 0;
    const auto current_time = ProfileTimer::GetCurrentTimeInMs();
    for (const auto& req : batch_state->schedule_output->running_reqs) {
      token_num += req->forwarding_tokens.size();
      if (req->kv_cached_token_num == 0) {
        REPORT_METRIC("batch_manager_schedule_ms", current_time - req->timestamp_in_ms);
      }
    }
    REPORT_METRIC("num_tokens_to_schedule", token_num);
  }
}

std::shared_ptr<ScheduleOutputGroup> BatchScheduler::Schedule(size_t multi_batch_id) {
  KLLM_LOG_INFO << "BatchScheduler::Schedule(multi_batch_id) invoked.";

  PROFILE_EVENT_SCOPE(Schedule_, fmt::format("Schedule_{}", multi_batch_id));
  std::lock_guard<std::mutex> guard(schedule_mutex_);

  KLLM_LOG_DEBUG << "Try scheduler multi_batch_id=" << multi_batch_id << ", waiting_reqs_size:" << waiting_reqs_.size();
  Singleton<LayerProgressTracker>::GetInstance()->ResetState();
  // Update running requests before workload balance
  for (size_t i = 0; i < dp_num_; i++) {
    schedule_strategies_[i]->SetBatchState(batch_states_[i][multi_batch_id]);
    schedule_strategies_[i]->UpdateRunningRequests();
  }

  // ADP Balance: Apply balance strategy before normal balance
  if (batch_scheduler_config_.attention_dp_lb_config.enable_balance && dp_num_ > 1) {
    BalanceADPRequests(multi_batch_id);
  } else {
    // Normal balance process when ADP Balance is disabled
    BalanceWaitingReqs();
  }
  BalancePPMultiBatchReqs(multi_batch_id);

  std::vector<std::future<void>> futures;
  for (size_t i = 0; i < dp_num_; i++) {
    futures.push_back(
        threadpool_->Submit([this, i, multi_batch_id] { schedule_strategies_[i]->Schedule(dp_waiting_reqs_[i]); }));
  }

  for (auto& future : futures) {
    future.wait();
  }

  size_t total_running_size = 0;
  size_t total_waiting_size_in_batch_states = 0;
  size_t total_dp_waiting_queue_size = 0;
  for (size_t i = 0; i < dp_num_; i++) {
    auto& batch_state = batch_states_[i][multi_batch_id];
    ReportBatchState(batch_state);
    schedule_output_group_->outputs[i] = batch_state->schedule_output;
    total_running_size += batch_state->schedule_output->running_reqs.size();
    total_waiting_size_in_batch_states += batch_state->waiting_queue.size();
    total_dp_waiting_queue_size += dp_waiting_reqs_[i].size();
  }

  // Add mock req when total_running_size == 0.
  ExpertParallelConfig ep_config;
  Singleton<Environment>::GetInstance()->GetExpertParallelConfig(ep_config);
  KLLM_LOG_DEBUG << "expert_world_size: " << ep_config.expert_world_size
                 << ", total_running_size: " << total_running_size;
  if (ep_config.expert_world_size > 1 && total_running_size == 0) {
    for (size_t i = 0; i < dp_num_; i++) {
      auto& batch_state = batch_states_[i][multi_batch_id];
      if (!batch_state->mock_queue.empty()) {
        auto it = batch_state->mock_queue.begin();
        batch_state->waiting_queue.push_back(*it);
        batch_state->mock_queue.erase(it);
      }
    }
  }
  // TODO(xingjinglu): remove potential mock request when running_size > 1.

  schedule_output_group_->schedule_id++;

  KLLM_LOG_SCHEDULER << "Finish schedule. multi_batch_id=" << multi_batch_id
                     << ", schedule_id=" << schedule_output_group_->schedule_id
                     << ", running_req.size(): " << total_running_size
                     << ", total_waiting_size_in_batch_states=" << total_waiting_size_in_batch_states
                     << ", total_dp_waiting_queue_size=" << total_dp_waiting_queue_size;

  ReportTotalState();
  return schedule_output_group_;
}

void BatchScheduler::ReportTotalState() {
  static time_t last_report_time_ms = ProfileTimer::GetCurrentTimeInMs();
  time_t current_time_ms = ProfileTimer::GetCurrentTimeInMs();
  // Report every 10 seconds.
  constexpr size_t kReportIntervalMs = 10000;
  if ((current_time_ms - last_report_time_ms) < kReportIntervalMs) {
    return;
  }
  last_report_time_ms = current_time_ms;

  size_t total_running_size = 0;
  size_t total_waiting_size = 0;
  size_t total_swapped_size = 0;
  {
    std::lock_guard<std::mutex> guard(waiting_reqs_mutex_);
    total_waiting_size = waiting_reqs_.size();
    for (size_t dp_rank = 0; dp_rank < dp_num_; ++dp_rank) {
      total_waiting_size += dp_waiting_reqs_[dp_rank].size();
      auto& batch_states = batch_states_[dp_rank];
      for (size_t multi_batch_id = 0; multi_batch_id < pp_batch_num_; ++multi_batch_id) {
        auto& batch_state = batch_states[multi_batch_id];
        std::lock_guard<std::mutex> guard(batch_state->queue_mutex);
        total_running_size += batch_state->schedule_output->running_reqs.size();
        total_waiting_size += batch_state->waiting_queue.size();
        total_swapped_size += batch_state->swapped_queue.size();
      }
    }
  }

  size_t total_used_blocks_num = 0;
  size_t total_free_blocks_num = 0;

  for (size_t dp_rank = 0; dp_rank < dp_num_; ++dp_rank) {
    auto& cache_manager = schedule_strategies_[dp_rank]->GetCacheManager();
    total_used_blocks_num += cache_manager->GetUsedBlockNumber();
    total_free_blocks_num += cache_manager->GetUsableBlockNumber();
  }
  size_t total_block_num = total_used_blocks_num + total_free_blocks_num;
  KLLM_LOG_INFO << " running_req_num=" << total_running_size << ", waiting_req_num=" << total_waiting_size
                << ", swapped_req_num=" << total_swapped_size << ", total_block_num=" << total_block_num
                << ", free_block_num=" << total_free_blocks_num
                << ", block_utils=" << (total_used_blocks_num * 100 / total_block_num) << "%";
}

void BatchScheduler::RegisterGrammar(std::shared_ptr<GrammarBackend> grammar_backend) {
  grammar_backend_ = grammar_backend;
  KLLM_LOG_INFO << "Grammar backend registered successfully";
}

void BatchScheduler::ProcessGrammarCompilation(std::shared_ptr<InferRequest> req) {
  if (!grammar_backend_) {
    KLLM_LOG_WARNING << "Grammar backend not available, skipping grammar compilation for request " << req->req_id;
    return;
  }

  try {
    auto compiled_grammar = grammar_backend_->CompileJSONSchema(req->sampling_config.json_schema);

    // Create grammar matcher
    req->grammar_matcher = grammar_backend_->CreateMatcher(compiled_grammar);

    KLLM_LOG_DEBUG << "Grammar compiled successfully for request " << req->req_id;
  } catch (const std::exception& e) {
    KLLM_LOG_WARNING << "Failed to compile grammar for request " << req->req_id << ": " << e.what();
    req->grammar_matcher = nullptr;
  }
}

Status BatchScheduler::CreateMockReq(const RuntimeConfig& runtime_config,
                                     std::vector<std::shared_ptr<InferRequest>>& infer_request_group) {
  // To avoid Mock requests being categorized as SingleTokenForward requests, we calculate the Mock request total
  // length as: Mock total length = MTP token count + SingleToken length + 1 (additional token)
  size_t mock_req_length = (runtime_config.enable_mtp_module ? 1 : 0) + 1 + 1;
  auto mock_req_input = std::make_shared<KsanaPythonInput>();
  alias_python_input_ = mock_req_input;
  std::vector<int> input_tokens(mock_req_length, 0);
  for (int i = 0; i < mock_req_length; ++i) {
    input_tokens[i] = (i + 1) % 100;  // Fill with some dummy tokens.
  }

  mock_req_input->input_tokens = input_tokens;
  // Only do one token prefill.
  mock_req_input->sampling_config.max_new_tokens = 1;
  mock_req_input->sampling_config.ignore_eos = true;
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto mock_req = std::make_shared<Request>(mock_req_input, req_ctx);
  alias_mock_request_ = mock_req;

  mock_req->waiter = std::make_shared<Waiter>(1);
  KLLM_LOG_DEBUG << "mock_req req_id " << mock_req->req_id << ", input_tokens_num " << mock_req->input_tokens.size()
                 << ", output_tokens addr " << mock_req->output_tokens.data();

  // mock_req->output_group.size() == 1.
  for (size_t i = 0; i < mock_req->output_group.size(); i++) {
    std::shared_ptr<InferRequest> infer_req = std::make_shared<InferRequest>(mock_req, i);
    infer_request_group.push_back(infer_req);
    RuntimeConfig runtime_config;
    Singleton<Environment>::GetInstance()->GetRuntimeConfig(runtime_config);
    infer_req->kv_cache_blocks.resize(runtime_config.parallel_basic_config.attn_tensor_parallel_size);
    CacheManagerConfig cache_manager_config;
    Singleton<Environment>::GetInstance()->GetCacheManagerConfig(cache_manager_config);
    infer_req->block_token_num = cache_manager_config.block_token_num;
    infer_req->infer_stage = InferStage::STAGE_CONTEXT;
    infer_req->step = 0;
    infer_req->kv_cached_token_num = 0;
    infer_req->req_id = mock_req->req_id;
    infer_req->is_mock_req = true;
  }

  for (auto& infer_req : infer_request_group) {
    infer_req->SetReqGroup(infer_request_group);
    KLLM_LOG_DEBUG << "InferRequest output_tokens_num " << infer_req->output_tokens.size() << ", Addr " << infer_req
                   << ", output_tokens addr " << infer_req->output_tokens.data();
  }

  return Status();
}

void BatchScheduler::CalculatePrefillWorkload(std::vector<float>& workload) {
  workload.assign(dp_num_, 0);
  for (size_t i = 0; i < dp_num_; ++i) {
    float prefill_workload = 0;
    // Calculate PrefillWorkload: sum of (forwarding_tokens - kv_cached_token_num) for running requests
    for (int j = 0; j < pp_batch_num_; j++) {
      auto& batch_state = batch_states_[i][j];
      std::lock_guard<std::mutex> guard(batch_state->queue_mutex);
      for (const auto& req : batch_state->schedule_output->running_reqs) {
        int64_t tokens_num = 0;
        if (req->forwarding_tokens.size() > 0) {
          tokens_num = req->forwarding_tokens.size() - req->kv_cached_token_num;
        } else {
          tokens_num = req->input_tokens.size() - req->kv_cached_token_num;
        }
        prefill_workload += static_cast<float>(tokens_num > 0 ? tokens_num : 1);
      }
    }
    workload[i] = prefill_workload;
  }
}

void BatchScheduler::DistributeRequestsByToken(
    const std::vector<std::pair<size_t, std::shared_ptr<InferRequest>>>& requests_with_tokens) {
  // Calculate current workload for each DP rank
  std::vector<float> workload;
  CalculatePrefillWorkload(workload);

  // Sort requests by token count in descending order (largest first)
  // This is a key optimization: assign heavy requests first for better global balance
  auto sorted_requests = requests_with_tokens;
  std::sort(sorted_requests.begin(), sorted_requests.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });

  // Use minimum makespan algorithm (minimize maximum workload)
  // This is better than simple greedy as it considers global optimization
  for (const auto& [tokens_num, req] : sorted_requests) {
    // Find the rank that would result in minimum maximum workload after assignment
    size_t best_rank = 0;
    float min_max_workload = workload[0] + static_cast<float>(tokens_num);

    for (size_t i = 1; i < dp_num_; ++i) {
      float potential_workload = workload[i] + static_cast<float>(tokens_num);
      if (potential_workload < min_max_workload) {
        min_max_workload = potential_workload;
        best_rank = i;
      }
    }

    // Assign request to the best rank
    dp_waiting_reqs_[best_rank].push_back(req);

    // Update workload for the selected rank
    workload[best_rank] += static_cast<float>(tokens_num);
  }

  // Calculate and log final load balance metrics for debugging
  float max_workload = *std::max_element(workload.begin(), workload.end());
  float min_workload = *std::min_element(workload.begin(), workload.end());
  float avg_workload = std::accumulate(workload.begin(), workload.end(), 0.0f) / dp_num_;
  float load_imbalance = max_workload > 0 ? (max_workload - min_workload) / max_workload : 0.0f;

  KLLM_LOG_DEBUG << "ADP DistributeRequestsByToken: assigned " << sorted_requests.size()
                 << " requests, load_imbalance=" << load_imbalance << ", max_workload=" << max_workload
                 << ", min_workload=" << min_workload << ", avg_workload=" << avg_workload;
}

bool BatchScheduler::IsADPBalanceTimeout() {
  // Check time-based timeout first
  if (adp_balance_waiting_iters_ > 0) {
    auto current_time = std::chrono::steady_clock::now();
    auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(current_time - adp_balance_start_time_).count();
    if (elapsed_ms >= static_cast<int64_t>(GetCurrentPrefillAccumulationMaxTimeMs())) {
      return true;
    }
  }

  // Check iteration-based timeout
  return adp_balance_waiting_iters_ >= GetCurrentPrefillAccumulationMaxSteps();
}

void BatchScheduler::UpdateQPS(size_t request_count) {
  request_count_window_ += request_count;  // 累加实际的请求数量

  auto now = std::chrono::steady_clock::now();
  auto elapsed = std::chrono::duration_cast<std::chrono::duration<double>>(now - last_qps_update_time_).count();

  // 每隔QPS_UPDATE_INTERVAL_SECONDS秒更新一次QPS
  if (elapsed >= static_cast<double>(QPS_UPDATE_INTERVAL_SECONDS)) {
    current_qps_ = request_count_window_ / elapsed;

    KLLM_LOG_DEBUG << "Updated QPS: " << current_qps_ << " req/s (based on " << request_count_window_ << " requests in "
                   << elapsed << "s)";

    last_qps_update_time_ = now;
    request_count_window_ = 0;
  }
}

size_t BatchScheduler::GetCurrentPrefillAccumulationMaxSteps() {
  double min_qps_for_waiting = batch_scheduler_config_.attention_dp_lb_config.min_qps_for_waiting;
  // QPS大于阈值时不做累积，否则使用配置值（阈值<0表示所有QPS都使用）
  return (min_qps_for_waiting >= 0 && current_qps_ > min_qps_for_waiting)
             ? 0
             : batch_scheduler_config_.attention_dp_lb_config.max_waiting_steps;
}

size_t BatchScheduler::GetCurrentPrefillAccumulationMaxTimeMs() {
  double min_qps_for_waiting = batch_scheduler_config_.attention_dp_lb_config.min_qps_for_waiting;
  // QPS大于阈值时不做累积，否则使用配置值（阈值<0表示所有QPS都使用）
  return (min_qps_for_waiting >= 0 && current_qps_ > min_qps_for_waiting)
             ? 0
             : batch_scheduler_config_.attention_dp_lb_config.max_waiting_time_in_ms;
}

void BatchScheduler::BalanceADPRequests(size_t multi_batch_id) {
  // Step 1: Collect all waiting requests (similar to BalanceWaitingReqs)
  std::vector<std::pair<size_t, std::shared_ptr<InferRequest>>> waiting_reqs_with_index;
  {
    std::lock_guard<std::mutex> guard(waiting_reqs_mutex_);

    // Collect from waiting_reqs_
    for (auto& req : waiting_reqs_) {
      int64_t tokens_num = 0;
      if (req->forwarding_tokens.size() > 0) {
        tokens_num = req->forwarding_tokens.size() - req->kv_cached_token_num;
      } else {
        tokens_num = req->input_tokens.size() - req->kv_cached_token_num;
      }
      tokens_num = tokens_num > 0 ? tokens_num : 1;
      waiting_reqs_with_index.emplace_back(
          std::make_pair<size_t, std::shared_ptr<InferRequest>>(static_cast<size_t>(tokens_num), std::move(req)));
    }
    waiting_reqs_.clear();
  }

  // Collect from dp_waiting_reqs_ and batch_states waiting queues
  for (size_t i = 0; i < dp_num_; ++i) {
    // From dp_waiting_reqs_
    for (auto& req : dp_waiting_reqs_[i]) {
      int64_t tokens_num = 0;
      if (req->forwarding_tokens.size() > 0) {
        tokens_num = req->forwarding_tokens.size() - req->kv_cached_token_num;
      } else {
        tokens_num = req->input_tokens.size() - req->kv_cached_token_num;
      }
      tokens_num = tokens_num > 0 ? tokens_num : 1;
      waiting_reqs_with_index.emplace_back(
          std::make_pair<size_t, std::shared_ptr<InferRequest>>(static_cast<size_t>(tokens_num), std::move(req)));
    }
    dp_waiting_reqs_[i].clear();

    // From batch_states waiting queues for the specific multi_batch_id
    auto& batch_state = batch_states_[i][multi_batch_id];
    std::lock_guard<std::mutex> guard(batch_state->queue_mutex);
    for (auto& req : batch_state->waiting_queue) {
      int64_t tokens_num = req->input_tokens.size() - req->kv_cached_token_num;
      tokens_num = tokens_num > 0 ? tokens_num : 1;
      waiting_reqs_with_index.emplace_back(
          std::make_pair<size_t, std::shared_ptr<InferRequest>>(static_cast<size_t>(tokens_num), std::move(req)));
    }
    batch_state->waiting_queue.clear();
  }

  // Step 2: All waiting requests are prefill requests
  // Check balance conditions:
  // 1. waiting_reqs_with_index.size() >= dp_num_ (enough requests for all ranks)
  // 2. Not all ranks have generation requests
  bool all_ranks_have_ctx_requests = waiting_reqs_with_index.size() >= dp_num_;
  bool all_ranks_have_gen_requests = true;

  // Check if all ranks have generation requests
  for (size_t i = 0; i < dp_num_; i++) {
    auto& batch_state = batch_states_[i][multi_batch_id];
    if (batch_state->schedule_output->running_reqs.size() == 0) {
      all_ranks_have_gen_requests = false;
      break;
    }
  }

  // Step 3: Check timeout condition
  bool timeout_reached = IsADPBalanceTimeout();

  // Step 4: Decide whether to proceed with prefill
  bool should_proceed_prefill = all_ranks_have_ctx_requests || !all_ranks_have_gen_requests || timeout_reached;
  // Step 5: Apply decision and distribute requests
  if (should_proceed_prefill) {
    // Proceed with prefill: distribute requests based on current workload
    DistributeRequestsByToken(waiting_reqs_with_index);

    adp_balance_waiting_iters_ = 0;
    adp_balance_context_batches_ = 0;

    if (timeout_reached) {
      KLLM_LOG_DEBUG << "ADP Balance: Proceeding with prefill due to timeout - waiting_iters="
                     << adp_balance_waiting_iters_ << ", waiting_reqs_count=" << waiting_reqs_with_index.size();
    } else {
      KLLM_LOG_DEBUG << "ADP Balance: Proceeding with prefill - waiting_reqs_count=" << waiting_reqs_with_index.size()
                     << ", dp_num=" << dp_num_ << ", all_ranks_have_gen=" << all_ranks_have_gen_requests;
    }
  } else {
    // Don't proceed with prefill: save all waiting requests back for next iteration
    {
      std::lock_guard<std::mutex> guard(waiting_reqs_mutex_);
      for (auto& [tokens_num, req] : waiting_reqs_with_index) {
        waiting_reqs_.push_back(req);
      }
    }

    // Initialize start time for first wait iteration
    if (adp_balance_waiting_iters_ == 0) {
      adp_balance_start_time_ = std::chrono::steady_clock::now();
    }
    adp_balance_waiting_iters_++;
  }
}

}  // namespace ksana_llm
