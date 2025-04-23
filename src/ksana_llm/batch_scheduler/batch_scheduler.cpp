/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/batch_scheduler/batch_scheduler.h"

#include <algorithm>
#include <future>
#include <memory>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#include "ksana_llm/profiler/reporter.h"
#include "ksana_llm/profiler/trace_event_recorder.h"
#include "ksana_llm/runtime/infer_request.h"
#include "ksana_llm/runtime/layer_progress_tracker.h"
#include "ksana_llm/utils/channel.h"
#include "ksana_llm/utils/context.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/memory_utils.h"
#include "ksana_llm/utils/ret_code.h"
#include "ksana_llm/utils/singleton.h"
#include "ksana_llm/utils/status.h"
#include "ksana_llm/utils/string_utils.h"
#include "ksana_llm/utils/tokenizer.h"

namespace ksana_llm {

BatchScheduler::BatchScheduler(const BatchSchedulerConfig& batch_scheduler_config, int dp_num, int tp_num)
    : batch_scheduler_config_(batch_scheduler_config) {
  // Config validation.
  KLLM_CHECK_WITH_INFO(batch_scheduler_config_.max_step_tokens >= batch_scheduler_config_.max_token_len,
                       FormatStr("The max_step_tokens must larger or equal than max_token_len, %d vs %d.",
                                 batch_scheduler_config_.max_step_tokens, batch_scheduler_config_.max_token_len));

  // max_waiting_queue_len is for each strategy
  waiting_reqs_.reserve(batch_scheduler_config_.max_waiting_queue_len * dp_num);
  dp_waiting_reqs_.resize(dp_num);

  schedule_output_group_ = std::make_shared<ScheduleOutputGroup>(dp_num);

  balance_reqs_algo_ = std::make_unique<BalanceReqsAlgo>();
  threadpool_ = std::make_unique<ThreadPool>(dp_num);
  threadpool_->Start();
  for (int i = 0; i < dp_num; i++) {
    auto batch_state = std::make_shared<BatchState>(batch_scheduler_config_);
    auto strategy = ScheduleStrategyFactory::CreateScheduleStrategy(batch_scheduler_config_, tp_num, batch_state);
    batch_states_.push_back(batch_state);
    schedule_strategies_.push_back(strategy);

    dp_waiting_reqs_[i].reserve(batch_scheduler_config_.max_waiting_queue_len);
  }
}

BatchScheduler::~BatchScheduler() {
  threadpool_->Stop();
}

void BatchScheduler::SetCacheManager(std::shared_ptr<CacheManagerInterface> cache_manager, int dp_idx) {
  KLLM_CHECK_WITH_INFO(
      dp_idx < schedule_strategies_.size(),
      FormatStr("dp_idx %d is out of range, schedule_strategies_size %d.", dp_idx, schedule_strategies_.size()));
  cache_manager_ = cache_manager;
  schedule_strategies_.at(dp_idx)->SetCacheManager(cache_manager_);
}

void BatchScheduler::SetTokenizer(std::shared_ptr<Tokenizer> tokenizer) {
  for (auto& strategy : schedule_strategies_) {
    strategy->SetTokenizer(tokenizer);
  }
}

std::shared_ptr<CacheManagerInterface>& BatchScheduler::GetCacheManager(int dp_idx) {
  KLLM_CHECK_WITH_INFO(
      dp_idx < schedule_strategies_.size(),
      FormatStr("dp_idx %d is out of range, schedule_strategies_size %d.", dp_idx, schedule_strategies_.size()));
  return schedule_strategies_.at(dp_idx)->GetCacheManager();
}

Status BatchScheduler::AddInferRequest(std::vector<std::shared_ptr<InferRequest>>& infer_request_group) {
  std::shared_ptr<InferRequest>& infer_request = infer_request_group[0];
  KLLM_LOG_DEBUG << "batch scheduler add infer req " << infer_request->req_id << ", max_new_tokens "
                 << infer_request->sampling_config.max_new_tokens;

  if (CheckRequestExceedLength(infer_request)) {
    KLLM_LOG_DEBUG << "input len or logits_custom_length is too long, req " << infer_request->req_id << " failed.";

    auto finish_status = Status(RET_INPUT_LENGTH_EXCEEDED, "input length or logits_custom_length exceeds the limit.");
    infer_request->finish_status = finish_status;
    for (auto& infer_request : infer_request_group) {
      infer_request->finished = true;

      RECORD_TRACE_EVENT_TAG("Input2Long", TraceEventType::DropReq, std::to_string(infer_request->req_id),
                             TRACE_THREAD_NAME_PREFILL_DECODE);
    }
    infer_request->Notify();
    return finish_status;
  }

  return EnqueueWaitingBufferQueue(infer_request_group);
}

bool BatchScheduler::IsIdle() {
  bool waiting_buffer_emtpy = false;
  {
    std::lock_guard<std::mutex> guard(waiting_reqs_mutex_);
    waiting_buffer_emtpy = waiting_reqs_.empty();
  }

  bool batch_state_queue_empty = true;
  for (auto& batch_state : batch_states_) {
    std::lock_guard<std::mutex> guard(batch_state->queue_mutex);
    batch_state_queue_empty =
        batch_state_queue_empty && batch_state->swapped_queue.empty() && batch_state->waiting_queue.empty();
  }

  return (waiting_buffer_emtpy && batch_state_queue_empty);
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
      RECORD_TRACE_EVENT_TAG("WaitingQFull", TraceEventType::DropReq, req->ToString(),
                             TRACE_THREAD_NAME_PREFILL_DECODE);
    }
    infer_request->Notify();
    return finish_status;
  }

  for (const auto& infer_request : infer_request_group) {
    infer_request->cache_manager = cache_manager_;
    waiting_reqs_.push_back(infer_request);
  }
  return Status();
}

inline bool BatchScheduler::CheckRequestExceedLength(const std::shared_ptr<InferRequest> req) {
  return req->input_tokens.size() > batch_scheduler_config_.max_token_len ||
         req->logits_custom_length > std::min(req->input_tokens.size(), batch_scheduler_config_.max_batch_size);
}

void BatchScheduler::BalanceWaitingReqs() {
  // inputs are waiting_reqs_ and batch_states_
  // output is dp_waiting_reqs_
  if (waiting_reqs_.empty()) {
    return;
  }

  if (dp_waiting_reqs_.size() == 1) {
    KLLM_CHECK_WITH_INFO(dp_waiting_reqs_.at(0).empty(),
                         "waiting_reqs should have been merged to batch_state->waiting_queue");
    std::lock_guard<std::mutex> guard(waiting_reqs_mutex_);
    dp_waiting_reqs_[0].insert(dp_waiting_reqs_[0].end(), waiting_reqs_.begin(), waiting_reqs_.end());
    waiting_reqs_.clear();
    return;
  }

  std::vector<float> workload(batch_states_.size(), 0);
  for (size_t i = 0; i < batch_states_.size(); ++i) {
    auto& batch_state = batch_states_[i];
    auto& waiting_reqs = dp_waiting_reqs_[i];

    size_t running_size = 0;
    size_t swapped_size = 0;
    size_t waiting_size = 0;
    {
      std::lock_guard<std::mutex> guard(batch_state->queue_mutex);
      KLLM_CHECK_WITH_INFO(waiting_reqs.empty(), "waiting_reqs should have been merged to batch_state->waiting_queue");

      running_size = batch_state->schedule_output->running_reqs.size();
      swapped_size = batch_state->swapped_queue.size();
      waiting_size = batch_state->waiting_queue.size();
    }
    // 计算负载，根据优先级分配不同权重，数值越低，权重越低
    workload[i] = running_size * 0.7f + waiting_size + swapped_size * 1.6f;
  }

  std::vector<std::pair<size_t, std::shared_ptr<InferRequest>>> waiting_reqs_with_index;
  {
    std::lock_guard<std::mutex> guard(waiting_reqs_mutex_);
    for (auto& req : waiting_reqs_) {
      int64_t tokens_num = req->forwarding_tokens.size() - req->kv_cached_token_num;
      tokens_num = tokens_num > 0 ? tokens_num : 1;
      waiting_reqs_with_index.emplace_back(
          std::make_pair<size_t, std::shared_ptr<InferRequest>>(static_cast<size_t>(tokens_num), std::move(req)));
    }
    waiting_reqs_.clear();
  }

  balance_reqs_algo_->BalanceReqs(workload, waiting_reqs_with_index, dp_waiting_reqs_);
}

void BatchScheduler::ReportBatchState(std::shared_ptr<BatchState> batch_state) {
  size_t batch_size = batch_state->schedule_output->running_reqs.size();
  REPORT_METRIC(batch_scheduler_batch_size, batch_size);
  REPORT_METRIC(batch_scheduler_waiting_size, batch_state->waiting_queue.size());
  REPORT_METRIC(batch_scheduler_swapped_size, batch_state->swapped_queue.size());

  if (batch_size > 0) {
    size_t token_num = 0;
    const auto current_time = ProfileTimer::GetCurrentTimeInMs();
    for (const auto& req : batch_state->schedule_output->running_reqs) {
      token_num += req->forwarding_tokens.size();
      if (req->kv_cached_token_num == 0) {
        REPORT_METRIC(batch_manager_schedule_ms, current_time - req->timestamp_in_ms);
      }
      REPORT_METRIC(req_total_cost_in_queue_ms, current_time - req->timestamp_in_ms);
    }
    REPORT_METRIC(token_num_in_batch, token_num);

    // token_fill_ratio represents token number per block compared to BlockTokenNum
    // It is always less than 1. If kv caches are shared, it may be greater than 1.
    if (cache_manager_->GetBlockAllocatorGroup()->GetDeviceBlockAllocator()->GetUsedBlockNumber() > 0) {
      REPORT_METRIC(token_fill_ratio,
                    token_num * 1.0 /
                        (cache_manager_->GetBlockAllocatorGroup()->GetDeviceBlockAllocator()->GetUsedBlockNumber() *
                         Singleton<Environment>::GetInstance()->GetBlockTokenNum()));
    }
  }
  REPORT_METRIC(block_num_free,
                cache_manager_->GetBlockAllocatorGroup()->GetDeviceBlockAllocator()->GetFreeBlockNumber());
  REPORT_METRIC(block_num_used,
                cache_manager_->GetBlockAllocatorGroup()->GetDeviceBlockAllocator()->GetUsedBlockNumber());
}

std::shared_ptr<ScheduleOutputGroup> BatchScheduler::Schedule() {
  KLLM_LOG_DEBUG << "Try scheduler waiting_reqs_size:" << waiting_reqs_.size();
  Singleton<LayerProgressTracker>::GetInstance()->ResetState();

  BalanceWaitingReqs();

  std::vector<std::future<void>> futures;
  for (size_t i = 0; i < schedule_strategies_.size(); i++) {
    futures.push_back(threadpool_->Submit([this, i] {
      schedule_strategies_.at(i)->Schedule(dp_waiting_reqs_.at(i));
    }));
  }

  for (auto& future : futures) {
    future.wait();
  }

  size_t total_running_size = 0;
  for (size_t i = 0; i < batch_states_.size(); i++) {
    ReportBatchState(batch_states_.at(i));
    schedule_output_group_->outputs[i] = batch_states_.at(i)->schedule_output;
    total_running_size += batch_states_.at(i)->schedule_output->running_reqs.size();
  }
  schedule_output_group_->schedule_id++;

  KLLM_LOG_DEBUG << "batch scheduler " << schedule_output_group_->schedule_id << " result: " << total_running_size;
  return schedule_output_group_;
}

}  // namespace ksana_llm
