/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <chrono>
#include <cstring>
#include <memory>
#include <thread>

#include "ksana_llm/batch_manager/batch_manager.h"
#include "ksana_llm/data_hub/data_hub.h"
#include "ksana_llm/profiler/reporter.h"
#include "ksana_llm/profiler/trace_event_recorder.h"
#include "ksana_llm/runtime/infer_request.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/memory_utils.h"
#include "ksana_llm/utils/request.h"
#include "ksana_llm/utils/string_utils.h"
#include "ksana_llm/utils/tensor.h"
#include "ksana_llm/utils/waiter.h"

namespace ksana_llm {

BatchManager::BatchManager(std::shared_ptr<Context> context, size_t max_pp_batch_num) {
  context_ = context;
  queue_waiter_ = std::make_shared<Waiter>(1);

  // Check that max_pp_batch_num is not zero
  if (max_pp_batch_num == 0) {
    KLLM_LOG_WARNING << "max_pp_batch_num cannot be 0, setting to default value of 1";
    max_pp_batch_num_ = 1;
  } else {
    max_pp_batch_num_ = max_pp_batch_num;
  }
}

Status BatchManager::RegisterModelInstance(const std::shared_ptr<ModelInstance> &model_instance) {
  KLLM_LOG_DEBUG << "register model instance " << model_instance->name << " : " << model_instance.get();
  model_instances_[model_instance->name] = model_instance;
  return Status();
}

void BatchManager::SetBatchScheduler(std::shared_ptr<BatchSchedulerInterface> batch_scheduler) {
  batch_scheduler_ = batch_scheduler;
}

void BatchManager::SetLlmRuntime(std::shared_ptr<LlmRuntime> llm_runtime) { llm_runtime_ = llm_runtime; }

Status BatchManager::Enqueue(std::shared_ptr<Request> &req) {
  KLLM_LOG_DEBUG << "batch manager enqueue req id " << req->req_id;

  Status enqueue_status = Status(RetCode::RET_SUCCESS);

  if (model_instances_.find(req->model_name) == model_instances_.end()) {
    KLLM_LOG_ERROR << "req->model_name=" << req->model_name << " not found!";
    req->finish_status = Status(RET_INVALID_ARGUMENT, fmt::format("Model {} not found.", req->model_name));
    req->waiter->Notify();
    return req->finish_status;
  }
  const std::shared_ptr<ModelInstance> &model_instance = model_instances_[req->model_name];

  // Update `stop_token_ids` based on the config of the requested model.
  std::vector<int> &stop_token_ids = req->sampling_config.stop_token_ids;
  if (req->sampling_config.ignore_eos) {  // Ignore any end ids.
    stop_token_ids.clear();
  } else {  // Supplement the end ids in model config or generation config.
    for (int end_id : model_instance->GetModelConfig().end_ids) {
      if (std::find(stop_token_ids.begin(), stop_token_ids.end(), end_id) == stop_token_ids.end()) {
        stop_token_ids.push_back(end_id);
      }
    }
  }

  std::vector<std::shared_ptr<InferRequest>> infer_request_group;
  for (size_t i = 0; i < req->output_group.size(); i++) {
    std::shared_ptr<InferRequest> infer_req = std::make_shared<InferRequest>(req, i);
    infer_request_group.push_back(infer_req);
    infer_req->kv_cache_blocks.resize(context_->GetTensorParallelSize());
    infer_req->block_token_num = Singleton<Environment>::GetInstance()->GetBlockTokenNum();
    infer_req->model_instance = model_instance;
    infer_req->infer_stage = InferStage::STAGE_CONTEXT;
    infer_req->step = 0;
    infer_req->kv_cached_token_num = 0;
  }

  for (auto &infer_req : infer_request_group) {
    infer_req->SetReqGroup(infer_request_group);

    RECORD_TRACE_EVENT_TAG("SchedBegin", TraceEventType::SchedBegin, std::to_string(infer_req->req_id),
                           TRACE_THREAD_NAME_PREFILL_DECODE);
  }

  enqueue_status = batch_scheduler_->AddInferRequest(infer_request_group);
  if (enqueue_status.OK()) {
    KLLM_LOG_DEBUG << "batch scheduler: added req id " << req->req_id << " and "
                   << infer_request_group[0]->input_tokens.size() << " input tokens";
  } else {
    KLLM_LOG_ERROR << "batch scheduler: add req id " << req->req_id << " and "
                   << infer_request_group[0]->input_tokens.size()
                   << " input tokens failed, message: " << enqueue_status.ToString();
    if (req->sampling_config.num_beams > 1) {
      for (auto &infer_req : infer_request_group) {
        infer_req->ClearReqGroup();
      }
    }
  }

  // Notify the scheduler only after the current batch of requests has been enqueued.
  // TODO(yfjin): Requests in the same batch need to share status. if any request fails,
  // all requests should stop and return the error status. Currently, only requests with
  // errors will be returned, while other requests will continue the inference, although
  // their results wiil be ignored in LocalEndpoint::HandleForward.
  if (req->last_in_batch) {
    queue_waiter_->Notify();
  }
  return enqueue_status;
}

Status BatchManager::WaitAllDone() { return Status(); }

Status BatchManager::MainProcess(size_t pp_batch_idx) {
  // Get block related information from device 0.
  // All devices have the same number of blocks.
  SetDevice(0);
  static time_t last_end_time_ms = ProfileTimer::GetCurrentTimeInMs();
  while (!terminated_) {
    std::shared_ptr<ScheduleOutputGroup> schedule_output_group = batch_scheduler_->Schedule(pp_batch_idx);
    ScheduleOutput schedule_output = MergeScheduleOutputGroup(schedule_output_group);
    if (schedule_output_group->RunningSize() == 0) {
      if (batch_scheduler_->IsIdle() && !terminated_) {
        queue_waiter_->Wait();
        queue_waiter_->Reset(1);
      } else {
        KLLM_LOG_DEBUG << "pp_batch_idx=" << pp_batch_idx << " not idle, sleep 100ms";
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
      continue;
    }
    size_t forwarding_token_num = 0, total_seq_len = 0;
    for (auto &req : schedule_output.running_reqs) {
      forwarding_token_num += req->forwarding_tokens.size() - req->kv_cached_token_num;
      total_seq_len += req->forwarding_tokens.size();
    }

    schedule_output.schedule_id = pp_batch_idx;
    time_t start_time_ms = ProfileTimer::GetCurrentTimeInMs();

    // Send schedule result to all workers if in distributed mode and init hidden unit buffer.
    if (!context_->IsStandalone()) {
      KLLM_LOG_DEBUG << "Broadcast schedule output schedule_id=" << schedule_output.schedule_id << " to all workers.";
      BroadcastScheduleOutput(&schedule_output);
      InitHiddenUnits(schedule_output.schedule_id);
    }

    Status status = llm_runtime_->Step(&schedule_output, false);
    if (!status.OK()) {
      KLLM_LOG_ERROR << status.ToString();
    }

    time_t middle_time_ms = ProfileTimer::GetCurrentTimeInMs();

    // Wait until last worker done.
    if (!context_->IsStandalone()) {
      SendHiddenUnits(schedule_output.schedule_id);

      // lm head & sampling
      ResetReceiveWaiter();
      status = llm_runtime_->Step(&schedule_output, true);
      if (!status.OK()) {
        KLLM_LOG_ERROR << status.ToString();
      }
      // free again.
      FreeHiddenUnits(schedule_output.schedule_id);
    }

    time_t end_time_ms = ProfileTimer::GetCurrentTimeInMs();
    int global_token_throughput =
        (end_time_ms - last_end_time_ms) > 0 ? forwarding_token_num * 1000 / (end_time_ms - last_end_time_ms) : -1;
    int local_token_throuphput = forwarding_token_num * 1000 / (end_time_ms - start_time_ms);
    KLLM_LOG_DEBUG << "pp_batch_idx=" << pp_batch_idx << ", running_reqs.size=" << schedule_output.running_reqs.size()
                   << ", forwarding_token_num=" << forwarding_token_num << ", total_seq_len=" << total_seq_len
                   << ", 1st step " << (middle_time_ms - start_time_ms) << "ms, 2nd step "
                   << (end_time_ms - middle_time_ms) << "ms, total " << (end_time_ms - start_time_ms)
                   << "ms, local token throughput(tokens/s): " << local_token_throuphput
                   << ", global token throughput(tokens/s): " << global_token_throughput;
    last_end_time_ms = end_time_ms;
  }

  return Status();
}

Status BatchManager::WorkerProcess() {
  SetDevice(0);
  while (!terminated_) {
    KLLM_LOG_DEBUG << "Wait schedule_output from upstream node.";
    ScheduleOutput *schedule_output = GetScheduleOutputPool()->GetFromRecvQueue();
    if (!schedule_output) {
      break;
    }
    InitHiddenUnits(schedule_output->schedule_id);

    time_t start_time_ms = ProfileTimer::GetCurrentTimeInMs();
    ResetReceiveWaiter();
    Status status = llm_runtime_->Step(schedule_output, false);
    if (!status.OK()) {
      KLLM_LOG_ERROR << status.ToString();
    }
    time_t end_time_ms = ProfileTimer::GetCurrentTimeInMs();
    KLLM_LOG_DEBUG << "schedule_id=" << schedule_output->schedule_id
                   << ", runningSize=" << schedule_output->running_reqs.size() << ", step cost "
                   << (end_time_ms - start_time_ms) << "ms";

    // Send hidden units to downstream node.
    SendHiddenUnits(schedule_output->schedule_id);

    // Free schedule output and hidden_unit..
    KLLM_LOG_DEBUG << "Free schedule output and hidden_unit.";
    GetScheduleOutputPool()->FreeScheduleOutput(schedule_output);

    // Free hidden units.
    FreeHiddenUnits(schedule_output->schedule_id);
  }

  return Status();
}

Status BatchManager::Start() {
  // Start main threads for standalone or master node of distributed mode.
  if (context_->IsChief()) {
    main_threads_.reserve(max_pp_batch_num_);
    for (size_t pp_batch_idx = 0; pp_batch_idx < max_pp_batch_num_; ++pp_batch_idx) {
      main_threads_.push_back(
          std::unique_ptr<std::thread>(new std::thread(&BatchManager::MainProcess, this, pp_batch_idx)));
    }
  } else {
    // Start worker thread only if in distributed mode, for worker node only.
    worker_thread_ = std::unique_ptr<std::thread>(new std::thread(&BatchManager::WorkerProcess, this));
  }

  return Status();
}

Status BatchManager::Stop() {
  KLLM_LOG_INFO << "Stop batch manager.";

  terminated_ = true;

  // Break process loop.
  queue_waiter_->Stop();

  // stop data hub pool, will unlock the blocking Get().
  KLLM_LOG_INFO << "Stop data hub pool.";
  GetScheduleOutputPool()->Stop();
  if (!context_->IsStandalone()) {
    GetHiddenUnitBufferPool()->Stop();
  }

  KLLM_LOG_INFO << "Stop work thread.";
  if (context_->IsChief()) {
    for (auto &thread : main_threads_) {
      if (thread && thread->joinable()) {
        thread->join();
      }
    }
    main_threads_.clear();
  } else {
    if (worker_thread_ && worker_thread_->joinable()) {
      worker_thread_->join();
    }
  }

  // Clear model intances.
  model_instances_.clear();

  KLLM_LOG_INFO << "batch manager stopped.";
  return Status();
}

ScheduleOutput BatchManager::MergeScheduleOutputGroup(std::shared_ptr<ScheduleOutputGroup> &schedule_output_group) {
  ScheduleOutput merged_schedule_output;
  if (schedule_output_group->outputs.size() == 1) {
    merged_schedule_output = *(schedule_output_group->outputs.at(0));
    merged_schedule_output.schedule_id = schedule_output_group->schedule_id;
  } else {
    // NOTE(karlluo): merge all schedule group outputs into one schedule output instance
    merged_schedule_output.schedule_id = schedule_output_group->schedule_id;

    // NOTE(karlluo): calculate reserve vector space
    size_t finish_req_ids_reserve_size = 0;
    size_t merged_swapout_req_ids_reserve_size = 0;
    size_t merged_swapin_req_ids_reserve_size = 0;
    size_t swapout_req_block_ids_reserve_size = 0;
    size_t swapin_req_block_ids_reserve_size = 0;
    size_t running_reqs_reserve_size = 0;
    size_t worker_running_reqs_reserve_size = 0;
    for (size_t attn_dp_idx = 0; attn_dp_idx < schedule_output_group->outputs.size(); ++attn_dp_idx) {
      ScheduleOutput *schedule_output = schedule_output_group->outputs.at(attn_dp_idx);
      if (schedule_output == nullptr) {
        continue;
      }
      finish_req_ids_reserve_size += schedule_output->finish_req_ids.size();
      merged_swapout_req_ids_reserve_size += schedule_output->merged_swapout_req_ids.size();
      merged_swapin_req_ids_reserve_size += schedule_output->merged_swapin_req_ids.size();
      swapout_req_block_ids_reserve_size += schedule_output->swapout_req_block_ids.size();
      swapin_req_block_ids_reserve_size += schedule_output->swapin_req_block_ids.size();
      running_reqs_reserve_size += schedule_output->running_reqs.size();
      worker_running_reqs_reserve_size += schedule_output->worker_running_reqs.size();
    }

    merged_schedule_output.finish_req_ids.reserve(finish_req_ids_reserve_size);
    merged_schedule_output.merged_swapout_req_ids.reserve(merged_swapout_req_ids_reserve_size);
    merged_schedule_output.merged_swapin_req_ids.reserve(merged_swapin_req_ids_reserve_size);
    merged_schedule_output.swapout_req_block_ids.reserve(swapout_req_block_ids_reserve_size);
    merged_schedule_output.swapin_req_block_ids.reserve(swapin_req_block_ids_reserve_size);
    merged_schedule_output.running_reqs.reserve(running_reqs_reserve_size);
    merged_schedule_output.worker_running_reqs.reserve(worker_running_reqs_reserve_size);

    for (size_t attn_dp_idx = 0; attn_dp_idx < schedule_output_group->outputs.size(); ++attn_dp_idx) {
      ScheduleOutput *schedule_output = schedule_output_group->outputs.at(attn_dp_idx);
      if (schedule_output == nullptr) {
        continue;
      }

      for (auto req = schedule_output->running_reqs.begin(); req != schedule_output->running_reqs.end(); ++req) {
        (*req)->attn_dp_group_id = attn_dp_idx;
      }
      for (auto req = schedule_output->worker_running_reqs.begin(); req != schedule_output->worker_running_reqs.end();
           ++req) {
        (*req)->attn_dp_group_id = attn_dp_idx;
      }

      merged_schedule_output.finish_req_ids.insert(merged_schedule_output.finish_req_ids.end(),
                                                   schedule_output->finish_req_ids.begin(),
                                                   schedule_output->finish_req_ids.end());
      merged_schedule_output.merged_swapout_req_ids.insert(merged_schedule_output.merged_swapout_req_ids.end(),
                                                           schedule_output->merged_swapout_req_ids.begin(),
                                                           schedule_output->merged_swapout_req_ids.end());
      merged_schedule_output.merged_swapin_req_ids.insert(merged_schedule_output.merged_swapin_req_ids.end(),
                                                          schedule_output->merged_swapin_req_ids.begin(),
                                                          schedule_output->merged_swapin_req_ids.end());
      merged_schedule_output.swapout_req_block_ids.insert(schedule_output->swapout_req_block_ids.begin(),
                                                          schedule_output->swapout_req_block_ids.end());
      merged_schedule_output.swapin_req_block_ids.insert(schedule_output->swapin_req_block_ids.begin(),
                                                         schedule_output->swapin_req_block_ids.end());
      merged_schedule_output.running_reqs.insert(merged_schedule_output.running_reqs.end(),
                                                 schedule_output->running_reqs.begin(),
                                                 schedule_output->running_reqs.end());
      merged_schedule_output.worker_running_reqs.insert(merged_schedule_output.worker_running_reqs.end(),
                                                        schedule_output->worker_running_reqs.begin(),
                                                        schedule_output->worker_running_reqs.end());
    }
  }

  return merged_schedule_output;
}

}  // namespace ksana_llm
