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

BatchManager::BatchManager(std::shared_ptr<Context> context) {
  context_ = context;
  queue_waiter_ = std::make_shared<Waiter>(1);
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

Status BatchManager::MainProcess() {
  // Get block related information from device 0.
  // All devices have the same number of blocks.
  SetDevice(0);

  while (!terminated_) {
    std::shared_ptr<ScheduleOutputGroup> schedule_output_group = batch_scheduler_->Schedule();
    ScheduleOutput schedule_output = MergeScheduleOutputGroup(schedule_output_group);
    if (schedule_output_group->RunningSize() == 0) {
      if (batch_scheduler_->IsIdle()) {
        queue_waiter_->Wait();
        queue_waiter_->Reset(1);
      }
      continue;
    }

#ifdef ENABLE_RECORD_EVENT
    // Cache some request info because they may be changed in Step()
    std::unordered_map<uint64_t, std::pair<std::string, TraceEventType>> req_infos;
    time_t start_time_ns = ProfileTimer::GetCurrentTimeInNs();
    uint64_t forward_token_num = 0;  // number of tokens computed in this step
    uint64_t input_token_num = 0;    // number of tokens may consume kv-cache
    for (auto &req : schedule_output.running_reqs) {
      input_token_num += req->output_tokens.size();
      // number of tokens computed in this step for current request
      int token_num =
          (req->infer_stage == InferStage::STAGE_CONTEXT) ? (req->output_tokens.size() - req->prefix_cache_len) : 1;
      forward_token_num += token_num;
      std::string name = ((req->infer_stage == InferStage::STAGE_CONTEXT) ? "P" : "D") + std::to_string(token_num);
      TraceEventType type =
          req->infer_stage == InferStage::STAGE_CONTEXT ? TraceEventType::Prefill : TraceEventType::Decode;
      req_infos[req->req_id] = std::make_pair(name, type);
    }

    RECORD_TRACE_EVENT(std::to_string(input_token_num), TraceEventType::InputTokenNum, TRACE_PROCESS_NAME_METRICS,
                       TRACE_THREAD_NAME_INPUT_TOKEN_NUM, TraceEventPhase::Begin, start_time_ns);
    RECORD_TRACE_EVENT(std::to_string(forward_token_num), TraceEventType::ForwardTokenNum, TRACE_PROCESS_NAME_METRICS,
                       TRACE_THREAD_NAME_FORWARD_TOKEN_NUM, TraceEventPhase::Begin, start_time_ns);

    for (auto &req : schedule_output.running_reqs) {
      RECORD_TRACE_EVENT(req_infos[req->req_id].first, req_infos[req->req_id].second, std::to_string(req->req_id),
                         TRACE_THREAD_NAME_PREFILL_DECODE, TraceEventPhase::Begin, start_time_ns);
    }
#endif

    {
      schedule_output.schedule_id = DEFAULT_SCHEDULE_ID;
      // Send schedule result to all workers if in distributed mode.
      if (!context_->IsStandalone()) {
        KLLM_LOG_DEBUG << "Broadcast schedule output " << schedule_output.schedule_id << " to all workers.";
        BroadcastScheduleOutput(&schedule_output);

        // Use a fixed hidden unit buffer with schedule_id from schedule_output.
        InitHiddenUnits(schedule_output.schedule_id);
      }

      Status status = llm_runtime_->Step(&schedule_output, false);
      if (!status.OK()) {
        KLLM_LOG_ERROR << status.ToString();
      }

      // Wait until last worker done.
      if (!context_->IsStandalone()) {
        SendHiddenUnits(schedule_output.schedule_id);
        FreeHiddenUnits(schedule_output.schedule_id);

        // lm head & sampling
        ResetReceiveWaiter();
        status = llm_runtime_->Step(&schedule_output, true);
        if (!status.OK()) {
          KLLM_LOG_ERROR << status.ToString();
        }
        // free again.
        FreeHiddenUnits(schedule_output.schedule_id);
      }
    }

#ifdef ENABLE_RECORD_EVENT
    // Record metrics
    time_t end_time_ns = ProfileTimer::GetCurrentTimeInNs();

    // Record input_token_num,forward_token_num and forward_token_per_sec
    RECORD_TRACE_EVENT(std::to_string(input_token_num), TraceEventType::InputTokenNum, TRACE_PROCESS_NAME_METRICS,
                       TRACE_THREAD_NAME_INPUT_TOKEN_NUM, TraceEventPhase::End, end_time_ns);
    RECORD_TRACE_EVENT(std::to_string(forward_token_num), TraceEventType::ForwardTokenNum, TRACE_PROCESS_NAME_METRICS,
                       TRACE_THREAD_NAME_FORWARD_TOKEN_NUM, TraceEventPhase::End, end_time_ns);

    std::string token_per_sec_str =
        std::to_string(forward_token_num * 1000 * 1000 * 1000 / (end_time_ns - start_time_ns));
    RECORD_TRACE_EVENT(token_per_sec_str, TraceEventType::TokenNumPerSec, TRACE_PROCESS_NAME_METRICS,
                       TRACE_THREAD_NAME_FORWARD_TOKEN_PER_SEC, TraceEventPhase::Begin, start_time_ns);
    RECORD_TRACE_EVENT(token_per_sec_str, TraceEventType::TokenNumPerSec, TRACE_PROCESS_NAME_METRICS,
                       TRACE_THREAD_NAME_FORWARD_TOKEN_PER_SEC, TraceEventPhase::End, end_time_ns);

    // Record usable block num, future block num
    std::string usable_block_num_str = std::to_string(batch_scheduler_->GetCacheManager()->GetUsableBlockNumber());
    RECORD_TRACE_EVENT(usable_block_num_str, TraceEventType::UsableBlockNum, TRACE_PROCESS_NAME_METRICS,
                       TRACE_THREAD_NAME_USABLE_BLK_NUM, TraceEventPhase::Begin, start_time_ns);
    RECORD_TRACE_EVENT(usable_block_num_str, TraceEventType::UsableBlockNum, TRACE_PROCESS_NAME_METRICS,
                       TRACE_THREAD_NAME_USABLE_BLK_NUM, TraceEventPhase::End, end_time_ns);
    std::string future_block_num_str = std::to_string(batch_scheduler_->GetCacheManager()->GetFutureFreeBlockNumber());
    RECORD_TRACE_EVENT(future_block_num_str, TraceEventType::FutureBlockNum, TRACE_PROCESS_NAME_METRICS,
                       TRACE_THREAD_NAME_FUTURE_BLK_NUM, TraceEventPhase::Begin, start_time_ns);
    RECORD_TRACE_EVENT(future_block_num_str, TraceEventType::FutureBlockNum, TRACE_PROCESS_NAME_METRICS,
                       TRACE_THREAD_NAME_FUTURE_BLK_NUM, TraceEventPhase::End, end_time_ns);

    // Record end of trace events
    for (auto &req : schedule_output.running_reqs) {
      RECORD_TRACE_EVENT(req_infos[req->req_id].first, req_infos[req->req_id].second, std::to_string(req->req_id),
                         TRACE_THREAD_NAME_PREFILL_DECODE, TraceEventPhase::End, end_time_ns);
    }

#endif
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

    ResetReceiveWaiter();
    Status status = llm_runtime_->Step(schedule_output, false);
    if (!status.OK()) {
      KLLM_LOG_ERROR << status.ToString();
    }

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
  // Start main thread for standalone or master node of distributed mode.
  if (context_->IsChief()) {
    main_thread_ = std::unique_ptr<std::thread>(new std::thread(&BatchManager::MainProcess, this));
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
  queue_waiter_->Notify();

  // stop data hub pool, will unlock the blocking Get().
  KLLM_LOG_INFO << "Stop data hub pool.";
  GetScheduleOutputPool()->Stop();
  if (!context_->IsStandalone()) {
    GetHiddenUnitBufferPool()->Stop();
  }

  KLLM_LOG_INFO << "Stop work thread.";
  if (context_->IsChief()) {
    if (main_thread_ && main_thread_->joinable()) {
      main_thread_->join();
    }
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
