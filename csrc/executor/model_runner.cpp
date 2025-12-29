/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_runner.h"

#include <unistd.h>

#include <algorithm>

#include "executor/layer_progress_tracker.h"
#include "utils/waiter.h"

namespace ksana_llm {

ModelRunner::ModelRunner(std::shared_ptr<Context> context) : mtp_step_num_(context->global->GetMtpStepNum()) {
  context_ = context;

  schedule_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  model_input_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<NewModelInput>>>();
  model_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<NewModelOutput>>>();
  sampling_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<SamplingOutput>>>();
}

void ModelRunner::SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper) {
  ipc_func_wrapper_ = ipc_func_wrapper;
}

void ModelRunner::SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime) {
  executor_runtime_ = executor_runtime;
}

void ModelRunner::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  model_instance_ = model_instance;
  executor_runtime_->SetModelInstance(model_instance_);
}

void ModelRunner::SetModelWeight(std::shared_ptr<WeightInstanceInterface> model_weight) {
  model_weight_ = model_weight;
  executor_runtime_->SetModelWeight(model_weight_);
}

void ModelRunner::SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  block_allocator_manager_ = block_allocator_manager;
  executor_runtime_->SetBlockAllocatorManager(block_allocator_manager_);
}

void ModelRunner::SetHiddenUnitBufferPool(std::shared_ptr<HiddenUnitBufferPool> hidden_unit_buffer_pool) {
  hidden_unit_buffer_pool_ = hidden_unit_buffer_pool;
  executor_runtime_->SetHiddenUnitBufferPool(hidden_unit_buffer_pool);
}

void ModelRunner::SetSamplingOutputPool(std::shared_ptr<SamplingOutputPool> sampling_output_pool) {
  sampling_output_pool_ = sampling_output_pool;
}

Status ModelRunner::Start() {
  preprocess_thread_ = std::thread(&ModelRunner::HandlePreprocess, this);
  execute_thread_ = std::thread(&ModelRunner::HandleExecute, this);

  if (context_->global->IsSamplingNode()) {
    postprocess_thread_ = std::thread(&ModelRunner::HandlePostprocess, this);
    result_report_thread_ = std::thread(&ModelRunner::HandleResultReportProcess, this);
  }

  return Status();
}

Status ModelRunner::Stop() {
  terminated_.store(true, std::memory_order_relaxed);

  schedule_output_queue_->Stop();
  model_input_queue_->Stop();
  model_output_queue_->Stop();
  sampling_output_queue_->Stop();

  if (preprocess_thread_.joinable()) {
    preprocess_thread_.join();
  }
  if (execute_thread_.joinable()) {
    execute_thread_.join();
  }
  if (postprocess_thread_.joinable()) {
    postprocess_thread_.join();
  }
  if (result_report_thread_.joinable()) {
    result_report_thread_.join();
  }

  return Status();
}

void ModelRunner::GetHiddenShape(const std::shared_ptr<ScheduleOutput>& schedule_output, std::vector<size_t>& shape) {
  std::vector<size_t> input_ids_cpu;
  for (const auto& req : schedule_output->executor_running_reqs) {
    const size_t skip_token_num = std::max(req->kv_cached_token_num, static_cast<size_t>(req->prefix_cache_len));
    input_ids_cpu.insert(input_ids_cpu.end(), req->forwarding_tokens.begin() + skip_token_num,
                         req->forwarding_tokens.end());
  }
  shape = {input_ids_cpu.size(), model_instance_->GetModelConfig().hidden_units};
}

DataType ModelRunner::GetHiddenDataType() { return model_instance_->GetModelConfig().weight_data_type; }

Status ModelRunner::HandlePreprocess() {
  SetDevice(context_->device->GetDeviceId());

  ipc_func_wrapper_->SetScheduleOutputRecvQueue(schedule_output_queue_);

  while (!terminated_.load(std::memory_order_relaxed)) {
    std::shared_ptr<ScheduleOutput> schedule_output = schedule_output_queue_->Get();
    if (!schedule_output) {
      KLLM_LOG_INFO << "HandlePreprocess stopped.";
      break;
    }

    executor_runtime_->UpdateCachedRequests(schedule_output);
    executor_runtime_->RebuildScheduleOutput(schedule_output);

    if (!context_->global->IsStandalone()) {
      std::vector<size_t> shape;
      GetHiddenShape(schedule_output, shape);
      DataType data_type = GetHiddenDataType();
      if (context_->global->IsDistributedWorker()) {
        hidden_unit_buffer_pool_->AddHiddenUnitRecvMeta(shape, data_type);
      }

      if (!context_->global->IsDistributedLastWorker()) {
        hidden_unit_buffer_pool_->AddHiddenUnitSendMeta(shape, data_type);
      }
    }

    std::shared_ptr<NewModelInput> model_input = std::make_shared<NewModelInput>();
    executor_runtime_->BuildModelInput(schedule_output, model_input, RunMode::kMain);

    model_input_queue_->Put(model_input);
  }
  return Status();
}

Status ModelRunner::HandleExecute() {
  SetDevice(context_->device->GetDeviceId());

  while (!terminated_.load(std::memory_order_relaxed)) {
    std::shared_ptr<NewModelInput> model_input = model_input_queue_->Get();
    if (!model_input) {
      KLLM_LOG_INFO << "HandleExecute stopped.";
      break;
    }

    std::shared_ptr<NewModelOutput> model_output = std::make_shared<NewModelOutput>();

    HiddenUnitDeviceBuffer* const hidden_unit = hidden_unit_buffer_pool_->GetBuffer();
    // Force set shape and dtype.
    GetHiddenShape(model_input->schedule_output, hidden_unit->tensor.shape);
    hidden_unit->tensor.dtype = GetHiddenDataType();

    executor_runtime_->Forward(model_input, hidden_unit, model_output);

    if (context_->global->IsSamplingNode()) {
      model_output->hidden_unit = hidden_unit;  // hidden_unit will free in post process
      model_output_queue_->Put(model_output);
    } else {
      hidden_unit_buffer_pool_->FreeBuffer(hidden_unit);
    }
  }
  return Status();
}

// TODO(lijiajieli, robertyuan): Replace with GenerationController.
void FilterDraftTokens(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs) {
  std::vector<std::pair<size_t, size_t>> hit_count;  // hit_num, draft_num
  for (auto& req : reqs) {
    req->accepted_tokens.clear();
    if (req->sampling_result_tokens.size() - kStepGenerateTokenNum != req->draft_tokens.size()) {
      KLLM_LOG_ERROR << fmt::format(
          "req {} sampling_result_tokens.size = {}, mtp_draft_tokens.size = {}, trie_draft_tokens.size = {}",
          req->req_id, req->sampling_result_tokens.size(), req->draft_tokens.mtp.size(), req->draft_tokens.trie.size());
      continue;
    }
    // Check which tokens are predicted correctly.
    size_t draft_hit_num = 0;
    std::vector<int> draft_tokens = req->draft_tokens.GetDraftTokens();
    for (size_t i = 0; i < draft_tokens.size(); ++i, ++draft_hit_num) {
      if (req->sampling_result_tokens[i] != draft_tokens[i]) {
        break;
      }

      // stop if stop token
      if (std::find(req->sampling_config.stop_token_ids.begin(), req->sampling_config.stop_token_ids.end(),
                    draft_tokens[i]) != req->sampling_config.stop_token_ids.end()) {
        break;
      }
    }

    hit_count.resize(std::max(req->draft_tokens.size(), hit_count.size()));
    for (size_t i = 0; i < req->draft_tokens.size(); ++i) {
      auto& [hit_num, draft_num] = hit_count[i];
      ++draft_num;
      if (i < draft_hit_num) {
        ++hit_num;
      }
    }

    req->accepted_tokens.swap(draft_tokens);
    req->accepted_tokens.resize(draft_hit_num);
    // Delete logprobs of tokens that were not accepted.
    size_t unaccepted_num = req->sampling_result_tokens.size() - kStepGenerateTokenNum - draft_hit_num;
    for (size_t i = 0; i < unaccepted_num; ++i) {
      if (!req->logprobs.empty()) req->logprobs.pop_back();
    }

    // replace generated_token with draft token's next token
    req->generated_tokens.clear();
    req->generated_tokens.push_back(req->sampling_result_tokens[draft_hit_num]);
    req->sampling_result_tokens.clear();
    // req->draft_tokens.clear();
  }

  if (hit_count.empty()) {
    return;
  }

  // TODO(lijiajieli) IntervalLogger, Log every 10 seconds
  size_t total_hit_num = 0, total_draft_num = 0;
  for (size_t i = 0; i < hit_count.size(); ++i) {
    const auto& [hit_num, draft_num] = hit_count[i];
    total_hit_num += hit_num;
    total_draft_num += draft_num;
    KLLM_LOG_DEBUG << fmt::format("Draft index {} hit rate: {} / {} = {:.3f}%", i, hit_num, draft_num,
                                  static_cast<double>(hit_num) / static_cast<double>(draft_num) * 100.0);
  }
}

// TODO(robertyuan): Change serializing struct from SamplingOutput to GenerationResult.
void SerializeGenerationResultToSamplingResult(const std::unordered_map<int64_t, GenerationResult>& generation_results,
                                               std::shared_ptr<SamplingOutput> sampling_output) {
  for (auto& [req_id, result] : generation_results) {
    result.SerializeToVector(sampling_output->sampling_result[req_id]);
  }
}

Status ModelRunner::HandlePostprocess() {
  SetDevice(context_->device->GetDeviceId());
  while (!terminated_.load(std::memory_order_relaxed)) {
    std::shared_ptr<NewModelOutput> model_output = model_output_queue_->Get();
    if (!model_output) {
      KLLM_LOG_INFO << "HandlePostprocess stopped.";
      break;
    }

    std::shared_ptr<SamplingOutput> sampling_output = std::make_shared<SamplingOutput>();
    executor_runtime_->Sampling(model_output, sampling_output);

    // Verify draft tokens
    FilterDraftTokens(model_output->schedule_output->executor_running_reqs);

    std::unordered_map<int64_t, GenerationResult> generation_results;
    for (auto& req : model_output->schedule_output->executor_running_reqs) {
      auto& result = generation_results[req->req_id];
      result.generated_tokens = req->generated_tokens;
      result.accepted_tokens = req->accepted_tokens;
    }

    HiddenUnitDeviceBuffer* const hidden_unit = model_output->hidden_unit;
    // MTP Forward
    if (context_->global->IsSamplingNode() && mtp_step_num_ > 0) {
      GetHiddenShape(model_output->schedule_output, hidden_unit->tensor.shape);
      hidden_unit->tensor.dtype = GetHiddenDataType();
      executor_runtime_->MtpForward(mtp_step_num_, model_output->schedule_output->executor_running_reqs, hidden_unit,
                                    model_output->schedule_output);
    }
    hidden_unit_buffer_pool_->FreeBuffer(hidden_unit);
    Singleton<LayerProgressTracker>::GetInstance()->ResetState();

    for (auto& req : model_output->schedule_output->executor_running_reqs) {
      generation_results[req->req_id].draft_tokens = req->draft_tokens.GetDraftTokens();
    }

    SerializeGenerationResultToSamplingResult(generation_results, sampling_output);
    sampling_output_queue_->Put(sampling_output);
  }
  return Status();
}

Status ModelRunner::HandleResultReportProcess() {
  SetDevice(context_->device->GetDeviceId());

  while (!terminated_.load(std::memory_order_relaxed)) {
    std::shared_ptr<SamplingOutput> sampling_output = sampling_output_queue_->Get();
    if (!sampling_output) {
      KLLM_LOG_INFO << "HandleResultReportProcess stopped.";
      break;
    }

    // Only device 0 need report sampling output.
    if (context_->device->GetDeviceId() != 0) {
      continue;
    }

    if (context_->global->IsStandalone()) {
      ipc_func_wrapper_->ReportSamplingOutput(sampling_output);
    } else if (context_->global->IsDistributedResultReporter()) {
      sampling_output_pool_->PutSendSamplingOutput(sampling_output.get());
    }
  }
  return Status();
}

}  // namespace ksana_llm
