/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_runner.h"

#include <unistd.h>

#include <algorithm>

#include "utils/waiter.h"

namespace ksana_llm {

ModelRunner::ModelRunner(std::shared_ptr<Context> context) {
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
  preprocess_thread_ = std::unique_ptr<std::thread>(new std::thread(&ModelRunner::HandlePreprocess, this));
  execute_thread_ = std::unique_ptr<std::thread>(new std::thread(&ModelRunner::HandleExecute, this));

  if (context_->global->IsStandalone() || context_->global->IsDistributedLastWorker()) {
    postprocess_thread_ = std::unique_ptr<std::thread>(new std::thread(&ModelRunner::HandlePostprocess, this));
    result_report_thread_ =
        std::unique_ptr<std::thread>(new std::thread(&ModelRunner::HandleResultReportProcess, this));
  }

  return Status();
}

Status ModelRunner::Stop() {
  terminated_.store(true);

  schedule_output_queue_->Stop();
  model_input_queue_->Stop();
  model_output_queue_->Stop();
  sampling_output_queue_->Stop();

  if (preprocess_thread_) {
    preprocess_thread_->join();
  }
  if (execute_thread_) {
    execute_thread_->join();
  }
  if (postprocess_thread_) {
    postprocess_thread_->join();
  }
  if (result_report_thread_) {
    result_report_thread_->join();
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

  while (!terminated_.load()) {
    std::shared_ptr<ScheduleOutput> schedule_output = schedule_output_queue_->Get();
    if (!schedule_output) {
      KLLM_LOG_INFO << "HandlePreprocess stopped.";
      break;
    }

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

    executor_runtime_->BuildModelInput(schedule_output, model_input);

    model_input_queue_->Put(model_input);
  }
  return Status();
}

Status ModelRunner::HandleExecute() {
  SetDevice(context_->device->GetDeviceId());

  while (!terminated_.load()) {
    std::shared_ptr<NewModelInput> model_input = model_input_queue_->Get();
    if (!model_input) {
      KLLM_LOG_INFO << "HandleExecute stopped.";
      break;
    }

    std::shared_ptr<NewModelOutput> model_output = std::make_shared<NewModelOutput>();

    HiddenUnitDeviceBuffer* hidden_unit = hidden_unit_buffer_pool_->GetBuffer();

    // Force set shape and dtype.
    std::vector<size_t> shape;
    GetHiddenShape(model_input->schedule_output, shape);
    DataType data_type = GetHiddenDataType();
    hidden_unit->tensor.shape = shape;
    hidden_unit->tensor.dtype = data_type;

    executor_runtime_->Forward(model_input, hidden_unit, model_output);

    if (context_->global->IsStandalone() || context_->global->IsDistributedLastWorker()) {
      model_output_queue_->Put(model_output);
    }
    hidden_unit_buffer_pool_->FreeBuffer(hidden_unit);
  }
  return Status();
}

// TODO(robertyuan): Replace with GenerationController.
void BuildGenerationResultFromSamplingResults(std::shared_ptr<SamplingOutput> sampling_output,
                                              std::unordered_map<int64_t, GenerationResult>& generation_results) {
  generation_results.clear();
  for (auto& [req_id, tokens] : sampling_output->sampling_result) {
    // TODO(robertyuan): add accepted_tokens and draft_tokens.
    generation_results[req_id].generated_tokens = tokens;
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

  while (!terminated_.load()) {
    std::shared_ptr<NewModelOutput> model_output = model_output_queue_->Get();
    if (!model_output) {
      KLLM_LOG_INFO << "HandlePostprocess stopped.";
      break;
    }

    std::shared_ptr<SamplingOutput> sampling_output = std::make_shared<SamplingOutput>();
    executor_runtime_->Sampling(model_output, sampling_output);

    sampling_output->sampling_result.clear();
    sampling_output->sampling_result.reserve(sampling_output->sampling_reqs.size());
    for (const auto& sampling_req : sampling_output->sampling_reqs) {
      int64_t req_id = sampling_req.req_id;
      sampling_output->sampling_result[req_id] = *sampling_req.sampling_result_tokens; 
    }

    std::unordered_map<int64_t, GenerationResult> generation_results;
    BuildGenerationResultFromSamplingResults(sampling_output, generation_results);
    SerializeGenerationResultToSamplingResult(generation_results, sampling_output);

    sampling_output_queue_->Put(sampling_output);
  }
  return Status();
}

Status ModelRunner::HandleResultReportProcess() {
  SetDevice(context_->device->GetDeviceId());

  while (!terminated_.load()) {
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
