/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_runner.h"
#include <unistd.h>

#include "data_hub/data_hub.h"
#include "utils/waiter.h"
namespace ksana_llm {

ModelRunner::ModelRunner(std::shared_ptr<Context> context) {
  context_ = context;

  schedule_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  model_input_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<NewModelInput>>>();
  model_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<NewModelOutput>>>();
  sampling_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<SamplingOutput>>>();

  if (!context_->global->IsStandalone() && context_->global->IsChief()) {
    pending_schedule_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  }

  distribted_waiter_ = std::make_shared<Waiter>(1);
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

Status ModelRunner::Start() {
  preprocess_thread_ = std::unique_ptr<std::thread>(new std::thread(&ModelRunner::HandlePreprocess, this));
  execute_thread_ = std::unique_ptr<std::thread>(new std::thread(&ModelRunner::HandleExecute, this));

  if (context_->global->IsChief()) {
    postprocess_thread_ = std::unique_ptr<std::thread>(new std::thread(&ModelRunner::HandlePostprocess, this));
    result_report_thread_ =
        std::unique_ptr<std::thread>(new std::thread(&ModelRunner::HandleResultReportProcess, this));

    if (!context_->global->IsStandalone()) {
      distribted_master_thread_ =
          std::unique_ptr<std::thread>(new std::thread(&ModelRunner::HandleDistributedScheduleOutput, this));
    }
  }

  return Status();
}

Status ModelRunner::Stop() {
  terminated_.store(true);

  schedule_output_queue_->Stop();
  model_input_queue_->Stop();
  model_output_queue_->Stop();
  sampling_output_queue_->Stop();

  if (!context_->global->IsStandalone() && context_->global->IsChief()) {
    pending_schedule_output_queue_->Stop();
  }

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

  if (!context_->global->IsStandalone() && context_->global->IsChief()) {
    distribted_master_thread_->join();
  }

  return Status();
}

Status ModelRunner::HandlePreprocess() {
  SetDevice(context_->device->GetDeviceId());

  // set attributes of recv function.
  ipc_func_wrapper_->SetScheduleOutputRecvQueue(schedule_output_queue_);

  while (!terminated_.load()) {
    std::shared_ptr<ScheduleOutput> schedule_output = schedule_output_queue_->Get();
    if (!schedule_output) {
      KLLM_LOG_INFO << "HandlePreprocess stopped.";
      break;
    }

    if (!context_->global->IsStandalone()) {
      // Set current batch id of hidden buffer.
      if (!schedule_output->is_buffer_ready) {
        InitHiddenUnits(schedule_output->multi_batch_id);
        schedule_output->is_buffer_ready = false;
      }

      // Cache it for sampling later.
      if (context_->global->IsChief() && !schedule_output->is_sampling) {
        pending_schedule_output_queue_->Put(schedule_output);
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

    // For distributed worker.
    if (!context_->global->IsChief()) {
      RecvHiddenUnits(model_input->schedule_output->multi_batch_id);
    }

    executor_runtime_->Forward(model_input, model_output);

    if (context_->global->IsStandalone()) {
      model_output_queue_->Put(model_output);
    } else {
      if (model_output->schedule_output->is_sampling) {
        model_output_queue_->Put(model_output);
      } else {
        SendHiddenUnits(model_output->schedule_output->multi_batch_id);
        distribted_waiter_->Notify();
      }

      // Free hidden_units if distributed worker.
      if (!context_->global->IsChief()) {
        FreeHiddenUnits(model_output->schedule_output->multi_batch_id);
      }
    }
  }
  return Status();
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

    sampling_output_queue_->Put(sampling_output);

    // Free hidden_units if distributed master.
    if (!context_->global->IsStandalone()) {
      FreeHiddenUnits(sampling_output->schedule_output->multi_batch_id);
    }
  }
  return Status();
}

Status ModelRunner::HandleResultReportProcess() {
  SetDevice(context_->device->GetDeviceId());

  while (!terminated_.load()) {
    std::shared_ptr<SamplingOutput> sampling_output = sampling_output_queue_->Get();
    if (!sampling_output) {
      KLLM_LOG_INFO << "HandleScheduleOutputSend stopped.";
      break;
    }

    ipc_func_wrapper_->ReportSamplingOutput(sampling_output);
  }
  return Status();
}

Status ModelRunner::HandleDistributedScheduleOutput() {
  if (context_->global->IsStandalone() || !context_->global->IsChief()) {
    return Status(RET_INVALID_ARGUMENT, "HandleDistributedScheduleOutput only for distributed master.");
  }

  while (!terminated_.load()) {
    std::shared_ptr<ScheduleOutput> schedule_output = pending_schedule_output_queue_->Get();
    if (!schedule_output) {
      KLLM_LOG_INFO << "HandleDistributedScheduleOutput stopped.";
      break;
    }

    distribted_waiter_->Wait();
    distribted_waiter_->Reset(1);

    RecvHiddenUnits(schedule_output->multi_batch_id);

    schedule_output->is_sampling = true;
    schedule_output->is_buffer_ready = true;
    schedule_output_queue_->Put(schedule_output);
  }
  return Status();
}

}  // namespace ksana_llm
