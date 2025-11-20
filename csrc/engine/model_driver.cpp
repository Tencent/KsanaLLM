/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "engine/model_driver.h"
#include "distributed/control_message.h"

namespace ksana_llm {

ModelDriver::ModelDriver(Channel<std::pair<Status, std::shared_ptr<Request>>>& request_queue,
                         std::shared_ptr<ScheduleOutputPool> schedule_output_pool,
                         std::shared_ptr<SamplingOutputPool> sampling_output_pool, std::shared_ptr<Context> context)
    : request_queue_(request_queue), context_(context) {
  schedule_output_pool_ = schedule_output_pool;
  schedule_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();

  sampling_output_pool_ = sampling_output_pool;
  if (sampling_output_pool_) {
    sampling_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<SamplingOutput>>>();
  }
}

void ModelDriver::SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper) {
  ipc_func_wrapper_ = ipc_func_wrapper;
}

Status ModelDriver::InitDeviceCommuniction() { return ipc_func_wrapper_->InitDeviceCommuniction(); }

Status ModelDriver::LoadWeight() { return ipc_func_wrapper_->BroadcastLoadWeight(); }

Status ModelDriver::LoadModel() { return ipc_func_wrapper_->BroadcastLoadModel(); }

Status ModelDriver::ResetPipelineConfig(const PipelineConfig& pipeline_config) {
  return ipc_func_wrapper_->BroadcastResetPipelineConfig(pipeline_config);
}

Status ModelDriver::ConnectDataChannels(
    std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator) {
  const char* use_tcp_data_channel = std::getenv("USE_TCP_DATA_CHANNEL");
  if (use_tcp_data_channel && strcmp(use_tcp_data_channel, "1") == 0) {
    std::vector<HostPort> executor_host_ports;

    if (context_->global->IsDistributedWorker()) {
      KLLM_LOG_INFO << "Start to listen tcp data channel.";
      ipc_func_wrapper_->ListenTcpDataChannel(executor_host_ports);
      for (size_t i = 0; i < executor_host_ports.size(); ++i) {
        KLLM_LOG_INFO << "Executor id:" << i << ", host_port:" << executor_host_ports[i].host << ":"
                      << executor_host_ports[i].port;
      }
    }

    KLLM_LOG_INFO << "Start to sync tcp downstream data channel.";
    std::vector<HostPort> executor_downstream_host_ports;
    distributed_control_coordinator->SynchronizeTcpDataPort(executor_host_ports, executor_downstream_host_ports);

    if (!context_->global->IsDistributedLastWorker()) {
      for (size_t i = 0; i < executor_downstream_host_ports.size(); ++i) {
        KLLM_LOG_INFO << "Executor id:" << i << ", downstream:" << executor_downstream_host_ports[i].host << ":"
                      << executor_downstream_host_ports[i].port;
      }

      KLLM_LOG_INFO << "Start to connect tcp downstream data channel.";
      ipc_func_wrapper_->ConnectTcpDataChannel(executor_downstream_host_ports);
    }

    distributed_control_coordinator->Barrier();
    KLLM_LOG_INFO << "ModelDriver::ConnectDataChannels finished.";
#ifdef ENABLE_CUDA
  } else {
    ncclUniqueId nccl_unique_id;
    distributed_control_coordinator->SynchronizeNcclUniqueId(nccl_unique_id);
    ipc_func_wrapper_->ConnectNcclDataChannel(nccl_unique_id);
    distributed_control_coordinator->Barrier();
#endif
  }

  return Status();
}

Status ModelDriver::InitializeResultReporter(
    std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator) {
  Status status;
  if (context_->global->IsDistributedLastWorker()) {
    KLLM_LOG_INFO << "Start to initialize result reporter channel.";
    status = ipc_func_wrapper_->ConnectResultReporterChannel();
  }

  distributed_control_coordinator->Barrier();
  KLLM_LOG_INFO << "ModelDriver::InitializeResultReporter initialize result reporter channel finished.";
  return status;
}

Status ModelDriver::CreateBlockManager(const BlockAllocatorManagerConfig& block_allocator_manager_config) {
  return ipc_func_wrapper_->BroadcastCreateBlockAllocatorManager(block_allocator_manager_config);
}

Status ModelDriver::CreateExecutorRuntime() { return ipc_func_wrapper_->BroadcastCreateExecutorRuntime(); }

void ModelDriver::SetBatchScheduler(std::shared_ptr<BatchScheduler> batch_scheduler) {
  if (!batch_scheduler) {
    KLLM_THROW("SetBatchScheduler error, nullptr found.");
  }
  batch_scheduler_ = batch_scheduler;
}

Status ModelDriver::Start() {
  if (!context_->global->IsDistributedWorker()) {
    request_recv_thread_ = std::unique_ptr<std::thread>(new std::thread(&ModelDriver::HandleRequestRecv, this));
    schedule_thread_ = std::unique_ptr<std::thread>(new std::thread(&ModelDriver::HandleSchedule, this));
  }

  if (!context_->global->IsDistributedWorker()) {
    schedule_update_thread_ = std::unique_ptr<std::thread>(new std::thread(&ModelDriver::HandleScheduleUpdate, this));
  }

  if (context_->global->IsDistributedMaster()) {
    distribted_master_thread_ =
        std::unique_ptr<std::thread>(new std::thread(&ModelDriver::HandleDistributedSamplingOutput, this));
  }

  if (context_->global->IsDistributedWorker()) {
    distribted_worker_thread_ =
        std::unique_ptr<std::thread>(new std::thread(&ModelDriver::HandleDistributedScheduleOutput, this));
  }

  schedule_output_send_thread_ =
      std::unique_ptr<std::thread>(new std::thread(&ModelDriver::HandleScheduleOutputSend, this));

  return Status();
}

Status ModelDriver::Stop() {
  terminated_.store(true);

  schedule_output_queue_->Stop();

  if (sampling_output_queue_) {
    sampling_output_queue_->Stop();
  }

  if (request_recv_thread_) {
    request_recv_thread_->join();
  }
  if (schedule_thread_) {
    schedule_thread_->join();
  }
  if (schedule_output_send_thread_) {
    schedule_output_send_thread_->join();
  }
  if (schedule_update_thread_) {
    schedule_update_thread_->join();
  }
  if (distribted_worker_thread_) {
    distribted_worker_thread_->join();
  }

  return Status();
}

Status ModelDriver::HandleRequestRecv() {
  while (!terminated_.load()) {
    std::pair<Status, std::shared_ptr<Request>> req_pair;
    request_queue_.Read(&req_pair);
    if (terminated_) {
      KLLM_LOG_INFO << "ModelDriver is terminated, HandleRequestRecv stopped.";
      break;
    }

    Status status = req_pair.first;
    if (status.GetCode() == RET_REQUEST_TERMINATED) {
      KLLM_LOG_INFO << "InferenceEngine is terminated, HandleRequestRecv stopped.";
      break;
    }

    std::shared_ptr<Request> req = req_pair.second;
    if (req) {
      KLLM_LOG_INFO << "ModelDriver::HandleRequestRecv, enqueue req to batch scheduler.";
      batch_scheduler_->Enqueue(req);
    }
  }
  return Status();
}

Status ModelDriver::HandleSchedule() {
  while (!terminated_.load()) {
    // The scheduler should be blocked if no requests.
    std::shared_ptr<ScheduleOutput> schedule_output = batch_scheduler_->Schedule();
    if (!schedule_output) {
      KLLM_LOG_INFO << "HandleSchedule stopped.";
      break;
    }

    // Force to 0 now.
    schedule_output->multi_batch_id = 0;

    if (schedule_output) {
      KLLM_LOG_INFO << "ModelDriver::HandleSchedule, put schedule_output to executors, running_queue:"
                    << schedule_output->running_reqs.size() << ", multi_batch_id:" << schedule_output->multi_batch_id;
      schedule_output_queue_->Put(schedule_output);

      if (context_->global->IsDistributedMaster()) {
        KLLM_LOG_INFO << "ModelDriver::HandleSchedule, send schedule_output to workers.";
        schedule_output_pool_->PutToSendQueue(schedule_output.get());
      }
    }
  }
  return Status();
}

Status ModelDriver::HandleScheduleOutputSend() {
  while (!terminated_.load()) {
    std::shared_ptr<ScheduleOutput> schedule_output = schedule_output_queue_->Get();
    if (!schedule_output) {
      KLLM_LOG_INFO << "HandleScheduleOutputSend stopped.";
      break;
    }

    KLLM_LOG_INFO << "ModelDriver::HandleScheduleOutputSend, broadcast schedule_output to executors, multi_batch_id:"
                  << schedule_output->multi_batch_id;
    ipc_func_wrapper_->BroadcastScheduleOutput(schedule_output);
  }
  return Status();
}

Status ModelDriver::HandleScheduleUpdate() {
  // set attributes of recv function.
  ipc_func_wrapper_->SetSamplingOutputRecvQueue(sampling_output_queue_);

  if (sampling_output_queue_ == nullptr) {
    throw std::runtime_error("HandleScheduleUpdate error, sampling_output_queue is nullptr.");
  }

  while (!terminated_.load()) {
    std::shared_ptr<SamplingOutput> sampling_output = sampling_output_queue_->Get();
    if (!sampling_output) {
      KLLM_LOG_INFO << "HandleScheduleUpdate stopped.";
      break;
    }

    if (!context_->global->IsDistributedWorker()) {
      KLLM_LOG_INFO << "ModelRunner::HandleScheduleUpdate, update sampling output from executors.";
      batch_scheduler_->UpdateSamplingOutput(sampling_output);
    }
  }
  return Status();
}

Status ModelDriver::HandleDistributedScheduleOutput() {
  if (!context_->global->IsDistributedWorker()) {
    return Status(RET_INVALID_ARGUMENT, "HandleDistributedScheduleOutput only for distributed worker.");
  }

  while (!terminated_.load()) {
    KLLM_LOG_MAIN << "Wait schedule_output from master node.";
    ScheduleOutput* schedule_output = schedule_output_pool_->GetFromRecvQueue();
    if (!schedule_output) {
      KLLM_LOG_INFO << "HandleDistributedScheduleOutput stopped.";
      break;
    }

    auto nop_deleter = [](ScheduleOutput* p) {};
    std::shared_ptr<ScheduleOutput> shared_schedule_output(schedule_output, nop_deleter);

    KLLM_LOG_INFO << "ModelDriver::HandleDistributedScheduleOutput, put schedule_output to executors, running_queue:"
                  << schedule_output->executor_running_reqs.size();
    schedule_output_queue_->Put(shared_schedule_output);
  }

  return Status();
}

Status ModelDriver::HandleDistributedSamplingOutput() {
  if (!context_->global->IsDistributedMaster()) {
    return Status(RET_INVALID_ARGUMENT, "HandleDistributedSamplingOutput only for distributed master.");
  }

  while (!terminated_.load()) {
    KLLM_LOG_MAIN << "Wait sampling_output from tail node.";
    SamplingOutput* sampling_output = sampling_output_pool_->GetFromRecvQueue();
    if (!sampling_output) {
      KLLM_LOG_INFO << "HandleDistributedSamplingOutput stopped.";
      break;
    }

    auto nop_deleter = [](SamplingOutput* p) {};
    std::shared_ptr<SamplingOutput> shared_sampling_output(sampling_output, nop_deleter);

    KLLM_LOG_INFO << "ModelDriver::HandleDistributedSamplingOutput, put sampling_output to schedule update queue.";
    sampling_output_queue_->Put(shared_sampling_output);
  }

  return Status();
}

}  // namespace ksana_llm
