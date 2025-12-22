/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "distributed/control_message.h"
#include "distributed/distributed_control_coordinator.h"
#include "distributed/distributed_data_coordinator.h"
#include "executor/executor_runtime.h"
#include "ipc/core/ipc_func_proxy.h"
#include "ipc/core/ipc_func_types.h"
#include "ipc/functions/report_layer_progress.h"
#include "runtime/sampling_output.h"
#include "runtime/schedule_output.h"
#include "utils/status.h"

namespace ksana_llm {

// Used to call some pre-defined functions in different process.
class IpcFuncWrapper {
 public:
  IpcFuncWrapper(size_t executor_num, bool is_engine, int executor_id);
  ~IpcFuncWrapper();

  // Engine to executors.
  Status SetDeviceCommunicationContext(std::shared_ptr<Context> context);
  Status InitDeviceCommunication();

  // Exchange between executor and engine: broadcast IPC pointers for custom communication
  Status SetCustomCommunicationContext(std::shared_ptr<Context> context);
  Status InitCustomCommunication(std::shared_ptr<Context> context);

  // Engine to executors.
  Status SetPipelineConfigEnvironment(std::shared_ptr<Environment> env);
  Status ResetPipelineConfig(const PipelineConfig& pipeline_config);

  // Engine to executors.
  void SetTcpDistributedDataCoordinator(std::shared_ptr<DistributedDataCoordinator> distributed_data_coordinator);
  Status ListenTcpDataChannel(std::vector<HostPort>& executor_host_ports);
  Status ConnectTcpDataChannel(const std::vector<HostPort>& executor_downstream_host_ports);

#ifdef ENABLE_CUDA
  void SetNcclDistributedDataCoordinator(std::shared_ptr<DistributedDataCoordinator> distributed_data_coordinator);
  Status ConnectNcclDataChannel(ncclUniqueId nccl_unique_id);
#endif

  void SetReporterDistributedControlCoordinator(
      std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator);
  Status ConnectResultReporterChannel();

  // Engine to executor, blocking.
  Status SetWeightInstance(std::shared_ptr<WeightInstanceInterface> model_weight);
  Status LoadWeight();

  // Engine to executor, blocking.
  Status SetModelInstance(std::shared_ptr<ModelInstance> model_instance);
  Status LoadModel();

  // Engine to executor, blocking.
  Status SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager);
  Status CreateBlockAllocatorManager(const BlockAllocatorManagerConfig& block_allocator_manager_config);

  // Engine to executor, blocking.
  Status SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime);
  Status CreateExecutorRuntime();

  // Engine to executor.
  Status SetScheduleOutputRecvQueue(
      std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> schedule_output_queue);
  Status DispatchScheduleOutput(std::shared_ptr<ScheduleOutput> schedule_output);
  Status DispatchScheduleOutput(Packet* serialized_packet);

  // Executor to engine.
  Status SetSamplingOutputRecvQueue(
      std::shared_ptr<BlockingQueue<std::shared_ptr<SamplingOutput>>> sampling_output_queue);
  Status ReportSamplingOutput(std::shared_ptr<SamplingOutput> sampling_output);

  // Executor to engine - 报告层进度
  Status SetLayerProgressRecvQueue(std::shared_ptr<BlockingQueue<LayerProgressInfo>> layer_progress_queue);
  Status ReportLayerProgress(int device_id, int layer_index);

 public:
  // Wait until all ipc executors are ready.
  Status WaitAllExecutorsReady();

  // Report current executor to engine.
  Status AddExecutor();

 private:
  void SetIpcFunctions();

 private:
  int executor_id_ = -1;
  size_t executor_num_ = 0;

  // The func proxy.
  std::shared_ptr<IpcFuncProxy> ipc_func_proxy_ = nullptr;
};

}  // namespace ksana_llm
