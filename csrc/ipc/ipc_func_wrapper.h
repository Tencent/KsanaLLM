/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "distributed/control_message.h"
#include "distributed/distributed_control_coordinator.h"
#include "distributed/distributed_data_coordinator.h"
#include "ipc/ipc_func_proxy.h"
#include "ipc/ipc_func_types.h"
#include "runtime/executor_runtime.h"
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
  Status SetContext(std::shared_ptr<Context> context);
  Status InitDeviceCommuniction();

  // Engine to executors.
  Status SetEnvironment(std::shared_ptr<Environment> env);
  Status BroadcastResetPipelineConfig(const PipelineConfig& pipeline_config);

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
  Status BroadcastLoadWeight();
  Status SetWeightInstance(std::shared_ptr<WeightInstanceInterface> model_weight);

  // Engine to executor, blocking.
  Status BroadcastLoadModel();
  Status SetModelInstance(std::shared_ptr<ModelInstance> model_instance);

  // Engine to executor, blocking.
  Status BroadcastCreateBlockAllocatorManager(const BlockAllocatorManagerConfig& block_allocator_manager_config);
  Status SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager);

  // Engine to executor, blocking.
  Status BroadcastCreateExecutorRuntime();
  Status SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime);

  // Engine to executor.
  Status BroadcastScheduleOutput(std::shared_ptr<ScheduleOutput> schedule_output);
  Status SetScheduleOutputRecvQueue(
      std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> schedule_output_queue);

  // Executor to engine.
  Status ReportSamplingOutput(std::shared_ptr<SamplingOutput> sampling_output);
  Status SetSamplingOutputRecvQueue(
      std::shared_ptr<BlockingQueue<std::shared_ptr<SamplingOutput>>> sampling_output_queue);

 public:
  // Wait until all ipc executors are ready.
  Status WaitAllIpcExecutorsReady();

  // Report current executor to engine.
  Status AddIpcExcutorToEngine();

 private:
  void SetIpcFunctions();

 private:
  int executor_id_ = -1;
  size_t executor_num_ = 0;

  // The func proxy.
  std::shared_ptr<IpcFuncProxy> ipc_func_proxy_ = nullptr;
};

}  // namespace ksana_llm
