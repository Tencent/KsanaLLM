/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/ipc_func_wrapper.h"

#include "ipc/functions/add_ipc_executor.h"
#include "ipc/functions/broadcast_create_block_manager.h"
#include "ipc/functions/broadcast_create_executor_runtime.h"
#include "ipc/functions/broadcast_init_device_communiction.h"
#include "ipc/functions/broadcast_load_model.h"
#include "ipc/functions/broadcast_load_weight.h"
#include "ipc/functions/broadcast_reset_pipeline_config.h"
#include "ipc/functions/broadcast_schdule_output.h"
#include "ipc/functions/connect_tcp_data_channel.h"
#include "ipc/functions/init_nccl_data_channel.h"
#include "ipc/functions/init_result_reporter_channel.h"
#include "ipc/functions/listen_tcp_data_channel.h"
#include "ipc/functions/report_sampling_output.h"
#include "ipc/ipc_func_types.h"
#include "utils/status.h"

#define IPC_FUNC_ADD_IPC_EXECUTOR 0
#define IPC_FUNC_BROADCAST_SCHEDULE_OUTPUT 1
#define IPC_FUNC_REPORT_SAMPLING_OUTPUT 2
#define IPC_FUNC_BROADCAST_LOAD_WEIGHT 3
#define IPC_FUNC_BROADCAST_LOAD_MODEL 4
#define IPC_FUNC_BROADCAST_RESET_PIPELINE_CONFIG 5
#define IPC_FUNC_BROADCAST_CREATE_BLOCK_ALLOCATOR 6
#define IPC_FUNC_BROADCAST_CREATE_EXECUTOR_RUNTIME 7
#define IPC_FUNC_BROADCAST_INIT_DEVICE_COMMUNICTION 8

#define IPC_FUNC_LISTEN_TCP_DATA_CHANNEL 9
#define IPC_FUNC_CONNECT_TCP_DATA_CHANNEL 10
#define IPC_FUNC_INIT_NCCL_DATA_CHANNEL 11
#define IPC_FUNC_INIT_RESULT_REPORTER_CHANNEL 12

namespace ksana_llm {

IpcFuncWrapper::IpcFuncWrapper(size_t executor_num, bool is_engine, int executor_id) {
  executor_id_ = executor_id;
  executor_num_ = executor_num;
  ipc_func_proxy_ = std::make_shared<IpcFuncProxy>(executor_num, is_engine, executor_id);
  SetIpcFunctions();
}

IpcFuncWrapper::~IpcFuncWrapper() {
  if (ipc_func_proxy_) {
    ipc_func_proxy_->Destroy();
  }
}

void IpcFuncWrapper::SetIpcFunctions() {
  // add ipc executors.
  ipc_func_proxy_
      ->SetFuncInfo<AddIpcExecutorCallable, AddIpcExecutorRequest, AddIpcExecutorResponse, AddIpcExecutorCallback>(
          IPC_FUNC_ADD_IPC_EXECUTOR);

  // broadcast init device communications.
  ipc_func_proxy_->SetFuncInfo<BroadcastInitDeviceCommunicationCallable, BroadcastInitDeviceCommunicationRequest,
                               BroadcastInitDeviceCommunicationResponse, BroadcastInitDeviceCommunicationCallback>(
      IPC_FUNC_BROADCAST_INIT_DEVICE_COMMUNICTION);

  // tcp data channel
  ipc_func_proxy_->SetFuncInfo<ListenTcpDataChannelCallable, ListenTcpDataChannelRequest, ListenTcpDataChannelResponse,
                               ListenTcpDataChannelCallback>(IPC_FUNC_LISTEN_TCP_DATA_CHANNEL);
  ipc_func_proxy_->SetFuncInfo<ConnectTcpDataChannelCallable, ConnectTcpDataChannelRequest,
                               ConnectTcpDataChannelResponse, ConnectTcpDataChannelCallback>(
      IPC_FUNC_CONNECT_TCP_DATA_CHANNEL);

  // nccl data channel
  ipc_func_proxy_->SetFuncInfo<InitNcclDataChannelCallable, InitNcclDataChannelRequest, InitNcclDataChannelResponse,
                               InitNcclDataChannelCallback>(IPC_FUNC_INIT_NCCL_DATA_CHANNEL);

  // result reporter channel
  ipc_func_proxy_->SetFuncInfo<InitResultReporterChannelCallable, InitResultReporterChannelRequest,
                               InitResultReporterChannelResponse, InitResultReporterChannelCallback>(
      IPC_FUNC_INIT_RESULT_REPORTER_CHANNEL);

  // broadcast reset pipeline config.
  ipc_func_proxy_->SetFuncInfo<BroadcastResetPipelineConfigCallable, BroadcastResetPipelineConfigRequest,
                               BroadcastResetPipelineConfigResponse, BroadcastResetPipelineConfigCallback>(
      IPC_FUNC_BROADCAST_RESET_PIPELINE_CONFIG);

  // broadcast load weights.
  ipc_func_proxy_->SetFuncInfo<BroadcastLoadWeightCallable, BroadcastLoadWeightRequest, BroadcastLoadWeightResponse,
                               BroadcastLoadWeightCallback>(IPC_FUNC_BROADCAST_LOAD_WEIGHT);

  // broadcast load model.
  ipc_func_proxy_->SetFuncInfo<BroadcastLoadModelCallable, BroadcastLoadModelRequest, BroadcastLoadModelResponse,
                               BroadcastLoadModelCallback>(IPC_FUNC_BROADCAST_LOAD_MODEL);

  // broadcast create block allocator manager.
  ipc_func_proxy_->SetFuncInfo<BroadcastCreateBlockManagerCallable, BroadcastCreateBlockManagerRequest,
                               BroadcastCreateBlockManagerResponse, BroadcastCreateBlockManagerCallback>(
      IPC_FUNC_BROADCAST_CREATE_BLOCK_ALLOCATOR);

  // broadcast create llm runtime.
  ipc_func_proxy_->SetFuncInfo<BroadcastCreateExecutorRuntimeCallable, BroadcastCreateExecutorRuntimeRequest,
                               BroadcastCreateExecutorRuntimeResponse, BroadcastCreateExecutorRuntimeCallback>(
      IPC_FUNC_BROADCAST_CREATE_EXECUTOR_RUNTIME);

  // broadcast schedule output.
  ipc_func_proxy_->SetFuncInfo<BroadcastScheduleOutputCallable, BroadcastScheduleOutputRequest,
                               BroadcastScheduleOutputResponse, BroadcastScheduleOutputCallback>(
      IPC_FUNC_BROADCAST_SCHEDULE_OUTPUT);

  // report sampling output.
  ipc_func_proxy_->SetFuncInfo<ReportSamplingOutputCallable, ReportSamplingOutputRequest, ReportSamplingOutputResponse,
                               ReportSamplingOutputCallback>(IPC_FUNC_REPORT_SAMPLING_OUTPUT);
}

Status IpcFuncWrapper::WaitAllIpcExecutorsReady() {
  auto callable = ipc_func_proxy_->GetSharedIpcFuncCallable<AddIpcExecutorCallable>(IPC_FUNC_ADD_IPC_EXECUTOR);
  callable->Reset(executor_num_);
  callable->Wait();

  // Make sure ipc resource removed if process crashed.
  ipc_func_proxy_->UnlinkIpcResource();
  return Status();
}

Status IpcFuncWrapper::AddIpcExcutorToEngine() {
  std::shared_ptr<IpcContext> ipc_context =
      CreateExecutor2EngineContext(IPC_FUNC_ADD_IPC_EXECUTOR, executor_id_, true, true, true, true);
  std::shared_ptr<AddIpcExecutorRequest> request = std::make_shared<AddIpcExecutorRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  return Status();
}

Status IpcFuncWrapper::SetContext(std::shared_ptr<Context> ipc_context) {
  auto callable = ipc_func_proxy_->GetSharedIpcFuncCallable<BroadcastInitDeviceCommunicationCallable>(
      IPC_FUNC_BROADCAST_INIT_DEVICE_COMMUNICTION);
  callable->SetContext(ipc_context);
  return Status();
}

Status IpcFuncWrapper::InitDeviceCommuniction() {
  auto callback = ipc_func_proxy_->GetSharedIpcFuncCallback<BroadcastInitDeviceCommunicationCallback>(
      IPC_FUNC_BROADCAST_INIT_DEVICE_COMMUNICTION);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_BROADCAST_INIT_DEVICE_COMMUNICTION, true, false, true, true);
  std::shared_ptr<BroadcastInitDeviceCommunicationRequest> request =
      std::make_shared<BroadcastInitDeviceCommunicationRequest>();
  request->nccl_uid = GenerateNCCLUniqueID();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return Status();
}

Status IpcFuncWrapper::SetEnvironment(std::shared_ptr<Environment> env) {
  auto callable = ipc_func_proxy_->GetSharedIpcFuncCallable<BroadcastResetPipelineConfigCallable>(
      IPC_FUNC_BROADCAST_RESET_PIPELINE_CONFIG);
  callable->SetEnvironment(env);
  return Status();
}

Status IpcFuncWrapper::BroadcastResetPipelineConfig(const PipelineConfig& pipeline_config) {
  auto callback = ipc_func_proxy_->GetSharedIpcFuncCallback<BroadcastResetPipelineConfigCallback>(
      IPC_FUNC_BROADCAST_RESET_PIPELINE_CONFIG);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_BROADCAST_RESET_PIPELINE_CONFIG, true, false, true, true);
  std::shared_ptr<BroadcastResetPipelineConfigRequest> request =
      std::make_shared<BroadcastResetPipelineConfigRequest>();
  request->pipeline_config = pipeline_config;
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return Status();
}

void IpcFuncWrapper::SetTcpDistributedDataCoordinator(
    std::shared_ptr<DistributedDataCoordinator> distributed_data_coordinator) {
  auto callable_listen =
      ipc_func_proxy_->GetSharedIpcFuncCallable<ListenTcpDataChannelCallable>(IPC_FUNC_LISTEN_TCP_DATA_CHANNEL);
  callable_listen->SetDistributedDataCoordinator(distributed_data_coordinator);

  auto callable_connect =
      ipc_func_proxy_->GetSharedIpcFuncCallable<ConnectTcpDataChannelCallable>(IPC_FUNC_CONNECT_TCP_DATA_CHANNEL);
  callable_connect->SetDistributedDataCoordinator(distributed_data_coordinator);
}

Status IpcFuncWrapper::ListenTcpDataChannel(std::vector<HostPort>& executor_host_ports) {
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<ListenTcpDataChannelCallback>(IPC_FUNC_LISTEN_TCP_DATA_CHANNEL);
  callback->Reset(executor_num_);
  callback->executor_host_ports.resize(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_LISTEN_TCP_DATA_CHANNEL, true, false, true, true);
  std::shared_ptr<ListenTcpDataChannelRequest> request = std::make_shared<ListenTcpDataChannelRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  executor_host_ports = callback->executor_host_ports;

  KLLM_LOG_INFO << "IpcFuncWrapper::ListenTcpDataChannel result.";
  for (size_t i = 0; i < callback->executor_host_ports.size(); ++i) {
    KLLM_LOG_INFO << "Executor id:" << i << ", host:" << callback->executor_host_ports[i].host
                  << ", port:" << callback->executor_host_ports[i].port;
  }

  return Status();
}

Status IpcFuncWrapper::ConnectTcpDataChannel(const std::vector<HostPort>& executor_downstream_host_ports) {
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<ConnectTcpDataChannelCallback>(IPC_FUNC_CONNECT_TCP_DATA_CHANNEL);
  callback->Reset(executor_num_);

  for (size_t executor_id = 0; executor_id < executor_num_; ++executor_id) {
    std::shared_ptr<IpcContext> ipc_context =
        CreateEngine2ExecutorContext(IPC_FUNC_CONNECT_TCP_DATA_CHANNEL, executor_id, true, false, true, true);
    std::shared_ptr<ConnectTcpDataChannelRequest> request = std::make_shared<ConnectTcpDataChannelRequest>();
    request->executor_downstream_host_port = executor_downstream_host_ports[executor_id];

    STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));
  }

  callback->Wait();
  return Status();
}

#ifdef ENABLE_CUDA
void IpcFuncWrapper::SetNcclDistributedDataCoordinator(
    std::shared_ptr<DistributedDataCoordinator> distributed_data_coordinator) {
  auto callable =
      ipc_func_proxy_->GetSharedIpcFuncCallable<InitNcclDataChannelCallable>(IPC_FUNC_INIT_NCCL_DATA_CHANNEL);
  callable->SetDistributedDataCoordinator(distributed_data_coordinator);
}
#endif

#ifdef ENABLE_CUDA
Status IpcFuncWrapper::ConnectNcclDataChannel(ncclUniqueId nccl_unique_id) {
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<InitNcclDataChannelCallback>(IPC_FUNC_INIT_NCCL_DATA_CHANNEL);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_INIT_NCCL_DATA_CHANNEL, true, false, true, true);
  std::shared_ptr<InitNcclDataChannelRequest> request = std::make_shared<InitNcclDataChannelRequest>();
  request->nccl_unique_id = nccl_unique_id;
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return Status();
}
#endif

void IpcFuncWrapper::SetReporterDistributedControlCoordinator(
    std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator) {
  auto callable = ipc_func_proxy_->GetSharedIpcFuncCallable<InitResultReporterChannelCallable>(
      IPC_FUNC_INIT_RESULT_REPORTER_CHANNEL);
  callable->SetDistributedControlCoordinator(distributed_control_coordinator);
}

Status IpcFuncWrapper::ConnectResultReporterChannel() {
  auto callback = ipc_func_proxy_->GetSharedIpcFuncCallback<InitResultReporterChannelCallback>(
      IPC_FUNC_INIT_RESULT_REPORTER_CHANNEL);
  callback->Reset(1);

  std::shared_ptr<IpcContext> ipc_context =
      CreateEngine2ExecutorContext(IPC_FUNC_INIT_RESULT_REPORTER_CHANNEL, 0, true, false, true, true);
  std::shared_ptr<InitResultReporterChannelRequest> request = std::make_shared<InitResultReporterChannelRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return callback->status;
}

Status IpcFuncWrapper::SetWeightInstance(std::shared_ptr<WeightInstanceInterface> model_weight) {
  auto callable =
      ipc_func_proxy_->GetSharedIpcFuncCallable<BroadcastLoadWeightCallable>(IPC_FUNC_BROADCAST_LOAD_WEIGHT);
  callable->SetWeightInstance(model_weight);
  return Status();
}

Status IpcFuncWrapper::BroadcastLoadWeight() {
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<BroadcastLoadWeightCallback>(IPC_FUNC_BROADCAST_LOAD_WEIGHT);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_BROADCAST_LOAD_WEIGHT, true, false, true, true);
  std::shared_ptr<BroadcastLoadWeightRequest> request = std::make_shared<BroadcastLoadWeightRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return callback->load_status;
}

Status IpcFuncWrapper::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  auto callable = ipc_func_proxy_->GetSharedIpcFuncCallable<BroadcastLoadModelCallable>(IPC_FUNC_BROADCAST_LOAD_MODEL);
  callable->SetModelInstance(model_instance);
  return Status();
}

Status IpcFuncWrapper::BroadcastLoadModel() {
  auto callback = ipc_func_proxy_->GetSharedIpcFuncCallback<BroadcastLoadModelCallback>(IPC_FUNC_BROADCAST_LOAD_MODEL);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_BROADCAST_LOAD_MODEL, true, false, true, true);
  std::shared_ptr<BroadcastLoadModelRequest> request = std::make_shared<BroadcastLoadModelRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return callback->load_status;
}

Status IpcFuncWrapper::SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  auto callable = ipc_func_proxy_->GetSharedIpcFuncCallable<BroadcastCreateBlockManagerCallable>(
      IPC_FUNC_BROADCAST_CREATE_BLOCK_ALLOCATOR);
  callable->SetBlockAllocatorManager(block_allocator_manager);
  return Status();
}

Status IpcFuncWrapper::BroadcastCreateBlockAllocatorManager(
    const BlockAllocatorManagerConfig& block_allocator_manager_config) {
  auto callback = ipc_func_proxy_->GetSharedIpcFuncCallback<BroadcastCreateBlockManagerCallback>(
      IPC_FUNC_BROADCAST_CREATE_BLOCK_ALLOCATOR);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_BROADCAST_CREATE_BLOCK_ALLOCATOR, true, false, true, true);
  std::shared_ptr<BroadcastCreateBlockManagerRequest> request = std::make_shared<BroadcastCreateBlockManagerRequest>();
  request->block_allocator_manager_config = block_allocator_manager_config;
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return callback->load_status;
}

Status IpcFuncWrapper::SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime) {
  auto callable = ipc_func_proxy_->GetSharedIpcFuncCallable<BroadcastCreateExecutorRuntimeCallable>(
      IPC_FUNC_BROADCAST_CREATE_EXECUTOR_RUNTIME);
  callable->SetExecutorRuntime(executor_runtime);
  return Status();
}

Status IpcFuncWrapper::BroadcastCreateExecutorRuntime() {
  auto callback = ipc_func_proxy_->GetSharedIpcFuncCallback<BroadcastCreateExecutorRuntimeCallback>(
      IPC_FUNC_BROADCAST_CREATE_EXECUTOR_RUNTIME);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_BROADCAST_CREATE_EXECUTOR_RUNTIME, true, false, true, true);
  std::shared_ptr<BroadcastCreateExecutorRuntimeRequest> request =
      std::make_shared<BroadcastCreateExecutorRuntimeRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return callback->create_status;
}

Status IpcFuncWrapper::SetScheduleOutputRecvQueue(
    std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> schedule_output_queue) {
  auto callable =
      ipc_func_proxy_->GetSharedIpcFuncCallable<BroadcastScheduleOutputCallable>(IPC_FUNC_BROADCAST_SCHEDULE_OUTPUT);
  callable->SetRecvQueue(schedule_output_queue);
  return Status();
}

Status IpcFuncWrapper::BroadcastScheduleOutput(std::shared_ptr<ScheduleOutput> schedule_output) {
  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_BROADCAST_SCHEDULE_OUTPUT, true, true, true, false);
  std::shared_ptr<BroadcastScheduleOutputRequest> request = std::make_shared<BroadcastScheduleOutputRequest>();
  request->schedule_output = schedule_output;

  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));
  return Status();
}

Status IpcFuncWrapper::SetSamplingOutputRecvQueue(
    std::shared_ptr<BlockingQueue<std::shared_ptr<SamplingOutput>>> sampling_output_queue) {
  // Make sure any callee could process it without lock.
  for (size_t executor_id = 0; executor_id < executor_num_; ++executor_id) {
    auto callable =
        ipc_func_proxy_->GetIpcFuncCallable<ReportSamplingOutputCallable>(IPC_FUNC_REPORT_SAMPLING_OUTPUT, executor_id);
    callable->SetRecvQueue(sampling_output_queue);
  }

  return Status();
}

Status IpcFuncWrapper::ReportSamplingOutput(std::shared_ptr<SamplingOutput> sampling_output) {
  if (executor_id_ != 0) {
    KLLM_LOG_INFO << "IpcFuncWrapper::ReportSamplingOutput skipped.";
    return Status();
  }

  std::shared_ptr<IpcContext> ipc_context =
      CreateExecutor2EngineContext(IPC_FUNC_REPORT_SAMPLING_OUTPUT, executor_id_, true, true, false, false);
  std::shared_ptr<ReportSamplingOutputRequest> request = std::make_shared<ReportSamplingOutputRequest>();
  request->sampling_output = sampling_output;
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));
  return Status();
}

}  // namespace ksana_llm
