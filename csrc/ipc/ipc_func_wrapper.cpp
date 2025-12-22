/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/ipc_func_wrapper.h"

#include "ipc/core/ipc_func_types.h"
#include "ipc/functions/add_executor.h"
#include "ipc/functions/connect_nccl_data_channel.h"
#include "ipc/functions/connect_tcp_data_channel.h"
#include "ipc/functions/create_block_manager.h"
#include "ipc/functions/create_executor_runtime.h"
#include "ipc/functions/dispatch_schdule_output.h"
#include "ipc/functions/init_custom_communication.h"
#include "ipc/functions/init_device_communication.h"
#include "ipc/functions/init_reporter_channel.h"
#include "ipc/functions/listen_tcp_data_channel.h"
#include "ipc/functions/load_model.h"
#include "ipc/functions/load_weight.h"
#include "ipc/functions/report_layer_progress.h"
#include "ipc/functions/report_sampling_output.h"
#include "ipc/functions/reset_pipeline_config.h"
#include "utils/status.h"

enum {
  IPC_FUNC_ADD_EXECUTOR = 0,
  IPC_FUNC_LOAD_WEIGHT,
  IPC_FUNC_LOAD_MODEL,

  IPC_FUNC_RESET_PIPELINE_CONFIG,
  IPC_FUNC_CREATE_BLOCK_ALLOCATOR,
  IPC_FUNC_CREATE_EXECUTOR_RUNTIME,

  IPC_FUNC_DISPATCH_SCHEDULE_OUTPUT,
  IPC_FUNC_REPORT_SAMPLING_OUTPUT,
  IPC_FUNC_REPORT_LAYER_PROGRESS,

  IPC_FUNC_INIT_DEVICE_COMMUNICATION,
  IPC_FUNC_INIT_CUSTOM_COMMUNICATION,
  IPC_FUNC_LISTEN_TCP_DATA_CHANNEL,
  IPC_FUNC_CONNECT_TCP_DATA_CHANNEL,
  IPC_FUNC_CONNECT_NCCL_DATA_CHANNEL,
  IPC_FUNC_INIT_REPORTER_CHANNEL,
};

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
  ipc_func_proxy_->SetFuncInfo<AddExecutorCallable, AddExecutorRequest, AddExecutorResponse, AddExecutorCallback>(
      IPC_FUNC_ADD_EXECUTOR);

  // broadcast init device communications.
  ipc_func_proxy_->SetFuncInfo<InitDeviceCommunicationCallable, InitDeviceCommunicationRequest,
                               InitDeviceCommunicationResponse, InitDeviceCommunicationCallback>(
      IPC_FUNC_INIT_DEVICE_COMMUNICATION);

  // broadcast init custom communications.
  ipc_func_proxy_->SetFuncInfo<InitCustomCommunicationCallable, InitCustomCommunicationRequest,
                               InitCustomCommunicationResponse, InitCustomCommunicationCallback>(
      IPC_FUNC_INIT_CUSTOM_COMMUNICATION);

  // tcp data channel
  ipc_func_proxy_->SetFuncInfo<ListenTcpDataChannelCallable, ListenTcpDataChannelRequest, ListenTcpDataChannelResponse,
                               ListenTcpDataChannelCallback>(IPC_FUNC_LISTEN_TCP_DATA_CHANNEL);
  ipc_func_proxy_->SetFuncInfo<ConnectTcpDataChannelCallable, ConnectTcpDataChannelRequest,
                               ConnectTcpDataChannelResponse, ConnectTcpDataChannelCallback>(
      IPC_FUNC_CONNECT_TCP_DATA_CHANNEL);

  // nccl data channel
  ipc_func_proxy_->SetFuncInfo<ConnectNcclDataChannelCallable, ConnectNcclDataChannelRequest,
                               ConnectNcclDataChannelResponse, ConnectNcclDataChannelCallback>(
      IPC_FUNC_CONNECT_NCCL_DATA_CHANNEL);

  // result reporter channel
  ipc_func_proxy_->SetFuncInfo<InitReporterChannelCallable, InitReporterChannelRequest, InitReporterChannelResponse,
                               InitReporterChannelCallback>(IPC_FUNC_INIT_REPORTER_CHANNEL);

  // broadcast reset pipeline config.
  ipc_func_proxy_->SetFuncInfo<ResetPipelineConfigCallable, ResetPipelineConfigRequest, ResetPipelineConfigResponse,
                               ResetPipelineConfigCallback>(IPC_FUNC_RESET_PIPELINE_CONFIG);

  // broadcast load weights.
  ipc_func_proxy_->SetFuncInfo<LoadWeightCallable, LoadWeightRequest, LoadWeightResponse, LoadWeightCallback>(
      IPC_FUNC_LOAD_WEIGHT);

  // broadcast load model.
  ipc_func_proxy_->SetFuncInfo<LoadModelCallable, LoadModelRequest, LoadModelResponse, LoadModelCallback>(
      IPC_FUNC_LOAD_MODEL);

  // broadcast create block allocator manager.
  ipc_func_proxy_->SetFuncInfo<CreateBlockManagerCallable, CreateBlockManagerRequest, CreateBlockManagerResponse,
                               CreateBlockManagerCallback>(IPC_FUNC_CREATE_BLOCK_ALLOCATOR);

  // broadcast create llm runtime.
  ipc_func_proxy_->SetFuncInfo<CreateExecutorRuntimeCallable, CreateExecutorRuntimeRequest,
                               CreateExecutorRuntimeResponse, CreateExecutorRuntimeCallback>(
      IPC_FUNC_CREATE_EXECUTOR_RUNTIME);

  // broadcast schedule output.
  ipc_func_proxy_->SetFuncInfo<DispatchScheduleOutputCallable, DispatchScheduleOutputRequest,
                               DispatchScheduleOutputResponse, DispatchScheduleOutputCallback>(
      IPC_FUNC_DISPATCH_SCHEDULE_OUTPUT);

  // report sampling output.
  ipc_func_proxy_->SetFuncInfo<ReportSamplingOutputCallable, ReportSamplingOutputRequest, ReportSamplingOutputResponse,
                               ReportSamplingOutputCallback>(IPC_FUNC_REPORT_SAMPLING_OUTPUT);

  // report layer progress.
  ipc_func_proxy_->SetFuncInfo<ReportLayerProgressCallable, ReportLayerProgressRequest, ReportLayerProgressResponse,
                               ReportLayerProgressCallback>(IPC_FUNC_REPORT_LAYER_PROGRESS);
}

Status IpcFuncWrapper::WaitAllExecutorsReady() {
  auto callable = ipc_func_proxy_->GetSharedIpcFuncCallable<AddExecutorCallable>(IPC_FUNC_ADD_EXECUTOR);
  callable->Reset(executor_num_);
  callable->Wait();

  // Make sure ipc resource removed if process crashed.
  ipc_func_proxy_->UnlinkIpcResource();
  return Status();
}

Status IpcFuncWrapper::AddExecutor() {
  std::shared_ptr<IpcContext> ipc_context =
      CreateExecutor2EngineContext(IPC_FUNC_ADD_EXECUTOR, executor_id_, true, true, true, true);
  std::shared_ptr<AddExecutorRequest> request = std::make_shared<AddExecutorRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  return Status();
}

Status IpcFuncWrapper::SetDeviceCommunicationContext(std::shared_ptr<Context> context) {
  auto callable =
      ipc_func_proxy_->GetSharedIpcFuncCallable<InitDeviceCommunicationCallable>(IPC_FUNC_INIT_DEVICE_COMMUNICATION);
  callable->SetContext(context);
  return Status();
}

Status IpcFuncWrapper::InitDeviceCommunication() {
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<InitDeviceCommunicationCallback>(IPC_FUNC_INIT_DEVICE_COMMUNICATION);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_INIT_DEVICE_COMMUNICATION, true, false, true, true);
  std::shared_ptr<InitDeviceCommunicationRequest> request = std::make_shared<InitDeviceCommunicationRequest>();
  request->nccl_uid = GenerateNCCLUniqueID();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return Status();
}

Status IpcFuncWrapper::SetCustomCommunicationContext(std::shared_ptr<Context> context) {
  auto callable =
      ipc_func_proxy_->GetSharedIpcFuncCallable<InitCustomCommunicationCallable>(IPC_FUNC_INIT_CUSTOM_COMMUNICATION);
  callable->SetContext(context);
  return Status();
}

Status IpcFuncWrapper::InitCustomCommunication(std::shared_ptr<Context> context) {
#ifdef ENABLE_CUDA
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<InitCustomCommunicationCallback>(IPC_FUNC_INIT_CUSTOM_COMMUNICATION);
  std::array<std::vector<cudaIpcMemHandle_t>, kCustomIpcHandleCount> ipc_handles;
  for (auto& ipc_handle : ipc_handles) {
    ipc_handle.resize(executor_num_);
  }
  callback->SetCustomCommunicationIpcHandles(ipc_handles.data());

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_INIT_CUSTOM_COMMUNICATION, true, false, true, true);
  std::shared_ptr<InitCustomCommunicationRequest> request = std::make_shared<InitCustomCommunicationRequest>();

  // First call: the executor sends its own IPC handle to the engine
  callback->Reset(executor_num_);
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));
  callback->Wait();

  // Second call: the engine sends all IPC handles to each executor
  callback->Reset(executor_num_);
  request->ipc_handles = std::move(ipc_handles);
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));
  callback->Wait();
#endif
  return Status();
}

Status IpcFuncWrapper::SetPipelineConfigEnvironment(std::shared_ptr<Environment> env) {
  auto callable =
      ipc_func_proxy_->GetSharedIpcFuncCallable<ResetPipelineConfigCallable>(IPC_FUNC_RESET_PIPELINE_CONFIG);
  callable->SetEnvironment(env);
  return Status();
}

Status IpcFuncWrapper::ResetPipelineConfig(const PipelineConfig& pipeline_config) {
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<ResetPipelineConfigCallback>(IPC_FUNC_RESET_PIPELINE_CONFIG);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_RESET_PIPELINE_CONFIG, true, false, true, true);
  std::shared_ptr<ResetPipelineConfigRequest> request = std::make_shared<ResetPipelineConfigRequest>();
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
      ipc_func_proxy_->GetSharedIpcFuncCallable<ConnectNcclDataChannelCallable>(IPC_FUNC_CONNECT_NCCL_DATA_CHANNEL);
  callable->SetDistributedDataCoordinator(distributed_data_coordinator);
}
#endif

#ifdef ENABLE_CUDA
Status IpcFuncWrapper::ConnectNcclDataChannel(ncclUniqueId nccl_unique_id) {
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<ConnectNcclDataChannelCallback>(IPC_FUNC_CONNECT_NCCL_DATA_CHANNEL);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_CONNECT_NCCL_DATA_CHANNEL, true, false, true, true);
  std::shared_ptr<ConnectNcclDataChannelRequest> request = std::make_shared<ConnectNcclDataChannelRequest>();
  request->nccl_unique_id = nccl_unique_id;
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return Status();
}
#endif

void IpcFuncWrapper::SetReporterDistributedControlCoordinator(
    std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator) {
  auto callable =
      ipc_func_proxy_->GetSharedIpcFuncCallable<InitReporterChannelCallable>(IPC_FUNC_INIT_REPORTER_CHANNEL);
  callable->SetDistributedControlCoordinator(distributed_control_coordinator);
}

Status IpcFuncWrapper::ConnectResultReporterChannel() {
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<InitReporterChannelCallback>(IPC_FUNC_INIT_REPORTER_CHANNEL);
  callback->Reset(1);

  std::shared_ptr<IpcContext> ipc_context =
      CreateEngine2ExecutorContext(IPC_FUNC_INIT_REPORTER_CHANNEL, 0, true, false, true, true);
  std::shared_ptr<InitReporterChannelRequest> request = std::make_shared<InitReporterChannelRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return callback->status;
}

Status IpcFuncWrapper::SetWeightInstance(std::shared_ptr<WeightInstanceInterface> model_weight) {
  auto callable = ipc_func_proxy_->GetSharedIpcFuncCallable<LoadWeightCallable>(IPC_FUNC_LOAD_WEIGHT);
  callable->SetWeightInstance(model_weight);
  return Status();
}

Status IpcFuncWrapper::LoadWeight() {
  auto callback = ipc_func_proxy_->GetSharedIpcFuncCallback<LoadWeightCallback>(IPC_FUNC_LOAD_WEIGHT);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context = CreateBroadcastContext(IPC_FUNC_LOAD_WEIGHT, true, false, true, true);
  std::shared_ptr<LoadWeightRequest> request = std::make_shared<LoadWeightRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return callback->load_status;
}

Status IpcFuncWrapper::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  auto callable = ipc_func_proxy_->GetSharedIpcFuncCallable<LoadModelCallable>(IPC_FUNC_LOAD_MODEL);
  callable->SetModelInstance(model_instance);
  return Status();
}

Status IpcFuncWrapper::LoadModel() {
  auto callback = ipc_func_proxy_->GetSharedIpcFuncCallback<LoadModelCallback>(IPC_FUNC_LOAD_MODEL);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context = CreateBroadcastContext(IPC_FUNC_LOAD_MODEL, true, false, true, true);
  std::shared_ptr<LoadModelRequest> request = std::make_shared<LoadModelRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return callback->load_status;
}

Status IpcFuncWrapper::SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  auto callable =
      ipc_func_proxy_->GetSharedIpcFuncCallable<CreateBlockManagerCallable>(IPC_FUNC_CREATE_BLOCK_ALLOCATOR);
  callable->SetBlockAllocatorManager(block_allocator_manager);
  return Status();
}

Status IpcFuncWrapper::CreateBlockAllocatorManager(const BlockAllocatorManagerConfig& block_allocator_manager_config) {
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<CreateBlockManagerCallback>(IPC_FUNC_CREATE_BLOCK_ALLOCATOR);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_CREATE_BLOCK_ALLOCATOR, true, false, true, true);
  std::shared_ptr<CreateBlockManagerRequest> request = std::make_shared<CreateBlockManagerRequest>();
  request->block_allocator_manager_config = block_allocator_manager_config;
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return callback->load_status;
}

Status IpcFuncWrapper::SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime) {
  auto callable =
      ipc_func_proxy_->GetSharedIpcFuncCallable<CreateExecutorRuntimeCallable>(IPC_FUNC_CREATE_EXECUTOR_RUNTIME);
  callable->SetExecutorRuntime(executor_runtime);
  return Status();
}

Status IpcFuncWrapper::CreateExecutorRuntime() {
  auto callback =
      ipc_func_proxy_->GetSharedIpcFuncCallback<CreateExecutorRuntimeCallback>(IPC_FUNC_CREATE_EXECUTOR_RUNTIME);
  callback->Reset(executor_num_);

  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_CREATE_EXECUTOR_RUNTIME, true, false, true, true);
  std::shared_ptr<CreateExecutorRuntimeRequest> request = std::make_shared<CreateExecutorRuntimeRequest>();
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));

  callback->Wait();
  return callback->create_status;
}

Status IpcFuncWrapper::SetScheduleOutputRecvQueue(
    std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> schedule_output_queue) {
  auto callable =
      ipc_func_proxy_->GetSharedIpcFuncCallable<DispatchScheduleOutputCallable>(IPC_FUNC_DISPATCH_SCHEDULE_OUTPUT);
  callable->SetRecvQueue(schedule_output_queue);
  return Status();
}

Status IpcFuncWrapper::DispatchScheduleOutput(std::shared_ptr<ScheduleOutput> schedule_output) {
  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_DISPATCH_SCHEDULE_OUTPUT, true, true, true, false);
  std::shared_ptr<DispatchScheduleOutputRequest> request = std::make_shared<DispatchScheduleOutputRequest>();
  request->schedule_output = schedule_output;
  request->serialized_packet = nullptr;

  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));
  return Status();
}

Status IpcFuncWrapper::DispatchScheduleOutput(Packet* serialized_packet) {
  std::shared_ptr<IpcContext> ipc_context =
      CreateBroadcastContext(IPC_FUNC_DISPATCH_SCHEDULE_OUTPUT, true, true, true, false);
  std::shared_ptr<DispatchScheduleOutputRequest> request = std::make_shared<DispatchScheduleOutputRequest>();
  request->schedule_output = nullptr;
  request->serialized_packet = serialized_packet;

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
  std::shared_ptr<IpcContext> ipc_context =
      CreateExecutor2EngineContext(IPC_FUNC_REPORT_SAMPLING_OUTPUT, executor_id_, true, true, false, false);
  std::shared_ptr<ReportSamplingOutputRequest> request = std::make_shared<ReportSamplingOutputRequest>();
  request->sampling_output = sampling_output;
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));
  return Status();
}

Status IpcFuncWrapper::SetLayerProgressRecvQueue(
    std::shared_ptr<BlockingQueue<LayerProgressInfo>> layer_progress_queue) {
  // Make sure any callee could process it without lock.
  for (size_t executor_id = 0; executor_id < executor_num_; ++executor_id) {
    auto callable =
        ipc_func_proxy_->GetIpcFuncCallable<ReportLayerProgressCallable>(IPC_FUNC_REPORT_LAYER_PROGRESS, executor_id);
    callable->SetRecvQueue(layer_progress_queue);
  }

  return Status();
}

Status IpcFuncWrapper::ReportLayerProgress(int device_id, int layer_index) {
  std::shared_ptr<IpcContext> ipc_context =
      CreateExecutor2EngineContext(IPC_FUNC_REPORT_LAYER_PROGRESS, executor_id_, true, true, false, false);
  std::shared_ptr<ReportLayerProgressRequest> request = std::make_shared<ReportLayerProgressRequest>();
  request->device_id = device_id;
  request->layer_index = layer_index;
  KLLM_LOG_DEBUG << "ReportLayerProgress, device_id: " << device_id << ", layer_index: " << layer_index;
  STATUS_CHECK_RETURN(ipc_func_proxy_->Invoke(request.get(), nullptr, ipc_context.get()));
  return Status();
}

}  // namespace ksana_llm
