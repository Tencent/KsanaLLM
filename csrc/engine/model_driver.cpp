/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "engine/model_driver.h"

#include <torch/csrc/autograd/python_variable.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <vector>

#include "batch_scheduler/global_cache_fetcher.h"
#include "distributed/control_message.h"
#include "ipc/functions/global_cache_query.h"
#include "ipc/functions/global_cache_query_done.h"
#include "multimodal/native_encoder_binding.h"
#include "profiler/profile_event.h"
#include "runtime/profile_metrics.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

class ScheduleProcessorLockGuard {
 public:
  explicit ScheduleProcessorLockGuard(ScheduleProcessorInterface& schedule_processor)
      : schedule_processor_(schedule_processor) {
    schedule_processor_.Lock();
  }

  ~ScheduleProcessorLockGuard() {
    if (must_unlock_on_destruction_) {
      schedule_processor_.Unlock();
    }
  }

  void Unlock() {
    must_unlock_on_destruction_ = false;
    schedule_processor_.Unlock();
  }

  ScheduleProcessorLockGuard(const ScheduleProcessorLockGuard&) = delete;
  ScheduleProcessorLockGuard& operator=(const ScheduleProcessorLockGuard&) = delete;

 private:
  ScheduleProcessorInterface& schedule_processor_;
  bool must_unlock_on_destruction_ = true;
};

}  // namespace

ModelDriver::ModelDriver(Channel<std::pair<Status, std::shared_ptr<Request>>>& request_queue,
                         std::shared_ptr<ScheduleOutputPool> schedule_output_pool,
                         std::shared_ptr<SamplingOutputPool> sampling_output_pool, std::shared_ptr<Context> context)
    : request_queue_(request_queue), context_(context) {
  schedule_output_pool_ = schedule_output_pool;

  sampling_output_pool_ = sampling_output_pool;
  if (sampling_output_pool_) {
    sampling_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<SamplingOutput>>>();
  }
}

void ModelDriver::SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper) {
  ipc_func_wrapper_ = ipc_func_wrapper;
}

Status ModelDriver::InitDeviceCommunication() {
  return ipc_func_wrapper_->InitDeviceCommunication(
      static_cast<int>(context_->global->GetAttentionTensorParallelSizeForCp()),
      static_cast<int>(context_->global->GetContextParallelSize()));
}

Status ModelDriver::InitCustomCommunication() { return ipc_func_wrapper_->InitCustomCommunication(); }

Status ModelDriver::InitMulticastCommunication() { return ipc_func_wrapper_->InitMulticastCommunication(); }

void ModelDriver::SetTransferEngine(std::shared_ptr<TransferEngine> transfer_engine) {
  transfer_engine_ = transfer_engine;
}

Status ModelDriver::GetDeviceMemory(size_t* device_free, size_t* device_total) {
  return ipc_func_wrapper_->GetDeviceMemory(device_free, device_total);
}

Status ModelDriver::LoadWeight() { return ipc_func_wrapper_->LoadWeight(); }

Status ModelDriver::LoadModel() {
  if (embedding_store_ && embedding_store_->IsInitialized()) {
    ipc_func_wrapper_->SetEmbeddingStore(embedding_store_->Reference());
  }
  return ipc_func_wrapper_->LoadModel();
}

Status ModelDriver::ResetPipelineConfig(const PipelineConfig& pipeline_config) {
  return ipc_func_wrapper_->ResetPipelineConfig(pipeline_config);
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

Status ModelDriver::SynchronizeEPCommunicationConfig(
    std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator) {
  KLLM_LOG_DEBUG << "Start to synchronize EP communicator config.";

  // Step 1: Get communicator config from all executors in current node
  std::vector<EPCommunicationConfig> executor_comm_configs;
  STATUS_CHECK_RETURN(ipc_func_wrapper_->GetEPCommunicationConfig(executor_comm_configs));
  KLLM_LOG_DEBUG << "Got EP communicator config from " << executor_comm_configs.size() << " executors.";

  // Step 2: Synchronize config across all nodes (master aggregates and broadcasts)
  std::vector<EPCommunicationConfig> aggregated_comm_configs;
  STATUS_CHECK_RETURN(distributed_control_coordinator->SynchronizeEPCommunicationConfig(executor_comm_configs,
                                                                                        aggregated_comm_configs));
  KLLM_LOG_DEBUG << "Synchronized EP communicator config across nodes, got " << aggregated_comm_configs.size()
                 << " entries.";

  // Step 3: Set aggregated config back to all executors in current node
  STATUS_CHECK_RETURN(ipc_func_wrapper_->SetEPCommunicationConfig(aggregated_comm_configs));
  distributed_control_coordinator->Barrier();
  KLLM_LOG_DEBUG << "EP communicator config synchronization finished.";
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

Status ModelDriver::CreateBlockManager(const BlockAllocatorManagerConfig& block_allocator_manager_config,
                                       const BlockAllocatorManagerConfig& draft_block_allocator_manager_config,
                                       const BlockAllocatorManagerConfig& swa_block_allocator_manager_config,
                                       const BlockAllocatorManagerConfig& mamba_block_allocator_manager_config) {
  return ipc_func_wrapper_->CreateBlockAllocatorManager(
      block_allocator_manager_config, draft_block_allocator_manager_config, swa_block_allocator_manager_config,
      mamba_block_allocator_manager_config);
}

Status ModelDriver::CreateExecutorRuntime(const VocabInfo& vocab_info) {
  return ipc_func_wrapper_->CreateExecutorRuntime(vocab_info);
}

void ModelDriver::SetScheduleProcessor(std::shared_ptr<ScheduleProcessorInterface> schedule_processor) {
  if (!schedule_processor) {
    KLLM_THROW("SetBatchScheduler error, nullptr found.");
  }
  schedule_processor_ = schedule_processor;
}

void ModelDriver::SetGlobalCacheRole(const std::string& role) { global_cache_role_ = role; }

// 只注入依赖；查询线程在 Start 里拉起。超时至少为 1 毫秒。
void ModelDriver::SetGlobalCachePpQuery(std::shared_ptr<DistributedControlCoordinator> coordinator,
                                        std::shared_ptr<GlobalCacheQueryCollector> collector, int fetch_timeout_ms) {
  gc_query_coordinator_ = std::move(coordinator);
  gc_query_collector_ = std::move(collector);
  gc_query_timeout_ms_ = std::max(1, fetch_timeout_ms);
}

Status ModelDriver::Start() {
  if (!context_->global->IsDistributedWorker()) {
    // Register before scheduling can publish its first result.
    ipc_func_wrapper_->SetSamplingOutputRecvQueue(sampling_output_queue_);
    request_recv_thread_ = std::unique_ptr<std::thread>(new std::thread(&ModelDriver::HandleRequestRecv, this));
    schedule_processor_->Start();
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
    if (gc_query_coordinator_ && gc_query_collector_) {
      gc_query_worker_thread_ =
          std::unique_ptr<std::thread>(new std::thread(&ModelDriver::HandleDistributedGlobalCacheQuery, this));
    }
  }

  return Status();
}

Status ModelDriver::Stop() {
  terminated_.store(true);

  schedule_processor_->Stop();

  if (sampling_output_queue_) {
    sampling_output_queue_->Stop();
  }

  if (request_recv_thread_) {
    request_recv_thread_->join();
  }
  if (schedule_thread_) {
    schedule_thread_->join();
  }
  if (schedule_update_thread_) {
    schedule_update_thread_->join();
  }
  if (gc_query_coordinator_) {
    // 先停队列，再 join Query 线程，避免 Get 阻塞 Stop。
    gc_query_coordinator_->StopGlobalCacheQueryRecv();
  }
  if (gc_query_collector_) {
    gc_query_collector_->Stop();
  }
  if (gc_query_worker_thread_) {
    gc_query_worker_thread_->join();
  }
  if (distribted_worker_thread_) {
    distribted_worker_thread_->join();
  }

  return Status();
}

Status ModelDriver::ConvertMultimodalEmbedding(std::shared_ptr<Request>& req) {
  struct Copy {
    Tensor* target;
    DataType dtype;
    std::vector<size_t> shape;
    const void* source;
  };
  std::vector<Copy> copies;
  const auto compute_copy_bytes = [](const Copy& copy, uint64_t* total_bytes) -> bool {
    uint64_t bytes = GetTypeSize(copy.dtype);
    if (bytes == 0 || copy.shape.empty()) {
      return false;
    }
    for (auto dimension : copy.shape) {
      if (dimension == 0 || dimension > std::numeric_limits<uint64_t>::max() / bytes) {
        return false;
      }
      bytes *= dimension;
    }
    *total_bytes = bytes;
    return true;
  };
  const auto materialize = [&]() -> Status {
    std::vector<uint64_t> sizes;
    sizes.reserve(copies.size());
    for (const auto& copy : copies) {
      uint64_t bytes = 0;
      if (!compute_copy_bytes(copy, &bytes)) {
        return Status(RET_INVALID_ARGUMENT, "Invalid multimodal embedding tensor shape");
      }
      sizes.push_back(bytes);
    }
    try {
      if (!embedding_store_) {
        for (size_t i = 0; i < copies.size(); ++i) {
          const auto& copy = copies[i];
          *copy.target = Tensor(MemoryLocation::LOCATION_HOST, copy.dtype, copy.shape);
          std::memcpy(copy.target->GetPtr<void>(), copy.source, sizes[i]);
        }
        return Status();
      }
      // Reserve a complete request before retaining any new allocation.
      auto allocations = embedding_store_->WaitAllocate(sizes);
      for (size_t i = 0; i < copies.size(); ++i) {
        const auto& copy = copies[i];
        const auto& allocation = allocations[i];
        std::memcpy(allocation->Data(), copy.source, sizes[i]);
        *copy.target =
            Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, copy.dtype, copy.shape, allocation->Data(),
                                       allocation, std::make_shared<EmbeddingReference>(allocation->Reference()));
      }
    } catch (const std::exception& error) {
      return Status(RET_INVALID_ARGUMENT, error.what());
    }
    return Status();
  };
  auto& refit = req->input_refit_embedding;
  if (!refit.embeddings.empty()) {
    refit.embedding_tensors.resize(refit.embeddings.size());
    for (size_t i = 0; i < refit.embeddings.size(); ++i) {
      const auto& embedding = refit.embeddings[i];
      copies.push_back({&refit.embedding_tensors[i], DataType::TYPE_FP32, {embedding.size()}, embedding.data()});
    }
    Status status = materialize();
    if (!status.OK()) {
      refit.embedding_tensors.clear();
      return status;
    }
    refit.embeddings.clear();
  } else if (!refit.embedding_bytes.empty()) {
    DataType dtype;
    if (refit.embedding_dtype == "fp16") {
      dtype = DataType::TYPE_FP16;
    } else if (refit.embedding_dtype == "bf16") {
      dtype = DataType::TYPE_BF16;
    } else {
      dtype = DataType::TYPE_FP32;
      if (refit.embedding_dtype != "fp32") {
        KLLM_LOG_WARNING << fmt::format("Invalid input refit embedding dtype: {}, use fp32 instead.",
                                        refit.embedding_dtype);
      }
    }
    const size_t elem_size = GetTypeSize(dtype);
    for (const auto& embedding : refit.embedding_bytes) {
      if (elem_size == 0 || embedding.empty() || embedding.size() % elem_size != 0) {
        return Status(RET_INVALID_ARGUMENT, "Invalid multimodal embedding byte length");
      }
    }
    refit.embedding_tensors.resize(refit.embedding_bytes.size());
    for (size_t i = 0; i < refit.embedding_bytes.size(); ++i) {
      const auto& embedding = refit.embedding_bytes[i];
      copies.push_back({&refit.embedding_tensors[i], dtype, {embedding.size() / elem_size}, embedding.data()});
    }
    Status status = materialize();
    if (!status.OK()) {
      refit.embedding_tensors.clear();
      return status;
    }
    refit.embedding_bytes.clear();
  } else if (!refit.embedding_pyobjects.empty() || !refit.additional_pyobjects.empty()) {
    py::gil_scoped_acquire acquire;
    std::vector<torch::Tensor> sources;
    int cache_hit_count = 0;
    const auto collect = [&](const std::vector<py::object>& objects, std::vector<Tensor>& tensors,
                             bool count_hits) -> Status {
      tensors.resize(objects.size());
      for (size_t i = 0; i < objects.size(); ++i) {
        if (!THPVariable_Check(objects[i].ptr())) {
          return Status(RET_INVALID_ARGUMENT, "Multimodal embedding pyobject is not a torch.Tensor");
        }
        sources.push_back(THPVariable_Unpack(objects[i].ptr()));
        auto& source = sources.back();
        bool is_cache_hit = false;
        if (ReadEmbeddingTensor(source, tensors[i], &is_cache_hit)) {
          if (count_hits && is_cache_hit) ++cache_hit_count;
          continue;
        }
        if (!source.device().is_cpu() || !source.is_contiguous()) {
          source = source.cpu().contiguous();
        }
        std::vector<size_t> shape;
        shape.reserve(source.dim());
        for (int64_t dim : source.sizes()) {
          if (dim <= 0) {
            return Status(RET_INVALID_ARGUMENT, "Invalid multimodal embedding tensor shape");
          }
          shape.push_back(static_cast<size_t>(dim));
        }
        copies.push_back({&tensors[i], GetDataTypeFromTorchType(source.scalar_type()), std::move(shape),
                          source.data_ptr()});
      }
      return Status();
    };
    try {
      Status status = collect(refit.embedding_pyobjects, refit.embedding_tensors, true);
      if (status.OK()) {
        status = collect(refit.additional_pyobjects, refit.additional_tensors, false);
      }
      if (!status.OK()) {
        refit.embedding_tensors.clear();
        refit.additional_tensors.clear();
        return status;
      }
    } catch (const std::exception& error) {
      refit.embedding_tensors.clear();
      refit.additional_tensors.clear();
      return Status(RET_INVALID_ARGUMENT, error.what());
    }
    Status status;
    {
      py::gil_scoped_release release;
      status = materialize();
    }
    if (!status.OK()) {
      refit.embedding_tensors.clear();
      refit.additional_tensors.clear();
      return status;
    }
    if (req->embedding_cache_hit_count == 0 && cache_hit_count > 0) {
      req->embedding_cache_hit_count = cache_hit_count;
    }
    refit.embedding_pyobjects.clear();
    refit.additional_pyobjects.clear();
  }
  return Status();
}

Status ModelDriver::Enqueue(std::shared_ptr<Request>& req) {
  KLLM_LOG_DEBUG << "BatchScheduler::Enqueue enqueue req id " << req->req_id;
  KLLM_LOG_DEBUG << "req id:" << req->req_id << ", input_tokens:" << Vector2Str(req->input_tokens);

  // Update `stop_token_ids` based on the config of the requested model.
  std::vector<int>& stop_token_ids = req->sampling_config.stop_token_ids;
  if (req->sampling_config.ignore_eos) {  // Ignore any end ids.
    stop_token_ids.clear();
  } else {  // Supplement the end ids in model config or generation config.
    for (int end_id : Singleton<Environment>::GetInstance()->GetBaseModelConfig()->end_ids) {
      if (std::find(stop_token_ids.begin(), stop_token_ids.end(), end_id) == stop_token_ids.end()) {
        stop_token_ids.push_back(end_id);
      }
    }
  }

  // 多模态embedding数据转换
  Status convert_status = ConvertMultimodalEmbedding(req);
  if (!convert_status.OK()) {
    KLLM_LOG_ERROR << "ConvertMultimodalEmbedding failed for req " << req->req_id << ": "
                   << convert_status.ToString();
    req->finish_status = convert_status;
    for (size_t i = 0; i < req->finisheds.size(); ++i) {
      req->finisheds[i] = true;
    }
    if (req->is_pd_v2_prefill && req->pd_v2_on_destroy) {
      req->pd_v2_on_destroy();
    }
    if (req->abort_waiter) req->abort_waiter->Notify();
    if (req->waiter) req->waiter->Notify();
    if (req->step_waiter) req->step_waiter->Notify();
    return convert_status;
  }

  std::vector<std::shared_ptr<InferRequest>> infer_request_group;
  for (size_t i = 0; i < req->output_group.size(); i++) {
    std::shared_ptr<InferRequest> infer_req = std::make_shared<InferRequest>(req, i);
    infer_request_group.push_back(infer_req);
    infer_req->kv_cache_blocks.clear();
    infer_req->block_token_num = runtime_config_.attn_backend_config.block_token_num;
    infer_req->infer_stage = InferStage::kContext;
    infer_req->step = 0;
    infer_req->kv_cached_token_num = 0;
    if (req->is_pd_v2_prefill) {
      // PD-V2 prefill 的 Request 生命周期由 PdV2PrefillCompletion 全程持有（admit 时存入
      // alive map，发送 SendPrefillComplete 时 erase 释放），因此 InferRequest 无需再额外
      // pin 住 Request。释放点恒晚于 in-flight 任务 drain，详见 pd_v2_prefill_completion.cpp。
      infer_req->pd_v2.decode_topology = req->pd_v2_decode_topology;
      if (req->pd_v2_on_destroy) {
        infer_req->AddOnDestroy(req->pd_v2_on_destroy);
      }
    }
  }

  for (auto& infer_req : infer_request_group) {
    infer_req->SetReqGroup(infer_request_group);
  }

  Status enqueue_status = schedule_processor_->AddInferRequest(infer_request_group);
  if (enqueue_status.OK()) {
    KLLM_LOG_DEBUG << "batch scheduler: added req id " << req->req_id << " and "
                   << infer_request_group[0]->input_tokens.size() << " input tokens";
  } else {
    KLLM_LOG_ERROR << "batch scheduler: add req id " << req->req_id << " and "
                   << infer_request_group[0]->input_tokens.size()
                   << " input tokens failed, message: " << enqueue_status.ToString();
    if (req->sampling_config.num_beams > 1) {
      for (auto& infer_req : infer_request_group) {
        infer_req->ClearReqGroup();
      }
    }
  }

  return enqueue_status;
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
      Enqueue(req);
    }
  }
  return Status();
}

void ModelDriver::SetInferRequestTransferMode(std::shared_ptr<ScheduleOutput> schedule_output) {
  // clear local cache, transfer in full mode.
  for (const auto& v : schedule_output->recompute_req_ids) {
    for (const int64_t& req_id : v) {
      req_ids_cache_.erase(req_id);
      KLLM_LOG_DEBUG << "Erase req " << req_id << " from local cache(recomputed).";
    }
  }

  for (const auto& v : schedule_output->finish_req_ids) {
    for (const int64_t& req_id : v) {
      req_ids_cache_.erase(req_id);
      KLLM_LOG_DEBUG << "Erase req " << req_id << " from local cache(finished).";
    }
  }

  for (auto& req : schedule_output->running_reqs) {
    bool patch_transfer = false;
    if (req_ids_cache_.count(req->req_id) == 0) {
      req_ids_cache_.insert(req->req_id);
      KLLM_LOG_DEBUG << "Cache req " << req->req_id << " to local cache.";
      patch_transfer = false;
      req->forwarding_tokens_synced_num = 0;
    } else {
      KLLM_LOG_DEBUG << "req " << req->req_id << " already in local cache.";
      patch_transfer = true;
    }
    req->patch_transfer = patch_transfer;
    // 将 patch_transfer 决策同步写入本 schedule 的 snapshot, 供异步 IPC 序列化读取
    // (避免相邻 schedule_id 覆写 req->patch_transfer, 见 InferRequestSerializationSnapshot).
    auto snap_it = schedule_output->req_serialization_snapshots.find(req->req_id);
    if (snap_it != schedule_output->req_serialization_snapshots.end()) {
      snap_it->second.patch_transfer = patch_transfer;
      snap_it->second.patch_transfer_populated = true;
    }
  }
}

void ModelDriver::DispatchBuildAheadTokens(size_t source_schedule_id, std::vector<std::pair<int64_t, int>> tokens) {
  if (tokens.empty()) {
    return;
  }
  auto token_handoff_output = std::make_shared<ScheduleOutput>();
  token_handoff_output->schedule_id = source_schedule_id;
  token_handoff_output->build_ahead_tokens = std::move(tokens);
  ipc_func_wrapper_->DispatchScheduleOutput(token_handoff_output);
}

Status ModelDriver::HandleSchedule() {
  while (!terminated_.load()) {
    // The scheduler should be blocked if no requests.
    std::shared_ptr<ScheduleResult> schedule_result;
    {
      PROFILE_EVENT_SCOPE(handle_schedule_get_next, "Engine.HandleSchedule.GetNext");
      schedule_result = schedule_processor_->GetNextScheduleResult();
    }
    if (!schedule_result || !schedule_result->schedule_output) {
      KLLM_LOG_INFO << "HandleSchedule stopped.";
      break;
    }
    std::shared_ptr<ScheduleOutput> schedule_output = schedule_result->schedule_output;

    PROFILE_EVENT_SCOPE(handle_schedule_iter, "Engine.HandleSchedule.iter");

    SetInferRequestTransferMode(schedule_output);

    // Prepare structured generator configs for Executor-side generation
    if (!schedule_output->running_reqs.empty()) {
      for (const auto& req : schedule_output->running_reqs) {
        KLLM_LOG_DEBUG << "req_id " << req->req_id
                       << ": HasConstraint=" << req->structured_generator_config.HasConstraint()
                       << ", constraint_type=" << static_cast<int>(req->structured_generator_config.constraint_type)
                       << ", constraint_spec=" << req->structured_generator_config.constraint_spec
                       << ", output_tokens_size=" << req->output_tokens.size();

        if (req->structured_generator_config.HasConstraint()) {
          // Create generator only once: when no tokens have been generated yet
          // output_tokens initially contains input_tokens, so we check if they're equal
          bool need_create = (req->output_tokens.size() == req->input_tokens.size());
          if (need_create) {
            // Set need_recreate_generator flag on the request itself
            // This will be serialized and sent to Executor
            req->need_recreate_generator = true;

            // Also add to ScheduleOutput level for backward compatibility
            schedule_output->structured_generator_configs[req->req_id] = req->structured_generator_config;
            schedule_output->need_create_generator_req_ids.insert(req->req_id);
            KLLM_LOG_DEBUG << "Marked req_id " << req->req_id << " for generator creation";
          } else {
            req->need_recreate_generator = false;
            KLLM_LOG_DEBUG << "req_id " << req->req_id << " already has output tokens, skipping generator creation";
          }
        }
      }
    }

    // PD 分离（GlobalCache prefill 角色）：调度完成、即将分发到 executor 前
    // 发送 prefill 通知，让 Router 尽早并行建立 decode 连接。
    // 仅对首次出现在调度中的 kContext 请求通知一次（compare_exchange_strong）。
    if (global_cache_role_ == "prefill") {
      for (auto& req : schedule_output->running_reqs) {
        if (req->infer_stage == InferStage::kContext && !req->is_mock_req) {
          bool expected = false;
          if (req->prefill_entering_forward.compare_exchange_strong(expected, true)) {
            req->NotifyStep();
            KLLM_LOG_DEBUG << "PD prefill notification sent for req_id=" << req->req_id;
          }
        }
      }
    }

    std::unordered_map<size_t, std::vector<std::pair<int64_t, int>>> ready_tokens_by_source_schedule;
    {
      std::lock_guard<std::mutex> guard(schedule_result_map_mutex_);
      schedule_result_map_[schedule_output->schedule_id] = schedule_result;
      for (const auto& [req_id, source_schedule_id] : schedule_output->build_ahead_dependencies) {
        // If the full result won the race, its fallback handoff was already
        // dispatched before the source ScheduleResult was erased.
        if (schedule_result_map_.count(source_schedule_id) == 0) {
          continue;
        }
        build_ahead_dependencies_[source_schedule_id].insert(req_id);
        auto source_it = pending_build_ahead_tokens_.find(source_schedule_id);
        if (source_it == pending_build_ahead_tokens_.end()) {
          continue;
        }
        auto token_it = source_it->second.find(req_id);
        const bool token_is_buffered = token_it != source_it->second.end();
        const bool is_first_delivery =
            token_is_buffered && delivered_build_ahead_tokens_[source_schedule_id].insert(req_id).second;
        if (is_first_delivery) {
          ready_tokens_by_source_schedule[source_schedule_id].emplace_back(req_id, token_it->second);
          source_it->second.erase(token_it);
        }
      }
      KLLM_LOG_DEBUG << "schedule_result insert schedule_id=" << schedule_output->schedule_id
                     << ", map_size=" << schedule_result_map_.size()
                     << ", num_reqs=" << schedule_output->running_reqs.size();
    }
    for (auto& [source_schedule_id, tokens] : ready_tokens_by_source_schedule) {
      DispatchBuildAheadTokens(source_schedule_id, std::move(tokens));
    }

    // Snapshot transfer state once so local and remote serialization paths share the same deltas.
    KLLM_CHECK(ScheduleOutputParser::SnapshotTransferState(schedule_output.get()).OK());

    // Build-ahead 直接发起 IPC dispatch，
    // 少一次 BlockingQueue Put/Get 带来的线程唤醒延迟。
    {
      PROFILE_EVENT_SCOPE(handle_schedule_dispatch, "Engine.HandleSchedule.Dispatch");
      if (schedule_output->enable_profile_metrics) {
        schedule_output->schedule_dispatch_time_ns = ModelPerfNowNs();
      }
      ipc_func_wrapper_->DispatchScheduleOutput(schedule_output);
    }
    if (context_->global->IsDistributedMaster()) {
      schedule_output_pool_->PutSendScheduleOutput(schedule_output.get());
    }

    // Release chunk N's inflight task to immediately unblock chunk N+1 in the next multi-batch.
    {
      PROFILE_EVENT_SCOPE(handle_schedule_notify_multi_batch, "Engine.HandleSchedule.NotifyNextPPMultiBatch");
      schedule_processor_->NotifyNextPPMultiBatch(schedule_result->generation_output_group.multi_batch_id,
                                                  schedule_output);
    }
  }
  return Status();
}

void ModelDriver::UpdateSamplingOutput(std::shared_ptr<SamplingOutput> sampling_output) {
  PROFILE_EVENT_SCOPE(update_sampling_total, "Engine.UpdateSamplingOutput.Total");
  if (!sampling_output->build_ahead_tokens.empty()) {
    std::vector<std::pair<int64_t, int>> ready_dependency_tokens;
    {
      std::lock_guard<std::mutex> guard(schedule_result_map_mutex_);
      const size_t source_schedule_id = sampling_output->schedule_id;
      if (schedule_result_map_.count(source_schedule_id) == 0) {
        return;
      }
      auto& pending_tokens_by_request = pending_build_ahead_tokens_[source_schedule_id];
      const auto dependency_it = build_ahead_dependencies_.find(source_schedule_id);
      for (const auto& [req_id, token] : sampling_output->build_ahead_tokens) {
        pending_tokens_by_request[req_id] = token;
        const bool dependent_step_is_registered =
            dependency_it != build_ahead_dependencies_.end() && dependency_it->second.count(req_id) != 0;
        const bool is_first_delivery =
            dependent_step_is_registered && delivered_build_ahead_tokens_[source_schedule_id].insert(req_id).second;
        if (is_first_delivery) {
          ready_dependency_tokens.emplace_back(req_id, token);
          pending_tokens_by_request.erase(req_id);
        }
      }
    }
    DispatchBuildAheadTokens(sampling_output->schedule_id, std::move(ready_dependency_tokens));
    return;
  }

  std::lock_guard<std::mutex> guard(schedule_result_map_mutex_);
  size_t schedule_id = sampling_output->schedule_id;
  auto it = schedule_result_map_.find(schedule_id);
  if (it == schedule_result_map_.end()) {
    // 高压下同 schedule_id 二次消费时勿 FATAL 打挂进程
    KLLM_LOG_ERROR << "schedule_result missing schedule_id=" << schedule_id
                   << ", map_size=" << schedule_result_map_.size()
                   << ", sampling_result_size=" << sampling_output->sampling_result.size()
                   << " (skip duplicate/stale sampling)";
    return;
  }

  std::shared_ptr<ScheduleResult> schedule_result = it->second;
  ScheduleProcessorLockGuard schedule_processor_guard(*schedule_processor_);

  // Apply executor-side failures before handing the batch back to the
  // scheduler. The scheduler owns request teardown and cache release.
  for (const auto& [req_id, status] : sampling_output->request_errors) {
    auto req_it = schedule_result->running_reqs.find(req_id);
    if (req_it != schedule_result->running_reqs.end()) {
      req_it->second->finish_status = status;
    }
  }
  sampling_output->request_errors.clear();

  // update response of request target
  for (auto& result_it : sampling_output->target_responses) {
    auto req_it = schedule_result->running_reqs.find(result_it.first);
    if (req_it != schedule_result->running_reqs.end() && req_it->second->finish_status.OK()) {
      auto req = req_it->second;
      req->response = std::move(result_it.second);
    }
  }
  sampling_output->target_responses.clear();

  // update logprobs of request target
  for (const auto& result_it : sampling_output->target_logprobs) {
    auto req_it = schedule_result->running_reqs.find(result_it.first);
    if (req_it != schedule_result->running_reqs.end() && req_it->second->finish_status.OK()) {
      auto req = req_it->second;
      req->logprobs.insert(req->logprobs.end(), result_it.second.begin(), result_it.second.end());
    }
  }
  sampling_output->target_logprobs.clear();

  // 收集需要通过transfer_engine发送token的请求
  std::vector<std::tuple<std::string, int64_t, std::vector<int>>> reqs_transfer_tokens;
  std::vector<std::pair<int64_t, int>> build_ahead_tokens;

  // update schedule state of every dp group.
  for (auto& result_it : sampling_output->sampling_result) {
    auto req_it = schedule_result->running_reqs.find(result_it.first);
    if (req_it != schedule_result->running_reqs.end() && req_it->second->finish_status.OK()) {
      GenerationResult& gen_result = result_it.second;
      if (!gen_result.generated_tokens.empty()) {
        KLLM_CHECK_WITH_INFO(context_ != nullptr && context_->global != nullptr,
                             "ModelDriver context is not initialized");
      }
      gen_result.SerializeToVector(schedule_result->generation_output_group.serialized_results[result_it.first]);
      auto req = req_it->second;
      req->generated_tokens = std::move(gen_result.generated_tokens);
      req->accepted_tokens = std::move(gen_result.accepted_tokens);
      req->draft_tokens = std::move(gen_result.draft_tokens);
      // Fallback handoff when the fast-path token was missing or arrived
      // before the dependent step registered. Also cover deps already
      // registered even if InflightCount raced down to 1.
      if (!req->generated_tokens.empty() && context_->global->GetWorldSize() > 1) {
        const bool dependency_is_registered = build_ahead_dependencies_[schedule_id].count(req->req_id) != 0;
        const bool newer_inflight_step_is_staged = req->GetInflightCount() > 1 && req->StageGenerationResult();
        const bool dependent_step_exists = newer_inflight_step_is_staged || dependency_is_registered;
        const bool is_first_delivery =
            dependent_step_exists && delivered_build_ahead_tokens_[schedule_id].insert(req->req_id).second;
        if (is_first_delivery) {
          build_ahead_tokens.emplace_back(req->req_id, req->generated_tokens[0]);
        }
      }

      // 如果有transfer_engine，准备发送token数据
      if (transfer_engine_ && transfer_engine_->GetGroupRole() == GroupRole::PREFILL) {
        std::vector<int> draft_tokens = req->draft_tokens.GetDraftTokens();
        // {generated_tokens.size(), generated_tokens, draft_tokens.size(), draft_tokens}
        std::vector<int> send_tokens(MAX_TRANSFER_TOKENS, -1);
        send_tokens[0] = req->generated_tokens.size();
        std::copy(req->generated_tokens.begin(), req->generated_tokens.end(), send_tokens.begin() + 1);
        send_tokens[req->generated_tokens.size() + 1] = draft_tokens.size();
        if (draft_tokens.size() > 0) {
          std::copy(draft_tokens.begin(), draft_tokens.end(), send_tokens.begin() + 2 + req->generated_tokens.size());
        }
        KLLM_LOG_DEBUG << "UpdateSamplingOutput: prepare to send tokens for req " << req->req_id
                       << ", send tokens: " << Vector2Str(send_tokens);
        reqs_transfer_tokens.emplace_back(req->kv_comm_group_key, req->req_id, send_tokens);
      }
    }
  }
  schedule_processor_guard.Unlock();

  if (!build_ahead_tokens.empty()) {
    DispatchBuildAheadTokens(schedule_id, std::move(build_ahead_tokens));
  }

  // SamplingOutput 已带 batch 级 ProfileMetrics（executor HandlePostprocess 写入，IPC 编解码保留）。
  // GenerationOutputGroup 是调度器侧入口；不转发则 ModelPerf 只会记下空 round。
  if (sampling_output->has_profile_metrics) {
    schedule_result->generation_output_group.has_profile_metrics = true;
    schedule_result->generation_output_group.profile_metrics = sampling_output->profile_metrics;
  }

  {
    PROFILE_EVENT_SCOPE(update_sampling_notify, "Engine.UpdateSamplingOutput.NotifyScheduler");
    schedule_processor_->UpdateWithGenerationResult(schedule_result->generation_output_group);
  }

  // 使用transfer_engine发送所有收集到的token
  if (transfer_engine_ && !reqs_transfer_tokens.empty()) {
    transfer_engine_->Send(reqs_transfer_tokens);
    KLLM_LOG_DEBUG << "UpdateSamplingOutput: sent tokens for " << reqs_transfer_tokens.size() << " requests";
  }

  schedule_result_map_.erase(it);
  pending_build_ahead_tokens_.erase(schedule_id);
  build_ahead_dependencies_.erase(schedule_id);
  delivered_build_ahead_tokens_.erase(schedule_id);
  KLLM_LOG_DEBUG << "schedule_result erase schedule_id=" << schedule_id << ", map_size=" << schedule_result_map_.size();
}

Status ModelDriver::HandleScheduleUpdate() {
  if (sampling_output_queue_ == nullptr) {
    throw std::runtime_error("HandleScheduleUpdate error, sampling_output_queue is nullptr.");
  }

  while (!terminated_.load()) {
    std::shared_ptr<SamplingOutput> sampling_output;
    {
      PROFILE_EVENT_SCOPE(update_queue_get, "Engine.HandleScheduleUpdate.QueueGet");
      sampling_output = sampling_output_queue_->Get();
    }
    if (!sampling_output) {
      KLLM_LOG_INFO << "HandleScheduleUpdate stopped.";
      break;
    }

    PROFILE_EVENT_SCOPE(update_iter, "Engine.HandleScheduleUpdate.iter");
    if (!context_->global->IsDistributedWorker()) {
      UpdateSamplingOutput(sampling_output);
    }
  }
  return Status();
}

Status ModelDriver::HandleDistributedScheduleOutput() {
  if (!context_->global->IsDistributedWorker()) {
    return Status(RET_INVALID_ARGUMENT, "HandleDistributedScheduleOutput only for distributed worker.");
  }

  while (!terminated_.load()) {
    Packet* serialized_packet = schedule_output_pool_->GetRecvSerializedPacket();
    if (!serialized_packet) {
      KLLM_LOG_INFO << "HandleDistributedScheduleOutput stopped.";
      break;
    }

    ipc_func_wrapper_->DispatchScheduleOutput(serialized_packet);

    // DO NOT forget this.
    free(serialized_packet);
  }

  return Status();
}

// 包头节点号只给日志，实际用本机 GetNodeRank()；回包前把本机卡号换成全局编号。超时的部分结果也回。
Status ModelDriver::HandleDistributedGlobalCacheQuery() {
  if (!context_->global->IsDistributedWorker() || !gc_query_coordinator_ || !gc_query_collector_ ||
      !ipc_func_wrapper_) {
    return Status();
  }
  const int tp_size = static_cast<int>(std::max<size_t>(1, context_->global->GetAttentionTensorParallelSize()));
  // 包头节点号可能与本机不一致；Mooncake key 和全局卡号一律用运行时 rank。
  const int pp_rank = static_cast<int>(context_->global->GetNodeRank());

  while (!terminated_.load()) {
    Packet* pkt = gc_query_coordinator_->GetRecvGlobalCacheQueryPacket();
    if (pkt == nullptr) {
      KLLM_LOG_INFO << "HandleDistributedGlobalCacheQuery stopped.";
      break;
    }
    int pkt_pp = 0;
    int pkt_tp = 0;
    GlobalCacheQueryRequest query;
    Status st = DeserializeGlobalCachePpQuery(pkt->body, &pkt_pp, &pkt_tp, &query);
    if (!st.OK()) {
      KLLM_LOG_ERROR << "deserialize global cache query failed, " << st.GetMessage();
      free(pkt);
      continue;
    }
    KLLM_LOG_INFO << "recv global cache query, req_id=" << query.req_id << ", node_rank=" << pp_rank
                  << ", pkt_pp=" << pkt_pp << ", pkt_tp=" << pkt_tp << ", kv_blocks=" << query.kv_cache_block_ids.size()
                  << ", swa_blocks=" << query.swa_kv_cache_block_ids.size();

    gc_query_collector_->Begin(query.req_id, tp_size);
    for (int local_id = 0; local_id < tp_size; ++local_id) {
      Status dispatch_status = ipc_func_wrapper_->DispatchGlobalCacheQuery(
          local_id, query.req_id, query.token_ids, query.local_cached_len, query.block_size, query.kv_cache_block_ids,
          query.swa_kv_cache_block_ids, query.swa_block_idx_offsets, query.swa_window_block_num, query.max_cached_len);
      if (!dispatch_status.OK()) {
        KLLM_LOG_ERROR << "dispatch global cache query failed, req_id=" << query.req_id << ", local_id=" << local_id
                       << ", " << dispatch_status.GetMessage();
        GlobalCacheQueryResult fail;
        fail.req_id = query.req_id;
        fail.device_id = local_id;
        fail.success = false;
        gc_query_collector_->OnDeviceComplete(fail);
      }
    }
    auto results = gc_query_collector_->Wait(query.req_id, gc_query_timeout_ms_);
    // IPC 报的是本机卡号；Fetcher 按全局卡号收齐，回包前必须换成全局编号。
    for (auto& result : results) {
      if (result.device_id >= 0 && result.device_id < tp_size) {
        result.device_id = pp_rank * tp_size + result.device_id;
      }
    }
    std::vector<uint8_t> body;
    Status ser = SerializeGlobalCacheQueryResults(results, &body);
    if (ser.OK()) {
      gc_query_coordinator_->SendGlobalCacheQueryResponse(body);
    } else {
      KLLM_LOG_ERROR << "serialize global cache query response failed, req_id=" << query.req_id << ", "
                     << ser.GetMessage();
    }
    free(pkt);
  }
  return Status();
}

Status ModelDriver::HandleDistributedSamplingOutput() {
  if (!context_->global->IsDistributedMaster()) {
    return Status(RET_INVALID_ARGUMENT, "HandleDistributedSamplingOutput only for distributed master.");
  }

  while (!terminated_.load()) {
    SamplingOutput* sampling_output = sampling_output_pool_->GetRecvSamplingOutput();
    if (!sampling_output) {
      KLLM_LOG_INFO << "HandleDistributedSamplingOutput stopped.";
      break;
    }

    auto nop_deleter = [](SamplingOutput* p) {};
    std::shared_ptr<SamplingOutput> shared_sampling_output(sampling_output, nop_deleter);
    sampling_output_queue_->Put(shared_sampling_output);
  }

  return Status();
}

}  // namespace ksana_llm
