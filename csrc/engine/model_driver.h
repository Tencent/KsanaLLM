/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <atomic>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "batch_scheduler/schedule_processor_interface.h"
#include "distributed/distributed_control_coordinator.h"
#include "ipc/ipc_func_wrapper.h"
#include "runtime/sampling_output.h"
#include "runtime/schedule_output.h"
#include "transfer/transfer_engine.h"
#include "utils/blocking_queue.h"
#include "utils/channel.h"
#include "utils/request.h"
#include "utils/status.h"

namespace ksana_llm {

class GlobalCacheQueryCollector;
class EmbeddingStore;

// Used to manage all engine threads and queues.
class ModelDriver {
 public:
  ModelDriver(Channel<std::pair<Status, std::shared_ptr<Request>>>& request_queue,
              std::shared_ptr<ScheduleOutputPool> schedule_output_pool,
              std::shared_ptr<SamplingOutputPool> sampling_output_pool, std::shared_ptr<Context> context);

  void SetEmbeddingStore(std::shared_ptr<EmbeddingStore> value) { embedding_store_ = std::move(value); }

  void SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper);

  // Set transfer engine for token transmission
  void SetTransferEngine(std::shared_ptr<TransferEngine> transfer_engine);

  // Initialize communication between multiple devices such as nccl.
  Status InitDeviceCommunication();
  Status GetDeviceMemory(size_t* device_free, size_t* device_total);

  // Initialize custom communication.
  Status InitCustomCommunication();

  // Initialize multicast communication.
  Status InitMulticastCommunication();

  // Load weight and model, blocked until all executor finished.
  Status LoadWeight();
  Status LoadModel();

  // Reset pipeline config on executor process.
  Status ResetPipelineConfig(const PipelineConfig& pipeline_config);

  void SetRuntimeConfigAndFetchModelConfig(const RuntimeConfig& runtime_config) {
    runtime_config_ = runtime_config;
  }

  // Build data communications between executors.
  Status ConnectDataChannels(std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator);

  // Synchronize EP communicator config across all nodes.
  // Get config from executors, synchronize across nodes, and set back to executors.
  Status SynchronizeEPCommunicationConfig(
      std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator);

  // Create control channel used for result report.
  Status InitializeResultReporter(std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator);

  // Create block manager on executor process.
  // Optional maps are empty when their independent device pool is disabled.
  Status CreateBlockManager(const BlockAllocatorManagerConfig& block_allocator_manager_config,
                            const BlockAllocatorManagerConfig& draft_block_allocator_manager_config = {},
                            const BlockAllocatorManagerConfig& swa_block_allocator_manager_config = {},
                            const BlockAllocatorManagerConfig& mamba_block_allocator_manager_config = {});

  // Create executor runtime on executor process.
  Status CreateExecutorRuntime(const VocabInfo& vocab_info);

  // Start driver, all worker threads should be ready.
  Status Start();

  // Stop driver, all thread must exit gracefully.
  Status Stop();

  void SetScheduleProcessor(std::shared_ptr<ScheduleProcessorInterface> schedule_processor);

  // PD 分离：设置 GlobalCache 角色（"prefill" / "decode" / ""）
  void SetGlobalCacheRole(const std::string& role);

  // Worker：独立线程处理准入阶段查询。不走 Schedule 通道。
  // block id 只用包里 master 下发的那套；包头节点号只给日志，实际用本机 GetNodeRank()。
  void SetGlobalCachePpQuery(std::shared_ptr<DistributedControlCoordinator> coordinator,
                             std::shared_ptr<GlobalCacheQueryCollector> collector, int fetch_timeout_ms);

 private:
  Status Enqueue(std::shared_ptr<Request>& req);
  void UpdateSamplingOutput(std::shared_ptr<SamplingOutput> sampling_output);
  Status HandleRequestRecv();
  Status HandleSchedule();
  Status HandleScheduleUpdate();

  // For distributed worker only.
  Status HandleDistributedScheduleOutput();
  // 收齐本机各卡后，把本机卡号换成全局编号再回包；超时的部分结果也回，缺的卡由 master 超时收尾。
  Status HandleDistributedGlobalCacheQuery();

  // For distributed master only.
  Status HandleDistributedSamplingOutput();

  void SetInferRequestTransferMode(std::shared_ptr<ScheduleOutput> schedule_output);
  void DispatchBuildAheadTokens(size_t source_schedule_id, std::vector<std::pair<int64_t, int>> tokens);

  // Convert multimodal embedding data from py::object to torch::Tensor
  Status ConvertMultimodalEmbedding(std::shared_ptr<Request>& req);

 private:
  std::shared_ptr<EmbeddingStore> embedding_store_;

  // The channel used to pass request from endpoint.
  Channel<std::pair<Status, std::shared_ptr<Request>>>& request_queue_;
  std::shared_ptr<Context> context_ = nullptr;

  // The ipc func wrapper, used to invoke functions between processes.
  std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper_ = nullptr;

  // Transfer engine for token transmission between prefill and decode nodes
  std::shared_ptr<TransferEngine> transfer_engine_ = nullptr;

  std::shared_ptr<ScheduleProcessorInterface> schedule_processor_ = nullptr;

  // <schedule_id, ScheduleResult>
  std::unordered_map<size_t, std::shared_ptr<ScheduleResult>> schedule_result_map_;
  // Sampled tokens that arrived before their dependent schedule was registered:
  // source schedule_id -> request_id -> sampled token.
  std::unordered_map<size_t, std::unordered_map<int64_t, int>> pending_build_ahead_tokens_;
  // Requests whose next scheduled step consumes a token from each source schedule_id.
  std::unordered_map<size_t, std::unordered_set<int64_t>> build_ahead_dependencies_;
  // Per-source request IDs already sent to the first pipeline stage; this
  // deduplicates the early sampling message and the full-result fallback.
  std::unordered_map<size_t, std::unordered_set<int64_t>> delivered_build_ahead_tokens_;
  std::mutex schedule_result_map_mutex_;

  // object pool of schedule and sampling output buffer.
  std::shared_ptr<ScheduleOutputPool> schedule_output_pool_ = nullptr;
  std::shared_ptr<SamplingOutputPool> sampling_output_pool_ = nullptr;

  // Recv incoming requests to schedule queue.
  std::unique_ptr<std::thread> request_recv_thread_ = nullptr;

  // The Schedule() function should be blocking.
  std::unique_ptr<std::thread> schedule_thread_ = nullptr;

  // Recv schedule output from master and send to executor.
  std::unique_ptr<std::thread> distribted_worker_thread_ = nullptr;

  // Recv sampling output from last worker and update schedule state.
  std::unique_ptr<std::thread> distribted_master_thread_ = nullptr;

  // Worker 查询线程独立于 Schedule；Stop 须先停队列再 join。
  std::unique_ptr<std::thread> gc_query_worker_thread_ = nullptr;
  std::shared_ptr<DistributedControlCoordinator> gc_query_coordinator_;
  std::shared_ptr<GlobalCacheQueryCollector> gc_query_collector_;
  int gc_query_timeout_ms_ = 5000;

  std::unique_ptr<std::thread> schedule_update_thread_ = nullptr;
  std::shared_ptr<BlockingQueue<std::shared_ptr<SamplingOutput>>> sampling_output_queue_ = nullptr;

  std::atomic<bool> terminated_ = false;

  RuntimeConfig runtime_config_;

  // PD 分离：GlobalCache 角色，"prefill" 时在调度完成后发送 prefill 通知
  std::string global_cache_role_;

  // Req ids that have been dispatched at least once to the executor side.
  // Used by SetInferRequestTransferMode to decide whether a request should
  // be transferred in full mode (first appearance) or patch mode (subsequent).
  std::unordered_set<int64_t> req_ids_cache_;
};

}  // namespace ksana_llm
