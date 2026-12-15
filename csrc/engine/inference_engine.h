/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.h"
#include "cache_manager/cache_layout/base_cache_layout.h"
#include "cache_manager/cache_manager_interface.h"
#include "distributed/distributed_control_coordinator.h"
#include "engine/model_driver.h"
#include "global_cache_connector/global_cache_connector_interface.h"
#include "ipc/ipc_func_wrapper.h"
#include "pd_v2/public/pd_v2_connector.h"
#include "transfer/transfer_engine.h"
#include "utils/channel.h"
#include "utils/status.h"

namespace ksana_llm {

// Forward declarations
class EventDrivenScheduleProcessor;
class ScheduleHookManager;
struct BatchSchedulerConfig;
struct ConnectorConfig;
struct PdV2RuntimeConfig;
class LocalEndpoint;
class EngineDescriptorProvider;
class CacheEventPublisher;

namespace pd_v2 {
class PdV2PrefillEndpoint;
class PdV2PrefillCompletion;
}  // namespace pd_v2

// The serving engine define.
class InferenceEngine {
 public:
  explicit InferenceEngine(Channel<std::pair<Status, std::shared_ptr<Request>>>& request_queue,
                           std::shared_ptr<Environment> env, std::shared_ptr<Context> context,
                           const std::string& model_perf_config = "", const std::string& model_perf_output_dir = "");
  ~InferenceEngine();

  // Initialize inference engine:
  // load weights & register model instance & start rpc port.
  Status Initialize();
  void SetEmbeddingStore(std::shared_ptr<EmbeddingStore> value);

  void SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper);

  // Must be called before Initialize() on Prefill engines using pd_v2.
  void SetLocalEndpoint(std::shared_ptr<LocalEndpoint> local_endpoint);

  // Start the rpc service.
  Status Start();

  // Stop the rpc service.
  Status Stop();

  // Health: whether this (Decode) engine's connector currently sees at least
  // one healthy pd_v2 Prefill peer. False when this process is not a pd_v2
  // Decode node (no connector loaded, or Prefill role). Surfaced up through
  // the service layer to the Python /health endpoint.
  bool HasHealthyPrefillPeer() const;

  // EngineDescriptor returned by gRPC GetServerInfo; null unless setting.grpc_endpoint
  // is enabled (available after Start()).
  std::shared_ptr<EngineDescriptorProvider> GetEngineDescriptor() const {
    return std::atomic_load(&engine_descriptor_);
  }
  void MarkCacheEventServiceStarted();
  void SetCacheEventHttpPort(uint32_t port) { cache_event_http_port_ = port; }

 private:
  // Builds engine_descriptor_ when setting.grpc_endpoint.enable is true.
  Status BuildEngineDescriptorIfNeeded();
  Status StartCacheEventPublisher();
  // Capture configured startup Graph programs before the endpoint becomes ready.
  // The device adapter owns shape selection and capture-request construction.
  Status DoGraphStartupCapture();

  // Warm up the deployed request path. Cache-free dense_varlen deployments
  // use prefill-only /forward + GATHER_TOKEN_ID; other services retain their
  // embedding or generation warmup behavior.
  Status DoWarmupRun();

  // 初始化 ModelPerfBackend（标准 CLI；兼容历史环境变量别名）。
  // 非 event-driven 调度下若已启用，Initialize 必须失败，禁止静默对外服务。
  bool InitModelPerfBackend(std::shared_ptr<EventDrivenScheduleProcessor> event_driven_schedule_processor,
                            const BatchSchedulerConfig& batch_scheduler_config);

  // 根据 pd_v2 / V1 连接器角色，推导 GlobalCacheFetcher 的 role 字符串。
  //   pd_v2 Prefill -> "pd_v2_prefill"，pd_v2 Decode -> "pd_v2_decode"，
  //   V1 Prefill    -> "prefill"，     V1 Decode     -> "decode"，其余 -> ""。
  std::string DetermineGlobalCacheFetcherRole(const ConnectorConfig& connector_config, bool connector_config_ok);

  // pd_v2 cross-node Prefill/Decode 引导入口：委托 pd_v2 层完成
  // dlopen + connector 创建/初始化（pd_v2::BuildEngineConnectorConfig +
  // CreateAndInitConnector），随后按角色把 connector 接入本引擎的调度器 hook 链 /
  // Prefill endpoint。当本进程不是 pd_v2 Prefill/Decode 节点时为 no-op。
  Status BootstrapPdV2Connector(const std::shared_ptr<EventDrivenScheduleProcessor>& schedule_processor,
                                const std::shared_ptr<ScheduleHookManager>& hook_manager);

  // 注册 pd_v2 Decode 侧 hook 到调度器 hook 链（内部构造 LinUCB 所需的 load 快照回调）。
  Status RegisterPdV2DecodeHook(const std::shared_ptr<EventDrivenScheduleProcessor>& schedule_processor,
                                const std::shared_ptr<ScheduleHookManager>& hook_manager,
                                const pd_v2::PdV2ConnectorConfig& pd_cfg);

  // 注册 pd_v2 Prefill 侧 endpoint 及 snapshot / barrier 回调。
  // 仅在 chief（node_rank==0）调用；PP worker 的 KV-done 回流走 SyncPdV2PrefillWorker。
  void RegisterPdV2PrefillEndpoint(const std::shared_ptr<EventDrivenScheduleProcessor>& schedule_processor,
                                   const pd_v2::PdV2ConnectorConfig& pd_cfg);

  // pd_v2 Decode warmup 前置：轮询等待本地 PeerSelector 出现健康的 Prefill peer。
  // 仅在本进程为 pd_v2 Decode 节点时生效，其余场景为 no-op。
  void WaitForPdV2DecodePeer();

  // pd_v2 Decode PP worker（NODE_RANK>0）参与 topology all-gather。
  // Chief（NODE_RANK==0）在 RegisterPdV2DecodeHook 内经 engine connector 上报本 stage 并阻塞聚合；
  // worker 不建 engine connector（无需 hook/endpoint/keepalive），仅需把自身 stage 的 layer 范围 +
  // KV pool VA（经 IpcFuncWrapper 直接向本进程 executor 查询）发给 chief，否则 chief 的 all-gather
  // 永远等不齐 world_size 而在 300s 后 Initialize 失败。聚合结果 worker 不消费（不 dispatch），丢弃即可。
  // 仅在本进程为 pd_v2 Decode 分布式 worker 时生效，其余场景为 no-op。
  Status SyncPdV2DecodeTopologyWorker();

  // pd_v2 Prefill PP worker（NODE_RANK>0）的 barrier-done → KV-done 回流。
  // Chief（NODE_RANK==0）在 RegisterPdV2PrefillEndpoint 内建 PdV2PrefillEndpoint + completion，
  // 并把本进程 executor 上报的 barrier-done（IPC SetPdV2BarrierDoneCallback）接到 completion。
  // worker 从不进入 chief-only 调度块，故上述接线从不发生，worker 的 barrier-done 被
  // PdV2BarrierDoneCallable 以 "no callback registered" 丢弃 → entry 的 expected_node_reports
  // 永远收不齐 → 30s kv-done 超时。这里走轻量逃生口：worker 不建 connector/endpoint（不广播、
  // 不收 incoming prefill），仅建一个 is_entry=false 的 PdV2PrefillCompletion（首个 barrier-done
  // 自 admit、聚合本节点 attn_tp 份后 fire report_kv_done_fn = coord->ReportPdV2KvDone 给 entry），
  // 并把 IPC barrier-done 接到它。仅在本进程为 pd_v2 Prefill 分布式 worker 时生效，其余为 no-op。
  void SyncPdV2PrefillWorker();

 private:
  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  // Explicit serving CLI values. Empty values retain the legacy env fallback.
  std::string model_perf_config_;
  std::string model_perf_output_dir_;

  // The channel used to pass request from endpoint.
  Channel<std::pair<Status, std::shared_ptr<Request>>>& request_queue_;

  // Manage all engine threads and queues.
  std::shared_ptr<ModelDriver> model_driver_ = nullptr;

  // The scheduler used for inference engine.
  std::shared_ptr<ScheduleProcessorInterface> schedule_processor_ = nullptr;

  // 仅在 ModelPerf 启用时非空；用于在 Start() 中跳过 warmup。
  std::shared_ptr<ModelPerfBackend> model_perf_backend_ = nullptr;

  // object pool of schedule and sampling output buffer.
  std::shared_ptr<ScheduleOutputPool> schedule_output_pool_ = nullptr;
  std::shared_ptr<SamplingOutputPool> sampling_output_pool_ = nullptr;

  // Used for pipeline mode.
  std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator_ = nullptr;

  // The cache manager inference used for inference engine.
  std::unique_ptr<CacheEventPublisher> cache_event_publisher_;
  std::vector<std::shared_ptr<CacheManagerInterface>> cache_managers_;

  // Transfer engine for layer progress handling
  std::shared_ptr<TransferEngine> transfer_engine_ = nullptr;

  // Global cache connector for supplementing local prefix cache
  std::shared_ptr<GlobalCacheConnectorInterface> global_cache_connector_ = nullptr;

  // IPC function wrapper for inter-process communication
  std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper_ = nullptr;

  // The model-level cache layout (holds all block cache layouts keyed by type).
  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_ = nullptr;

  // pd_v2 connector (loaded via dlopen on engine-side when ConnectorConfig
  // sets is_pd_v2 = true and group_role = DECODE). Kept alive for the
  // engine's lifetime; the dlopen handle is released on destruction.
  std::shared_ptr<pd_v2::PdV2ConnectorInterface> pd_v2_connector_ = nullptr;
  void* pd_v2_dlopen_handle_ = nullptr;
  std::shared_ptr<LocalEndpoint> local_endpoint_ = nullptr;
  // pd_v2 Prefill side: connector → PdV2PrefillEndpoint → request_queue_.
  std::shared_ptr<pd_v2::PdV2PrefillEndpoint> pd_v2_prefill_endpoint_ = nullptr;

  // pd_v2 Prefill PP worker(NODE_RANK>0) 侧的轻量 completion（无 endpoint/connector）：
  // 聚合本节点 barrier-done → coord->ReportPdV2KvDone 回流给 entry。见 SyncPdV2PrefillWorker。
  std::shared_ptr<pd_v2::PdV2PrefillCompletion> pd_v2_prefill_worker_completion_ = nullptr;

  // Whether the handle loop terminated.
  std::atomic<bool> terminated_ = false;

  // EngineDescriptor + instance epoch (gRPC endpoint only).
  std::shared_ptr<EngineDescriptorProvider> engine_descriptor_ = nullptr;
  uint32_t cache_event_http_port_ = 0;
};

}  // namespace ksana_llm
