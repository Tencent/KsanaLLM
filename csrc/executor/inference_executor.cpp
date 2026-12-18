/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/inference_executor.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "cache_manager/cache_layout/cache_layout_factory.h"
#include "connector/config.h"
#include "executor/executor_runtime.h"
#include "executor/global_cache_put_worker.h"
#include "executor/inflight_resource.h"
#include "executor/layer_progress_tracker.h"
#include "global_cache_connector/global_cache_connector_factory.h"
#include "ipc/functions/create_block_manager.h"
#include "model_loader/weight_loader/model_weight_loader.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/eagle3/eagle3_draft_config.h"
#include "pd_v2/configure/pd_v2_connector_config_builder.h"
#include "pd_v2/public/pd_v2_connector_bootstrap.h"
#include "profiler/profiler.h"
#include "runtime/fast_path_controller.h"
#include "runtime/model_instance.h"
#include "runtime/speculative/common/speculative_resource_profile.h"
#include "runtime/speculative/dflash/dflash_decoder_adapter.h"
#include "runtime/speculative/orchestration/composite_speculative_decoder.h"
#include "utils/memory_allocator.h"

#ifdef ENABLE_CUDA
#  include "ipc/functions/nccl_operations.h"
#endif

namespace ksana_llm {

InferenceExecutor::InferenceExecutor(int executor_id, std::shared_ptr<Environment> env,
                                     std::shared_ptr<Context> context)
    : executor_id_(executor_id), env_(env), context_(context) {
  EnsureDFlashDecoderAdapterLinked();
  terminated_.store(false);

  // Set distributed config.
  PipelineConfig pipeline_config;
  env_->GetPipelineConfig(pipeline_config);
  pipeline_config.SetDistributeRelatedConfig();
  env_->SetPipelineConfig(pipeline_config);

  // Initialize EP config from environment variables first
  env_->InitializeExpertParallelConfig();

  // Then initialize distributed config which reads EP config
  context_->global->InitDistributedConfig();
  KLLM_LOG_DEBUG << "Set distributed config, is_standalone:" << context_->global->IsStandalone()
                 << ", is_distributed_master::" << context_->global->IsDistributedMaster();

  SetDevice(executor_id);
  int node_device_num = context_->global->GetTensorParallelSize();
  context_->device = std::make_shared<DeviceContext>(node_device_num);

  model_runner_ = std::make_shared<ModelRunner>(context_);
}

InferenceExecutor::~InferenceExecutor() {
  if (pd_v2_connector_) {
    pd_v2_connector_->Shutdown().GetMessage();
    pd_v2_connector_.reset();
  }
  if (pd_v2_dlopen_handle_ != nullptr) {
    dlclose(pd_v2_dlopen_handle_);
    pd_v2_dlopen_handle_ = nullptr;
  }
}

void InferenceExecutor::SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper) {
  ipc_func_wrapper_ = ipc_func_wrapper;
  model_runner_->SetIpcFuncWrapper(ipc_func_wrapper_);
}

void InferenceExecutor::Start() {
  KLLM_LOG_INFO << "InferenceExecutor::Start invoked.";

  STATUS_CHECK_FAILURE(model_runner_->Start());
  KLLM_LOG_INFO << "InferenceExecutor::Start finished.";
}

void InferenceExecutor::Stop() {
  DestroyProcessProfiler();
  std::lock_guard<std::mutex> lock(mutex_);
  terminated_.store(true);
  cond_.notify_all();
}

void InferenceExecutor::BlockingForever() {
  std::unique_lock<std::mutex> lock(mutex_);
  cond_.wait(lock, [this] { return terminated_.load(); });

  // Force exit, should not return.
  _exit(EXIT_FAILURE);
}

void InferenceExecutor::LoadWeights() {
  auto model_config = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  if (!model_config) {
    KLLM_LOG_ERROR << "base_model_config not initialized";
    return;
  }
  KLLM_LOG_INFO << "Start to load model weights";
  ModelWeightLoader weight_loader(Singleton<Environment>::GetInstance(), context_);
  auto dev_weight = std::make_shared<ModelWeight>();
  Status status = weight_loader.LoadWeight(model_config, dev_weight);
  if (!status.OK()) {
    KLLM_THROW("LoadWeight failed: " + status.GetMessage());
  }
  weight_ = dev_weight;
  model_runner_->SetModelWeight(weight_);
  model_instance_->SetModelWeight(weight_);

  // EAGLE3 pruned draft: publish the resident d2t hot-token map to the sampler.
  InjectEagle3D2TMapIntoSampler(dev_weight);

  // 此刻 SWA 布局已注册且早于引擎下发 CreateBlockManager（见函数注释），补建一次。
  EnsureSwaBlockAllocatorManager();
}

// EAGLE3 pruned draft: publish the resident d2t hot-token map to the sampler.
// Absence means a full-vocab draft or a non-EAGLE3 model.
//
// ORDERING: LoadWeights() runs on the weight-load IPC, which fires well BEFORE
// ExecutorRuntime::Initialize() constructs the ModelSampler (observed: weights at ~5-33s, sampler
// at ~60s). So GetModelSampler() is normally still null here and a direct injection would be
// silently dropped -> draft_token_map_ stays null -> the sampler falls back to full target-vocab
// sampling with no d2t remap (0% draft acceptance). Inject now only if the sampler already exists;
// otherwise defer to the post-init hook, which fires at the end of Initialize() once the sampler
// is constructed.
void InferenceExecutor::InjectEagle3D2TMapIntoSampler(const std::shared_ptr<ModelWeight> &dev_weight) {
  bool has_d2t_map = false;
  for (const auto &weight_name : dev_weight->GetWeightNames()) {
    if (weight_name == "eagle3.d2t.hot_token_id") {
      has_d2t_map = true;
      break;
    }
  }
  if (!has_d2t_map) {
    return;
  }

  // Capture dev_weight by value so the resident map outlives this scope regardless of when the
  // deferred callback runs; it is the same object as weight_ and stays alive for the model's life.
  auto inject_d2t = [this, dev_weight]() -> bool {
    auto model_sampler = executor_runtime_ != nullptr ? executor_runtime_->GetModelSampler() : nullptr;
    auto sampler = model_sampler != nullptr ? model_sampler->GetSampler() : nullptr;
    if (sampler == nullptr) {
      return false;
    }
    const Tensor &hot_token_id = dev_weight->GetWeightTensor("eagle3.d2t.hot_token_id");
    sampler->SetDraftTokenMap(hot_token_id.GetPtr<int32_t>(), static_cast<int64_t>(hot_token_id.shape[0]));
    KLLM_LOG_INFO << "EAGLE3 d2t hot-token map injected into the sampler: " << hot_token_id.shape[0] << " entries.";
    return true;
  };
  // A pruned draft running without its d2t map would emit draft-vocab ids as target ids — wrong tokens.
  if (!inject_d2t()) {
    if (executor_runtime_ != nullptr) {
      executor_runtime_->RegisterPostInitCallback([inject_d2t]() {
        if (!inject_d2t()) {
          KLLM_THROW(
              "EAGLE3 d2t hot-token map: sampler unavailable at post-init; refusing to run the "
              "pruned draft unmapped.");
        }
      });
    } else {
      KLLM_THROW(
          "EAGLE3 d2t hot-token map: executor_runtime_ is null during weight loading; cannot "
          "inject or defer the draft token map.");
    }
  }
}

// SWA 布局在模型加载期（ResetPipelineConfig IPC）才注册，晚于 Initialize()；引擎在 LoadWeights 返回后才建组下发。
void InferenceExecutor::EnsureSwaBlockAllocatorManager() {
  if (swa_block_allocator_manager_ != nullptr) return;  // 幂等：已建则跳过
  CacheManagerConfig cache_manager_config;
  BlockManagerConfig block_manager_config;
  if (!env_->GetCacheManagerConfig(cache_manager_config).OK() ||
      !env_->GetBlockManagerConfig(block_manager_config).OK()) {
    return;
  }
  // 与 engine 建 SWA 组同条件：布局已注册（swa_block_size > 0）且 SWA 开启。
  if (cache_manager_config.sliding_window_size > 0 && block_manager_config.swa_device_allocator_config.block_size > 0) {
    KLLM_LOG_INFO << "InferenceExecutor create SWA block allocator manager, sliding_window="
                  << cache_manager_config.sliding_window_size;
    swa_block_allocator_manager_ = std::make_shared<BlockAllocatorManager>(false, memory_allocator_, context_);
    ipc_func_wrapper_->SetSwaBlockAllocatorManager(swa_block_allocator_manager_);
    // 上面那个只更新 block-manager callable；全局 cache 查询 callable 要单独补，否则查询侧
    // use_swa 恒为 false（swa_aligned_hit_len 恒 0），fetcher 会把全局命中整段丢弃。
    ipc_func_wrapper_->SetGlobalCacheQuerySwaBlockAllocatorManager(context_->device->GetDeviceId(),
                                                                   swa_block_allocator_manager_);
    model_runner_->SetSwaBlockAllocatorManager(swa_block_allocator_manager_);
    // connector / put worker 在 Initialize() 就建好了，那时 manager 还是 nullptr，SetSwaConfig 没被注入。
    // 这里补一次：没有 SWA 选点配置，put worker 会静默跳过 SWA block（swa_put_blocks=0），
    // 全局 cache 命中在 fetcher 的 SWA 对齐校验处被整段丢弃。
    if (global_cache_put_worker_ != nullptr) {
      GlobalCacheConnectorConfig global_cache_config;
      if (env_->GetGlobalCacheConnectorConfig(global_cache_config).OK()) {
        global_cache_put_worker_->SetSwaConfig(swa_block_allocator_manager_, global_cache_config.swa_tail_block_num,
                                               global_cache_config.swa_front_equal_parts);
        KLLM_LOG_INFO << "SWA config injected into existing GlobalCachePutWorker: tail_block_num="
                      << global_cache_config.swa_tail_block_num
                      << ", front_equal_parts=" << global_cache_config.swa_front_equal_parts;
      } else {
        KLLM_LOG_WARNING << "failed to read GlobalCacheConnectorConfig, SWA config not injected into "
                            "GlobalCachePutWorker";
      }
    }
  }
}

Status InferenceExecutor::Initialize() {
  KLLM_LOG_INFO << "InferenceExecutor::Initialize invoked.";

  RuntimeConfig runtime_config;
  STATUS_CHECK_RETURN(env_->GetRuntimeConfig(runtime_config));

  auto base_cfg = env_->GetBaseModelConfig();
  if (!base_cfg) return Status(RET_MODEL_INVALID, "base_model_config not initialized");

  size_t max_batch_size = runtime_config.max_batch_size;
  size_t max_vocab_size = base_cfg->vocab_size;
  BatchSchedulerConfig batch_scheduler_config;
  STATUS_CHECK_RETURN(env_->GetBatchSchedulerConfig(batch_scheduler_config));

  batch_scheduler_config.max_batch_size = max_batch_size;
  batch_scheduler_config.max_vocab_size = max_vocab_size;
  // Set to draft_vocab_size for pruned draft model
  batch_scheduler_config.max_draft_vocab_size = base_cfg->vocab_size;
  if (IsEagle3Active(base_cfg->eagle3, batch_scheduler_config.eagle3_step_num) &&
      base_cfg->eagle3->draft_vocab_size != base_cfg->eagle3->vocab_size) {
    batch_scheduler_config.max_draft_vocab_size = base_cfg->eagle3->draft_vocab_size;
  }

  // 与 Engine 相同：在构造 ModelInstance / Sampler 之前完成启动期 gate 判定。
  FastPathController::GetInstance().InitializeAtStartup(batch_scheduler_config, runtime_config, base_cfg->type);
  if (!FastPathController::GetInstance().IsEnabledAtStartup()) {
    batch_scheduler_config.enable_executor_build_ahead = false;
    if (batch_scheduler_config.scheduler_type == SchedulerType::EVENT_DRIVEN &&
        !batch_scheduler_config.max_pp_batch_num_explicitly_set) {
      batch_scheduler_config.max_pp_batch_num = context_->global->GetWorldSize();
    }
  }
  env_->SetBatchSchedulerConfig(batch_scheduler_config);
  STATUS_CHECK_RETURN(env_->GetRuntimeConfig(runtime_config));
  KLLM_LOG_DEBUG << "Reset batch_scheduler_config, max_batch_size: " << max_batch_size
                 << ", max_vocab_size: " << max_vocab_size
                 << ", max_pp_batch_num: " << batch_scheduler_config.max_pp_batch_num;

  // Use std::function for the IPC load callback.
  ipc_func_wrapper_->SetWeightLoader([this]() { LoadWeights(); });

  model_instance_ = std::make_shared<ModelInstance>(runtime_config, context_, base_cfg);
  ipc_func_wrapper_->SetModelInstance(model_instance_);

  // Create cache layout; flags are derived from the config inside the factory.
  block_cache_layout_ = CacheLayoutFactory::CreateModelCacheLayout(*base_cfg, runtime_config);
  model_instance_->SetBlockCacheLayout(block_cache_layout_);
  ipc_func_wrapper_->SetBlockCacheLayout(block_cache_layout_);

  ipc_func_wrapper_->SetEnvironment(env_);
  ipc_func_wrapper_->SetDeviceCommunicationContext(context_);
  ipc_func_wrapper_->SetCustomCommunicationContext(context_);
  ipc_func_wrapper_->SetMulticastCommunicationContext(context_);

#ifdef ENABLE_CUDA
  // Create the NCCL executor handler only when the V1 NCCL PD connector is actually in use.
  // The handler pre-allocates 2 * send_thread_num staging blocks up front (704 MiB with the
  // default transfer_batch/send_thread_num), while single-machine and pd_v2 (Mooncake)
  // deployments never issue a single ConnectorNccl* call. A missing connector config
  // (single machine) leaves group_role NONE and fails UsesV1NcclConnector below; the
  // callables tolerate a null handler by failing their own call instead of dereferencing it.
  ConnectorConfig connector_config;
  const Status connector_config_status = env_->GetConnectorConfigs(connector_config);
  if (UsesV1NcclConnector(connector_config)) {
    nccl_executor_handler_ =
        std::make_shared<NcclExecutorHandler>(context_->device->GetDeviceId(), connector_config);

    // Set NCCL handler to all Connector NCCL IPC callables
    auto init_callable =
        ipc_func_wrapper_->GetIpcFuncProxy()->GetSharedIpcFuncCallable<ConnectorInitNcclCommGroupCallable>(
            IPC_FUNC_CONNECTOR_INIT_NCCL_COMM_GROUP);
    init_callable->SetNcclExecutorHandler(nccl_executor_handler_);

    auto send_callable = ipc_func_wrapper_->GetIpcFuncProxy()->GetSharedIpcFuncCallable<ConnectorNcclSendDataCallable>(
        IPC_FUNC_CONNECTOR_NCCL_SEND_DATA);
    send_callable->SetNcclExecutorHandler(nccl_executor_handler_);

    auto recv_callable = ipc_func_wrapper_->GetIpcFuncProxy()->GetSharedIpcFuncCallable<ConnectorNcclRecvDataCallable>(
        IPC_FUNC_CONNECTOR_NCCL_RECV_DATA);
    recv_callable->SetNcclExecutorHandler(nccl_executor_handler_);

    auto send_blocks_callable =
        ipc_func_wrapper_->GetIpcFuncProxy()->GetSharedIpcFuncCallable<ConnectorNcclSendBlocksCallable>(
            IPC_FUNC_CONNECTOR_NCCL_SEND_BLOCKS);
    send_blocks_callable->SetNcclExecutorHandler(nccl_executor_handler_);

    auto recv_blocks_callable =
        ipc_func_wrapper_->GetIpcFuncProxy()->GetSharedIpcFuncCallable<ConnectorNcclRecvBlocksCallable>(
            IPC_FUNC_CONNECTOR_NCCL_RECV_BLOCKS);
    recv_blocks_callable->SetNcclExecutorHandler(nccl_executor_handler_);

    auto info_callable =
        ipc_func_wrapper_->GetIpcFuncProxy()->GetSharedIpcFuncCallable<ConnectorGetNcclCommInfoCallable>(
            IPC_FUNC_CONNECTOR_GET_NCCL_COMM_INFO);
    info_callable->SetNcclExecutorHandler(nccl_executor_handler_);

    KLLM_LOG_INFO << "Created NcclExecutorHandler for device " << context_->device->GetDeviceId();
  } else {
    KLLM_LOG_INFO << "Skip NcclExecutorHandler GPU staging buffers on device " << context_->device->GetDeviceId()
                  << ": PD disaggregation over the V1 NCCL connector is not enabled (group_role="
                  << GroupRoleToString(connector_config.group_role)
                  << ", communication_type="
                  << ConnectorConfig::CommunicationTypeToString(connector_config.communication_type)
                  << ", is_pd_v2=" << connector_config.is_pd_v2 << ")"
                  << (connector_config_status.OK() ? "" : " [no connector config]");
  }
#endif

  // Set block manager, created in ipc function.
  memory_allocator_ = std::make_shared<MemoryAllocator>();
  block_allocator_manager_ = std::make_shared<BlockAllocatorManager>(false, memory_allocator_, context_);
  int dp_group_id = context_->device->GetDeviceId() / context_->global->GetAttentionTensorParallelSize();
  int device_idx_in_dp_group = context_->device->GetDeviceId() % context_->global->GetAttentionTensorParallelSize();
  ipc_func_wrapper_->SetBlockAllocatorManager(block_allocator_manager_, dp_group_id);

  if (runtime_config.eagle3_step_num > 0) {
    KLLM_LOG_INFO << "InferenceExecutor create EAGLE3 Draft block allocator manager";
    draft_block_allocator_manager_ = std::make_shared<BlockAllocatorManager>(false, memory_allocator_, context_);
    ipc_func_wrapper_->SetDraftBlockAllocatorManager(draft_block_allocator_manager_);
  }

  // SWA 管理器：这里布局可能还没注册，LoadWeights 里会再问一次（见函数注释）。
  EnsureSwaBlockAllocatorManager();

  if (base_cfg->use_linear_attn) {
    mamba_block_allocator_manager_ = std::make_shared<BlockAllocatorManager>(false, memory_allocator_, context_);
    ipc_func_wrapper_->SetMambaBlockAllocatorManager(mamba_block_allocator_manager_);
  }

#ifdef ENABLE_CUDA
  // Set BlockAllocatorManager to NcclExecutorHandler for pointer resolution
  if (nccl_executor_handler_) {
    int rank = context_->device->GetDeviceId();
    nccl_executor_handler_->SetBlockAllocatorManager(block_allocator_manager_, rank, runtime_config);
    KLLM_LOG_INFO << "Set BlockAllocatorManager to NcclExecutorHandler with rank=" << rank;
  }
#endif

  // Set executor runtime, created in ipc function.
  executor_runtime_ = std::make_shared<ExecutorRuntime>(env_, context_);
  ipc_func_wrapper_->SetExecutorRuntime(executor_runtime_);

  // Set environment for executor to receive vocab info from Engine
  ipc_func_wrapper_->SetExecutorEnvironment(env_);

  model_runner_->SetExecutorRuntime(executor_runtime_);
  model_runner_->SetModelInstance(model_instance_);
  model_runner_->SetBlockAllocatorManager(block_allocator_manager_);
  if (draft_block_allocator_manager_) {
    model_runner_->SetDraftBlockAllocatorManager(draft_block_allocator_manager_);
  }
  if (swa_block_allocator_manager_) {
    model_runner_->SetSwaBlockAllocatorManager(swa_block_allocator_manager_);
  }

  // Only for distributed mode.
  if (!context_->global->IsStandalone()) {
    distributed_data_coordinator_ = std::make_shared<DistributedDataCoordinator>(GetPacketObject, env_, context_);

    const char *use_tcp_data_channel = std::getenv("USE_TCP_DATA_CHANNEL");
    if (use_tcp_data_channel && strcmp(use_tcp_data_channel, "1") == 0) {
      distributed_data_coordinator_->InitializeTcpDataChannel();
      ipc_func_wrapper_->SetTcpDistributedDataCoordinator(distributed_data_coordinator_);
#ifdef ENABLE_CUDA
    } else {
      distributed_data_coordinator_->InitializeNcclDataChannl();
      ipc_func_wrapper_->SetNcclDistributedDataCoordinator(distributed_data_coordinator_);
#endif
    }

    // Initialize result report, on executor 0 of last worker only.
    if (context_->global->IsDistributedResultReporter() && context_->device->GetDeviceId() == 0) {
      sampling_output_pool_ = std::make_shared<SamplingOutputPool>();
      distributed_control_coordinator_ =
          std::make_shared<DistributedControlCoordinator>(GetPacketObject, nullptr, sampling_output_pool_, context_);
      ipc_func_wrapper_->SetReporterDistributedControlCoordinator(distributed_control_coordinator_);
      model_runner_->SetSamplingOutputPool(sampling_output_pool_);
    }

    KLLM_LOG_INFO << "InferenceExecutor::Initialize distributed mode, initialize data coordinator succeed.";
  } else {
    KLLM_LOG_INFO << "InferenceExecutor::Initialize standalone mode, skip distributed coordinator.";
  }

  // Register speculative decoder adapters via SpeculativeRegistry factory.
  // Registration order: Trie/ASR first, then PTP, then MTP.
  auto composite_decoder = std::make_shared<CompositeSpeculativeDecoder>();

  if (batch_scheduler_config.enable_speculative_decoding) {
    // Unified decoder factory lookup via SpeculativeRegistry.
    // Each adapter registers its factory during static init.
    auto result =
        SpeculativeRegistry::Get().CreateDecoder(batch_scheduler_config.speculative_method, batch_scheduler_config);
    if (result.adapter) {
      composite_decoder->Register(std::move(result.adapter));
      KLLM_LOG_INFO << "Registered speculative decoder: " << batch_scheduler_config.speculative_method;
    } else if (SpeculativeRegistry::Get().HasDecoderMethod(batch_scheduler_config.speculative_method)) {
      // Some model-bound decoders (DFlash2) can only be constructed after the
      // target ModelInstance is loaded. Their registered post-init setup adds
      // the concrete adapter later; keep speculative scheduling enabled here.
      KLLM_LOG_INFO << "Deferred speculative decoder initialization: " << batch_scheduler_config.speculative_method;
    } else {
      KLLM_LOG_WARNING << "Unknown speculative_method: " << batch_scheduler_config.speculative_method
                       << ", speculative decoding disabled.";
      batch_scheduler_config.enable_speculative_decoding = false;
    }
  }
  if (batch_scheduler_config.ptp_step_num > 0) {
    auto result = SpeculativeRegistry::Get().CreateDecoder("ptp", batch_scheduler_config);
    if (result.adapter) {
      composite_decoder->Register(std::move(result.adapter));
      KLLM_LOG_INFO << "Registered speculative decoder: ptp" << ", ptp_step_num=" << batch_scheduler_config.ptp_step_num
                    << ", ptp_token_id=" << batch_scheduler_config.ptp_token_id;
    }
  }
  model_runner_->SetCompositeSpeculativeDecoder(composite_decoder);

  executor_runtime_->SetCompositeSpeculativeDecoder(composite_decoder);

  // Execute post-init setup callbacks registered by speculative decoder modules.
  // Each decoder (e.g. MTP) registers a static PostInitSetup that binds their
  // lazy-creation logic to ExecutorRuntime::Initialize() lifecycle.
  SpeculativeSetupContext setup_ctx{composite_decoder, model_instance_, context_, executor_runtime_.get()};
  SpeculativeRegistry::Get().RunPostInitSetups(setup_ctx);

  // Inject GenerationController so CompositeSpeculativeDecoder can delegate
  // CreateGenerators/RestoreGenerators/UpdateGenerationState/RemoveGenerator.
  composite_decoder->SetGenerationController(executor_runtime_->GetGenerationController().get());

  // For standalone mode, the first argument is nullptr.
  hidden_unit_buffer_pool_ = std::make_shared<HiddenUnitBufferPool>(distributed_data_coordinator_, env_, context_);
  model_runner_->SetHiddenUnitBufferPool(hidden_unit_buffer_pool_);
  Singleton<LayerProgressTracker>::GetInstance()->Initialize(
      // ModelInstance derives the physical local layer count from the configured main/NextN ranges. Reusing that
      // source avoids treating EAGLE3's repeated draft steps as distinct layers.
      context_->device->GetDeviceId(), model_instance_->GetLayerNum());
  Singleton<LayerProgressTracker>::GetInstance()->SetIpcFuncWrapper(ipc_func_wrapper_);

  // Initialize global cache connector for this executor's device.
  GlobalCacheConnectorConfig global_cache_config;
  Status global_cache_status = env_->GetGlobalCacheConnectorConfig(global_cache_config);
  if (global_cache_status.OK()) {
    global_cache_config.device_id = context_->device->GetDeviceId();
    global_cache_config.device_count = context_->global->GetAttentionTensorParallelSize();
    // 节点号从运行时 NODE_RANK 取，不读 yaml，避免两套数字对不上。key 带节点号后，各机缓存互不覆盖。
    global_cache_config.pp_rank = static_cast<int>(context_->global->GetNodeRank());
    global_cache_config.pp_size = static_cast<int>(std::max<size_t>(1, context_->global->GetWorldSize()));
    global_cache_config.block_byte_size = runtime_config.attn_backend_config.block_size;
    // SWA block 字节数与主 KV 不同，connector 需要它建独立的 staging pool。
    if (swa_block_allocator_manager_) {
      auto swa_group = swa_block_allocator_manager_->GetBlockAllocatorGroup(dp_group_id);
      if (swa_group) {
        global_cache_config.swa_block_byte_size = swa_group->GetBlockAllocatorGroupConfig().block_size;
      }
    }
    global_cache_connector_ = GlobalCacheConnectorFactory::CreateConnector(global_cache_config);
    KLLM_CHECK_WITH_INFO(
        global_cache_connector_ != nullptr,
        FormatStr("Failed to create/initialize global cache connector for device %d", context_->device->GetDeviceId()));
    if (global_cache_connector_) {
      int device_id = context_->device->GetDeviceId();
      // pd_v2 节点自动覆盖 role: 与 engine 侧 fetcher_role 保持一致, 让 QueryCallable /
      // PutWorker 进 pd_v2 分支 (单次查询、不 reject、不强制 PutFirstTokens).
      std::string effective_role = global_cache_config.role;
      PdV2RuntimeConfig pd_v2_rt;
      if (env_->GetPdV2RuntimeConfig(pd_v2_rt).OK() && pd_v2_rt.is_pd_v2) {
        if (pd_v2_rt.group_role == GroupRole::PREFILL) {
          effective_role = "pd_v2_prefill";
        } else if (pd_v2_rt.group_role == GroupRole::DECODE) {
          effective_role = "pd_v2_decode";
        }
      }
      // decode 角色会在 connector 内部循环重试直到全命中，这与 SWA 的「命中边界必须对齐到
      // 有 SWA 的位置」冲突：重试期间边界会变，拉到的 SWA 与最终命中长度不再对应。
      // 不静默降级，直接报错退出。
      if (swa_block_allocator_manager_) {
        KLLM_CHECK_WITH_INFO(effective_role != "decode" && effective_role != "pd_v2_decode",
                             FormatStr("global cache + SWA is not supported for role '%s'.", effective_role.c_str()));
      }
      KLLM_LOG_INFO << "global cache connector pp_rank=" << global_cache_config.pp_rank
                    << ", pp_size=" << global_cache_config.pp_size << ", device_id=" << device_id;

      ipc_func_wrapper_->SetGlobalCacheQueryCallableDeps(global_cache_connector_, block_allocator_manager_, dp_group_id,
                                                         env_, device_id, effective_role,
                                                         global_cache_config.timeout_ms, swa_block_allocator_manager_);

      // 创建 GlobalCachePutWorker 并注入到 ModelRunner
      auto global_cache_put_worker = std::make_shared<GlobalCachePutWorker>(
          global_cache_connector_, block_allocator_manager_, dp_group_id, device_id, ipc_func_wrapper_, effective_role,
          global_cache_config.fetch_thread_num);
      if (swa_block_allocator_manager_) {
        global_cache_put_worker->SetSwaConfig(swa_block_allocator_manager_, global_cache_config.swa_tail_block_num,
                                              global_cache_config.swa_front_equal_parts);
      }
      global_cache_put_worker->Start();
      model_runner_->SetGlobalCachePutWorker(global_cache_put_worker);
      global_cache_put_worker_ = global_cache_put_worker;

      KLLM_LOG_INFO << "GlobalCacheConnector and GlobalCachePutWorker created in executor for device " << device_id;
    }
  }

  // pd_v2: dlopen the backend .so, create the executor connector, bind it to
  // IpcFuncWrapper (so the engine's PdV2GetKvPoolBaseVa RPC resolves back to
  // GetLocalKvPool), register the KV-pool callback, and — Prefill only — stand
  // up per-layer KV-write infrastructure. Details live in
  // BootstrapPdV2Connector; non-pd_v2 processes no-op. The actual RegisterKvPool
  // (KV pool VA + shape → mooncake registerLocalMemory) fires later when the
  // contiguous KV pool is available. See TODO(C-impl exec KV pool register).
  BootstrapPdV2Connector();

  // Initialize per-process profiler for this executor.
  ProfilerConfig profiler_config;
  if (env_->GetProfilerConfig(profiler_config).OK()) {
    profiler_config.process_role = "executor";
    profiler_config.executor_id = executor_id_;
    InitProcessProfiler(profiler_config);
  }

  KLLM_LOG_INFO << "InferenceExecutor::Initialize finished.";
  return Status();
}

void InferenceExecutor::BootstrapPdV2Connector() {
  PdV2RuntimeConfig pd_v2_rt;
  if (!env_->GetPdV2RuntimeConfig(pd_v2_rt).OK() || !pd_v2_rt.is_pd_v2) {
    return;
  }

  // Config-mapping (per-rank identity + RPC port) and dlopen/create/init are
  // shared with inference_engine through the pd_v2 layer
  // (BuildExecutorConnectorConfig + CreateAndInitConnector); the executor only
  // keeps the KV-pool / per-layer wiring below.
  if (pd_v2_connector_ == nullptr) {
    const pd_v2::PdV2ConnectorConfig pd_cfg = pd_v2::BuildExecutorConnectorConfig(pd_v2_rt, executor_id_);
    pd_v2_connector_ = pd_v2::CreateAndInitConnector(pd_cfg, pd_v2_rt.redis_password, ipc_func_wrapper_.get(),
                                                     &pd_v2_dlopen_handle_, /*context_hint=*/"executor");
  }

  // Publish this process's executor connector so the model's attention-meta
  // wiring (WireInflightResources) can lazily register the compressor-state
  // pools — those buffers live on the model's ModelInput (built later) and are
  // not reachable at create_block_manager time like the main KV / SWA pools are.
  pd_v2::SetLocalExecutorPdV2Connector(pd_v2_connector_.get());

  // pd_v2 M1: bind the compressor-slot reserve/release answerer.
  // Captures executor_runtime_ (outlives the wrapper); resolves the
  // CompressorSlotResource lazily at call time — it is registered at model
  // load, which completes before any request-time reserve IPC arrives.
  // reserve (op=0) → Alloc(req_id) (idempotent) + Get slot id; release (op=1) → Free.
  {
    std::weak_ptr<ExecutorRuntime> rt_weak = executor_runtime_;
    ipc_func_wrapper_->SetPdV2CompressorSlotFn([rt_weak](uint32_t op, uint64_t req_id, int64_t *out_slot_id) -> bool {
      if (out_slot_id) *out_slot_id = -1;
      auto rt = rt_weak.lock();
      if (rt == nullptr) return false;
      auto mgr = rt->GetInflightResourceManager();
      if (mgr == nullptr) return false;
      auto *res = mgr->GetTypedResource<CompressorSlotResource>("compressor_slot");
      if (res == nullptr) return false;  // model without compressor state
      const int64_t rid = static_cast<int64_t>(req_id);
      if (op == 0) {  // reserve
        // TryAlloc, not Alloc: this runs in the IPC dispatch thread
        // (IpcFuncProxy::ExecuteIpcPacketsImpl), which has no try/catch, so a throw on
        // pool exhaustion would abort the whole executor process. Reporting failure lets
        // SubmitPrefillRequest fail just this request.
        if (!res->TryAlloc(rid)) return false;
        if (out_slot_id) *out_slot_id = static_cast<int64_t>(res->Get(rid));
      } else {  // release
        res->Free(rid);
      }
      return true;
    });
  }

  // Wire the connector into CreateBlockManagerCallable so RegisterKvPool
  // fires automatically after block_allocator_manager_->Initialize.
  auto cbm_callable = ipc_func_wrapper_->GetIpcFuncProxy()->GetSharedIpcFuncCallable<CreateBlockManagerCallable>(
      IPC_FUNC_CREATE_BLOCK_ALLOCATOR);
  if (cbm_callable) {
    // Each executor process owns one (dp_group_id, device_idx_in_dp_group)
    // tuple inside the global TP/DP topology — same coordinates the
    // block_allocator_manager_ setup used. Forward both so pd_v2 RegisterKvPool
    // can locate THIS process's DeviceBlockAllocator under attn_DP > 1.
    const int attn_tp = static_cast<int>(context_->global->GetAttentionTensorParallelSize());
    const int safe_attn_tp = attn_tp > 0 ? attn_tp : 1;
    const int dp_group_id = executor_id_ / safe_attn_tp;
    const int device_idx_in_dp_group = executor_id_ % safe_attn_tp;
    cbm_callable->SetPdV2Connector(pd_v2_connector_, env_, dp_group_id, device_idx_in_dp_group);
  }

  if (pd_v2_rt.group_role == GroupRole::PREFILL) {
    SetupPdV2PrefillKvWrite(pd_v2_rt);
  }
}

void InferenceExecutor::SetupPdV2PrefillKvWrite(const PdV2RuntimeConfig &pd_v2_rt) {
  auto base_cfg = env_->GetBaseModelConfig();
  bool use_mla = base_cfg && base_cfg->mla != nullptr;
  const uint32_t base_num_layer = base_cfg ? base_cfg->num_layer : 0;
  PipelineConfig pipeline_config;
  env_->GetPipelineConfig(pipeline_config);
  uint32_t num_layers =
      pd_v2::ComputeNodeLayerNum(pipeline_config.lower_layer_idx, pipeline_config.upper_layer_idx,
                                 pipeline_config.lower_nextn_layer_idx, pipeline_config.upper_nextn_layer_idx);
  if (num_layers == 0) {
    num_layers = base_num_layer;
  }
  const uint32_t prefill_tp = static_cast<uint32_t>(context_->global->GetAttentionTensorParallelSize());
  uint32_t chunk_size = pd_v2_rt.transfer_layer_chunk_size;
  // DeepSeek-V4: per-layer KV block sizes differ (c0/c4/c128 + indexer), so the
  // dispatcher's uniform element_size = block_size / num_layers chunk math is
  // invalid. Force whole-block transfer (chunk_size=0 → one transfer at the
  // final layer, byte-for-byte block copy) — the only layout-agnostic-safe mode.
  // SWA / c128_state are likewise whole-transferred at the final layer.
  if (base_cfg && base_cfg->dsv4_attn != nullptr && chunk_size != 0) {
    KLLM_LOG_INFO << "pd_v2 DeepSeek-V4: forcing transfer_layer_chunk_size=0 (was " << chunk_size
                  << ") — per-layer compressed KV requires whole-block transfer.";
    chunk_size = 0;
  }

  // Attention layers report a node-local index. The PP slice is not known yet,
  // so size the event vector to the whole model; oversizing is harmless because
  // the monitor stops at max_recorded. The nextn range holds every MTP/DSpark
  // layer of the checkpoint (DeepSeek-V4.1 has 3) regardless of mtp_step_num, so
  // size by the larger of the two: an index past the vector is dropped silently and
  // the final-layer transfer would then never fire.
  const uint32_t mtp = static_cast<uint32_t>(context_->global->GetMtpStepNum());
  const uint32_t nextn = base_cfg ? static_cast<uint32_t>(base_cfg->num_nextn_predict_layers) : 0;
  const int tracker_size = static_cast<int>(base_num_layer + std::max(mtp, nextn));
  pd_v2_layer_tracker_ = Singleton<pd_v2::PdV2LayerEventTracker>::GetInstance();
  pd_v2_layer_tracker_->Initialize(executor_id_, tracker_size);

  pd_v2::PdV2KvBarrier::Deps barrier_deps;
  barrier_deps.connector = pd_v2_connector_.get();
  barrier_deps.ipc_func_wrapper = ipc_func_wrapper_.get();
  pd_v2_kv_barrier_ = std::make_unique<pd_v2::PdV2KvBarrier>(barrier_deps);

  pd_v2::PdV2KvDispatcher::Deps disp_deps;
  disp_deps.connector = pd_v2_connector_.get();
  disp_deps.request_manager = executor_runtime_->GetExecutorRequestManager();
  disp_deps.transfer_layer_chunk_size = chunk_size;
  disp_deps.num_layers = num_layers;
  disp_deps.pf_lower_layer_idx =
      pipeline_config.lower_layer_idx < 0 ? 0 : static_cast<uint32_t>(pipeline_config.lower_layer_idx);
  disp_deps.pf_upper_layer_idx = pipeline_config.upper_layer_idx < 0
                                     ? (num_layers == 0 ? 0 : num_layers - 1)
                                     : static_cast<uint32_t>(pipeline_config.upper_layer_idx);
  if (pipeline_config.lower_nextn_layer_idx >= 0 &&
      pipeline_config.upper_nextn_layer_idx >= pipeline_config.lower_nextn_layer_idx) {
    disp_deps.pf_nextn_lo = static_cast<uint32_t>(pipeline_config.lower_nextn_layer_idx);
    disp_deps.pf_nextn_hi = static_cast<uint32_t>(pipeline_config.upper_nextn_layer_idx);
  }
  disp_deps.pf_pp_rank = static_cast<uint32_t>(context_->global->GetNodeRank());
  disp_deps.pf_pp_world_size = static_cast<uint32_t>(context_->global->GetWorldSize());
  disp_deps.prefill_tp = prefill_tp;
  // attn_TP per Prefill DP group; dispatcher needs this to compute each rank's
  // local DeviceBlockAllocator slot. Already equals
  // GetAttentionTensorParallelSize() (= TP / DP).
  disp_deps.prefill_attn_tp_per_dp = prefill_tp;
  disp_deps.use_mla = use_mla;
  disp_deps.barrier = pd_v2_kv_barrier_.get();
  // DeepSeek-V4: give the dispatcher this Prefill executor's inflight resource
  // manager so it can resolve the request's local compressor slot id (source)
  // for the c128_state RDMA write. nullptr on non-DSv4 → c128 write skipped.
  disp_deps.inflight_resource_mgr = executor_runtime_ ? executor_runtime_->GetInflightResourceManager().get() : nullptr;
  // Lazy post-PP-sync layer bounds. The eager fields above are captured at
  // t=9s, BEFORE the engine's SynchronizeNodeLayers + ResetPipelineConfig, so
  // under PP they hold the whole-model fallback (pf_lower=0/pf_upper=26,
  // num_layers=27) rather than this node's real slice. The dispatcher calls
  // this provider once on first OnLayerComplete (real inference time, after
  // reset) to read the now-synced pipeline_config. Captures env_ (shared_ptr,
  // outlives the dispatcher) — keeps pd_v2_prefill decoupled from Environment.
  auto env_for_cfg = env_;
  disp_deps.layer_config_provider = [env_for_cfg]() -> pd_v2::PdV2KvDispatcher::LayerConfig {
    pd_v2::PdV2KvDispatcher::LayerConfig cfg;
    PipelineConfig pc;
    if (!env_for_cfg->GetPipelineConfig(pc).OK()) return cfg;  // valid=false
    uint32_t n = pd_v2::ComputeNodeLayerNum(pc.lower_layer_idx, pc.upper_layer_idx, pc.lower_nextn_layer_idx,
                                            pc.upper_nextn_layer_idx);
    if (n == 0 || pc.lower_layer_idx < 0 || pc.upper_layer_idx < 0) return cfg;  // not yet synced
    cfg.num_layers = n;
    cfg.pf_lower_layer_idx = static_cast<uint32_t>(pc.lower_layer_idx);
    cfg.pf_upper_layer_idx = static_cast<uint32_t>(pc.upper_layer_idx);
    if (pc.lower_nextn_layer_idx >= 0 && pc.upper_nextn_layer_idx >= pc.lower_nextn_layer_idx) {
      cfg.pf_nextn_lo = static_cast<uint32_t>(pc.lower_nextn_layer_idx);
      cfg.pf_nextn_hi = static_cast<uint32_t>(pc.upper_nextn_layer_idx);
    }
    cfg.valid = true;
    return cfg;
  };
  pd_v2_kv_dispatcher_ = std::make_unique<pd_v2::PdV2KvDispatcher>(disp_deps);

  auto *dispatcher_raw = pd_v2_kv_dispatcher_.get();
  pd_v2_layer_tracker_->RegisterCallback([dispatcher_raw](int rank, uint64_t epoch_id, int layer_index) {
    dispatcher_raw->OnLayerComplete(rank, epoch_id, layer_index);
  });
  // Guaranteed per-epoch cleanup: ResetState fires this for every epoch it
  // seals (even aborted forwards that never reached the final layer), so
  // dispatch_plans_by_epoch_ can't leak strong request refs and starve the
  // BlockAllocator.
  pd_v2_layer_tracker_->RegisterEpochEndCallback(
      [dispatcher_raw](int rank, uint64_t epoch_id) { dispatcher_raw->OnEpochEnd(rank, epoch_id); });
  // Pin batch reqs at BeginBatch for PdV2KvDispatcher.
  model_runner_->SetEpochReqCapture(
      [dispatcher_raw](uint64_t epoch_id, const std::vector<std::shared_ptr<ExecutorInferRequest>> &reqs) {
        dispatcher_raw->CaptureEpochReqs(epoch_id, reqs);
      });
  KLLM_LOG_INFO << "pd_v2 Prefill executor: layer_tracker + kv_dispatcher + "
                << "kv_barrier wired (num_layers=" << num_layers << " prefill_tp=" << prefill_tp
                << " chunk_size=" << chunk_size << " use_mla=" << use_mla << ")";
}

}  // namespace ksana_llm
