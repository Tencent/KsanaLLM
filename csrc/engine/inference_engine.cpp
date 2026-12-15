/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "engine/inference_engine.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "batch_scheduler/batch_scheduler.h"
#include "batch_scheduler/event_driven_scheduler/continuous_batching_backend.h"
#include "batch_scheduler/event_driven_scheduler/event_driven_schedule_processor.h"
#include "batch_scheduler/event_driven_scheduler/global_cache_query_hook.h"
#include "batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.h"
#include "batch_scheduler/event_driven_scheduler/model_perf/model_perf_workload_balancer.h"
#include "batch_scheduler/event_driven_scheduler/schedule_hook_manager.h"
#include "batch_scheduler/event_driven_scheduler/workload_balance/basic_workload_balancer.h"
#include "batch_scheduler/event_driven_scheduler/workload_balance/pp_batch_distributor.h"
#include "batch_scheduler/global_cache_fetcher.h"
#include "batch_scheduler/global_cache_put_tracker.h"
#include "batch_scheduler/schedule_processor.h"
#include "cache_manager/cache_event_publisher.h"
#include "cache_manager/cache_layout/cache_layout_factory.h"
#include "cache_manager/cache_manager_factory.h"
#include "configure/environment.h"
#include "connector/config.h"
#include "connector/connector.h"
#include "endpoints/pd_v2/pd_v2_prefill_completion.h"
#include "endpoints/pd_v2/pd_v2_prefill_endpoint.h"
#include "engine/model_driver.h"
#include "engine/warmup_cost_profiler.h"
#include "executor/layer_progress_tracker.h"
#include "global_cache_connector/global_cache_connector_factory.h"
#include "ipc/core/ipc_process_watchdog.h"
#include "ipc/functions/report_layer_progress.h"
#include "models/base/base_model_config.h"
#include "models/eagle3/eagle3_draft_config.h"
#include "pd_v2/configure/pd_v2_connector_config_builder.h"
#include "pd_v2/configure/pd_v2_runtime_config.h"
#include "pd_v2/decode/pd_v2_decode_hook.h"
#include "pd_v2/decode/pd_v2_decode_topology_sync.h"
#include "pd_v2/public/pd_v2_connector.h"
#include "pd_v2/public/pd_v2_connector_bootstrap.h"
#include "periphery/version_reporter.h"
#include "profiler/reporter.h"
#include "profiler/timer.h"
#include "runtime/fast_path_controller.h"
#include "runtime/speculative/common/speculative_resource_profile.h"
#ifdef ENABLE_DCU
#  include "device/hygon/graph/dcu_graph_eligibility.h"
#endif
#include "engine/engine_descriptor.h"
#include "runtime/infer_request.h"
#include "runtime/prompt_score.h"
#include "transfer/transfer_engine.h"
#include "utils/blocking_queue.h"
#include "utils/memory_allocator.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"
#include "utils/status.h"
#include "utils/tensor.h"
#include "utils/tokenizer.h"
#include "utils/waiter.h"

namespace ksana_llm {

InferenceEngine::InferenceEngine(Channel<std::pair<Status, std::shared_ptr<Request>>> &request_queue,
                                 std::shared_ptr<Environment> env, std::shared_ptr<Context> context,
                                 const std::string &model_perf_config, const std::string &model_perf_output_dir)
    : env_(env),
      context_(context),
      model_perf_config_(model_perf_config),
      model_perf_output_dir_(model_perf_output_dir),
      request_queue_(request_queue) {
  schedule_output_pool_ = std::make_shared<ScheduleOutputPool>();
  if (!context_->global->IsDistributedWorker()) {
    sampling_output_pool_ = std::make_shared<SamplingOutputPool>();
  }

  model_driver_ = std::make_shared<ModelDriver>(request_queue_, schedule_output_pool_, sampling_output_pool_, context_);
}

void InferenceEngine::SetEmbeddingStore(std::shared_ptr<EmbeddingStore> value) {
  model_driver_->SetEmbeddingStore(std::move(value));
}

InferenceEngine::~InferenceEngine() {
  if (cache_event_publisher_) cache_event_publisher_->Stop();
  // pd_v2: drop shared_ptr before unloading the .so (vtable lives there).
  if (pd_v2_prefill_endpoint_) {
    pd_v2_prefill_endpoint_.reset();
  }
  if (pd_v2_connector_) {
    pd_v2_connector_->Shutdown().GetMessage();
    pd_v2_connector_.reset();
  }
  if (pd_v2_dlopen_handle_ != nullptr) {
    dlclose(pd_v2_dlopen_handle_);
    pd_v2_dlopen_handle_ = nullptr;
  }
  KLLM_LOG_DEBUG << "InferenceEngine destroyed.";
}

void InferenceEngine::SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper) {
  ipc_func_wrapper_ = ipc_func_wrapper;
  model_driver_->SetIpcFuncWrapper(ipc_func_wrapper_);
}

void InferenceEngine::SetLocalEndpoint(std::shared_ptr<LocalEndpoint> local_endpoint) {
  local_endpoint_ = std::move(local_endpoint);
}

Status InferenceEngine::Initialize() {
  // Initialize device communications.
  STATUS_CHECK_RETURN(model_driver_->InitDeviceCommunication());

  RuntimeConfig runtime_config;
  STATUS_CHECK_RETURN(env_->GetRuntimeConfig(runtime_config));

  auto base_cfg = env_->GetBaseModelConfig();
  if (!base_cfg) return Status(RET_MODEL_INVALID, "base_model_config not initialized");

  PipelineConfig pipeline_config;
  STATUS_CHECK_RETURN(env_->GetPipelineConfig(pipeline_config));

  // Only for distributed mode.
  if (!context_->global->IsStandalone() || !context_->global->IsExpertParallelStandalone()) {
    distributed_control_coordinator_ = std::make_shared<DistributedControlCoordinator>(
        GetPacketObject, schedule_output_pool_, sampling_output_pool_, context_);

    KLLM_LOG_INFO << "InferenceEngine::Initialize distributed mode, start to initialize control cluster.";
    distributed_control_coordinator_->InitializeCluster();
    KLLM_LOG_INFO << "Initialize control cluster succeed.";
  }

  if (!context_->global->IsStandalone()) {
    const char *sampling_node_offload_layer_num_env = std::getenv("SAMPLING_NODE_OFFLOAD_LAYER_NUM");
    size_t sampling_node_offload_layer_num =
        sampling_node_offload_layer_num_env ? std::stoi(sampling_node_offload_layer_num_env) : 0;

    std::vector<int16_t> layer_nums = {static_cast<int16_t>(base_cfg->num_layer),
                                       static_cast<int16_t>(base_cfg->num_nextn_predict_layers)};

    KLLM_LOG_INFO << "Start to synchronize node layers, sampling_node_offload_layer_num:"
                  << sampling_node_offload_layer_num;
    std::vector<int16_t> layer_indexes;
    distributed_control_coordinator_->SynchronizeNodeLayers(layer_nums, runtime_config.mtp_step_num,
                                                            sampling_node_offload_layer_num, layer_indexes);
    pipeline_config.lower_layer_idx = layer_indexes[0];
    pipeline_config.upper_layer_idx = layer_indexes[1];
    pipeline_config.lower_nextn_layer_idx = layer_indexes[2];
    pipeline_config.upper_nextn_layer_idx = layer_indexes[3];
    env_->SetPipelineConfig(pipeline_config);

    KLLM_LOG_INFO << "InferenceEngine Synchronize layer range:[" << pipeline_config.lower_layer_idx << ", "
                  << pipeline_config.upper_layer_idx << ", " << pipeline_config.lower_nextn_layer_idx << ", "
                  << pipeline_config.upper_nextn_layer_idx << "].";

  } else {
    KLLM_LOG_INFO << "InferenceEngine::Initialize standalone mode, skip distributed coordinator.";

    pipeline_config.lower_layer_idx = 0;
    pipeline_config.upper_layer_idx = base_cfg->num_layer - 1;
    if (base_cfg->num_nextn_predict_layers != 0 && runtime_config.mtp_step_num > 0) {
      pipeline_config.lower_nextn_layer_idx = base_cfg->num_layer;
      pipeline_config.upper_nextn_layer_idx = base_cfg->num_layer + base_cfg->num_nextn_predict_layers - 1;
    } else if (runtime_config.eagle3_step_num > 0) {
      // One extra logical layer for the EAGLE3 draft head, mirroring InitializeBlockManagerConfig. The
      // draft is a single physical layer run once per speculated token, so the range never spans more than
      // one layer regardless of eagle3_step_num.
      pipeline_config.lower_nextn_layer_idx = base_cfg->num_layer;
      pipeline_config.upper_nextn_layer_idx = base_cfg->num_layer;
    }
    env_->SetPipelineConfig(pipeline_config);
    KLLM_LOG_INFO << "InferenceEngine set layer range:[" << pipeline_config.lower_layer_idx << ", "
                  << pipeline_config.upper_layer_idx << ", " << pipeline_config.lower_nextn_layer_idx << ", "
                  << pipeline_config.upper_nextn_layer_idx << "].";
  }

  // Create cache layout — flags are derived from the config inside the factory.
  block_cache_layout_ = CacheLayoutFactory::CreateModelCacheLayout(*base_cfg, runtime_config);
  block_cache_layout_->Initialize(*base_cfg, pipeline_config, runtime_config);

  // Get block size config of specific layers, runtime_config is changed, get it again.
  STATUS_CHECK_RETURN(env_->InitializeBlockManagerConfig(block_cache_layout_));
  STATUS_CHECK_RETURN(env_->GetRuntimeConfig(runtime_config));

  // set layer range to executors.
  KLLM_LOG_INFO << "InferenceEngine start reset pipeline config.";
  STATUS_CHECK_RETURN(model_driver_->ResetPipelineConfig(pipeline_config));
  KLLM_LOG_INFO << "InferenceEngine reset pipeline config finished.";

  // Build data communications between executors.
  if (!context_->global->IsStandalone()) {
    KLLM_LOG_INFO << "InferenceEngine start connect data channels.";
    STATUS_CHECK_RETURN(model_driver_->ConnectDataChannels(distributed_control_coordinator_));
    KLLM_LOG_INFO << "InferenceEngine connect data channels finished.";

    KLLM_LOG_INFO << "InferenceEngine start connect result reporter channel.";
    STATUS_CHECK_RETURN(model_driver_->InitializeResultReporter(distributed_control_coordinator_));
    KLLM_LOG_INFO << "InferenceEngine connect result reporter channel finished.";
  }

  // Load weight.
  KLLM_LOG_INFO << "InferenceEngine start load weight.";
  STATUS_CHECK_RETURN(model_driver_->LoadWeight());
  KLLM_LOG_INFO << "InferenceEngine load weight finished.";

  // Load model.
  KLLM_LOG_INFO << "InferenceEngine start load model.";
  STATUS_CHECK_RETURN(model_driver_->LoadModel());
  KLLM_LOG_INFO << "InferenceEngine load model finished.";

  // Initialize custom/multicast communications after loading model.
  STATUS_CHECK_RETURN(model_driver_->InitCustomCommunication());
  STATUS_CHECK_RETURN(model_driver_->InitMulticastCommunication());

  // Synchronize EP communicator config.
  if (!context_->global->IsExpertParallelStandalone()) {
    STATUS_CHECK_RETURN(model_driver_->SynchronizeEPCommunicationConfig(distributed_control_coordinator_));
  }

  ProfilerConfig profiler_config;
  STATUS_CHECK_RETURN(env_->GetProfilerConfig(profiler_config));
  profiler_config.process_role = "engine";
  InitProcessProfiler(profiler_config);

  // Create batch scheduler.
  // NOTE: BatchSchedulerConfig is also needed on distributed workers (e.g. rank1 in PP mode) to
  // correctly detect flags like enable_xgrammar, otherwise the vocab info loading below would be
  // skipped on workers and the executor process would fail with "Vocab info not initialized".
  BatchSchedulerConfig batch_scheduler_config;
  STATUS_CHECK_RETURN(env_->GetBatchSchedulerConfig(batch_scheduler_config));
  if (!context_->global->IsDistributedWorker()) {
    batch_scheduler_config.max_batch_size = runtime_config.max_batch_size;
    batch_scheduler_config.max_vocab_size = base_cfg->vocab_size;
    batch_scheduler_config.max_draft_vocab_size = base_cfg->vocab_size;
    // Set to draft_vocab_size for pruned draft model
    if (IsEagle3Active(base_cfg->eagle3, batch_scheduler_config.eagle3_step_num) &&
        base_cfg->eagle3->draft_vocab_size != base_cfg->eagle3->vocab_size) {
      batch_scheduler_config.max_draft_vocab_size = base_cfg->eagle3->draft_vocab_size;
    }
    KLLM_LOG_DEBUG << "Batch Scheduler Config Max Batch Size= " << batch_scheduler_config.max_batch_size
                   << ", Max Vocab Size= " << batch_scheduler_config.max_vocab_size
                   << ", max_pp_batch_num=" << batch_scheduler_config.max_pp_batch_num;

    // 启动期硬条件 gate：yaml 总开关 + async/调度器/并行度/高级特性等约束。
    FastPathController::GetInstance().InitializeAtStartup(batch_scheduler_config, runtime_config, base_cfg->type);
    if (!FastPathController::GetInstance().IsEnabledAtStartup()) {
      batch_scheduler_config.enable_executor_build_ahead = false;
      if (batch_scheduler_config.scheduler_type == SchedulerType::EVENT_DRIVEN &&
          !batch_scheduler_config.max_pp_batch_num_explicitly_set) {
        batch_scheduler_config.max_pp_batch_num = pipeline_config.world_size;
      }
    }
    env_->SetBatchSchedulerConfig(batch_scheduler_config);
    STATUS_CHECK_RETURN(env_->GetRuntimeConfig(runtime_config));
  }

  // Calc block number after model loaded.
  KLLM_LOG_INFO << "InferenceEngine calc block number.";
  size_t device_free, device_total;
  STATUS_CHECK_RETURN(model_driver_->GetDeviceMemory(&device_free, &device_total));
  KLLM_LOG_INFO << "InferenceEngine Get device memory, free:" << device_free << ", total:" << device_total;
  STATUS_CHECK_RETURN(env_->CalculateBlockNumber(device_free, device_total));

  if (!context_->global->IsStandalone()) {
    KLLM_LOG_INFO << "Start to synchronize cache block num.";

    std::vector<size_t> node_block_nums;
    std::vector<size_t> block_nums = {env_->GetTotalDeviceBlockNum(), env_->GetTotalHostBlockNum()};
    distributed_control_coordinator_->SynchronizeCacheBlockNum(block_nums, node_block_nums);

    pipeline_config.device_block_num = node_block_nums[0];
    pipeline_config.host_block_num = node_block_nums[1];
    KLLM_LOG_INFO << "InferenceEngine Synchronize device block num " << pipeline_config.device_block_num
                  << ", host block_num " << pipeline_config.host_block_num << ".";

    env_->SetPipelineConfig(pipeline_config);
    env_->ResetPipelineBlockNumber();
  }

  KLLM_LOG_INFO << "InferenceEngine create block allocator group.";
  BlockAllocatorManagerConfig block_allocator_manager_config;

  for (size_t dp_id = 0; dp_id < context_->global->GetAttentionDataParallelSize(); ++dp_id) {
    BlockAllocatorGroupConfig dp_group_config;
    dp_group_config.devices = env_->GetDataParaGroupDevices(dp_id);
    dp_group_config.device_block_num = env_->GetTotalDeviceBlockNum();
    dp_group_config.host_block_num = env_->GetTotalHostBlockNum();
    dp_group_config.block_size = runtime_config.attn_backend_config.block_size;

    block_allocator_manager_config[dp_id] = dp_group_config;
  }

  BlockManagerConfig block_manager_config;
  STATUS_CHECK_RETURN(env_->GetBlockManagerConfig(block_manager_config));
  const size_t swa_block_num = block_manager_config.swa_device_allocator_config.blocks_num;
  const size_t swa_block_size = block_manager_config.swa_device_allocator_config.block_size;
  const size_t main_block_num = block_manager_config.device_allocator_config.blocks_num;
  const size_t main_block_size = block_manager_config.device_allocator_config.block_size;
  const size_t draft_block_num = block_manager_config.draft_device_allocator_config.blocks_num;
  const size_t draft_block_size = block_manager_config.draft_device_allocator_config.block_size;
  BlockAllocatorManagerConfig draft_block_allocator_manager_config;
  if (draft_block_num > 0 && draft_block_size > 0) {
    KLLM_LOG_INFO << "InferenceEngine create EAGLE3 Draft block allocator config, draft_block_num=" << draft_block_num
                  << ", draft_block_size=" << draft_block_size;
    for (size_t dp_id = 0; dp_id < context_->global->GetAttentionDataParallelSize(); ++dp_id) {
      BlockAllocatorGroupConfig draft_dp_group_config;
      draft_dp_group_config.devices = env_->GetDataParaGroupDevices(dp_id);
      // Draft KV is derived from Target IDs and never swapped independently,
      // so only the executor-side device pool is required.
      draft_dp_group_config.device_block_num = draft_block_num;
      draft_dp_group_config.host_block_num = 0;
      draft_dp_group_config.block_size = draft_block_size;
      draft_block_allocator_manager_config[dp_id] = draft_dp_group_config;
    }
  }
  BatchSchedulerConfig swa_log_bs_cfg;
  STATUS_CHECK_RETURN(env_->GetBatchSchedulerConfig(swa_log_bs_cfg));
  const float swa_block_num_ratio = swa_log_bs_cfg.swa_block_num_ratio;
  BlockAllocatorManagerConfig swa_block_allocator_manager_config;
  // 要建 SWA 池 = sliding_window_size>0；swa_block_size>0 = 布局已注册（防御）
  CacheManagerConfig cache_manager_config;
  STATUS_CHECK_RETURN(env_->GetCacheManagerConfig(cache_manager_config));
  if (cache_manager_config.sliding_window_size > 0 && swa_block_size > 0) {
    KLLM_LOG_INFO << "InferenceEngine create SWA block allocator group, sliding_window="
                  << cache_manager_config.sliding_window_size
                  << ", swa_block_num_ratio=" << swa_block_num_ratio
                  << ", swa_block_num=" << swa_block_num << ", swa_block_size=" << swa_block_size
                  << ", main_block_num=" << main_block_num << ", main_block_size=" << main_block_size;
    for (size_t dp_id = 0; dp_id < context_->global->GetAttentionDataParallelSize(); ++dp_id) {
      BlockAllocatorGroupConfig swa_dp_group_config;
      swa_dp_group_config.devices = env_->GetDataParaGroupDevices(dp_id);
      swa_dp_group_config.device_block_num = swa_block_num;
      swa_dp_group_config.host_block_num = 0;
      swa_dp_group_config.block_size = swa_block_size;
      swa_block_allocator_manager_config[dp_id] = swa_dp_group_config;
    }
  }

  const size_t mamba_block_num = block_manager_config.mamba_device_allocator_config.blocks_num;
  const size_t mamba_block_size = block_manager_config.mamba_device_allocator_config.block_size;
  BlockAllocatorManagerConfig mamba_block_allocator_manager_config;
  if (mamba_block_num > 0 && mamba_block_size > 0) {
    KLLM_LOG_INFO << "InferenceEngine create Mamba block allocator group, mamba_block_num=" << mamba_block_num
                  << ", mamba_block_size=" << mamba_block_size << ", main_block_num=" << main_block_num
                  << ", main_block_size=" << main_block_size;
    for (size_t dp_id = 0; dp_id < context_->global->GetAttentionDataParallelSize(); ++dp_id) {
      BlockAllocatorGroupConfig mamba_dp_group_config;
      mamba_dp_group_config.devices = env_->GetDataParaGroupDevices(dp_id);
      mamba_dp_group_config.device_block_num = mamba_block_num;
      mamba_dp_group_config.host_block_num = 0;
      mamba_dp_group_config.block_size = mamba_block_size;
      mamba_block_allocator_manager_config[dp_id] = mamba_dp_group_config;
    }
  }

  // Create cache manager.
  if (!context_->global->IsDistributedWorker()) {
    std::shared_ptr<MemoryAllocatorInterface> memory_allocator_ = std::make_shared<MemoryAllocator>();
    BlockAllocatorManager block_allocator_manager(true, block_allocator_manager_config, memory_allocator_, context_);

    // Create SWA block allocator manager when SWA is enabled.
    std::unique_ptr<BlockAllocatorManager> swa_block_allocator_manager;
    if (!swa_block_allocator_manager_config.empty()) {
      swa_block_allocator_manager = std::make_unique<BlockAllocatorManager>(true, swa_block_allocator_manager_config,
                                                                            memory_allocator_, context_);
    }

    std::unique_ptr<BlockAllocatorManager> mamba_block_allocator_manager;
    if (!mamba_block_allocator_manager_config.empty()) {
      mamba_block_allocator_manager = std::make_unique<BlockAllocatorManager>(
          true, mamba_block_allocator_manager_config, memory_allocator_, context_);
    }

    KLLM_LOG_INFO << "InferenceEngine create cache manager.";
    for (size_t dp_id = 0; dp_id < context_->global->GetAttentionDataParallelSize(); ++dp_id) {
      std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group =
          block_allocator_manager.GetBlockAllocatorGroup(dp_id);
      std::shared_ptr<BlockAllocatorGroupInterface> swa_block_allocator_group;
      if (swa_block_allocator_manager) {
        swa_block_allocator_group = swa_block_allocator_manager->GetBlockAllocatorGroup(dp_id);
      }
      std::shared_ptr<BlockAllocatorGroupInterface> mamba_block_allocator_group;
      if (mamba_block_allocator_manager) {
        mamba_block_allocator_group = mamba_block_allocator_manager->GetBlockAllocatorGroup(dp_id);
      }
      cache_managers_.emplace_back(CacheManagerFactory::CreateCacheManager(
          cache_manager_config, block_allocator_group, swa_block_allocator_group, mamba_block_allocator_group));
    }
  }

  // Create block managers on executors (Target KV + optional Draft/SWA/Mamba).
  STATUS_CHECK_RETURN(
      model_driver_->CreateBlockManager(block_allocator_manager_config, draft_block_allocator_manager_config,
                                        swa_block_allocator_manager_config, mamba_block_allocator_manager_config));

  if (!context_->global->IsStandalone()) {
    distributed_control_coordinator_->Barrier();
  }

  // Initialize tokenzier
  Singleton<Tokenizer>::GetInstance()->InitTokenizer(base_cfg->path);

  // Get vocab info and store in Environment for Executor to use
  if (batch_scheduler_config.enable_xgrammar) {
    VocabInfo vocab_info;
    auto tokenizer = Singleton<Tokenizer>::GetInstance();

    Status vocab_status = tokenizer->GetVocabInfo(vocab_info.vocab, vocab_info.vocab_size, vocab_info.stop_token_ids);
    if (vocab_status.OK()) {
      vocab_info.initialized = true;
      // Detect tokenizer metadata (vocab_type, add_prefix_space)
      // This is done in Engine process where Python API is safe to use
      Status metadata_status = tokenizer->DetectTokenizerMetadata(vocab_info);
      if (!metadata_status.OK()) {
        KLLM_LOG_WARNING << "Failed to detect tokenizer metadata: " << metadata_status.GetMessage()
                         << ", using defaults";
      }

      // Get think_end_token_ids from Environment (set by InitService earlier)
      vocab_info.think_end_token_ids = env_->GetThinkEndTokenIds();

      env_->SetVocabInfo(vocab_info);
      KLLM_LOG_INFO << "Vocab info stored in Environment, vocab_size: " << vocab_info.vocab_size
                    << ", stop_token_ids size: " << vocab_info.stop_token_ids.size()
                    << ", vocab_type: " << vocab_info.vocab_type
                    << ", add_prefix_space: " << vocab_info.add_prefix_space
                    << ", think_end_token_ids size: " << vocab_info.think_end_token_ids.size();
    } else {
      KLLM_LOG_WARNING << "Failed to get vocab info: " << vocab_status.GetMessage();
    }
  }

  // Create TransferEngine instance first (before batch scheduler).
  // pd_v2 has its own data plane (Mooncake tent + libpd_v2_connector_mooncake.so)
  // and does NOT use the V1 TransferEngine / Connector. Skipping V1 here:
  //   - removes "Invalid request_id: -1" / "Task address is empty" log noise,
  //   - reclaims a few seconds of boot time,
  //   - prevents two stacks from racing on the same notify channels.
  // We still set up the layer_progress_queue unconditionally because the
  // V1 LayerProgressTracker singleton in the executor pushes to it
  // regardless of whether V1 transfer is enabled — null queue → crash.
  ConnectorConfig connector_config;
  Status status = env_->GetConnectorConfigs(connector_config);
  if (status.OK() && connector_config.group_role != GroupRole::NONE) {
    auto layer_progress_queue = std::make_shared<BlockingQueue<LayerProgressInfo>>();
    ipc_func_wrapper_->SetLayerProgressRecvQueue(layer_progress_queue);
    if (!connector_config.is_pd_v2) {
      transfer_engine_ = std::make_shared<TransferEngine>();
      // Set IpcFuncWrapper to TransferEngine (which will set it to Connector)
      transfer_engine_->SetIpcFuncWrapper(ipc_func_wrapper_);
      transfer_engine_->Initialize(connector_config.group_role);
      transfer_engine_->SetLayerProgressRecvQueue(layer_progress_queue);
      KLLM_LOG_INFO << "TransferEngine created and initialized.";
    } else {
      KLLM_LOG_INFO << "pd_v2 enabled: skipping V1 TransferEngine / Connector setup "
                    << "(layer_progress_queue still wired so executor's V1 LayerProgressTracker "
                    << "has somewhere to push).";
    }
  }

  // Create global cache connector if configured.
  GlobalCacheConnectorConfig global_cache_config;
  Status global_cache_status = env_->GetGlobalCacheConnectorConfig(global_cache_config);
  if (global_cache_status.OK()) {
    global_cache_config.device_count = context_->global->GetAttentionTensorParallelSize();
    // engine 侧 connector 也把节点号写进 key；不读 yaml，与 executor 同一来源（NODE_RANK）。
    global_cache_config.pp_rank = static_cast<int>(context_->global->GetNodeRank());
    global_cache_config.pp_size = static_cast<int>(std::max<size_t>(1, context_->global->GetWorldSize()));
    global_cache_config.block_byte_size = runtime_config.attn_backend_config.block_size;

    global_cache_connector_ = GlobalCacheConnectorFactory::CreateConnector(global_cache_config);
    if (global_cache_connector_) {
      KLLM_LOG_INFO << "GlobalCacheConnector created and initialized in engine.";
    } else {
      KLLM_LOG_WARNING << "Failed to create GlobalCacheConnector, global cache will be unavailable.";
    }
  }

  // Worker 没有 CacheManager：只用 master 下发的 block id 在本机查询拉取，并把 Put 完成回传 master。
  if (context_->global->IsDistributedWorker() && global_cache_connector_ && ipc_func_wrapper_ &&
      distributed_control_coordinator_) {
    auto collector = std::make_shared<GlobalCacheQueryCollector>();
    ipc_func_wrapper_->SetGlobalCacheQueryDoneCallableCollector(collector);
    ipc_func_wrapper_->SetGlobalCachePutDoneForwarder(
        [this](int device_id, int64_t req_id, int fa_put_blocks, int swa_put_blocks) {
          // IPC 的卡号仍是本机卡号；上报时带上本机节点号，由 master 换成全局卡号。
          distributed_control_coordinator_->ReportGlobalCachePutDone(static_cast<int>(context_->global->GetNodeRank()),
                                                                     device_id, req_id, fa_put_blocks, swa_put_blocks);
        });
    model_driver_->SetGlobalCachePpQuery(distributed_control_coordinator_, collector, global_cache_config.timeout_ms);
    KLLM_LOG_INFO << "worker global cache query collector wired, timeout_ms=" << global_cache_config.timeout_ms;
  }

  // Create batch scheduler.
  if (!context_->global->IsDistributedWorker()) {
    KLLM_LOG_INFO << "InferenceEngine create batch scheduler.";

    if (batch_scheduler_config.scheduler_type == SchedulerType::EVENT_DRIVEN) {
      const size_t attn_dp_size = context_->global->GetAttentionDataParallelSize();
      auto event_driven_schedule_processor = std::make_shared<EventDrivenScheduleProcessor>(
          attn_dp_size, pipeline_config.world_size, batch_scheduler_config.max_pp_batch_num,
          batch_scheduler_config.enable_executor_build_ahead);

      const bool use_model_perf_backend = InitModelPerfBackend(event_driven_schedule_processor, batch_scheduler_config);
      if (!use_model_perf_backend) {
        event_driven_schedule_processor->SetScheduleBackend(
            std::make_shared<ContinuousBatchingBackend>(batch_scheduler_config, runtime_config));
        if (runtime_config.parallel_basic_config.expert_world_size > 1) {
          CacheManagerConfig cache_config;
          STATUS_CHECK_RETURN(env_->GetCacheManagerConfig(cache_config));
          const auto spec_profile = SpeculativeRegistry::Get().Aggregate(batch_scheduler_config);
          event_driven_schedule_processor->SetExpertParallelKeepAlive(
              static_cast<size_t>(spec_profile.workload_multiplier) + 2, cache_config.block_token_num);
        }
      }
      event_driven_schedule_processor->SetCacheManagers(cache_managers_);

      auto hook_manager = std::make_shared<ScheduleHookManager>();

      // 创建 GlobalCacheFetcher 并注入到 GlobalCacheQueryHook
      {
        const int tp_size = context_->global->GetAttentionTensorParallelSize();
        const int world_size = static_cast<int>(std::max<size_t>(1, context_->global->GetWorldSize()));
        // Fetcher 要等齐全部机器上的卡，不是只等本机这几张。
        const int device_count = tp_size * world_size;
        std::shared_ptr<IpcFuncWrapper> fetcher_ipc = global_cache_connector_ ? ipc_func_wrapper_ : nullptr;
        // role 与节点身份一一对应:
        //   V1 standalone -> ""，V1 Prefill -> "prefill"，V1 Decode -> "decode"，
        //   pd_v2 Prefill -> "pd_v2_prefill"，pd_v2 Decode -> "pd_v2_decode"。
        const std::string fetcher_role = DetermineGlobalCacheFetcherRole(connector_config, status.OK());
        auto global_cache_fetcher =
            std::make_shared<GlobalCacheFetcher>(device_count, fetcher_ipc, fetcher_role,
                                                 global_cache_config.fetch_thread_num, global_cache_config.timeout_ms);
        global_cache_fetcher->SetPipelineShape(tp_size, world_size);

        if (global_cache_connector_) {
          ipc_func_wrapper_->SetGlobalCacheQueryDoneCallableFetcher(global_cache_fetcher);
        }
        if (world_size > 1 && distributed_control_coordinator_ && global_cache_connector_) {
          auto coord = distributed_control_coordinator_;
          // 注入而非 Fetcher 直连 ControlChannel；world_size==1 不挂。
          global_cache_fetcher->SetRemoteQueryFn(
              [coord](int64_t req_id, const std::vector<int> &token_ids, size_t local_cached_len, int block_size,
                      const std::vector<int> &kv_cache_block_ids, const std::vector<int> &swa_kv_cache_block_ids,
                      const std::vector<size_t> &swa_block_idx_offsets, size_t swa_window_block_num,
                      size_t max_cached_len, std::vector<int> *sent_node_ranks) {
                return coord->BroadcastGlobalCacheQuery(
                    req_id, token_ids, local_cached_len, block_size, kv_cache_block_ids, swa_kv_cache_block_ids,
                    swa_block_idx_offsets, swa_window_block_num, max_cached_len, sent_node_ranks);
              });
          coord->SetGlobalCacheFetcher(global_cache_fetcher);
        }
        // SWA 命中边界要按窗口覆盖的 block 数对齐，公式与本地 prefix 命中判据保持一致。
        global_cache_fetcher->SetSlidingWindowSize(cache_manager_config.sliding_window_size);
        global_cache_fetcher->Start();

        const bool is_pd_v2_decode = (fetcher_role == "pd_v2_decode");
        const char *enable_global_cache_hook_env = std::getenv("ENABLE_GLOBAL_CACHE_HOOK");
        const bool enable_global_cache_hook =
            (enable_global_cache_hook_env != nullptr && std::string(enable_global_cache_hook_env) == "1");
        if (enable_global_cache_hook || is_pd_v2_decode) {
          auto global_cache_hook = std::make_shared<GlobalCacheQueryHook>(global_cache_fetcher, batch_scheduler_config,
                                                                          /*hook_idx=*/0, is_pd_v2_decode);
          hook_manager->AddHook(global_cache_hook);

          event_driven_schedule_processor->SetPdV2DecodeMode(is_pd_v2_decode);

          KLLM_LOG_INFO << "GlobalCacheQueryHook created and added to event-driven scheduler, device_count="
                        << device_count << ", global_cache_enabled=" << (global_cache_connector_ != nullptr)
                        << ", defer_admission_on_block_full=" << is_pd_v2_decode;
        } else {
          KLLM_LOG_INFO << "GlobalCacheQueryHook disabled (ENABLE_GLOBAL_CACHE_HOOK="
                        << (enable_global_cache_hook_env ? enable_global_cache_hook_env : "not set") << ")";
        }
      }

      // pd_v2 cross-node Prefill/Decode bootstrap.
      // 详见 BootstrapPdV2Connector：dlopen 后端 .so、创建 connector 并按角色注册
      // Decode hook / Prefill endpoint。非 pd_v2 Prefill/Decode 节点为 no-op。
      STATUS_CHECK_RETURN(BootstrapPdV2Connector(event_driven_schedule_processor, hook_manager));

      // 创建 GlobalCachePutTracker，防止 put 进行中释放 block 导致 use-after-free
      if (global_cache_connector_) {
        const int tp_size = context_->global->GetAttentionTensorParallelSize();
        const int world_size = static_cast<int>(std::max<size_t>(1, context_->global->GetWorldSize()));
        // 与 Fetcher 相同：要等齐全部机器上的卡，不是只等本机这几张。
        const int device_count = tp_size * world_size;
        auto put_tracker = std::make_shared<GlobalCachePutTracker>(device_count, cache_managers_[0]);
        put_tracker->SetDpCacheManagers(cache_managers_);
        event_driven_schedule_processor->SetGlobalCachePutTracker(put_tracker);
        ipc_func_wrapper_->SetGlobalCachePutDoneCallableTracker(put_tracker);
        if (world_size > 1 && distributed_control_coordinator_) {
          distributed_control_coordinator_->SetGlobalCachePutTracker(put_tracker);
        }
        KLLM_LOG_INFO << "GlobalCachePutTracker created for event-driven scheduler, device_count=" << device_count;
      }

      event_driven_schedule_processor->SetScheduleHookManager(hook_manager);

      if (!use_model_perf_backend) {
        event_driven_schedule_processor->SetWorkloadBalancer(std::make_shared<BasicWorkloadBalancer>(
            attn_dp_size, static_cast<size_t>(batch_scheduler_config.max_batch_size),
            static_cast<size_t>(batch_scheduler_config.max_decode_tokens_per_req),
            static_cast<size_t>(batch_scheduler_config.max_step_token_num)));
      }

      // The legacy request-bucket path is explicit and off by default.
      // ModelPerfBackend also uses the global queue and does not use the distributor.
      if (!use_model_perf_backend && batch_scheduler_config.pp_multibatch_wb_strategy.enable &&
          batch_scheduler_config.max_pp_batch_num > 1) {
        auto distributor = std::make_shared<PpBatchDistributor>(batch_scheduler_config.pp_multibatch_wb_strategy);
        event_driven_schedule_processor->SetPpBatchDistributor(std::move(distributor));
      }

      schedule_processor_ = event_driven_schedule_processor;
      schedule_processor_->Initialize(nullptr);
    } else {
      if (ModelPerfRequested(model_perf_config_)) {
        KLLM_THROW("ModelPerf requires event-driven scheduler (scheduler_type=1); refusing to start serving");
      }
      auto batch_scheduler =
          std::make_shared<BatchScheduler>(batch_scheduler_config, runtime_config, schedule_output_pool_);
      // Under KLLM_PCP_OPT_8CARD_DP the scheduler has dp_num=2 routing groups but only one node-wide KV
      // cache_manager (created above with GetAttentionDataParallelSize()==1), so all groups share
      // cache_managers_[0]. Normal DP keeps the 1:1 mapping (cache_managers_[dp_id]).
      const size_t scheduler_dp_num = batch_scheduler->GetDpNum();
      for (size_t dp_id = 0; dp_id < scheduler_dp_num; ++dp_id) {
        if (cache_managers_.size() == scheduler_dp_num) {
          batch_scheduler->SetCacheManager(cache_managers_[dp_id], dp_id);
        } else {
          KLLM_CHECK_WITH_INFO(
              cache_managers_.size() == 1,
              fmt::format("cache_managers {} vs scheduler dp_num {}: expected 1 shared manager or {}",
                          cache_managers_.size(), scheduler_dp_num, scheduler_dp_num));
          batch_scheduler->SetCacheManager(cache_managers_[0], dp_id);
        }
      }

      // Set TransferEngine for batch scheduler if it exists
      if (transfer_engine_) {
        batch_scheduler->SetTransferEngine(transfer_engine_);
        KLLM_LOG_INFO << "TransferEngine set for BatchScheduler.";
      }

      // 创建 GlobalCachePutTracker 并注入 BatchScheduler 和 IPC callable。
      if (global_cache_connector_) {
        const int tp_size = context_->global->GetAttentionTensorParallelSize();
        const int world_size = static_cast<int>(std::max<size_t>(1, context_->global->GetWorldSize()));
        // 与 Fetcher 相同：要等齐全部机器上的卡，不是只等本机这几张。
        const int device_count = tp_size * world_size;
        auto put_tracker = std::make_shared<GlobalCachePutTracker>(device_count, cache_managers_[0]);
        std::dynamic_pointer_cast<BatchScheduler>(batch_scheduler)->SetGlobalCachePutTracker(put_tracker);
        ipc_func_wrapper_->SetGlobalCachePutDoneCallableTracker(put_tracker);
        if (world_size > 1 && distributed_control_coordinator_) {
          distributed_control_coordinator_->SetGlobalCachePutTracker(put_tracker);
        }
        KLLM_LOG_INFO << "GlobalCachePutTracker created and injected, device_count=" << device_count;
      }

      schedule_processor_ = std::make_shared<ScheduleProcessor>(batch_scheduler_config.enable_async,
                                                                batch_scheduler_config.max_pp_batch_num);
      schedule_processor_->Initialize(batch_scheduler);
    }

    if (transfer_engine_) {
      model_driver_->SetTransferEngine(transfer_engine_);
    }
    model_driver_->SetRuntimeConfigAndFetchModelConfig(runtime_config);
    model_driver_->SetScheduleProcessor(schedule_processor_);

    // PD 分离：将 GlobalCache 角色传递给 ModelDriver，用于在调度时发送 prefill 通知
    if (global_cache_status.OK()) {
      model_driver_->SetGlobalCacheRole(global_cache_config.role);
    }

    // For locking with scheduler thread.
    ScheduleOutputParser::SetScheduleProcessor(schedule_processor_);
  }

  // PD 分离 v2 + PP：分布式 worker（node_rank>0）不进入 chief-only 块，因此不会调用
  // BootstrapPdV2Connector 里的 decode topology all-gather。若不让 worker 参与，chief
  // (node_rank==0) 会在 SynchronizeDecodeTopology 处等到 300s 后 Initialize 失败。
  // 这里让 worker 轻量地把自己 stage 的 KV pool 拓扑注入 all-gather，解开死锁。
  STATUS_CHECK_RETURN(SyncPdV2DecodeTopologyWorker());

  // PD 分离 v2 + PP：prefill 分布式 worker（node_rank>0）同样不进入 chief-only 块，因此
  // RegisterPdV2PrefillEndpoint（含 SetPdV2BarrierDoneCallback + report_kv_done_fn 接线）从不在
  // worker 上运行 —— worker 完成的 barrier 被 PdV2BarrierDoneCallable "no callback registered" 丢弃，
  // entry 的 expected_node_reports 永远收不齐 → 30s kv-done 超时。这里补 worker→entry 的 KV-done 回流。
  SyncPdV2PrefillWorker();

  if (env_->IsReportVersion()) {
    VersionReporter::GetInstance().Init();
  }

  // Create executor runtime on executor process.
  // Get vocab info to pass to executor (already set in Environment earlier)
  VocabInfo vocab_info;
  Status vocab_status = env_->GetVocabInfo(vocab_info);
  if (!vocab_status.OK()) {
    KLLM_LOG_WARNING << "Failed to get vocab info for executor: " << vocab_status.GetMessage();
  } else {
    KLLM_LOG_INFO << "Passing vocab info to executor, vocab_size: " << vocab_info.vocab_size
                  << ", think_end_token_ids size: " << vocab_info.think_end_token_ids.size();
  }
  STATUS_CHECK_RETURN(model_driver_->CreateExecutorRuntime(vocab_info));

  return Status();
}

Status InferenceEngine::DoWarmupRun() {
  if (std::getenv("DISABLE_WARMUP") != nullptr) {
    KLLM_LOG_DEBUG << "warmup is disabled";
    return Status();
  }

  // pd_v2 Decode 需先等到一个健康的 Prefill peer，否则 warmup 请求会因 CanAccept 失败而
  // 产生空输出（详见 WaitForPdV2DecodePeer）。非 pd_v2 Decode 节点为 no-op。
  WaitForPdV2DecodePeer();

  auto cache_model_cfg = env_->GetBaseModelConfig();
  if (!cache_model_cfg) {
    return Status(RET_INVALID_ARGUMENT, "No model config found for warmup run.");
  }
  const bool is_embedding = cache_model_cfg->is_embedding_model;

  RuntimeConfig runtime_config;
  STATUS_CHECK_RETURN(env_->GetRuntimeConfig(runtime_config));
  bool prefill_only_warmup = false;
#ifdef ENABLE_DCU
  prefill_only_warmup = !is_embedding && UsesCacheFreePrefillAttention(runtime_config);
#endif
  // Cache-free scoring warmup bypasses the prompt-score pipeline. Preserve
  // the existing internal-id rules for PD prefill and PD-v2 decode as well.
  bool use_internal_request_id = prefill_only_warmup;
  ConnectorConfig connector_config;
  env_->GetConnectorConfigs(connector_config);
  use_internal_request_id |= connector_config.group_role == GroupRole::PREFILL;
  PdV2RuntimeConfig pd_v2_rt_warmup;
  if (env_->GetPdV2RuntimeConfig(pd_v2_rt_warmup).OK() && pd_v2_rt_warmup.is_pd_v2 &&
      pd_v2_rt_warmup.group_role == GroupRole::DECODE) {
    use_internal_request_id = true;
  }

  int max_warmup_input_length = std::min(static_cast<int>(runtime_config.max_seq_len), 2048);
  if (std::getenv("MAX_WARMUP_INPUT_LENGTH") != nullptr) {
    max_warmup_input_length = std::stoi(std::getenv("MAX_WARMUP_INPUT_LENGTH"));
  }
  if (prefill_only_warmup && max_warmup_input_length < 2) {
    return Status(RET_INVALID_ARGUMENT, "Prefill-only /forward warmup requires MAX_WARMUP_INPUT_LENGTH >= 2.");
  }

  const int warmup_input_length_step = 64;
  std::vector<int> warmup_input_lengths;
  // Use <= to include the boundary length, ensuring warmup covers the full max input length.
  for (int i = warmup_input_length_step; i <= max_warmup_input_length; i += warmup_input_length_step) {
    warmup_input_lengths.push_back(i);
  }
  if (prefill_only_warmup && warmup_input_lengths.empty()) {
    warmup_input_lengths.push_back(max_warmup_input_length);
  }

  pybind11::gil_scoped_release release;
  KLLM_LOG_INFO << "Start to do warmup run, mode="
                << (prefill_only_warmup ? "prefill_only_forward" : (is_embedding ? "embedding" : "generation"))
                << ", warmup req number=" << warmup_input_lengths.size();

  for (int input_length : warmup_input_lengths) {
    auto warmup_run_input = std::make_shared<KsanaPythonInput>();

    // Fill dummy tokens.
    std::vector<int> input_tokens(input_length, 0);
    for (int i = 0; i < input_length; ++i) {
      input_tokens[i] = i % 100;  // Fill with some dummy tokens.
    }
    warmup_run_input->input_tokens = input_tokens;
    warmup_run_input->sampling_config.ignore_eos = true;

    if (is_embedding) {
      // Embedding: only one prefill forward, no decode step.
      warmup_run_input->sampling_config.max_new_tokens = 1;
      // Set request_target with "layernorm" to trigger the embedding LmHead path.
      TargetDescribe target_desc;
      target_desc.token_reduce_mode = TokenReduceMode::GATHER_ALL;
      warmup_run_input->request_target["layernorm"] = target_desc;
    } else if (prefill_only_warmup) {
      // Match the native /forward scoring endpoint: return one target-token
      // probability for every prompt position except the final token. Keeping
      // max_new_tokens at one makes AttentionMetaCreator choose cache-free
      // dense varlen and completes the request without entering decode.
      warmup_run_input->sampling_config.max_new_tokens = 1;
      TargetDescribe target_desc;
      target_desc.cutoff_layer.clear();
      target_desc.slice_pos = {{0, input_length - 2}};
      target_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
      warmup_run_input->request_target["logits"] = std::move(target_desc);
    } else {
      // LLM: one context + one decode.
      warmup_run_input->sampling_config.max_new_tokens = 2;
    }

    auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
    auto req = std::make_shared<Request>(warmup_run_input, req_ctx);

    // Internal warmup requests bypass PD waits and, when selected above,
    // the prompt-score request pipeline.
    if (use_internal_request_id) {
      req->req_id = -1;
      req->req_ids[0] = -1;
    }

    req->waiter = std::make_shared<Waiter>(1);
    request_queue_.Write({Status(), req});
    req->waiter->Wait();

    // Verification.
    if (is_embedding) {
      if (req->response.find("layernorm") == req->response.end()) {
        KLLM_LOG_WARNING << "Embedding warmup (len=" << input_length
                         << ") did not produce 'layernorm' response, skipping verification";
      }
    } else if (prefill_only_warmup) {
      if (!req->finish_status.OK()) {
        return Status(req->finish_status.GetCode(),
                      fmt::format("Prefill-only /forward warmup failed for input length {}: {}", input_length,
                                  req->finish_status.GetMessage()));
      }
      if (req->response.find("logits") == req->response.end()) {
        return Status(RET_INVALID_ARGUMENT,
                      fmt::format("Prefill-only /forward warmup (len={}) did not produce logits.", input_length));
      }
    } else {
      for (const auto &[output, req_logprobs, total_score] : req->output_group) {
        KLLM_CHECK_WITH_INFO(req->input_tokens.size() < output.size(),
                             "Warmup run generated empty output tokens. Inference run failed");
      }
    }
  }

  KLLM_LOG_INFO << "End to do warmup run, mode="
                << (prefill_only_warmup ? "prefill_only_forward" : (is_embedding ? "embedding" : "generation"));
  pybind11::gil_scoped_acquire acquire;
  return Status();
}

bool InferenceEngine::InitModelPerfBackend(
    std::shared_ptr<EventDrivenScheduleProcessor> event_driven_schedule_processor,
    const BatchSchedulerConfig &batch_scheduler_config) {
  if (!ModelPerfRequested(model_perf_config_)) {
    if (!model_perf_config_.empty()) {
      KLLM_LOG_WARNING << "Ignoring --model-perf-config because ENABLE_MODEL_PERF is not 1; keeping serving";
    }
    return false;
  }
  const std::string &config_path = model_perf_config_;

  KLLM_LOG_INFO << "ModelPerfBackend activated. config=" << config_path << ", output_dir=" << model_perf_output_dir_;

  auto cache_model_cfg = env_->GetBaseModelConfig();
  if (!cache_model_cfg) {
    KLLM_THROW("ModelPerfBackend: failed to get BaseModelConfig (null).");
  }
  if (cache_model_cfg->vocab_size == 0) {
    KLLM_THROW("ModelPerfBackend: BaseModelConfig.vocab_size is 0");
  }

  RuntimeConfig runtime_config;
  Status runtime_config_status = env_->GetRuntimeConfig(runtime_config);
  if (!runtime_config_status.OK()) {
    KLLM_THROW(fmt::format("ModelPerfBackend: failed to get RuntimeConfig: {}", runtime_config_status.GetMessage()));
  }

  const size_t attn_dp_size = context_->global->GetAttentionDataParallelSize();
  auto model_perf_backend = std::make_shared<ModelPerfBackend>(
      batch_scheduler_config, config_path, cache_model_cfg->vocab_size,
      runtime_config.attn_backend_config.block_token_num, attn_dp_size, model_perf_output_dir_);
  event_driven_schedule_processor->SetScheduleBackend(model_perf_backend);

  // 使用专用 balancer（透传 attn_dp_group_id，不做轮询覆写）
  auto model_perf_balancer = std::make_shared<ModelPerfWorkloadBalancer>(attn_dp_size);
  event_driven_schedule_processor->SetWorkloadBalancer(model_perf_balancer);

  // SetWorkloadBalancer 完成后，将 processor 注入 backend
  model_perf_backend->SetScheduleProcessor(event_driven_schedule_processor);
  model_perf_backend_ = model_perf_backend;
  return true;
}

std::string InferenceEngine::DetermineGlobalCacheFetcherRole(const ConnectorConfig &connector_config,
                                                             bool connector_config_ok) {
  // pd_v2 read-sites consult PdV2RuntimeConfig (process-internal) rather than
  // ConnectorConfig to keep V1 derivations from leaking — see K7.
  PdV2RuntimeConfig pd_v2_rt;
  const bool is_pd_v2 = env_->GetPdV2RuntimeConfig(pd_v2_rt).OK() && pd_v2_rt.is_pd_v2;
  if (is_pd_v2 && pd_v2_rt.group_role == GroupRole::PREFILL) {
    return "pd_v2_prefill";  // 全命中保留 1 token 走 prefill 流水线
  } else if (is_pd_v2 && pd_v2_rt.group_role == GroupRole::DECODE) {
    return "pd_v2_decode";  // 无 reject, peer Prefill 通过 RDMA 兜底
  } else if (connector_config_ok && connector_config.group_role == GroupRole::PREFILL) {
    return "prefill";  // max_new_tokens=1 + flip kDecode
  } else if (connector_config_ok && connector_config.group_role == GroupRole::DECODE) {
    return "decode";  // partial hit reject
  }
  return "";
}

Status InferenceEngine::BootstrapPdV2Connector(const std::shared_ptr<EventDrivenScheduleProcessor> &schedule_processor,
                                               const std::shared_ptr<ScheduleHookManager> &hook_manager) {
  // Both Decode and Prefill engines dlopen the same backend .so; the role is
  // selected via PdV2ConnectorConfig.node_role at factory time. Decode side
  // adds PdV2DecodeHook to the EDS hook chain; Prefill side constructs
  // PdV2PrefillEndpoint and registers its incoming-request callback with the
  // connector. Executor-side RegisterKvPool lives in InferenceExecutor.
  // pd_v2 reads from PdV2RuntimeConfig (process-internal) rather than
  // ConnectorConfig to keep V1 derivations from leaking — see K7.
  PdV2RuntimeConfig pd_v2_rt;
  const bool pd_v2_rt_ok = env_->GetPdV2RuntimeConfig(pd_v2_rt).OK();
  if (!pd_v2_rt_ok || !pd_v2_rt.is_pd_v2 ||
      (pd_v2_rt.group_role != GroupRole::DECODE && pd_v2_rt.group_role != GroupRole::PREFILL)) {
    return Status();
  }

  // Config-mapping + dlopen/create/init are pushed down into the pd_v2 layer
  // (shared with inference_executor); the engine only keeps the scheduler /
  // endpoint wiring below, which needs engine-owned deps.
  const pd_v2::PdV2ConnectorConfig pd_cfg = pd_v2::BuildEngineConnectorConfig(
      pd_v2_rt, static_cast<uint32_t>(context_->global->GetAttentionTensorParallelSize()));
  pd_v2_connector_ = pd_v2::CreateAndInitConnector(pd_cfg, pd_v2_rt.redis_password, ipc_func_wrapper_.get(),
                                                   &pd_v2_dlopen_handle_, /*context_hint=*/"engine");

  if (pd_v2_rt.group_role == GroupRole::DECODE) {
    return RegisterPdV2DecodeHook(schedule_processor, hook_manager, pd_cfg);
  }
  RegisterPdV2PrefillEndpoint(schedule_processor, pd_cfg);
  return Status();
}

Status InferenceEngine::RegisterPdV2DecodeHook(const std::shared_ptr<EventDrivenScheduleProcessor> &schedule_processor,
                                               const std::shared_ptr<ScheduleHookManager> &hook_manager,
                                               const pd_v2::PdV2ConnectorConfig &pd_cfg) {
  // pd_v2 Decode-side preempt path (swap removal): under memory pressure a
  // kv_from_remote req is preempted via recompute, which HandleRecomputeRequest
  // turns into a full PD restart (release local KV + re-fetch from a peer
  // Prefill through AddInferRequest). This works under any preempt_mode, so the
  // previous "must be SWAP" requirement no longer applies.
  //
  // LinUCB router (selector_policy == kLinUCB) needs this Decode engine's
  // per-step EWMA load for the LocalArmContext. Capture the EDS weakly (mirror
  // of the Prefill snapshot_fn): a call after teardown safely yields a zero
  // ScheduleLoadStat.
  std::weak_ptr<EventDrivenScheduleProcessor> weak_eds_decode = schedule_processor;
  std::function<ScheduleLoadStat()> load_stat_fn = [weak_eds_decode]() -> ScheduleLoadStat {
    // PdV2DecodeHook invokes this from inside DispatchEvent, where the EDS
    // thread already holds infer_request_mutex_. Use the unlocked reader; the
    // locking GetLocalLoad() would self-deadlock.
    if (auto eds = weak_eds_decode.lock()) return eds->GetLocalLoadUnlocked();
    return ScheduleLoadStat{};
  };
  auto pd_v2_hook =
      std::make_shared<pd_v2::PdV2DecodeHook>(pd_v2_connector_, /*hook_idx=*/1, pd_cfg.engine.local_complete_threshold,
                                              pd_cfg.engine.selector_policy, std::move(load_stat_fn));
  hook_manager->AddHook(pd_v2_hook);

  PipelineConfig pipeline_config;
  env_->GetPipelineConfig(pipeline_config);
  const auto &base_cfg = env_->GetBaseModelConfig();
  pd_v2::DecodeTopologySyncInput sync_in;
  sync_in.attn_tp_decode = pd_cfg.engine.attn_tp_decode == 0 ? 1 : pd_cfg.engine.attn_tp_decode;
  sync_in.world_size = static_cast<uint32_t>(context_->global->GetWorldSize());
  sync_in.node_rank = static_cast<uint32_t>(context_->global->GetNodeRank());
  sync_in.num_layer = base_cfg->num_layer > 0 ? static_cast<uint32_t>(base_cfg->num_layer) : 0;
  sync_in.local.stage_idx = sync_in.node_rank;
  sync_in.local.inference_addr = pd_cfg.inference_addr;
  if (pipeline_config.lower_layer_idx >= 0 && pipeline_config.upper_layer_idx >= pipeline_config.lower_layer_idx) {
    sync_in.local.layer_lo = static_cast<uint32_t>(pipeline_config.lower_layer_idx);
    sync_in.local.layer_hi = static_cast<uint32_t>(pipeline_config.upper_layer_idx);
  } else if (base_cfg->num_layer > 0) {
    sync_in.local.layer_hi = base_cfg->num_layer - 1;
  }
  if (pipeline_config.lower_nextn_layer_idx >= 0 &&
      pipeline_config.upper_nextn_layer_idx >= pipeline_config.lower_nextn_layer_idx) {
    sync_in.local.nextn_lo = static_cast<uint32_t>(pipeline_config.lower_nextn_layer_idx);
    sync_in.local.nextn_hi = static_cast<uint32_t>(pipeline_config.upper_nextn_layer_idx);
  }
  sync_in.local.node_layer_num =
      pd_v2::ComputeNodeLayerNum(pipeline_config.lower_layer_idx, pipeline_config.upper_layer_idx,
                                 pipeline_config.lower_nextn_layer_idx, pipeline_config.upper_nextn_layer_idx);
  // Per-rank arrays are gathered for EVERY decode device (attn_dp * attn_tp) and
  // indexed by device_id; BuildPrefillRequest slices out the request's DP group.
  // Gathering only attn_tp ranks would advertise DP group 0's pools for every group.
  const uint32_t decode_num_ranks = sync_in.attn_tp_decode * static_cast<uint32_t>(std::max<size_t>(
                                                                 1, context_->global->GetAttentionDataParallelSize()));
  sync_in.local.kv_pool_base_va.resize(decode_num_ranks);
  for (uint32_t r = 0; r < decode_num_ranks; ++r) {
    const int device_id = static_cast<int>(r);
    uint64_t base_va = 0, total = 0;
    Status va_s;
    // The executor's RegisterKvPool may not have run yet when Decode chief
    // reaches here (boot-order race). GetKvBufferVa has only 1 internal retry,
    // so add a bounded outer retry mirroring the worker path
    // (SyncPdV2DecodeTopologyWorker) instead of silently baking in VA 0 — a
    // zero base_va would make every RDMA KV write target remote VA 0 for this
    // rank for the whole process lifetime (topology is cached once at boot).
    for (int attempt = 0; attempt < 40; ++attempt) {  // up to ~2s
      va_s = pd_v2_connector_->GetKvBufferVa(device_id, &base_va, &total);
      if (va_s.OK() && base_va != 0) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (va_s.OK() && base_va != 0) {
      sync_in.local.kv_pool_base_va[r] = base_va;
    } else {
      // Fail loud: do not silently proceed with a zero VA. Prefill would RDMA
      // this rank's KV to remote VA 0.
      KLLM_LOG_ERROR << "pd_v2 Decode chief: GetKvBufferVa rank=" << r << " returned zero/failed after retries ("
                     << va_s.GetMessage()
                     << ") — this stage will advertise a zero base_va and KV writes to it will be invalid";
    }
  }
  uint64_t shape_base = 0, shape_total = 0;
  size_t block_size = 0, num_blocks = 0, num_layers = 0;
  if (pd_v2_connector_->GetLocalKvPoolShape(&shape_base, &shape_total, &block_size, &num_blocks, &num_layers) &&
      num_layers > 0 && block_size > 0) {
    sync_in.local.block_size = block_size;
    if (sync_in.local.node_layer_num == 0) {
      sync_in.local.node_layer_num = static_cast<uint32_t>(num_layers);
    }
    // Prefer the per-layer prefix-sum offset table over the uniform stride.
    // DeepSeek-V4's per-layer KV size is driven by compress_ratios[global_layer]
    // (0 / 4 / 128 → 0 / 41216 / 1024 bytes), so block_size / num_layers is not a
    // real stride for this model; under PP the stages do not even agree on it.
    // A table makes element_size meaningless, so zero it: every element_size
    // consumer (validators + dispatcher) is `!= 0`-guarded, so zeroing disables
    // the whole legacy uniform-stride path in one move.
    std::vector<uint64_t> layer_offsets;
    if (pd_v2_connector_->GetLocalKvLayerOffsets(&layer_offsets) && !layer_offsets.empty()) {
      sync_in.local.layer_offsets = std::move(layer_offsets);
      sync_in.element_size = 0;
      KLLM_LOG_INFO << "pd_v2 Decode chief: using per-layer KV offset table, entries="
                    << sync_in.local.layer_offsets.size() << " back=" << sync_in.local.layer_offsets.back()
                    << " block_size=" << block_size;
    } else {
      sync_in.element_size = block_size / num_layers;
    }
  } else {
    // Fail loud. block_size is the per-block stride peer Prefill's
    // PdV2KvDispatcher uses to address THIS node's KV pool; leaving it 0 makes
    // every block of every request land on block 0 — no crash, no transport
    // error, just wrong generated tokens. The dispatcher drops an
    // unaddressable stage, so the symptom becomes a failed request instead.
    KLLM_LOG_ERROR << "pd_v2 Decode chief: GetLocalKvPoolShape failed (block_size=" << block_size
                   << " num_layers=" << num_layers
                   << ") — this stage would advertise a zero per-block stride and its KV writes would all target "
                      "block 0; peer Prefill will drop the stage";
  }
  // DeepSeek-V4 / SWA (PP): advertise this node's SWA KV pool base VA per rank
  // in the local stage so the all-gathered topology carries the CORRECT per-node
  // SWA target for cross-node PP decode. SWA KV is block-addressed
  // (target = swa_kv_pool_base_va + swa_block_id * swa_block_size), so the static
  // base VA is all Prefill needs — no per-request slot. Compressor state
  // (c128/c4/c4-indexer) is slot-addressed; its per-rank STATIC base VA + stride
  // are gathered here too so the topology carries the correct cross-node target
  // for whichever PP stage holds each compressor layer. The per-request slot is
  // chosen at submit time (BuildPrefillRequest) and stamped onto every stage.
  // Non-SWA / non-compressor models: the Get*BufferVa calls fail / return 0 →
  // state_targets stay default → unchanged.
  sync_in.local.state_targets.resize(decode_num_ranks);
  for (uint32_t r = 0; r < decode_num_ranks; ++r) {
    auto &st = sync_in.local.state_targets[r];
    uint64_t swa_base = 0, swa_total = 0;
    if (pd_v2_connector_->GetSwaBufferVa(static_cast<int>(r), &swa_base, &swa_total).OK() && swa_base != 0) {
      st.swa_kv_pool_base_va = swa_base;
    }
    // Compressor-state pools (c128 / c4 / c4-indexer) are slot-addressed. Advertise
    // this node's per-rank STATIC base VA + slot stride so the all-gathered topology
    // carries the correct cross-node compressor target for whichever PP stage physically
    // holds each compressor layer. The per-request slot is chosen later at submit time
    // (BuildPrefillRequest reserves ONE authority slot and stamps it onto every stage
    // that carries a pool). A stage lacking a given pool returns not-OK / 0 → left
    // default → the dispatcher skips it. Base VAs are static (registered once at boot),
    // so gathering them here is sufficient — no per-request refresh needed.
    uint64_t c_base = 0, c_stride = 0;
    if (pd_v2_connector_->GetC128StateBufferVa(static_cast<int>(r), &c_base, &c_stride).OK() && c_base != 0) {
      st.c128_state_base_va = c_base;
      st.c128_slot_stride_bytes = c_stride;
    }
    c_base = 0, c_stride = 0;
    if (pd_v2_connector_->GetC4StateBufferVa(static_cast<int>(r), &c_base, &c_stride).OK() && c_base != 0) {
      st.c4_state_base_va = c_base;
      st.c4_slot_stride_bytes = c_stride;
    }
    c_base = 0, c_stride = 0;
    if (pd_v2_connector_->GetC4IndexerStateBufferVa(static_cast<int>(r), &c_base, &c_stride).OK() && c_base != 0) {
      st.c4_indexer_state_base_va = c_base;
      st.c4_indexer_slot_stride_bytes = c_stride;
    }
  }
  pd_v2::DecodeTopologyLite cached;
  STATUS_CHECK_RETURN(pd_v2::SynchronizeDecodeTopology(sync_in, distributed_control_coordinator_.get(), &cached));
  pd_v2_connector_->SetCachedDecodeTopology(std::move(cached));

  KLLM_LOG_INFO << "pd_v2 Decode hook registered, cluster=" << pd_cfg.cluster_name
                << " inference_addr=" << pd_cfg.inference_addr
                << " local_complete_threshold=" << pd_cfg.engine.local_complete_threshold
                << " selector_policy=" << static_cast<int>(pd_cfg.engine.selector_policy);
  return Status();
}

Status InferenceEngine::SyncPdV2DecodeTopologyWorker() {
  // Chief 侧的 topology all-gather（control_channel.cpp SynchronizeDecodeTopology）会阻塞等到
  // rank_pd_v2_decode_topology_.size() == world_size_。PP worker 的 engine 从不进入 chief-only
  // 调度器分支，因此不会经 RegisterPdV2DecodeHook 上报本 stage —— 若不在此补一次上报，chief 会
  // 等到 300s 后 Initialize 失败。这里走轻量路径：worker 不建 engine connector（runtime 不需要
  // hook/endpoint），仅用 IpcFuncWrapper 直接向本进程 executor 查询已 RegisterKvPool 的 KV pool
  // VA + shape，构造本 stage 后调用同一个 SynchronizeDecodeTopology（node_rank!=0 分支只发送、
  // 不聚合），聚合结果丢弃。
  if (context_->global->IsStandalone() || !context_->global->IsDistributedWorker()) {
    return Status();
  }
  PdV2RuntimeConfig pd_v2_rt;
  if (!env_->GetPdV2RuntimeConfig(pd_v2_rt).OK() || !pd_v2_rt.is_pd_v2 || pd_v2_rt.group_role != GroupRole::DECODE) {
    return Status();
  }
  if (ipc_func_wrapper_ == nullptr || distributed_control_coordinator_ == nullptr) {
    return Status(RET_RUNTIME_FAILED,
                  "pd_v2 Decode PP worker: missing ipc_func_wrapper_/coordinator, cannot report topology");
  }

  PipelineConfig pipeline_config;
  env_->GetPipelineConfig(pipeline_config);
  const auto &base_cfg = env_->GetBaseModelConfig();
  const uint32_t attn_tp = static_cast<uint32_t>(context_->global->GetAttentionTensorParallelSize());

  pd_v2::DecodeTopologySyncInput sync_in;
  sync_in.attn_tp_decode = attn_tp == 0 ? 1 : attn_tp;
  sync_in.world_size = static_cast<uint32_t>(context_->global->GetWorldSize());
  sync_in.node_rank = static_cast<uint32_t>(context_->global->GetNodeRank());
  sync_in.num_layer = base_cfg->num_layer > 0 ? static_cast<uint32_t>(base_cfg->num_layer) : 0;
  sync_in.local.stage_idx = sync_in.node_rank;
  sync_in.local.inference_addr = pd_v2_rt.inference_addr;
  if (pipeline_config.lower_layer_idx >= 0 && pipeline_config.upper_layer_idx >= pipeline_config.lower_layer_idx) {
    sync_in.local.layer_lo = static_cast<uint32_t>(pipeline_config.lower_layer_idx);
    sync_in.local.layer_hi = static_cast<uint32_t>(pipeline_config.upper_layer_idx);
  } else if (base_cfg->num_layer > 0) {
    sync_in.local.layer_hi = base_cfg->num_layer - 1;
  }
  if (pipeline_config.lower_nextn_layer_idx >= 0 &&
      pipeline_config.upper_nextn_layer_idx >= pipeline_config.lower_nextn_layer_idx) {
    sync_in.local.nextn_lo = static_cast<uint32_t>(pipeline_config.lower_nextn_layer_idx);
    sync_in.local.nextn_hi = static_cast<uint32_t>(pipeline_config.upper_nextn_layer_idx);
  }
  sync_in.local.node_layer_num =
      pd_v2::ComputeNodeLayerNum(pipeline_config.lower_layer_idx, pipeline_config.upper_layer_idx,
                                 pipeline_config.lower_nextn_layer_idx, pipeline_config.upper_nextn_layer_idx);

  // Query THIS worker's per-rank KV pool VA + shape straight from its executor
  // via IPC (the engine-side connector, which normally proxies this, is not
  // built on a worker). Executor RegisterKvPool has run by now (CreateBlockManager
  // during Initialize); PdV2GetKvPoolBaseVa retries internally are not present
  // here, so tolerate a not-yet-registered rank with a short bounded retry.
  // Every decode device (attn_dp * attn_tp), indexed by device_id — see the chief path.
  const uint32_t decode_num_ranks = sync_in.attn_tp_decode * static_cast<uint32_t>(std::max<size_t>(
                                                                 1, context_->global->GetAttentionDataParallelSize()));
  sync_in.local.kv_pool_base_va.resize(decode_num_ranks);
  uint64_t block_size = 0, num_blocks = 0, num_layers = 0;
  std::vector<uint64_t> layer_offsets;
  for (uint32_t r = 0; r < decode_num_ranks; ++r) {
    uint64_t base_va = 0, total = 0, bs = 0, nb = 0, nl = 0;
    std::vector<uint64_t> offs;
    Status va_s;
    for (int attempt = 0; attempt < 40; ++attempt) {  // up to ~2s
      offs.clear();
      va_s = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(static_cast<int>(r), /*pool_type=*/0, &base_va, &total, &bs, &nb,
                                                    &nl, &offs);
      if (va_s.OK()) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!va_s.OK()) {
      KLLM_LOG_ERROR << "pd_v2 Decode PP worker: PdV2GetKvPoolBaseVa rank=" << r << " failed: " << va_s.GetMessage()
                     << " — chief topology all-gather will use a zero VA for this stage";
      continue;
    }
    sync_in.local.kv_pool_base_va[r] = base_va;
    block_size = bs;
    num_layers = nl;
    (void)num_blocks;
    num_blocks = nb;
    // The per-layer offset table describes the block layout, which is identical
    // across TP ranks of this stage (same layout object, same layer set). Take the
    // first one published and fail loud if a later rank disagrees — a mismatch means
    // the ranks are not running the same layout and any single table would misaddress
    // the others.
    if (!offs.empty()) {
      if (layer_offsets.empty()) {
        layer_offsets = std::move(offs);
      } else if (layer_offsets != offs) {
        KLLM_LOG_ERROR << "pd_v2 Decode PP worker: rank=" << r
                       << " published a per-layer KV offset table differing from rank 0's — dropping the table and "
                          "falling back to the uniform stride";
        layer_offsets.clear();
        break;
      }
    }
  }
  if (num_layers > 0 && block_size > 0) {
    sync_in.local.block_size = block_size;
    if (sync_in.local.node_layer_num == 0) {
      sync_in.local.node_layer_num = static_cast<uint32_t>(num_layers);
    }
    // Table wins over the uniform stride; zeroing element_size disables every
    // `!= 0`-guarded legacy stride path at once (see the chief path above).
    if (!layer_offsets.empty()) {
      sync_in.local.layer_offsets = std::move(layer_offsets);
      sync_in.element_size = 0;
      KLLM_LOG_INFO << "pd_v2 Decode PP worker: using per-layer KV offset table, entries="
                    << sync_in.local.layer_offsets.size() << " back=" << sync_in.local.layer_offsets.back()
                    << " block_size=" << block_size;
    } else {
      sync_in.element_size = block_size / num_layers;
    }
  }

  // DeepSeek-V4 / SWA (PP): advertise this worker node's SWA + compressor pool base
  // VAs per rank in its local stage (symmetric with the chief path). SWA KV is
  // block-addressed so only the base VA matters; compressor pools (c128/c4/c4-indexer)
  // are slot-addressed — gather base VA + slot stride, the per-request slot is stamped
  // at submit time by the chief. pool_type: 1=kSwa, 2=kC128State, 3=kC4State,
  // 4=kC4IndexerState. A pool absent on this stage returns not-OK / 0 → left default.
  sync_in.local.state_targets.resize(decode_num_ranks);
  for (uint32_t r = 0; r < decode_num_ranks; ++r) {
    auto &st = sync_in.local.state_targets[r];
    uint64_t swa_base = 0, swa_total = 0, sbs = 0, snb = 0, snl = 0;
    Status ss = ipc_func_wrapper_->PdV2GetKvPoolBaseVa(static_cast<int>(r), /*pool_type=*/1, &swa_base, &swa_total,
                                                       &sbs, &snb, &snl);
    if (ss.OK() && swa_base != 0) {
      st.swa_kv_pool_base_va = swa_base;
    }
    // Compressor pools: total/num_blocks/num_layers outs are unused; the slot stride
    // is returned in the block_size out (bs), mirroring the connector's C*StateBufferVa.
    uint64_t c_base = 0, c_total = 0, c_stride = 0, cnb = 0, cnl = 0;
    if (ipc_func_wrapper_
            ->PdV2GetKvPoolBaseVa(static_cast<int>(r), /*pool_type=*/2, &c_base, &c_total, &c_stride, &cnb, &cnl)
            .OK() &&
        c_base != 0) {
      st.c128_state_base_va = c_base;
      st.c128_slot_stride_bytes = c_stride;
    }
    c_base = 0, c_total = 0, c_stride = 0, cnb = 0, cnl = 0;
    if (ipc_func_wrapper_
            ->PdV2GetKvPoolBaseVa(static_cast<int>(r), /*pool_type=*/3, &c_base, &c_total, &c_stride, &cnb, &cnl)
            .OK() &&
        c_base != 0) {
      st.c4_state_base_va = c_base;
      st.c4_slot_stride_bytes = c_stride;
    }
    c_base = 0, c_total = 0, c_stride = 0, cnb = 0, cnl = 0;
    if (ipc_func_wrapper_
            ->PdV2GetKvPoolBaseVa(static_cast<int>(r), /*pool_type=*/4, &c_base, &c_total, &c_stride, &cnb, &cnl)
            .OK() &&
        c_base != 0) {
      st.c4_indexer_state_base_va = c_base;
      st.c4_indexer_slot_stride_bytes = c_stride;
    }
  }

  pd_v2::DecodeTopologyLite discard;
  STATUS_CHECK_RETURN(pd_v2::SynchronizeDecodeTopology(sync_in, distributed_control_coordinator_.get(), &discard));
  KLLM_LOG_INFO << "pd_v2 Decode PP worker topology reported, stage_idx=" << sync_in.local.stage_idx
                << " inference_addr=" << sync_in.local.inference_addr << " layer_lo=" << sync_in.local.layer_lo
                << " layer_hi=" << sync_in.local.layer_hi << " attn_tp=" << sync_in.attn_tp_decode;
  return Status();
}

void InferenceEngine::SyncPdV2PrefillWorker() {
  // 见 inference_engine.h 的说明：worker 侧轻量 KV-done 回流。不建 connector/endpoint，只建
  // is_entry=false 的 completion 并把 IPC barrier-done 接到它。completion 的 worker 路径
  // （pd_v2_prefill_completion.cpp OnBarrierDone !is_entry 分支）首个 barrier-done 自 admit、
  // 聚合本节点 attn_tp 份后 fire report_kv_done_fn；connector/snapshot_fn 在该路径不使用，可空。
  if (context_->global->IsStandalone() || !context_->global->IsDistributedWorker()) {
    return;
  }
  PdV2RuntimeConfig pd_v2_rt;
  if (!env_->GetPdV2RuntimeConfig(pd_v2_rt).OK() || !pd_v2_rt.is_pd_v2 || pd_v2_rt.group_role != GroupRole::PREFILL) {
    return;
  }
  if (ipc_func_wrapper_ == nullptr || distributed_control_coordinator_ == nullptr) {
    KLLM_LOG_WARNING << "pd_v2 Prefill PP worker: missing ipc_func_wrapper_/coordinator, skip KV-done relay "
                        "(entry will time out on this node's barrier)";
    return;
  }

  auto *coord = distributed_control_coordinator_.get();
  pd_v2::PdV2PrefillCompletion::Deps completion_deps;
  completion_deps.connector = nullptr;  // worker 路径不发 SendPrefillComplete
  completion_deps.snapshot_fn = {};
  completion_deps.is_entry = false;
  BatchSchedulerConfig batch_scheduler_config;
  Status batch_config_status = env_->GetBatchSchedulerConfig(batch_scheduler_config);
  if (!batch_config_status.OK()) {
    KLLM_THROW(
        fmt::format("pd_v2 Prefill worker failed to get BatchSchedulerConfig: {}", batch_config_status.GetMessage()));
  }
  completion_deps.overall_timeout = std::chrono::milliseconds(batch_scheduler_config.waiting_timeout_in_ms);
  completion_deps.report_kv_done_fn = [coord](uint64_t req_id, uint8_t status) {
    Status s = coord->ReportPdV2KvDone(req_id, status);
    if (!s.OK()) {
      KLLM_LOG_WARNING << "pd_v2 Prefill PP worker ReportPdV2KvDone failed req_id=" << req_id
                       << " err=" << s.GetMessage();
    }
  };
  const uint32_t attn_tp = static_cast<uint32_t>(context_->global->GetAttentionTensorParallelSize());
  const uint32_t expected_local = attn_tp == 0 ? 1 : attn_tp;
  completion_deps.expected_local_barrier_reports = expected_local;
  pd_v2_prefill_worker_completion_ = std::make_shared<pd_v2::PdV2PrefillCompletion>(std::move(completion_deps));

  std::weak_ptr<pd_v2::PdV2PrefillCompletion> weak_completion = pd_v2_prefill_worker_completion_;
  ipc_func_wrapper_->SetPdV2BarrierDoneCallback(
      [weak_completion](int64_t req_id, uint8_t status, uint32_t expected_local_barrier_reports) {
        if (auto p = weak_completion.lock()) {
          p->OnBarrierDone(req_id, status, expected_local_barrier_reports);
        }
      });

  KLLM_LOG_INFO << "pd_v2 Prefill PP worker KV-done relay registered, node_rank=" << context_->global->GetNodeRank()
                << " expected_local_barrier_reports=" << expected_local;
}

void InferenceEngine::RegisterPdV2PrefillEndpoint(
    const std::shared_ptr<EventDrivenScheduleProcessor> &schedule_processor, const pd_v2::PdV2ConnectorConfig &pd_cfg) {
  if (local_endpoint_ == nullptr) {
    KLLM_THROW("pd_v2 Prefill role requires InferenceEngine::SetLocalEndpoint before Initialize");
  }
  pd_v2::PdV2PrefillEndpoint::Deps endpoint_deps;
  endpoint_deps.local_endpoint = local_endpoint_;
  endpoint_deps.connector = pd_v2_connector_;
  endpoint_deps.prefill_attn_tp = static_cast<uint32_t>(context_->global->GetAttentionTensorParallelSize());
  BatchSchedulerConfig batch_scheduler_config;
  Status batch_config_status = env_->GetBatchSchedulerConfig(batch_scheduler_config);
  if (!batch_config_status.OK()) {
    KLLM_THROW(
        fmt::format("pd_v2 Prefill endpoint failed to get BatchSchedulerConfig: {}", batch_config_status.GetMessage()));
  }
  endpoint_deps.overall_timeout = std::chrono::milliseconds(batch_scheduler_config.waiting_timeout_in_ms);

  // pd_v2 Prefill load-snapshot provider: produces a PeerHealth that reflects
  // this Prefill engine's real load. Fed to BOTH snapshot paths — the
  // per-completion reply (endpoint_deps.snapshot_fn, consumed in
  // pd_v2_prefill_completion.cpp) and the periodic heartbeat (connector
  // SetSnapshotProvider → BroadcastSnapshot). cache_managers_ is copied by
  // value (vector of shared_ptr); the EDS processor is captured weakly so a
  // snapshot firing after engine teardown is a harmless no-op (load fields
  // stay 0).
  std::weak_ptr<EventDrivenScheduleProcessor> weak_eds = schedule_processor;
  auto snapshot_cache_mgrs = cache_managers_;
  const std::string snapshot_server_name = pd_cfg.inference_addr;
  const uint32_t snapshot_pp_world_size = static_cast<uint32_t>(context_->global->GetWorldSize());
  const uint32_t snapshot_pp_stage_idx = static_cast<uint32_t>(context_->global->GetNodeRank());
  // Per-replica PP-group identity. Decode groups Prefill peers by pp_group_id
  // (peer_selector.cpp GroupKey) when pp_world_size>1; a constant would collapse
  // every PP-prefill replica into one group so only one replica ever gets
  // selected. Only the entry (stage 0) broadcasts its snapshot to Decode — PP
  // workers never do (see peer_selector GroupIsHealthy) — so hashing this
  // entry's (cluster_name, inference_addr) yields a stable id that is unique per
  // replica (distinct entry addr) yet identical across a restart of the same
  // entry. Truncated to uint32_t to fit PeerHealth.pp_group_id.
  const uint32_t snapshot_pp_group_id =
      static_cast<uint32_t>(std::hash<std::string>{}(pd_cfg.cluster_name + "|" + pd_cfg.inference_addr));
  std::function<pd_v2::PeerHealth()> snapshot_fn = [weak_eds, snapshot_cache_mgrs, snapshot_server_name,
                                                    snapshot_pp_world_size, snapshot_pp_stage_idx,
                                                    snapshot_pp_group_id]() -> pd_v2::PeerHealth {
    pd_v2::PeerHealth h;
    h.server_name = snapshot_server_name;
    h.healthy = true;
    h.last_snapshot_ms = static_cast<uint64_t>(ProfileTimer::GetCurrentTimeInMs());
    uint64_t free_blocks = 0;
    // swap removed: no swapout-in-flight blocks, so future-free is always 0.
    uint64_t future_free_blocks = 0;
    for (const auto &cm : snapshot_cache_mgrs) {
      if (cm != nullptr) {
        free_blocks += cm->GetUsableBlockNumber();
      }
    }
    h.free_kv_blocks = static_cast<uint32_t>(free_blocks);
    h.future_free_kv_blocks = static_cast<uint32_t>(future_free_blocks);
    if (auto eds = weak_eds.lock()) {
      const ScheduleLoadStat ld = eds->GetLocalLoad();
      h.waiting_reqs = ld.waiting_reqs;
      h.running_reqs = ld.running_reqs;
      h.pending_prefill_tokens = ld.pending_prefill_tokens;
      h.step_token_num = ld.step_token_num;
      h.step_latency_us = ld.step_latency_us;
    }
    h.pp_world_size = snapshot_pp_world_size;
    h.pp_stage_idx = snapshot_pp_stage_idx;
    h.pp_group_id = snapshot_pp_group_id;
    return h;
  };
  endpoint_deps.snapshot_fn = snapshot_fn;
  endpoint_deps.prefill_pp_world_size = static_cast<uint32_t>(context_->global->GetWorldSize());
  endpoint_deps.on_kv_settled_fn = schedule_processor->ConfigureReleaseHold(
      [](const InferRequest &req) { return !req.pd_v2.decode_topology.empty(); },
      [weak_eds](uint64_t req_id) {
        if (auto eds = weak_eds.lock()) eds->ClearReleaseHold(static_cast<int64_t>(req_id));
      });

  pd_v2_prefill_endpoint_ = std::make_shared<pd_v2::PdV2PrefillEndpoint>(std::move(endpoint_deps));
  pd_v2_prefill_endpoint_->Register();
  if (distributed_control_coordinator_ != nullptr) {
    std::weak_ptr<pd_v2::PdV2PrefillEndpoint> weak_kv = pd_v2_prefill_endpoint_;
    distributed_control_coordinator_->SetPdV2KvDoneCallback(
        [weak_kv](uint64_t req_id, uint32_t node_rank, uint8_t status) {
          if (auto p = weak_kv.lock()) p->OnWorkerKvDone(req_id, node_rank, status);
        });
  }
  // Periodic heartbeat path: the connector's BroadcastSnapshot uses the same
  // provider to fill PeerHealth load fields each cycle.
  pd_v2_connector_->SetSnapshotProvider(snapshot_fn);
  {
    std::weak_ptr<pd_v2::PdV2PrefillEndpoint> weak_endpoint = pd_v2_prefill_endpoint_;
    ipc_func_wrapper_->SetPdV2BarrierDoneCallback(
        [weak_endpoint](int64_t req_id, uint8_t status, uint32_t expected_local_barrier_reports) {
          if (auto p = weak_endpoint.lock()) {
            p->OnBarrierDone(req_id, status, expected_local_barrier_reports);
          }
        });
  }
  KLLM_LOG_INFO << "pd_v2 Prefill endpoint registered, cluster=" << pd_cfg.cluster_name
                << " inference_addr=" << pd_cfg.inference_addr;
}

void InferenceEngine::WaitForPdV2DecodePeer() {
  // pd_v2 DECODE warmup synthesizes a request that has to clear CanAccept;
  // CanAccept needs at least one healthy Prefill peer in the local
  // PeerSelector, which only populates after Prefill's heartbeat
  // (snapshot_push_interval_ms, default 1s) sends us its first PrefillSnapshot.
  // If Decode boots faster than the first snapshot arrives we hit `Warmup run
  // generated empty output tokens`. Poll CanAccept(probe_req=-2)+Release until
  // it succeeds, capped by an env-overridable timeout.
  PdV2RuntimeConfig pd_v2_rt;
  if (!(env_->GetPdV2RuntimeConfig(pd_v2_rt).OK() && pd_v2_rt.is_pd_v2 && pd_v2_rt.group_role == GroupRole::DECODE &&
        pd_v2_connector_ != nullptr)) {
    return;
  }

  int wait_ms = 30000;
  if (const char *env = std::getenv("PD_V2_WARMUP_PEER_WAIT_MS")) {
    try {
      wait_ms = std::max(0, std::stoi(env));
    } catch (...) {
    }
  }
  if (pd_v2::WaitForHealthyPeer(pd_v2_connector_, wait_ms)) {
    KLLM_LOG_INFO << "pd_v2 DECODE warmup: PeerSelector has healthy peer, proceeding";
  } else {
    KLLM_LOG_WARNING << "pd_v2 DECODE warmup: timed out (" << wait_ms
                     << "ms) waiting for first PrefillSnapshot; warmup will likely fail. "
                     << "Check Prefill side / Redis connectivity.";
  }
}

Status InferenceEngine::Start() {
  // Initialize cached block tree only for chief node.
  if (!context_->global->IsDistributedWorker()) {
    for (auto &cache_manager : cache_managers_) {
      cache_manager->InitializeCachedBlocks();
    }
  }

  STATUS_CHECK_RETURN(StartCacheEventPublisher());

  // Start batch manager.
  model_driver_->Start();

  // Start TransferEngine if needed
  if (transfer_engine_) {
    transfer_engine_->Start();
    KLLM_LOG_INFO << "TransferEngine started for layer progress handling.";
  }

  if (!context_->global->IsStandalone()) {
    distributed_control_coordinator_->Barrier();
    distributed_control_coordinator_->Frozen();
    KLLM_LOG_INFO << "All Nodes are ready, ready to server";
  }
#ifndef ENABLE_ACL
  // ModelPerfBackend 模式：执行性能测试（阻塞直到所有 batch 完成）；否则执行正常 warmup。
  if (model_perf_backend_ != nullptr) {
    KLLM_LOG_INFO << "ModelPerfBackend active: starting performance profiling (replacing DoWarmupRun)";
    model_perf_backend_->StartPerf();
    if (model_perf_backend_->IsNsysProfileEnabled()) {
      KLLM_LOG_INFO << "ModelPerfBackend: profiling complete, waiting for nsys shutdown";
      IgnoreChildExitWatchdog();
      return Status();
    }
    KLLM_LOG_INFO << "ModelPerfBackend: profiling complete, exiting";
    std::cout << "ModelPerfBackend: profiling complete, exiting." << std::endl;
    _exit(0);
  } else if (!context_->global->IsDistributedWorker()) {
#  ifdef ENABLE_DCU
    // Graph startup capture initializes the DCU executor even when warmup is disabled.
    STATUS_CHECK_RETURN(DoGraphStartupCapture());
#  endif
    STATUS_CHECK_RETURN(DoWarmupRun());
    BatchSchedulerConfig config;
    STATUS_CHECK_RETURN(env_->GetBatchSchedulerConfig(config));
    if (config.enable_adaptive_mtp) {
      // Profile before external requests arrive. Executors use fixed-width drafts
      // until this complete curve is published to every local rank.
      pybind11::gil_scoped_release release;
      WarmupCostProfiler profiler;
      profiler.Init(schedule_processor_, env_);
      STATUS_CHECK_RETURN(profiler.Profile());
      STATUS_CHECK_RETURN(ipc_func_wrapper_->SyncCostTable(profiler.GetCostTable()));
    }
  }
#endif

  // Built only when the gRPC request plane is enabled, so a failure here only
  // affects engines that explicitly asked for gRPC (which then fail fast).
  STATUS_CHECK_RETURN(BuildEngineDescriptorIfNeeded());

  return Status();
}

void InferenceEngine::MarkCacheEventServiceStarted() {
  if (cache_event_publisher_) cache_event_publisher_->SetStarted();
}

Status InferenceEngine::StartCacheEventPublisher() {
  const auto &config = env_->GetCacheEventConfig();
  if (config.directory.empty() || context_->global->IsDistributedWorker()) return Status();

  const auto &grpc = env_->GetGrpcEndpointConfig();
  std::string host = config.request_host.empty() ? grpc.host : config.request_host;
  if (!grpc.enable || !grpc.port || host.empty() || host == "0.0.0.0" || host == "::" || host == "[::]") {
    return Status(RET_INVALID_ARGUMENT, "cache events require a fixed gRPC port and a routable request host");
  }
  if (host.find(':') != std::string::npos && host.front() != '[') host = "[" + host + "]";
  auto scheduler = std::dynamic_pointer_cast<EventDrivenScheduleProcessor>(schedule_processor_);
  if (!scheduler) {
    return Status(RET_INVALID_ARGUMENT, "cache events require EVENT_DRIVEN scheduling for a safe idle cache clear");
  }

  STATUS_CHECK_RETURN(BuildEngineDescriptorIfNeeded());
  const auto provider = GetEngineDescriptor();
  const auto &descriptor = provider->StaticDescriptor();
  const auto block_tokens = descriptor.at("block_token_num").get<size_t>();
  const auto ranks = cache_managers_.size();
  nlohmann::json hello = {
      {"type", "PublisherHello"},
      {"epoch", provider->InstanceEpoch()},
      {"engine", "ksanallm"},
      {"dp_size", ranks},
      {"groups", nlohmann::json::array({{{"group_idx", 0}, {"kind", "full_attention"}, {"block_size", block_tokens}}})},
      {"capabilities", {"clear_recovery", "load"}},
      {"serving_state", "ready"},
      {"request_endpoint", host + ":" + std::to_string(grpc.port)},
      {"http_port", cache_event_http_port_},
      {"model_id", descriptor.at("model_id")},
      {"tokenizer_dir", descriptor.at("tokenizer_dir")},
      {"max_token_len", descriptor.at("max_token_len")}};
  try {
    cache_event_publisher_ =
        std::make_unique<CacheEventPublisher>(config.directory, provider->InstanceEpoch(), std::move(hello), ranks,
                                              block_tokens, [provider, processor = scheduler.get()](bool draining) {
                                                provider->SetServingState(draining ? "draining" : "ready");
                                                if (draining) processor->WakeForCacheRecovery();
                                              });
    auto &ring = cache_event_publisher_->Ring();
    for (size_t rank = 0; rank < ranks; ++rank) {
      const auto &cache = cache_managers_[rank];
      cache->SetCacheEventRing(&ring, rank);
      const size_t usable = cache->GetUsableBlockNumber();
      ring.SetLoad(rank, {usable, usable, 0, 0});
    }
    scheduler->SetCacheEventPublisher(cache_event_publisher_.get());
    const auto error = cache_event_publisher_->Start(std::chrono::milliseconds(config.ready_timeout_ms));
    if (!error.empty()) return Status(RET_INVALID_ARGUMENT, "cache event publisher: " + error);
  } catch (const std::exception &error) {
    return Status(RET_INVALID_ARGUMENT, std::string("cache event publisher: ") + error.what());
  }
  KLLM_LOG_INFO << "Cache event publisher listening for " << ranks << " attention DP ranks";
  return Status();
}

Status InferenceEngine::BuildEngineDescriptorIfNeeded() {
  const auto &grpc_config = env_->GetGrpcEndpointConfig();
  // The descriptor only exists in the serving process (node 0) of a gRPC-enabled engine.
  if (!grpc_config.enable || context_ == nullptr || context_->global == nullptr ||
      context_->global->IsDistributedWorker() || GetEngineDescriptor() != nullptr) {
    return Status();
  }
  EngineDescriptorOptions options;
  options.model_id_override = grpc_config.model_id;
  options.tokenizer_dir_override = grpc_config.tokenizer_dir;
  options.tokenizer_skip_special_tokens = grpc_config.tokenizer_skip_special_tokens;
  nlohmann::json descriptor;
  STATUS_CHECK_RETURN(BuildEngineDescriptor(*env_, block_cache_layout_.get(), options, &descriptor));
  const uint64_t epoch = AllocateInstanceEpoch();
  std::atomic_store(&engine_descriptor_, std::make_shared<EngineDescriptorProvider>(std::move(descriptor), epoch));
  KLLM_LOG_INFO << "Engine descriptor ready, instance_epoch=" << epoch;
  return Status();
}

Status InferenceEngine::Stop() {
  if (terminated_) {
    return Status();
  }

  terminated_ = true;
  if (cache_event_publisher_) cache_event_publisher_->Stop();

  request_queue_.Write({Status(RET_REQUEST_TERMINATED), nullptr});

  request_queue_.Close();

  // Stop TransferEngine if needed
  if (transfer_engine_) {
    transfer_engine_->Stop();
    KLLM_LOG_INFO << "TransferEngine stopped.";
  }

  // 释放 global cache connector，shared_ptr 析构时自动调用 Shutdown 和 delete。
  if (global_cache_connector_) {
    global_cache_connector_.reset();
    KLLM_LOG_INFO << "GlobalCacheConnector released.";
  }

  // Destroy the tokenizer.
  Singleton<Tokenizer>::GetInstance()->DestroyTokenizer();
  if (!context_->global->IsStandalone()) {
    KLLM_LOG_INFO << "Destroy distributed coordinator.";
    distributed_control_coordinator_->DestroyCluster();
    distributed_control_coordinator_ = nullptr;
  }

  // Stop model driver and all its threads.
  model_driver_->Stop();

  // Clear batch scheduler
  KLLM_LOG_INFO << "Destroy batch scheduler.";

  if (env_->IsReportVersion()) {
    KLLM_LOG_INFO << "Stop version reporter.";
    VersionReporter::GetInstance().StopReporting();
    VersionReporter::GetInstance().Destroy();
  }

  KLLM_LOG_INFO << "Destroy Profiler";
  DestroyProcessProfiler();

  KLLM_LOG_INFO << "The Inference Engine has stopped.";
  return Status();
}

bool InferenceEngine::HasHealthyPrefillPeer() const {
  if (pd_v2_connector_ == nullptr) {
    return false;
  }
  return pd_v2_connector_->HasHealthyPrefillPeer();
}

}  // namespace ksana_llm
