/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "supervisor/inference_supervisor.h"
#include <unistd.h>

#include <algorithm>
#include <memory>

#include "configure/schedule_config_parser.h"
#include "device/device_utils.h"
#include "ipc/core/ipc_process_watchdog.h"
#include "pybind11/pybind11.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"
#include "utils/string_utils.h"

#define PROCESS_LOCK_FILE "/tmp/ksana_llm.lock"

namespace ksana_llm {

InferenceSupervisor::InferenceSupervisor(const std::string &config_file, bool is_engine, int executor_id,
                                         const std::string &json_model_override_args,
                                         const std::string &model_perf_config,
                                         const std::string &model_perf_output_dir) {
  config_file_ = config_file;
  model_perf_config_ = model_perf_config;
  model_perf_output_dir_ = model_perf_output_dir;
  is_engine_ = is_engine;
  executor_id_ = executor_id;

  // TODO(yancyliu): Use std::make_shared later, should remove singleton.
  env_ = Singleton<Environment>::GetInstance();
  if (!is_engine_) {
    env_->InitializeAttentionBackend();
  }

  STATUS_CHECK_FAILURE(env_->ParseConfig(config_file_, "", "config.json", json_model_override_args));

  PipelineConfig pipeline_config;
  STATUS_CHECK_FAILURE(env_->GetPipelineConfig(pipeline_config));
  pipeline_config.SetDistributeRelatedConfig();
  env_->SetPipelineConfig(pipeline_config);

  RuntimeConfig runtime_config;
  STATUS_CHECK_FAILURE(env_->GetRuntimeConfig(runtime_config));

  // get batch schedule config;
  BatchSchedulerConfig batch_scheduler_config;
  STATUS_CHECK_FAILURE(env_->GetBatchSchedulerConfig(batch_scheduler_config));

  size_t tp_size = runtime_config.parallel_basic_config.tensor_parallel_size;
  size_t adp_size = runtime_config.parallel_basic_config.attn_data_parallel_size;
  size_t cp_size = runtime_config.parallel_basic_config.attn_cp_size;
  int deployment_mode = runtime_config.parallel_basic_config.deployment_mode;
  int decode_grouping = runtime_config.parallel_basic_config.decode_grouping;

  // Environment must be initialized before context.
  KLLM_LOG_INFO << "Get tensor parallel: " << tp_size << " attention data parallel: " << adp_size
                << " max_pp_batch_num: " << batch_scheduler_config.max_pp_batch_num
                << " context parallel: " << cp_size
                << " deployment mode: " << deployment_mode << " decode grouping: " << decode_grouping;
  context_ = std::make_shared<Context>();
  context_->global.reset(new GlobalContext(tp_size, adp_size, batch_scheduler_config.max_pp_batch_num, env_, cp_size,
                                           deployment_mode, decode_grouping));
}

InferenceSupervisor::~InferenceSupervisor() { Destroy(); }

Status InferenceSupervisor::InitIpc() {
  // Create ipc func wrapper；long-task 并行度来自 yaml（已与 fetch_thread_num 取 max 对齐）。
  const size_t long_task_thread_num = static_cast<size_t>(std::max(1, env_->GetLongTaskThreadNum()));
  // 写通道等待超时来自 yaml（setting.ipc.write_timeout_ms），<= 0 表示无限等待。
  const int64_t ipc_write_timeout_ms = env_->GetIpcWriteTimeoutMs();
  ipc_func_wrapper_ = std::make_shared<IpcFuncWrapper>(context_->global->GetTensorParallelSize(), is_engine_,
                                                       executor_id_, /*initialize_device=*/true, long_task_thread_num,
                                                       /*initialize_ipc=*/true, ipc_write_timeout_ms);
  return Status();
}

Status InferenceSupervisor::InitService(const EndpointConfig &endpoint_config,
                                        const std::vector<int> &think_end_token_ids,
                                        std::shared_ptr<EmbeddingStore> embedding_store,
                                        bool initialize_embedding_store, bool unlink_embedding_store) {
  endpoint_config_ = endpoint_config;
  context_->global->SetEngineProcess(true);

  KLLM_LOG_INFO << "InferenceSupervisor: Setting think_end_token_ids=" << Vector2Str(think_end_token_ids);
  env_->SetThinkEndTokenIds(think_end_token_ids);

  MonitorChildren();

  // Wait until all ipc executors are ready.
  std::vector<int64_t> executor_pids;
  ipc_func_wrapper_->WaitAllExecutorsReady(executor_pids);
  KLLM_LOG_INFO << "Get all executor pids: " << Vector2Str(executor_pids);
  SetMonitoredChildPids(executor_pids);

  // Start engine service.
  inference_service_ =
      std::make_shared<InferenceService>(endpoint_config_, env_, context_, model_perf_config_, model_perf_output_dir_);
  inference_service_->SetEmbeddingStore(std::move(embedding_store));
  inference_service_->SetIpcFuncWrapper(ipc_func_wrapper_);
  STATUS_CHECK_RETURN(inference_service_->Initialize(initialize_embedding_store, unlink_embedding_store));

  return inference_service_->Start();
}

Status InferenceSupervisor::InitExecutor() {
  context_->global->SetEngineProcess(false);

  MonitorParent();

  // Start executor.
  inference_executor_ = std::make_shared<InferenceExecutor>(executor_id_, env_, context_);
  inference_executor_->SetIpcFuncWrapper(ipc_func_wrapper_);
  inference_executor_->Initialize();
  inference_executor_->Start();

  // Mark current executor as ready.
  ipc_func_wrapper_->AddExecutor();

  // Never return.
  {
    pybind11::gil_scoped_release release;
    inference_executor_->BlockingForever();
  }
  return Status();
}

Status InferenceSupervisor::Destroy() {
  Status first_error;
  if (inference_service_) {
    try {
      first_error = inference_service_->Stop();
    } catch (const std::exception &e) {
      first_error = Status(RET_RUNTIME_FAILED, e.what());
    } catch (...) {
      first_error = Status(RET_RUNTIME_FAILED, "Unknown exception stopping inference service.");
    }
    inference_service_ = nullptr;
  }

  if (is_engine_) {
    // Join local IPC receivers before releasing their shared-memory mappings.
    if (ipc_func_wrapper_) {
      try {
        ipc_func_wrapper_->Shutdown();
      } catch (const std::exception &e) {
        if (first_error.OK()) first_error = Status(RET_RUNTIME_FAILED, e.what());
      } catch (...) {
        if (first_error.OK()) first_error = Status(RET_RUNTIME_FAILED, "Unknown exception shutting down IPC.");
      }
    }
    const Status monitor_status = StopMonitoringChildren();
    if (first_error.OK() && !monitor_status.OK()) first_error = monitor_status;
  }

  return first_error;
}

std::shared_ptr<InferenceService> &InferenceSupervisor::GetService() {
  // Expose inference service to serving op.
  return inference_service_;
}

bool InferenceSupervisor::HasHealthyPrefillPeer() const {
  if (inference_service_ == nullptr) {
    return false;
  }
  return inference_service_->HasHealthyPrefillPeer();
}

}  // namespace ksana_llm
