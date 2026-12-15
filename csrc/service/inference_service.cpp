/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "service/inference_service.h"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "endpoints/endpoint_factory.h"
#include "engine/engine_descriptor.h"
#include "engine/engine_rpc_endpoint_host.h"
#include "multimodal/embedding_store.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {

InferenceService::InferenceService(const EndpointConfig &endpoint_config, std::shared_ptr<Environment> env,
                                   std::shared_ptr<Context> context, const std::string &model_perf_config,
                                   const std::string &model_perf_output_dir) {
  KLLM_LOG_INFO << "Init inference service.";

  // Set distributed config.
  PipelineConfig pipeline_config;
  env->GetPipelineConfig(pipeline_config);
  pipeline_config.SetDistributeRelatedConfig();
  env->SetPipelineConfig(pipeline_config);

  Singleton<Environment>::GetInstance()->InitializeExpertParallelConfig();

  context->global->InitDistributedConfig();

  // Init inference engine.
  inference_engine_ =
      std::make_shared<InferenceEngine>(request_queue_, env, context, model_perf_config, model_perf_output_dir);

  // Init local endpoint.
  local_endpoint_ = EndpointFactory::CreateLocalEndpoint(endpoint_config, request_queue_);
  inference_engine_->SetLocalEndpoint(local_endpoint_);

  // Init rpc endpoint if specified.
  if (endpoint_config.type == EndpointType::RPC) {
    rpc_endpoint_ = EndpointFactory::CreateRpcEndpoint(endpoint_config, local_endpoint_);
  }

  inference_engine_->SetCacheEventHttpPort(endpoint_config.port);

  // Init the gRPC endpoint (libgrpc_endpoint.so) in addition to the endpoint above.
  const auto &grpc_config = env->GetGrpcEndpointConfig();
  if (grpc_config.enable && !context->global->IsDistributedWorker()) {
    local_endpoint_->SetRpcEndpointHost(std::make_shared<EngineRpcEndpointHost>(
        [engine = std::weak_ptr<InferenceEngine>(inference_engine_)]() -> std::shared_ptr<EngineDescriptorProvider> {
          const auto locked = engine.lock();
          return locked ? locked->GetEngineDescriptor() : nullptr;
        }));
    EndpointConfig grpc_endpoint_config = endpoint_config;
    grpc_endpoint_config.type = EndpointType::RPC;
    grpc_endpoint_config.rpc_plugin_name = "grpc";
    grpc_endpoint_config.host = grpc_config.host;
    grpc_endpoint_config.port = grpc_config.port;
    grpc_endpoint_config.grpc_endpoint = grpc_config;
    grpc_endpoint_config.grpc_endpoint.http_port = endpoint_config.port;
    grpc_endpoint_ = EndpointFactory::CreateRpcEndpoint(grpc_endpoint_config, local_endpoint_);
  } else if (grpc_config.enable) {
    KLLM_LOG_WARNING << "setting.grpc_endpoint.enable is ignored on distributed worker nodes: "
                        "only the master node serves the gRPC request plane.";
  }

  KLLM_LOG_INFO << "Inference service is initialized.";
}

Status InferenceService::Initialize(bool initialize_embedding_store, bool unlink_embedding_store) {
  if (!embedding_store_) {
    EmbeddingStore::CleanupOrphanedSegments();
    embedding_store_ = std::make_shared<EmbeddingStore>(uint64_t{1} << 30);
  }
  if (initialize_embedding_store) embedding_store_->Data();
  inference_engine_->SetEmbeddingStore(embedding_store_);
  const Status status = inference_engine_->Initialize();
  if (initialize_embedding_store && unlink_embedding_store) {
    embedding_store_->Unlink();
  }
  return status;
}

void InferenceService::SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper) {
  inference_engine_->SetIpcFuncWrapper(ipc_func_wrapper);
}

InferenceService::~InferenceService() { KLLM_LOG_DEBUG << "InferenceService destroyed."; }

Status InferenceService::Handle(const std::shared_ptr<KsanaPythonInput> &ksana_python_input,
                                const std::shared_ptr<std::unordered_map<std::string, std::string>> &req_ctx,
                                ksana_llm::KsanaPythonOutput &ksana_python_output) {
  STATUS_CHECK_AND_REPORT(local_endpoint_->Handle(ksana_python_input, req_ctx, ksana_python_output));
}

Status InferenceService::HandleStreaming(const std::shared_ptr<KsanaPythonInput> &ksana_python_input,
                                         const std::shared_ptr<std::unordered_map<std::string, std::string>> &req_ctx,
                                         std::shared_ptr<StreamingIterator> &streaming_iterator) {
  STATUS_CHECK_AND_REPORT(local_endpoint_->HandleStreaming(ksana_python_input, req_ctx, streaming_iterator));
}

Status InferenceService::HandleForward(const std::string &request_bytes,
                                       const std::shared_ptr<std::unordered_map<std::string, std::string>> &req_ctx,
                                       std::string &response_bytes) {
  STATUS_CHECK_AND_REPORT(local_endpoint_->HandleForward(request_bytes, req_ctx, response_bytes));
}

bool InferenceService::HasHealthyPrefillPeer() const {
  if (inference_engine_ == nullptr) {
    return false;
  }
  return inference_engine_->HasHealthyPrefillPeer();
}

Status InferenceService::Start() {
  KLLM_LOG_INFO << "Inference service start.";

  const auto fail_start = [this](const Status &failure) {
    // Start may already have launched engine workers before warmup fails.
    try {
      const Status cleanup = inference_engine_->Stop();
      if (!cleanup.OK()) KLLM_LOG_ERROR << "Engine cleanup after start failure: " << cleanup.ToString();
    } catch (const std::exception &error) {
      KLLM_LOG_ERROR << "Engine cleanup after start failure: " << error.what();
    } catch (...) {
      KLLM_LOG_ERROR << "Unknown engine cleanup failure after start failure.";
    }
    return failure;
  };
  const Status engine_status = inference_engine_->Start();
  if (!engine_status.OK()) return fail_start(engine_status);
  if (rpc_endpoint_) {
    const Status rpc_status = rpc_endpoint_->Start();
    if (!rpc_status.OK()) return fail_start(rpc_status);
  }
  if (grpc_endpoint_) {
    // An explicitly requested gRPC port that cannot be served fails the start
    // (fail fast, like the HTTP port) instead of running without it.
    const Status grpc_status = grpc_endpoint_->Start();
    if (!grpc_status.OK()) {
      if (rpc_endpoint_) rpc_endpoint_->Stop();
      return fail_start(grpc_status);
    }
  }

  inference_engine_->MarkCacheEventServiceStarted();
  return Status();
}

Status InferenceService::Stop() {
  KLLM_LOG_INFO << "Inference service stop.";
  Status first_error;
  auto stop = [&first_error](auto &&action) {
    Status status;
    try {
      status = action();
    } catch (const std::exception &e) {
      status = Status(RET_RUNTIME_FAILED, e.what());
    } catch (...) {
      status = Status(RET_RUNTIME_FAILED, "Unknown exception during service shutdown.");
    }
    if (!status.OK()) {
      KLLM_LOG_ERROR << "Service shutdown: " << status.ToString();
      if (first_error.OK()) first_error = status;
    }
  };

  // Stop accepting RPCs and finish their handlers while the engine can still
  // produce responses. Stopping the engine first strands in-flight HTTP waits
  // and prevents the RPC runtime from joining its worker threads.
  if (grpc_endpoint_) {
    stop([this]() { return grpc_endpoint_->Stop(); });
  }
  if (rpc_endpoint_) {
    stop([this]() { return rpc_endpoint_->Stop(); });
  }
  if (inference_engine_) {
    stop([this]() { return inference_engine_->Stop(); });
  }

  // Force exit here.
  KLLM_LOG_INFO << "Inference service exit.";
  return first_error;
}

}  // namespace ksana_llm
