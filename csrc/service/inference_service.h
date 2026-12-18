/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>

#include "configure/context.h"
#include "configure/environment.h"
#include "endpoints/local/local_endpoint.h"
#include "endpoints/rpc/rpc_endpoint.h"
#include "engine/inference_engine.h"

namespace ksana_llm {

// The Inference service.
class InferenceService {
 public:
  InferenceService(const EndpointConfig &endpoint_config, std::shared_ptr<Environment> env,
                   std::shared_ptr<Context> context, const std::string &model_perf_config = "",
                   const std::string &model_perf_output_dir = "");
  ~InferenceService();

  void SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper);

  // Initialize inference service.
  Status Initialize(bool initialize_embedding_store = false, bool unlink_embedding_store = true);
  void SetEmbeddingStore(std::shared_ptr<EmbeddingStore> value) { embedding_store_ = std::move(value); }

  // Start the inference service.
  Status Start();

  // Stop the inference service.
  Status Stop();

  // Handle serving request.
  Status Handle(const std::shared_ptr<KsanaPythonInput> &ksana_python_input,
                const std::shared_ptr<std::unordered_map<std::string, std::string>> &req_ctx,
                ksana_llm::KsanaPythonOutput &ksana_python_output);

  // Handle serving request, in streaming mode.
  Status HandleStreaming(const std::shared_ptr<KsanaPythonInput> &ksana_python_input,
                         const std::shared_ptr<std::unordered_map<std::string, std::string>> &req_ctx,
                         std::shared_ptr<StreamingIterator> &streaming_iterator);

  // Handle serving forward request.
  Status HandleForward(const std::string &request_bytes,
                       const std::shared_ptr<std::unordered_map<std::string, std::string>> &req_ctx,
                       std::string &response_bytes);

  // Health: whether the underlying engine's connector sees at least one
  // healthy pd_v2 Prefill peer. False when not a pd_v2 Decode node.
  bool HasHealthyPrefillPeer() const;

 private:
  std::shared_ptr<EmbeddingStore> embedding_store_;

  // The inference engine.
  std::shared_ptr<InferenceEngine> inference_engine_;

  // The local endpoint of this service.
  std::shared_ptr<LocalEndpoint> local_endpoint_;

  // The optional rpc endpoint of this service.
  std::shared_ptr<RpcEndpoint> rpc_endpoint_;

  // The optional gRPC endpoint (setting.grpc_endpoint.enable), served next to
  // the Python HTTP service or rpc_endpoint_ (endpoint_type is not affected).
  std::shared_ptr<RpcEndpoint> grpc_endpoint_;

  // The channel between endpoint and inference engine.
  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue_;
};

}  // namespace ksana_llm
