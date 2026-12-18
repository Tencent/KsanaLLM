/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "endpoints/rpc/rpc_endpoint_host.h"
#include "endpoints/streaming/streaming_iterator.h"

#include "configure/environment.h"
#include "utils/channel.h"
#include "utils/request.h"
#include "utils/request_packer.h"
#include "utils/status.h"

namespace ksana_llm {

class LocalEndpoint {
 public:
  LocalEndpoint(const EndpointConfig& endpoint_config,
                Channel<std::pair<Status, std::shared_ptr<Request>>>& request_queue);

  // Handle a request.
  virtual Status Handle(const std::shared_ptr<KsanaPythonInput>& ksana_python_input,
                        const std::shared_ptr<std::unordered_map<std::string, std::string>>& req_ctx,
                        ksana_llm::KsanaPythonOutput& ksana_python_output);

  // Handle a streaming request.
  virtual Status HandleStreaming(const std::shared_ptr<KsanaPythonInput>& ksana_python_input,
                                 const std::shared_ptr<std::unordered_map<std::string, std::string>>& req_ctx,
                                 std::shared_ptr<StreamingIterator>& streaming_iterator);

  // Handle a forward request.
  virtual Status HandleForward(const std::string& request_bytes,
                               const std::shared_ptr<std::unordered_map<std::string, std::string>>& req_ctx,
                               std::string& response_bytes);

  // Enqueue a fully-built Request without blocking (pd_v2 Prefill path).
  Status SubmitAsync(const std::shared_ptr<Request>& request);

  // Submit a streaming request without a blocking iterator (RPC endpoint plugins).
  // `on_step` runs on an engine thread whenever new output is available or the
  // request finished; `on_abort_done` runs once after an aborted request
  // (request->aborted = true) was released by the engine. Both must be cheap
  // and must not block. The returned Request references fields of
  // `ksana_python_input` without owning it: the caller must keep its own
  // shared_ptr to the input until the request finished or `on_abort_done` ran
  // (the gRPC plugin's EngineStream holds both).
  virtual Status SubmitStreamingAsync(const std::shared_ptr<KsanaPythonInput>& ksana_python_input,
                                      const std::shared_ptr<std::unordered_map<std::string, std::string>>& req_ctx,
                                      std::function<void()> on_step, std::function<void()> on_abort_done,
                                      std::shared_ptr<Request>* request);

  // Engine identity services for RPC endpoint plugins; null until set by InferenceService.
  void SetRpcEndpointHost(std::shared_ptr<RpcEndpointHost> host) { rpc_endpoint_host_ = std::move(host); }
  std::shared_ptr<RpcEndpointHost> GetRpcEndpointHost() const { return rpc_endpoint_host_; }

 private:
  // The endpoint config.
  EndpointConfig endpoint_config_;

  // The channel used to pass request from endpoint to inference engine.
  Channel<std::pair<Status, std::shared_ptr<Request>>>& request_queue_;

  // Used in the forward interface to unpack requests and pack responses.
  RequestPacker request_packer_;

  // Engine identity services for RPC endpoint plugins.
  std::shared_ptr<RpcEndpointHost> rpc_endpoint_host_;
};

}  // namespace ksana_llm
