/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "endpoints/grpc/grpc_endpoint.h"

#include <memory>
#include <string>
#include <utility>

#include "endpoints/grpc/abi_version.h"
#include "endpoints/grpc/grpc_server.h"
#include "endpoints/grpc/ksana_engine_port.h"
#include "endpoints/local/local_endpoint.h"
#include "utils/logger.h"

namespace ksana_llm {

GrpcEndpoint::GrpcEndpoint(const EndpointConfig& endpoint_config, const std::shared_ptr<LocalEndpoint>& local_endpoint)
    : RpcEndpoint(endpoint_config, local_endpoint) {}

GrpcEndpoint::~GrpcEndpoint() { Stop(); }

Status GrpcEndpoint::Start() {
  if (server_) return Status();
  if (local_endpoint_ == nullptr || local_endpoint_->GetRpcEndpointHost() == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "gRPC endpoint requires the engine descriptor host");
  }
  const GrpcEndpointConfig& config = endpoint_config_.grpc_endpoint;
  grpc_endpoint::GrpcServerOptions options;
  options.host = config.host;
  options.port = config.port;
  options.max_open_requests = config.max_open_requests;
  options.max_message_bytes = config.max_message_bytes;
  options.output_threads = config.output_threads;
  options.shutdown_grace_ms = config.shutdown_grace_ms;
  options.http_port = config.http_port;
  auto server =
      std::make_unique<grpc_endpoint::GrpcServer>(options, grpc_endpoint::MakeKsanaEnginePort(local_endpoint_));
  std::string error;
  if (!server->Start(&error)) return Status(RET_RUNTIME_FAILED, "gRPC endpoint: " + error);
  KLLM_LOG_INFO << "gRPC endpoint (ksana.engine) listening on " << options.host << ":" << server->port()
                << " request_plane=" << server->RequestPlaneJson();
  server_ = std::move(server);
  return Status();
}

Status GrpcEndpoint::Stop() {
  if (!server_) return Status();
  server_->Stop();
  const auto counters = server_->Counters();
  KLLM_LOG_INFO << "gRPC endpoint stopped: accepted=" << counters.accepted << " completed=" << counters.completed
                << " cancelled=" << counters.cancelled << " failed=" << counters.failed
                << " rejected=" << counters.rejected << " messages=" << counters.messages;
  server_.reset();
  return Status();
}

}  // namespace ksana_llm

extern "C" unsigned GrpcEndpointAbiVersion() { return ksana_llm::grpc_endpoint::kAbiVersion; }

extern "C" std::shared_ptr<ksana_llm::RpcEndpoint> CreateGrpcEndpoint(
    const ksana_llm::EndpointConfig& endpoint_config, const std::shared_ptr<ksana_llm::LocalEndpoint>& local_endpoint) {
  return std::make_shared<ksana_llm::GrpcEndpoint>(endpoint_config, local_endpoint);
}
