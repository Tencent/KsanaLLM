/* Copyright 2026 Tencent Inc.  All rights reserved.

gRPC request plane plugin (libgrpc_endpoint.so, ksana.engine.KsanaEngine). Loaded by
EndpointFactory::CreateRpcEndpoint (dlopen + CreateGrpcEndpoint) when
setting.grpc_endpoint.enable is true, next to the Python HTTP service.
gRPC, protobuf, abseil, re2 and c-ares are linked statically into the .so with
hidden visibility; the factory and ABI version are exported.
==============================================================================*/
#pragma once

#include <memory>

#include "endpoints/rpc/rpc_endpoint.h"

namespace ksana_llm {

namespace grpc_endpoint {
class GrpcServer;
}

class GrpcEndpoint : public RpcEndpoint {
 public:
  GrpcEndpoint(const EndpointConfig& endpoint_config, const std::shared_ptr<LocalEndpoint>& local_endpoint);
  ~GrpcEndpoint() override;

  // Binds setting.grpc_endpoint.{host,port} and publishes request_plane in the EngineDescriptor.
  Status Start() override;

  // Drains in-flight streams (shutdown_grace_ms) and stops the server.
  Status Stop() override;

 private:
  std::unique_ptr<grpc_endpoint::GrpcServer> server_;
};

}  // namespace ksana_llm

extern "C" {
// EndpointFactory checks this C ABI before calling the C++ factory below.
__attribute__((visibility("default"))) unsigned GrpcEndpointAbiVersion();
//
// ABI contract: this factory and the RpcEndpointHost / LocalEndpoint interfaces
// pass C++ types (std::shared_ptr, std::string, std::function) across the dlopen
// boundary, exactly like the trpc plugin. The plugin must therefore be built in
// the same tree with the same compiler, libstdc++ and _GLIBCXX_USE_CXX11_ABI as
// the core library (cmake/grpc.cmake derives the ABI flag from USE_CXX11_ABI);
// both sides then share one libstdc++, so allocation and release across the
// boundary use the same allocator. A prebuilt plugin from another toolchain is
// not supported.
__attribute__((visibility("default"))) std::shared_ptr<ksana_llm::RpcEndpoint> CreateGrpcEndpoint(
    const ksana_llm::EndpointConfig& endpoint_config, const std::shared_ptr<ksana_llm::LocalEndpoint>& local_endpoint);
}
