/* Copyright 2026 Tencent Inc.  All rights reserved.

ksana.engine.KsanaEngine on the gRPC callback API.

Thread model (bounded, no thread per stream):
  * gRPC callback reactions (library pool) parse and admit requests inline;
    they never block on the engine.
  * Engine step notifications only enqueue the call on a small output pool
    (`output_threads`) that polls the engine stream and writes responses.

This header deliberately has no gRPC/protobuf includes (pimpl).
==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "endpoints/grpc/engine_port.h"

namespace ksana_llm::grpc_endpoint {

struct GrpcServerOptions {
  std::string host = "127.0.0.1";
  uint32_t port = 0;
  uint32_t max_open_requests = 288;
  uint64_t max_message_bytes = 32ULL << 20;
  uint32_t output_threads = 2;
  uint64_t shutdown_grace_ms = 5000;
  // HTTP port of the same engine process (0: not advertised).
  uint32_t http_port = 0;
};

struct GrpcServerCounters {
  uint64_t open_requests = 0;
  uint64_t accepted = 0;
  uint64_t rejected = 0;
  uint64_t completed = 0;
  uint64_t failed = 0;
  uint64_t cancelled = 0;
  uint64_t messages = 0;
};

class GrpcServer {
 public:
  GrpcServer(GrpcServerOptions options, std::shared_ptr<EnginePort> engine);
  ~GrpcServer();

  GrpcServer(const GrpcServer&) = delete;
  GrpcServer& operator=(const GrpcServer&) = delete;

  // Binds and starts serving; publishes request_plane through the engine port.
  bool Start(std::string* error);
  // Drains (UNAVAILABLE for new RPCs, serving_state=draining), waits up to
  // shutdown_grace_ms for in-flight streams, then cancels the rest. Idempotent.
  void Stop();

  uint16_t port() const;
  std::string RequestPlaneJson() const;
  GrpcServerCounters Counters() const;

  struct Impl;

 private:
  // Shared with in-flight calls: an engine callback that fires after Stop()
  // (e.g. a late abort completion) still finds a live Impl.
  std::shared_ptr<Impl> impl_;
};

}  // namespace ksana_llm::grpc_endpoint
