/* Copyright 2026 Tencent Inc.  All rights reserved.

Plain C++ services the KsanaLLM core offers to dlopen'd RPC endpoint plugins
(e.g. libgrpc_endpoint.so). No pybind / torch / protobuf types cross this
boundary: plugins call virtual methods only, so they need no link-time
dependency on the core library. std::string is used deliberately; see the ABI
contract on CreateGrpcEndpoint (endpoints/grpc/grpc_endpoint.h).
==============================================================================*/
#pragma once

#include <cstdint>
#include <string>

#include "utils/status.h"

namespace ksana_llm {

// Engine identity services for RPC endpoints (implemented by InferenceService).
class RpcEndpointHost {
 public:
  virtual ~RpcEndpointHost() = default;

  // Process instance epoch; changes on every engine process start, never 0 once started.
  virtual uint64_t InstanceEpoch() const = 0;

  // The EngineDescriptor JSON returned by GetServerInfo.
  virtual std::string DescriptorJson() const = 0;

  // Publishes the endpoint's request_plane object (JSON) in the descriptor.
  virtual Status SetRequestPlane(const std::string& json) = 0;

  // "ready" or "draining".
  virtual std::string ServingState() const = 0;
  virtual void SetServingState(const std::string& state) = 0;
};

}  // namespace ksana_llm
