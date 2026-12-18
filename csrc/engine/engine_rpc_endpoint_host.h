/* Copyright 2026 Tencent Inc.  All rights reserved.

RpcEndpointHost backed by the engine's EngineDescriptorProvider.
==============================================================================*/
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "endpoints/rpc/rpc_endpoint_host.h"
#include "engine/engine_descriptor.h"

namespace ksana_llm {

// Engine identity services for RPC endpoint plugins. The descriptor is looked up
// on every call: it exists only after InferenceEngine::Start built it, and the
// engine may already be gone while a plugin is shutting down.
class EngineRpcEndpointHost final : public RpcEndpointHost {
 public:
  // Called concurrently by gRPC handlers and service lifecycle code. Keep the lookup thread-safe and cheap.
  using DescriptorSource = std::function<std::shared_ptr<EngineDescriptorProvider>()>;

  explicit EngineRpcEndpointHost(DescriptorSource source) : source_(std::move(source)) {}

  uint64_t InstanceEpoch() const override;
  std::string DescriptorJson() const override;
  Status SetRequestPlane(const std::string& json) override;
  std::string ServingState() const override;
  void SetServingState(const std::string& state) override;

 private:
  std::shared_ptr<EngineDescriptorProvider> Descriptor() const;

  DescriptorSource source_;
};

}  // namespace ksana_llm
