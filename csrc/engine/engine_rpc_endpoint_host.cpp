/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "engine/engine_rpc_endpoint_host.h"

#include <memory>
#include <string>

#include "utils/logger.h"

namespace ksana_llm {

std::shared_ptr<EngineDescriptorProvider> EngineRpcEndpointHost::Descriptor() const {
  return source_ ? source_() : nullptr;
}

uint64_t EngineRpcEndpointHost::InstanceEpoch() const {
  const auto descriptor = Descriptor();
  return descriptor ? descriptor->InstanceEpoch() : 0;
}

std::string EngineRpcEndpointHost::DescriptorJson() const {
  const auto descriptor = Descriptor();
  return descriptor ? descriptor->Render() : "{}";
}

Status EngineRpcEndpointHost::SetRequestPlane(const std::string& json) {
  const auto descriptor = Descriptor();
  if (descriptor == nullptr) return Status(RET_SERVICE_TERMINATED, "engine descriptor is not available");
  return descriptor->SetRequestPlane(json);
}

std::string EngineRpcEndpointHost::ServingState() const {
  const auto descriptor = Descriptor();
  return descriptor ? descriptor->ServingState() : "draining";
}

void EngineRpcEndpointHost::SetServingState(const std::string& state) {
  const auto descriptor = Descriptor();
  if (!descriptor) {
    KLLM_LOG_WARNING << "Cannot set RPC serving state: engine descriptor is not available";
    return;
  }
  const auto status = descriptor->SetServingState(state);
  if (!status.OK()) KLLM_LOG_WARNING << status.GetMessage();
}

}  // namespace ksana_llm
