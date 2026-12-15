/* Copyright 2026 Tencent Inc.  All rights reserved.

EnginePort implementation on top of KsanaLLM's LocalEndpoint. Compiled with
KsanaLLM headers only (no gRPC / protobuf headers).
==============================================================================*/
#pragma once

#include <memory>

#include "endpoints/grpc/engine_port.h"
#include "utils/id_generator.h"

namespace ksana_llm {
class LocalEndpoint;
struct SamplingConfig;
}

namespace ksana_llm::grpc_endpoint {

// C++ and Python allocators reserve bit 62 for gRPC and the low bits for choices.
inline constexpr int kGrpcRequestIdBit = IdGenerator::kGrpcRequestIdBit;
int64_t NextGrpcRequestId();

// ksana.engine.SamplingParams -> ksana_llm::SamplingConfig, reproducing the
// Python OpenAI endpoint's normalization (request_converter + ksana_engine).
void MapSamplingParams(const SamplingParams& in, SamplingConfig* out);

std::shared_ptr<EnginePort> MakeKsanaEnginePort(std::shared_ptr<LocalEndpoint> local_endpoint);

}  // namespace ksana_llm::grpc_endpoint
