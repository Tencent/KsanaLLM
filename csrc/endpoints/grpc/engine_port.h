/* Copyright 2026 Tencent Inc.  All rights reserved.

The narrow interface between the gRPC transport (grpc_server.cpp, compiled
against the bundled gRPC/protobuf headers only) and the KsanaLLM engine adapter
(ksana_engine_port.cpp, compiled against KsanaLLM headers only). Plain C++ types
only, so neither side sees the other's third-party headers.
==============================================================================*/
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ksana_llm::grpc_endpoint {

// ksana.engine.SamplingParams (proto field presence kept where it matters).
struct SamplingParams {
  std::optional<float> temperature;
  float top_p = 0;
  uint32_t top_k = 0;
  float repetition_penalty = 0;
  std::optional<uint32_t> max_tokens;
  std::vector<std::string> stop;
  std::vector<uint32_t> stop_token_ids;
  bool ignore_eos = false;
  uint32_t n = 0;
  std::optional<int32_t> logprobs;
  std::string json_schema;
  std::string regex;
  std::string grammar;
  std::string structural_tag;
  bool grammar_from_first_token = false;
};

struct GenerateSubmission {
  std::string request_id;
  std::vector<uint32_t> input_ids;
  SamplingParams sampling;
  // Accepted for protocol compatibility, not honored yet (see ksana_engine.proto).
  bool return_cache_stat = false;
  std::optional<int32_t> data_parallel_rank;
  // gRPC client metadata worth keeping in the request context (trace headers).
  std::vector<std::pair<std::string, std::string>> context;
};

// gRPC status classification of a failure (grpc_server maps it to grpc::StatusCode).
enum class FailureKind { kInvalidArgument, kResourceExhausted, kUnavailable, kDeadlineExceeded, kCancelled, kInternal };

struct EngineFailureInfo {
  FailureKind kind = FailureKind::kInternal;
  std::string message;
};

struct TokenLogprobs {
  std::vector<uint32_t> token_ids;
  std::vector<float> values;
};

struct ChoiceDelta {
  uint32_t index = 0;
  uint64_t token_offset = 0;
  std::vector<uint32_t> token_ids;
  // One entry per token when logprobs were requested.
  std::vector<TokenLogprobs> logprobs;
};

// Output collected by one EngineStream::Poll call.
struct StreamPoll {
  std::vector<ChoiceDelta> deltas;
  // Every choice finished; the completion fields below are valid.
  bool finished = false;
  // The engine released the request (finished, or an abort completed).
  bool released = false;
  std::optional<EngineFailureInfo> failure;
  // Per choice: stop | length | eos. An aborted request reports released
  // without finished, so no finish reason is produced for it.
  std::vector<std::string> finish_reasons;
  std::vector<uint32_t> output_tokens;      // per choice
  uint32_t prompt_tokens = 0;
  uint32_t cached_tokens = 0;
};

class EngineStream {
 public:
  virtual ~EngineStream() = default;
  // Collects output produced since the previous call. One caller at a time.
  virtual void Poll(StreamPoll* poll) = 0;
  // Asks the engine to stop the request; idempotent. Completion is reported
  // through the notify callback (StreamPoll::released).
  virtual void Abort() = 0;
};

class EnginePort {
 public:
  virtual ~EnginePort() = default;

  virtual uint64_t InstanceEpoch() const = 0;
  virtual std::string DescriptorJson() const = 0;
  virtual std::string ServingState() const = 0;
  // Publishes the request_plane JSON; false (with `error`) when the host rejected it.
  virtual bool SetRequestPlane(const std::string& json, std::string* error) = 0;
  virtual void SetServingState(const std::string& state) = 0;

  // Submits one request without blocking. `notify` runs on engine threads whenever
  // Poll() has something new; it must be cheap.
  virtual bool Submit(GenerateSubmission&& submission, std::function<void()> notify,
                      std::unique_ptr<EngineStream>* stream, EngineFailureInfo* failure) = 0;
};

}  // namespace ksana_llm::grpc_endpoint
