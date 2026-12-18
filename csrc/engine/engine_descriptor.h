/* Copyright 2026 Tencent Inc.  All rights reserved.

EngineDescriptor: the engine identity JSON returned by the gRPC GetServerInfo RPC
(KsanaLLM-Router direct membership).
==============================================================================*/
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include <nlohmann/json.hpp>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/environment.h"
#include "utils/status.h"

namespace ksana_llm {

struct EngineDescriptorOptions {
  // Advertised model id; empty means the model directory name.
  std::string model_id_override;
  // Tokenizer directory hashed into the contract; empty means the engine tokenizer path.
  std::string tokenizer_dir_override;
  bool tokenizer_skip_special_tokens = true;
};

// tokenizer_config.json "clean_up_tokenization_spaces" when it is a boolean,
// else true (the transformers default). The Router hashes the flag into the
// tokenizer contract fingerprint.
bool ReadCleanUpTokenizationSpaces(const std::string& tokenizer_dir);

// Tokenizer contract fingerprint, same algorithm as KsanaLLM-Router
// fingerprints.cpp: "sha256:" + hex(sha256("ksana-tokenizer-v1\0" + per file
// (name\0, \0 | \1 sha256(file)) + flags)). Requires tokenizer.json.
Status ComputeTokenizerFingerprint(const std::string& tokenizer_dir, bool skip_special_tokens,
                                   bool clean_up_tokenization_spaces, std::string* fingerprint);

// Builds the static part of the EngineDescriptor: everything except
// instance_epoch, serving_state and request_plane, which
// EngineDescriptorProvider fills in. `layout` may be null (logical_kv.cache_types
// is then omitted). Includes "swa" (null without sliding-window attention) and
// "tokenizer_fingerprint" ("" = unavailable, e.g. tokenizer.json is missing;
// informational only: the Router computes its own fingerprint from its tokenizer_dir).
Status BuildEngineDescriptor(Environment& env, BaseModelCacheLayout* layout, const EngineDescriptorOptions& options,
                             nlohmann::json* descriptor);

// A fresh, non-zero instance epoch for this process (changes on every start,
// including crash restarts): splitmix64 of wall clock ns, pid and random bits.
uint64_t AllocateInstanceEpoch();

// Owns the process EngineDescriptor: the static descriptor plus the dynamic
// fields. Thread-safe; Render() is what GetServerInfo publishes (polled by the Router).
class EngineDescriptorProvider {
 public:
  EngineDescriptorProvider(nlohmann::json static_descriptor, uint64_t instance_epoch);

  uint64_t InstanceEpoch() const noexcept { return instance_epoch_; }
  const nlohmann::json& StaticDescriptor() const noexcept { return static_descriptor_; }

  // A JSON object publishes "request_plane"; JSON null removes it.
  Status SetRequestPlane(const std::string& json);
  // "ready" (default) or "draining".
  Status SetServingState(const std::string& state);
  std::string ServingState() const;

  nlohmann::json RenderJson() const;
  std::string Render() const { return RenderJson().dump(); }

 private:
  const nlohmann::json static_descriptor_;
  const uint64_t instance_epoch_;
  mutable std::mutex mutex_;
  nlohmann::json request_plane_;
  std::string serving_state_ = "ready";
};

}  // namespace ksana_llm
