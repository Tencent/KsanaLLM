/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/env_setup.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <initializer_list>
#include <string_view>
#include <system_error>
#include <utility>

#include "configure/schedule_config_parser.h"
#include "configure/yaml_reader.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

template <typename T>
T ReadGraphEnum(const char* name, T default_value, std::initializer_list<std::pair<std::string_view, T>> values) {
  const char* raw = std::getenv(name);
  if (raw == nullptr) return default_value;
  for (const auto& [text, value] : values) {
    if (text == raw) return value;
  }
  KLLM_THROW(fmt::format("Invalid {}='{}' for DCU graph execution.", name, raw));
}

size_t ParseGraphSize(const char* name, std::string_view text) {
  size_t value = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc() || result.ptr != text.data() + text.size()) {
    KLLM_THROW(fmt::format("{} expects a non-negative integer, got '{}'.", name, text));
  }
  return value;
}

size_t ReadGraphSize(const char* name, size_t default_value) {
  const char* raw = std::getenv(name);
  return raw == nullptr ? default_value : ParseGraphSize(name, raw);
}

}  // namespace

GraphExecutionConfig GraphExecutionConfig::FromEnv(size_t default_max_decode_batch_size) {
  GraphExecutionConfig graph;
  graph.decode_mode = ReadGraphEnum<GraphExecutionMode>("KSANA_DCU_GRAPH_DECODE_MODE", graph.decode_mode,
                                                        {{"disabled", GraphExecutionMode::DISABLED},
                                                         {"off", GraphExecutionMode::DISABLED},
                                                         {"piecewise", GraphExecutionMode::PIECEWISE},
                                                         {"full", GraphExecutionMode::FULL}});
  graph.prefill_mode = ReadGraphEnum<GraphExecutionMode>("KSANA_DCU_GRAPH_PREFILL_MODE", graph.prefill_mode,
                                                         {{"disabled", GraphExecutionMode::DISABLED},
                                                          {"off", GraphExecutionMode::DISABLED},
                                                          {"piecewise", GraphExecutionMode::PIECEWISE}});
  graph.capture_policy =
      ReadGraphEnum<GraphCapturePolicy>("KSANA_DCU_GRAPH_CAPTURE_POLICY", graph.capture_policy,
                                        {{"startup", GraphCapturePolicy::STARTUP}, {"lazy", GraphCapturePolicy::LAZY}});
  graph.capture_mode = ReadGraphEnum<GraphCaptureMode>("KSANA_DCU_GRAPH_CAPTURE_MODE", graph.capture_mode,
                                                       {{"global", GraphCaptureMode::GLOBAL},
                                                        {"thread_local", GraphCaptureMode::THREAD_LOCAL},
                                                        {"stream", GraphCaptureMode::THREAD_LOCAL},
                                                        {"relaxed", GraphCaptureMode::RELAXED}});
  graph.max_decode_batch_size = ReadGraphSize("KSANA_DCU_GRAPH_MAX_DECODE_BATCH_SIZE", default_max_decode_batch_size);
  if (graph.decode_mode != GraphExecutionMode::DISABLED && graph.max_decode_batch_size == 0) {
    KLLM_THROW("KSANA_DCU_GRAPH_MAX_DECODE_BATCH_SIZE must be positive when decode graphs are enabled.");
  }
  graph.max_prefill_tokens = ReadGraphSize("KSANA_DCU_GRAPH_MAX_PREFILL_TOKENS", graph.max_prefill_tokens);
  graph.warmup_steps = ReadGraphSize("KSANA_DCU_GRAPH_WARMUP_STEPS", graph.warmup_steps);
  graph.max_cached_programs = ReadGraphSize("KSANA_DCU_GRAPH_MAX_CACHED_PROGRAMS", graph.max_cached_programs);
  if (graph.max_cached_programs == 0) {
    KLLM_THROW("KSANA_DCU_GRAPH_MAX_CACHED_PROGRAMS must be greater than zero.");
  }
  constexpr const char* kTokenSizes = "KSANA_DCU_GRAPH_STARTUP_PREFILL_TOKEN_SIZES";
  const char* raw_sizes = std::getenv(kTokenSizes);
  if (raw_sizes != nullptr && raw_sizes[0] != '\0') {
    std::string_view remaining(raw_sizes);
    while (true) {
      const size_t comma = remaining.find(',');
      std::string_view token = remaining.substr(0, comma);
      const size_t first = token.find_first_not_of(" \t");
      if (first == std::string_view::npos) KLLM_THROW(fmt::format("{} contains an empty token size.", kTokenSizes));
      token = token.substr(first, token.find_last_not_of(" \t") - first + 1);
      const size_t size = ParseGraphSize(kTokenSizes, token);
      if (size == 0) KLLM_THROW(fmt::format("{} must contain positive values.", kTokenSizes));
      graph.startup_prefill_token_sizes.push_back(size);
      if (comma == std::string_view::npos) break;
      remaining.remove_prefix(comma + 1);
    }
    auto& sizes = graph.startup_prefill_token_sizes;
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  }
  return graph;
}

static const std::vector<EnvVar> kPlatformGenericEnvs;
static const std::unordered_map<std::string, std::vector<EnvVar>> kModelSpecificEnvs;

void SetupRuntimeEnv(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                     const YamlReader& yaml_reader) {
  InjectEnvVars(runtime_config, model_config, yaml_reader, "hygon", kPlatformGenericEnvs, kModelSpecificEnvs);
}

void SetupDefaultRuntimeEnv() {}

}  // namespace ksana_llm
