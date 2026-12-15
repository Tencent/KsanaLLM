/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "engine/engine_descriptor.h"

#include <unistd.h>

#include <chrono>
#include <cstring>
#include <exception>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "configure/model_structures.h"
#include "device/device_types.h"
#include "global_cache_connector/sha256_lite.h"
#include "models/base/base_model_config.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

std::string DirBaseName(std::string path) {
  while (path.size() > 1 && path.back() == '/') path.pop_back();
  const size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

// Only the scheduler knobs the Router contract needs; attention_dp_size and
// max_token_len are mandatory for the Router-side registration.
nlohmann::json BuildSchedulerContract(const BatchSchedulerConfig& scheduler, const RuntimeConfig& runtime) {
  return {{"attention_dp_size", runtime.parallel_basic_config.attn_data_parallel_size},
          {"max_token_len", scheduler.max_token_len},
          {"max_batch_size", scheduler.max_batch_size},
          {"max_step_token_num", scheduler.max_step_token_num},
          {"max_pp_batch_num", scheduler.max_pp_batch_num},
          {"max_waiting_queue_len", scheduler.max_waiting_queue_len},
          {"max_decode_tokens_per_req", scheduler.max_decode_tokens_per_req},
          {"split_fuse_token_num", scheduler.split_fuse_token_num},
          {"launch_block_threshold", scheduler.launch_block_threshold},
          {"enable_speculative_decoding", scheduler.enable_speculative_decoding},
          {"mtp_step_num", scheduler.mtp_step_num},
          {"scheduler_type", static_cast<int>(scheduler.scheduler_type)},
          {"waiting_timeout_ms", scheduler.waiting_timeout_in_ms}};
}

std::string HexLower(const uint8_t* data, size_t size) {
  static const char kDigits[] = "0123456789abcdef";
  std::string out;
  out.reserve(size * 2);
  for (size_t i = 0; i < size; ++i) {
    out.push_back(kDigits[data[i] >> 4]);
    out.push_back(kDigits[data[i] & 0x0f]);
  }
  return out;
}

bool Sha256File(const std::filesystem::path& path, uint8_t digest[32]) {
  std::ifstream input(path, std::ios::binary);
  if (!input) return false;
  sha256_detail::Sha256Context context;
  std::vector<char> buffer(1 << 20);
  while (input) {
    input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const std::streamsize got = input.gcount();
    if (got > 0) context.Update(reinterpret_cast<const uint8_t*>(buffer.data()), static_cast<size_t>(got));
  }
  if (input.bad()) return false;
  context.FinalizeTo(digest);
  return true;
}

// The SWA contract block (null without sliding-window attention). DeepSeek V4.1
// with encoder replay hits align_down(max(0, fa_hit - window), block) tokens.
nlohmann::json BuildSwaContract(Environment& env, const BaseModelConfig& model, const RuntimeConfig& runtime) {
  if (model.dsv4_attn == nullptr || model.dsv4_attn->sliding_window == 0) return nullptr;
  CacheManagerConfig cache_config;
  const bool has_cache_config = env.GetCacheManagerConfig(cache_config).OK();
  return {{"window_tokens", model.dsv4_attn->sliding_window},
          {"encoder_replay", has_cache_config && cache_config.enable_swa_encoder_replay},
          {"decoder_bounded_replay", runtime.enable_decoder_swa_bounded_replay},
          // No SlidingWindow boundary events are published yet.
          {"shared_swa_events", false}};
}

}  // namespace

bool ReadCleanUpTokenizationSpaces(const std::string& tokenizer_dir) {
  const std::filesystem::path path = std::filesystem::path(tokenizer_dir) / "tokenizer_config.json";
  try {
    if (!std::filesystem::is_regular_file(path)) return true;
    std::ifstream input(path);
    nlohmann::json tokenizer_config;
    input >> tokenizer_config;
    const auto cleanup = tokenizer_config.find("clean_up_tokenization_spaces");
    if (cleanup != tokenizer_config.end() && cleanup->is_boolean()) return cleanup->get<bool>();
  } catch (const std::exception&) {
    // Unreadable tokenizer_config.json: keep the transformers default.
  }
  return true;
}

Status ComputeTokenizerFingerprint(const std::string& tokenizer_dir, bool skip_special_tokens,
                                   bool clean_up_tokenization_spaces, std::string* fingerprint) {
  const std::filesystem::path dir(tokenizer_dir);
  std::error_code error;
  if (!std::filesystem::is_regular_file(dir / "tokenizer.json", error)) {
    return Status(RET_INVALID_ARGUMENT, "KRTP tokenizer contract requires tokenizer.json in " + tokenizer_dir);
  }
  sha256_detail::Sha256Context digest;
  const auto update = [&digest](const void* data, size_t size) {
    digest.Update(static_cast<const uint8_t*>(data), size);
  };
  static constexpr char kDomain[] = "ksana-tokenizer-v1";
  update(kDomain, sizeof(kDomain));  // includes the trailing NUL
  static const char* const kFiles[] = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                                       "added_tokens.json"};
  for (const char* name : kFiles) {
    update(name, std::strlen(name) + 1);
    const std::filesystem::path path = dir / name;
    if (!std::filesystem::is_regular_file(path, error)) {
      const uint8_t absent = 0;
      update(&absent, 1);
      continue;
    }
    uint8_t file_digest[32];
    if (!Sha256File(path, file_digest)) {
      return Status(RET_INVALID_ARGUMENT, "KRTP tokenizer contract cannot read " + path.string());
    }
    const uint8_t present = 1;
    update(&present, 1);
    update(file_digest, sizeof(file_digest));
  }
  static constexpr char kSkip[] = "skip_special_tokens";
  static constexpr char kCleanup[] = "clean_up_tokenization_spaces";
  const uint8_t skip = skip_special_tokens ? 1 : 0;
  const uint8_t cleanup = clean_up_tokenization_spaces ? 1 : 0;
  update(kSkip, sizeof(kSkip));
  update(&skip, 1);
  update(kCleanup, sizeof(kCleanup));
  update(&cleanup, 1);
  uint8_t result[32];
  digest.FinalizeTo(result);
  *fingerprint = "sha256:" + HexLower(result, sizeof(result));
  return Status();
}

Status BuildEngineDescriptor(Environment& env, BaseModelCacheLayout* layout, const EngineDescriptorOptions& options,
                             nlohmann::json* descriptor) {
  const auto& model = env.GetBaseModelConfig();
  if (!model) return Status(RET_INVALID_ARGUMENT, "engine descriptor: base model config is not initialized");
  BatchSchedulerConfig scheduler;
  RuntimeConfig runtime;
  PipelineConfig pipeline;
  STATUS_CHECK_RETURN(env.GetBatchSchedulerConfig(scheduler));
  STATUS_CHECK_RETURN(env.GetRuntimeConfig(runtime));
  STATUS_CHECK_RETURN(env.GetPipelineConfig(pipeline));
  const size_t block_tokens = runtime.attn_backend_config.block_token_num;
  if (block_tokens == 0 || block_tokens > std::numeric_limits<uint32_t>::max() || scheduler.max_token_len == 0) {
    return Status(RET_INVALID_ARGUMENT, "engine descriptor: invalid block_token_num / max_token_len");
  }
  const auto& parallel = runtime.parallel_basic_config;
  if (parallel.attn_data_parallel_size > std::numeric_limits<uint16_t>::max()) {
    return Status(RET_INVALID_ARGUMENT, "engine descriptor supports at most 65535 attention DP ranks");
  }

  nlohmann::json logical_kv = {{"block_token_num", block_tokens},
                               {"head_dim", model->size_per_head},
                               {"hidden_size", model->hidden_units},
                               {"kv_cache", {{"dtype", GetTypeString(runtime.attn_backend_config.kv_cache_dtype)}}},
                               {"model_type", model->type},
                               {"num_attention_heads", model->head_num},
                               {"num_hidden_layers", model->num_layer},
                               {"num_key_value_heads", model->num_key_value_heads}};
  if (layout != nullptr) {
    try {
      auto kv_layout = layout->GetBlockCacheLayout("kv-cache");
      if (kv_layout) logical_kv["cache_types"] = kv_layout->GetActiveKvCacheTypes();
    } catch (const std::exception&) {
      // Layout without logical cache type names: leave cache_types out.
    }
  }

  nlohmann::json attrs = {{"execution.tp_size", std::to_string(parallel.tensor_parallel_size)},
                          {"execution.pp_size", std::to_string(pipeline.world_size)},
                          {"execution.ep_size", std::to_string(parallel.expert_parallel_size)},
                          {"execution.ep_world_size", std::to_string(parallel.expert_world_size)},
                          {"execution.cp_size", std::to_string(parallel.attn_cp_size)},
                          {"hardware.device_count", std::to_string(parallel.tensor_parallel_size)}};
  if (model->weight_data_type != TYPE_INVALID) attrs["execution.weight_dtype"] = GetTypeString(model->weight_data_type);
  if (runtime.inter_data_type != TYPE_INVALID) {
    attrs["execution.activation_dtype"] = GetTypeString(runtime.inter_data_type);
  }
  attrs["execution.quantization"] = GetQuantModeString(model->quant ? model->quant->method : QUANT_NONE);
#if ACTIVE_DEVICE_TYPE == DEVICE_TYPE_NVIDIA
  attrs["hardware.device_type"] = "nvidia";
#endif

  const std::string tokenizer_dir = !options.tokenizer_dir_override.empty() ? options.tokenizer_dir_override
                                    : model->tokenizer_path.empty()         ? model->path
                                                                            : model->tokenizer_path;
  const bool clean_up_tokenization_spaces = ReadCleanUpTokenizationSpaces(tokenizer_dir);
  std::string fingerprint;
  const Status fingerprint_status = ComputeTokenizerFingerprint(tokenizer_dir, options.tokenizer_skip_special_tokens,
                                                                clean_up_tokenization_spaces, &fingerprint);
  if (!fingerprint_status.OK()) KLLM_LOG_WARNING << "EngineDescriptor: " << fingerprint_status.GetMessage();
  nlohmann::json out = {
      {"schema", 1},
      {"model_id", options.model_id_override.empty() ? DirBaseName(model->path) : options.model_id_override},
      {"data_parallel_size", parallel.attn_data_parallel_size},
      {"max_token_len", scheduler.max_token_len},
      {"block_token_num", block_tokens},
      {"kv_state_match_unit_tokens", block_tokens},
      {"tokenizer_dir", tokenizer_dir},
      {"tokenizer_fingerprint", fingerprint},
      {"tokenizer_skip_special_tokens", options.tokenizer_skip_special_tokens},
      {"tokenizer_clean_up_tokenization_spaces", clean_up_tokenization_spaces},
      {"logical_kv", std::move(logical_kv)},
      {"scheduler", BuildSchedulerContract(scheduler, runtime)},
      {"registration_attrs", std::move(attrs)},
      {"swa", BuildSwaContract(env, *model, runtime)},
      // Keep in sync with the routes registered by python/serving_server.py.
      {"supported_apis",
       {"openai_chat_completions", "openai_completions", "openai_embeddings", "openai_models", "openai_tokenize",
        "openai_detokenize", "ksana_generate", "ksana_forward", "ksana_encode", "ksana_health_generate",
        "ksana_model_info", "ksana_tokenize", "ksana_detokenize"}}};
  *descriptor = std::move(out);
  return Status();
}

uint64_t AllocateInstanceEpoch() {
  auto mix = [](uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  };
  std::random_device device;
  const uint64_t now = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
          .count());
  const uint64_t random = (static_cast<uint64_t>(device()) << 32) ^ device();
  uint64_t epoch = mix(now ^ (static_cast<uint64_t>(getpid()) << 40) ^ random);
  // Keep it a positive JSON-safe integer (Router parses it as u64; some tools as int64).
  epoch &= (1ULL << 62) - 1;
  return epoch == 0 ? 1 : epoch;
}

EngineDescriptorProvider::EngineDescriptorProvider(nlohmann::json static_descriptor, uint64_t instance_epoch)
    : static_descriptor_(std::move(static_descriptor)), instance_epoch_(instance_epoch) {}

Status EngineDescriptorProvider::SetRequestPlane(const std::string& json) {
  auto parsed = nlohmann::json::parse(json, nullptr, /*allow_exceptions=*/false);
  if (!parsed.is_object() && !parsed.is_null()) {
    return Status(RET_INVALID_ARGUMENT, "request_plane must be a JSON object or null");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  request_plane_ = std::move(parsed);
  return Status();
}

Status EngineDescriptorProvider::SetServingState(const std::string& state) {
  if (state != "ready" && state != "draining") {
    return Status(RET_INVALID_ARGUMENT, "serving_state must be ready or draining");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  serving_state_ = state;
  return Status();
}

std::string EngineDescriptorProvider::ServingState() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return serving_state_;
}

nlohmann::json EngineDescriptorProvider::RenderJson() const {
  nlohmann::json out = static_descriptor_;
  out["instance_epoch"] = instance_epoch_;
  std::lock_guard<std::mutex> lock(mutex_);
  out["serving_state"] = serving_state_;
  if (!request_plane_.is_null()) out["request_plane"] = request_plane_;
  return out;
}

}  // namespace ksana_llm
