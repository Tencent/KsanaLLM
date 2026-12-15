/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/environment.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>

#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "fmt/core.h"
#include "gflags/gflags.h"

#include "utils/memory_utils.h"

#include "configure/dflash_config.h"
#include "configure/json_config_utils.h"
#include "device/device_utils.h"
#include "layers/base_moe_layer.h"
#include "model_loader/config_parser/model_config_parser.h"
#include "models/deepseek_v3/deepseek_v3_config.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "utils/attention_backend/attention_backend_manager.h"
#ifdef ENABLE_DCU
#  include "utils/attention_backend/hygon/hygon_flash_attention_backend.h"
#endif
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"
#include "utils/string_utils.h"

DEFINE_string(config_file, "examples/ksana_llm.yaml", "The config file path");
DEFINE_string(host, "localhost", "HTTP service hostname, default is localhost");
DEFINE_int32(port, 8080, "HTTP service port, default is 8080");
namespace ksana_llm {

// setting.grpc_endpoint: gRPC request plane (see GrpcEndpointConfig).
Status ParseGrpcEndpointConfig(YamlReader &yaml_reader, GrpcEndpointConfig &config) {
  // A fresh root handle per lookup: GetNodeFromDomain re-binds the node it walks.
  const auto root = [&yaml_reader]() { return yaml_reader.GetRootNode(); };
  const std::string prefix = "setting.grpc_endpoint.";
  const GrpcEndpointConfig defaults;
  config.enable = yaml_reader.GetScalar<bool>(root(), prefix + "enable", defaults.enable);
  config.host = yaml_reader.GetScalar<std::string>(root(), prefix + "host", defaults.host);
  config.port = yaml_reader.GetScalar<uint32_t>(root(), prefix + "port", defaults.port);
  config.max_open_requests =
      yaml_reader.GetScalar<uint32_t>(root(), prefix + "max_open_requests", defaults.max_open_requests);
  config.max_message_bytes =
      yaml_reader.GetScalar<uint64_t>(root(), prefix + "max_message_bytes", defaults.max_message_bytes);
  config.model_id = yaml_reader.GetScalar<std::string>(root(), prefix + "model_id", defaults.model_id);
  config.tokenizer_dir = yaml_reader.GetScalar<std::string>(root(), prefix + "tokenizer_dir", defaults.tokenizer_dir);
  config.tokenizer_skip_special_tokens = yaml_reader.GetScalar<bool>(root(), prefix + "tokenizer_skip_special_tokens",
                                                                     defaults.tokenizer_skip_special_tokens);
  config.output_threads = yaml_reader.GetScalar<uint32_t>(root(), prefix + "output_threads", defaults.output_threads);
  config.shutdown_grace_ms =
      yaml_reader.GetScalar<uint64_t>(root(), prefix + "shutdown_grace_ms", defaults.shutdown_grace_ms);
  // serving_server.py --grpc_port / --grpc_host export these. A port enables the
  // gRPC request plane on its own (serve gRPC next to the HTTP port in this
  // process); a host only overrides the bind address and never enables it.
  const char *port = std::getenv("KLLM_GRPC_ENDPOINT_PORT");
  const bool enabled_by_env = !config.enable && port != nullptr && port[0] != '\0';
  if (port != nullptr && port[0] != '\0') {
    char *end = nullptr;
    errno = 0;
    const uint64_t value = std::strtoull(port, &end, 10);
    if (end == port || *end != '\0' || errno == ERANGE || value > 65535) {
      return Status(RET_INVALID_ARGUMENT,
                    std::string("invalid KLLM_GRPC_ENDPOINT_PORT (--grpc_port): ") + port);
    }
    config.enable = true;
    config.port = static_cast<uint32_t>(value);
  }
  if (const char *host = std::getenv("KLLM_GRPC_ENDPOINT_HOST"); host != nullptr && host[0] != '\0') {
    config.host = host;
  }
  if (!config.enable) return Status();
  const auto invalid = [enabled_by_env](const std::string &message) {
    return Status(RET_INVALID_ARGUMENT, enabled_by_env ? message + " (enabled by KLLM_GRPC_ENDPOINT_PORT)" : message);
  };
  if (config.port > 65535) return invalid("setting.grpc_endpoint.port must be in [0, 65535]");
  if (config.max_open_requests == 0) {
    return invalid("setting.grpc_endpoint.max_open_requests must be positive");
  }
  if (config.max_message_bytes < 1024 || config.max_message_bytes > (1ULL << 31) - 1) {
    return invalid("setting.grpc_endpoint.max_message_bytes must be in [1024, 2^31)");
  }
  // Output threads only poll engine streams and hand responses to gRPC.
  constexpr uint32_t kMaxOutputThreads = 64;
  if (config.output_threads > kMaxOutputThreads) {
    return invalid("setting.grpc_endpoint.output_threads must be in [1, 64]");
  }
  config.output_threads = std::max<uint32_t>(1, config.output_threads);
  return Status();
}

namespace {

// 把 dsv4_attn_config.compress_ratios 按 override 后的 num_layer 重新对齐:
//   原数组布局: [main(0..N-1), mtp(N..N+M-1)], 其中 N = 原 num_hidden_layers,
//               M = num_nextn_predict_layers。
//   重排后布局: [main(0..n-1), mtp(N..N+M-1)], 其中 n = override 后的 num_layer。
// 这样, 重排后 compress_ratios[i] 对所有 global layer index i 都与运行时实际语义一致:
//   * 0 .. num_layer-1: 截断后的 main 层
//   * num_layer .. num_layer+num_nextn_predict_layers-1: 原始模型尾部的真实 MTP 项
// 仅在 json_model_override_args 实际改小了 num_layer (compress_ratios.size() > num_layer + M)
// 时才会触发重排; 其它情况 (数组长度已对齐, 或无 MTP) 保持原值不变。
// Applies the json_model_override_args override to the unified config's common fields.
#define APPLY_BASE_OVERRIDE_FIELD(json, cfg, field, T)                                              \
  if ((json).contains(#field)) {                                                                    \
    try {                                                                                           \
      (cfg).field = (json).at(#field).get<T>();                                                     \
    } catch (const std::exception &_e) {                                                            \
      KLLM_LOG_WARNING << "json_model_override_args: failed to override " #field ": " << _e.what(); \
    }                                                                                               \
  }

void ApplyJsonModelOverrideToBaseConfig(const nlohmann::json &override_json, BaseModelConfig &base_config) {
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, num_layer, uint32_t)
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, hidden_units, uint32_t)
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, head_num, size_t)
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, num_key_value_heads, size_t)
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, inter_size, uint32_t)
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, size_per_head, uint32_t)
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, vocab_size, uint32_t)
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, rotary_embedding, uint32_t)
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, max_position_embeddings, int)
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, rope_theta, float)
  APPLY_BASE_OVERRIDE_FIELD(override_json, base_config, layernorm_eps, float)
}

void RealignDsv4CompressRatiosAfterOverride(BaseModelConfig &base_config) {
  auto *dsv4_cfg = dynamic_cast<DeepSeekV4Config *>(&base_config);
  if (dsv4_cfg == nullptr) {
    return;
  }
  auto &compress_ratios = dsv4_cfg->dsv4_attn_config.compress_ratios;
  const size_t mtp_count = static_cast<size_t>(dsv4_cfg->num_nextn_predict_layers);
  const size_t target_size = static_cast<size_t>(dsv4_cfg->num_layer) + mtp_count;

  if (compress_ratios.size() == target_size) {
    return;
  }
  if (compress_ratios.size() < target_size) {
    KLLM_LOG_WARNING << fmt::format(
        "dsv4 compress_ratios size {} smaller than expected num_layer+num_nextn_predict_layers={} "
        "after json_model_override_args; skip realignment.",
        compress_ratios.size(), target_size);
    return;
  }
  if (mtp_count > compress_ratios.size()) {
    KLLM_LOG_WARNING << fmt::format(
        "dsv4 compress_ratios size {} smaller than num_nextn_predict_layers={}; skip realignment.",
        compress_ratios.size(), mtp_count);
    return;
  }

  std::vector<uint32_t> aligned_compress_ratios;
  aligned_compress_ratios.reserve(target_size);
  aligned_compress_ratios.insert(aligned_compress_ratios.end(), compress_ratios.begin(),
                                 compress_ratios.begin() + dsv4_cfg->num_layer);
  aligned_compress_ratios.insert(aligned_compress_ratios.end(), compress_ratios.end() - mtp_count,
                                 compress_ratios.end());
  compress_ratios = std::move(aligned_compress_ratios);
}

}  // namespace

// Derive max_training_seq_len from BaseModelConfig (matching the legacy ParseModelMaxLength logic):
// - xdrope rope: max_position_embeddings * scaling_alpha
// - yarn rope: original_max_position_embeddings * factor
// - other non-trivial rope (dynamic/mrope/etc.): max_position_embeddings * factor
// - su/longrope/llama3 / no rope_scaling: max_position_embeddings
size_t DeriveMaxTrainingSeqLen(const BaseModelConfig &cfg) {
  size_t max_training_seq_len = cfg.max_position_embeddings;
  const auto &rope = cfg.rope_scaling_factor_config;
  if (rope.type == "xdrope") {
    max_training_seq_len = static_cast<size_t>(cfg.max_position_embeddings * rope.scaling_alpha);
  } else if (!rope.type.empty() && rope.type != "default" && rope.type != "su" && rope.type != "longrope" &&
             rope.type != "llama3") {
    if (rope.type == "yarn") {
      max_training_seq_len = static_cast<size_t>(rope.original_max_position_embeddings);
    }
    max_training_seq_len = static_cast<size_t>(max_training_seq_len * rope.factor);
  }
  return max_training_seq_len;
}

// Detect embedding model and populate is_embedding_model / pooling_type / normalize_embedding
// from 1_Pooling/config.json and modules.json under the model dir.
void DetectEmbeddingConfig(BaseModelConfig &cfg, bool yaml_is_embedding, const std::string &abs_model_dir) {
  cfg.is_embedding_model = yaml_is_embedding;
  const std::string pooling_config_path = abs_model_dir + "/1_Pooling/config.json";
  if (!cfg.is_embedding_model && std::filesystem::exists(pooling_config_path)) {
    cfg.is_embedding_model = true;
    KLLM_LOG_INFO << "Detected embedding model (found 1_Pooling/config.json)";
  }
  if (cfg.is_embedding_model) {
    nlohmann::json pooling_json = ReadJsonFromFile(pooling_config_path);
    if (!pooling_json.empty()) {
      if (pooling_json.value("pooling_mode_lasttoken", false)) {
        cfg.pooling_type = PoolingType::LAST;
      } else if (pooling_json.value("pooling_mode_cls_token", false)) {
        cfg.pooling_type = PoolingType::CLS;
      } else if (pooling_json.value("pooling_mode_mean_tokens", false)) {
        cfg.pooling_type = PoolingType::MEAN;
      } else {
        cfg.pooling_type = PoolingType::LAST;
      }
    }
    nlohmann::json modules_json = ReadJsonFromFile(abs_model_dir + "/modules.json");
    if (!modules_json.empty() && modules_json.is_array()) {
      bool found_normalize = false;
      for (const auto &module : modules_json) {
        if (module.value("type", "") == "sentence_transformers.models.Normalize") {
          found_normalize = true;
          break;
        }
      }
      cfg.normalize_embedding = found_normalize;
    }
  }
}

size_t GetDecodeTokenNumThreshold() {
  static size_t decode_token_num_threshold = 0;
  if (decode_token_num_threshold == 0) {
    const auto env = Singleton<Environment>::GetInstance();
    RuntimeConfig runtime_config;
    const bool runtime_config_ok = env->GetRuntimeConfig(runtime_config).OK();
    // NOTE: must be derived only after runtime_config has been populated.
    const size_t speculative_step_num = !runtime_config_ok ? 0
                                        : runtime_config.dflash_config != nullptr
                                            ? runtime_config.dflash_config->DraftTokenNum()
                                            : runtime_config.mtp_step_num + runtime_config.eagle3_step_num;
    std::string speculative_mode = "disabled";
    if (!runtime_config_ok) {
      speculative_mode = "config-unavailable";
    } else if (runtime_config.dflash_config != nullptr) {
      speculative_mode = "dflash2";
    } else if (runtime_config.mtp_step_num > 0) {
      speculative_mode = "mtp";
    } else if (runtime_config.eagle3_step_num > 0) {
      speculative_mode = "eagle3";
    } else if (runtime_config.enable_speculative_decoding && !runtime_config.speculative_method.empty()) {
      speculative_mode = runtime_config.speculative_method;
    }
    KLLM_LOG_INFO << fmt::format("Effective speculative decoding: mode={}, draft_token_num={}", speculative_mode,
                                 speculative_step_num);

    if (runtime_config_ok && speculative_step_num > 0 &&
        runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv) {
      const auto base_cfg = env->GetBaseModelConfig();
      // MTP and EAGLE3 are mutually exclusive; the sum is the active draft step count.
      // For models with MTP/EAGLE3 enabled and blocked multi-token forwarding KV (e.g., DeepSeek V3, GLM4-MoE),
      // the threshold is set to draft_token_num + 1, corresponding to the number of tokens during the
      // validation phase. This allows multi-token decode to use the kPage path instead of falling
      // back to the kFlash prefill path.
      // PTP in steady state needs 2*ptp_step_num (verify + placeholder) + 1 (generated) tokens.
      decode_token_num_threshold = speculative_step_num + 2 * (base_cfg ? base_cfg->ptp_step_num : 0) + 1;
    } else {
      // Set to one by default
      decode_token_num_threshold = 1;
    }
  }
  return decode_token_num_threshold;
}

Environment::Environment() {}
Environment::~Environment() = default;

void Environment::InitializeAttentionBackend() {
#ifdef ENABLE_CUDA
  // Initialize attention backend manager using singleton pattern.
  auto attention_manager = AttentionBackendManager::GetInstance();
  if (attention_manager->Initialize()) {
    KLLM_LOG_INFO << "Attention backend initialized.";
  } else {
    KLLM_LOG_ERROR << "Failed to initialize attention backend.";
  }
#elif defined(ENABLE_DCU)
  // The DCU backend uses the DAS flash-attention wrapper.
  auto *hygon_backend = HygonFlashAttentionBackend::GetInstance();
  if (!hygon_backend->Initialize()) {
    KLLM_THROW(
        "DCU attention backend (DAS FlashAttention) required but not loadable. "
        "Install the DCU flash-attention package or select an explicit fallback backend.");
  }
#else
  KLLM_LOG_INFO << "Attention backend skipped (non-CUDA platform, using native layer implementation).";
#endif
}

void Environment::Reset() {
  model_config_initialized_ = false;
  base_model_config_.reset();
  yaml_gptq_backend_ = "";
  yaml_weight_quant_method_ = "";
  is_version_report_ = true;
  profiler_config_ = {};
  grpc_endpoint_config_ = {};
  schedule_config_parser_.Reset();
}

Status Environment::ParseConfig(const std::string &config_file, const std::string &model_dir_override,
                                const std::string &model_config_filename, const std::string &json_model_override_args) {
  Reset();
  YamlReader yaml_reader;
  const Status status = yaml_reader.LoadFile(config_file);
  if (!status.OK()) {
    KLLM_LOG_ERROR << "Load yaml config error." << status.GetMessage();
    return status;
  }

  // Read profiler config.
  profiler_config_.metrics_export_url =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.profiler.metrics_export_url", "");
  profiler_config_.export_interval_millis =
      yaml_reader.GetScalar<uint64_t>(yaml_reader.GetRootNode(), "setting.profiler.export_interval_millis", 60000);
  profiler_config_.export_timeout_millis =
      yaml_reader.GetScalar<uint64_t>(yaml_reader.GetRootNode(), "setting.profiler.export_timeout_millis", 1000);

  auto attributes = yaml_reader.GetMap(yaml_reader.GetRootNode(), "setting.profiler.attributes");
  for (auto it = attributes.begin(); it != attributes.end(); ++it) {
    const std::string &key = it->first.as<std::string>();
    const std::string &value = it->second.as<std::string>();
    profiler_config_.resource_attributes[key] = value;
  }

  // Read the gRPC request plane config.
  STATUS_CHECK_RETURN(ParseGrpcEndpointConfig(yaml_reader, grpc_endpoint_config_));
  cache_event_config_.directory =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.cache_events.directory", "");
  cache_event_config_.request_host =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.cache_events.request_host", "");
  cache_event_config_.ready_timeout_ms =
      yaml_reader.GetScalar<uint32_t>(yaml_reader.GetRootNode(), "setting.cache_events.ready_timeout_ms", 30000);
  if (const char *dir = std::getenv("KLLM_CACHE_EVENT_DIR")) cache_event_config_.directory = dir;
  if (const char *host = std::getenv("KLLM_CACHE_EVENT_REQUEST_HOST")) cache_event_config_.request_host = host;
  if (!cache_event_config_.directory.empty() && cache_event_config_.ready_timeout_ms == 0) {
    return Status(RET_INVALID_ARGUMENT, "setting.cache_events.ready_timeout_ms must be positive");
  }

  // Read log config.
  LogConfig log_config;
  log_config.log_dir = yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.log.log_dir", "log/");
  // 支持人类可读格式，如 "512mb", "1gb"，也支持纯数字（字节）
  std::string max_file_size_str =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.log.max_file_size", "512mb");
  log_config.max_file_size = ParseFileSize(max_file_size_str);
  log_config.max_backup_count =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.log.max_backup_count", 2);
  SetLogConfig(log_config);

  // quantization_config in yaml takes effect when quantization_config in
  // config.json is null.
  yaml_weight_quant_method_ = yaml_reader.GetScalar<std::string>(
      yaml_reader.GetRootNode(), "setting.quantization_config.weight.quant_method", "auto");

  yaml_gptq_backend_ = yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(),
                                                          "setting.quantization_config.gptq_backend", "cutlass");

  // Read base model.
  std::string base_model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  std::string tokenizer_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.tokenizer_dir", "");
  if (tokenizer_dir.empty()) {
    tokenizer_dir = base_model_dir;
  }
  if (!model_dir_override.empty()) {
    base_model_dir = model_dir_override;
    tokenizer_dir = model_dir_override;
  }

  STATUS_CHECK_RETURN(ParseModelAndScheduleConfig(yaml_reader, base_model_dir, tokenizer_dir, model_config_filename,
                                                  json_model_override_args));

  return Status();
}

void Environment::SetReservedDeviceRatio(float reserved_device_memory_ratio) {
  schedule_config_parser_.SetReservedDeviceRatio(reserved_device_memory_ratio);
}

Status Environment::UpdateModelConfig() {
  KLLM_CHECK_WITH_INFO(model_config_initialized_, "model_config not initialized.");
  return schedule_config_parser_.UpdateModelConfig(*base_model_config_);
}

Status Environment::ParseModelAndScheduleConfig(YamlReader &yaml_reader, const std::string &model_dir,
                                                const std::string &tokenizer_dir,
                                                const std::string &model_config_filename,
                                                const std::string &json_model_override_args) {
  KLLM_CHECK_WITH_INFO(!model_config_initialized_, "model_config_initialized_ initialized.");

  // Create the unified BaseModelConfig subclass (the sole config source).
  {
    // Read parallelism config directly from yaml (ParseScheduleConfig runs after this block).
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size =
        yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.tensor_para_size", 0);
    parallel_basic_config.attn_data_parallel_size =
        yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.attn_data_para_size", 1);
    parallel_basic_config.expert_world_size =
        yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.expert_world_size", 1);
    parallel_basic_config.expert_parallel_size =
        yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.expert_para_size", 1);
    parallel_basic_config.attn_cp_size =
        yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.context_parallel.attn_cp_size", 1);
    parallel_basic_config.deployment_mode =
        yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.context_parallel.deployment_mode", 0);
    parallel_basic_config.decode_grouping =
        yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.context_parallel.decode_grouping", 0);
    if (parallel_basic_config.tensor_parallel_size == 0) {
      int device_size = -1;
      GetDeviceCount(&device_size);
      parallel_basic_config.tensor_parallel_size = static_cast<size_t>(device_size);
    }

    // Initialize ExpertParallelConfig before the new config parser runs, since
    // DeepSeekV4ConfigParser reads it (GetExpertParallelConfig) to shard MoE weights.
    ExpertParallelConfig expert_parallel_config;
    expert_parallel_config.expert_world_size = parallel_basic_config.expert_world_size;
    expert_parallel_config.expert_para_size = parallel_basic_config.expert_parallel_size;
    // Model parsers snapshot this config for expert weight sharding. Populate
    // the node rank now; service/executor initialization happens after parsing.
    const char *expert_node_rank = std::getenv("EXPERT_NODE_RANK");
    expert_parallel_config.expert_node_rank = expert_node_rank ? std::stoi(expert_node_rank) : 0;
    SetExpertParallelConfig(expert_parallel_config);

    ModelConfigParser base_config_parser;
    Status base_status = base_config_parser.ParseModelConfig(model_dir, parallel_basic_config, base_model_config_);
    if (base_status.OK() && base_model_config_) {
      base_model_config_->max_training_seq_len = DeriveMaxTrainingSeqLen(*base_model_config_);
      // PTP fields are read directly from config.json.
      nlohmann::json model_json =
          ReadJsonFromFile(std::filesystem::absolute(model_dir).u8string() + "/" + model_config_filename);
      if (!model_json.empty()) {
        base_model_config_->ptp_token_id = model_json.value("reg_token_id", 0);
        base_model_config_->ptp_step_num = model_json.value("num_register_token", 0);
      }
      // Path fields come directly from the function arguments.
      base_model_config_->path = std::filesystem::absolute(model_dir).u8string();
      base_model_config_->tokenizer_path = std::filesystem::absolute(tokenizer_dir).u8string();

      // Embedding detection (is_embedding_model / pooling_type / normalize_embedding).
      const bool yaml_is_embedding =
          yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "model_spec.base_model.is_embedding_model", false);
      DetectEmbeddingConfig(*base_model_config_, yaml_is_embedding, std::filesystem::absolute(model_dir).u8string());

      // Apply json_model_override_args directly to BaseModelConfig.
      if (!json_model_override_args.empty()) {
        try {
          nlohmann::json override_json = nlohmann::json::parse(json_model_override_args);
          ApplyJsonModelOverrideToBaseConfig(override_json, *base_model_config_);
          RealignDsv4CompressRatiosAfterOverride(*base_model_config_);
        } catch (const std::exception &e) {
          KLLM_LOG_WARNING << "json_model_override_args: failed to parse JSON, skipping override: " << e.what();
        }
      }
      // KV scales are initialized directly on BaseModelConfig (the new parser does
      // not populate them, and they are required by layer creation).
      base_model_config_->k_scales =
          std::vector<float>(base_model_config_->num_layer + base_model_config_->num_nextn_predict_layers, 1.0f);
      base_model_config_->v_scales =
          std::vector<float>(base_model_config_->num_layer + base_model_config_->num_nextn_predict_layers, 1.0f);
    } else {
      KLLM_LOG_WARNING << "Failed to create BaseModelConfig: " << base_status.GetMessage();
    }
  }

  KLLM_CHECK_WITH_INFO(base_model_config_ != nullptr, "Failed to create BaseModelConfig.");

  schedule_config_parser_.ParseScheduleConfig(yaml_reader, *base_model_config_);
  schedule_config_parser_.UpdateModelConfig(*base_model_config_);
  schedule_config_parser_.UpdateMembers(model_dir, *base_model_config_);

  model_config_initialized_ = true;

  KLLM_LOG_INFO << fmt::format(
      "Load model {} from config file: {} success. num_layer={}, "
      "hidden_units={}, head_num={}, vocab_size={}",
      base_model_config_->type, base_model_config_->path, base_model_config_->num_layer,
      base_model_config_->hidden_units, base_model_config_->head_num, base_model_config_->vocab_size);
  return Status();
}

void Environment::SetBaseModelConfig(std::shared_ptr<BaseModelConfig> base_model_config) {
  base_model_config_ = std::move(base_model_config);
}

Status Environment::InitializeBlockManagerConfig(std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  return schedule_config_parser_.InitializeBlockManagerConfig(*base_model_config_, block_cache_layout);
}

size_t Environment::GetVocabSize() const { return base_model_config_->vocab_size; }

Status Environment::GetBatchSchedulerConfig(BatchSchedulerConfig &batch_scheduler_config) {
  return schedule_config_parser_.GetBatchSchedulerConfig(batch_scheduler_config);
}

Status Environment::GetCacheManagerConfig(CacheManagerConfig &cache_manager_config) {
  return schedule_config_parser_.GetCacheManagerConfig(cache_manager_config);
}

Status Environment::GetBlockManagerConfig(BlockManagerConfig &block_manager_config) {
  return schedule_config_parser_.GetBlockManagerConfig(block_manager_config);
}

Status Environment::GetRuntimeConfig(RuntimeConfig &runtime_config) {
  return schedule_config_parser_.GetRuntimeConfig(runtime_config);
}

void Environment::SetBlockManagerConfig(const BlockManagerConfig &block_manager_config) {
  schedule_config_parser_.SetBlockManagerConfig(block_manager_config);
}

Status Environment::CalculateBlockNumber(size_t device_free, size_t device_total) {
  return schedule_config_parser_.CalculateBlockNumber(device_free, device_total);
}

Status Environment::ResetPipelineBlockNumber() { return schedule_config_parser_.ResetPipelineBlockNumber(); }

size_t Environment::GetTotalDeviceBlockNum() { return schedule_config_parser_.GetTotalDeviceBlockNum(); }

size_t Environment::GetTotalHostBlockNum() { return schedule_config_parser_.GetTotalHostBlockNum(); }

std::vector<int> Environment::GetDataParaGroupDevices(int dp_id) {
  return schedule_config_parser_.GetDataParaGroupDevices(dp_id);
}

Status Environment::GetProfilerConfig(ProfilerConfig &profiler_config) {
  profiler_config = profiler_config_;
  return Status();
}

size_t Environment::GetTransferLayerChunkSize() { return schedule_config_parser_.GetTransferLayerChunkSize(); }

}  // namespace ksana_llm
