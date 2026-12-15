/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "configure/yaml_reader.h"
#include "connector/config.h"
#include "device/device_types.h"
#include "global_cache_connector/global_cache_connector_types.h"
#include "models/base/base_model_config.h"
#include "utils/logger.h"
#include "utils/search_path.h"
#include "utils/status.h"

namespace ksana_llm {

constexpr size_t kStepGenerateTokenNum = 1;  // The number of tokens that the model generated at each step

// Threshold for determining decode vs prefill requests
// `input_ids_len <= decode_token_num_threshold` will regard as decode (use page attention), default is 1
size_t GetDecodeTokenNumThreshold();

// Derive max_training_seq_len from BaseModelConfig (matching the legacy ParseModelMaxLength logic).
// Exposed for unit testing; used by Environment::ParseModelAndScheduleConfig.
size_t DeriveMaxTrainingSeqLen(const BaseModelConfig &cfg);

// Detect embedding model and populate is_embedding_model / pooling_type / normalize_embedding
// from 1_Pooling/config.json and modules.json under abs_model_dir.
// Exposed for unit testing; used by Environment::ParseModelAndScheduleConfig.
void DetectEmbeddingConfig(BaseModelConfig &cfg, bool yaml_is_embedding, const std::string &abs_model_dir);

// Vocabulary information for structured output generation
struct VocabInfo {
  std::vector<std::string> vocab;
  int vocab_size = 0;               // Vocabulary size (int is sufficient: max ~2B >> actual ~500K)
  std::vector<int> stop_token_ids;  // EOS token IDs from tokenizer
  bool initialized = false;

  // Tokenizer type information (to avoid Python API calls in Executor process)
  int vocab_type = 0;  // 0: RAW, 1: BYTE_FALLBACK, 2: BYTE_LEVEL
  bool add_prefix_space = false;

  // Reasoning configuration: canonical token sequence that ends thinking.
  // An empty sequence disables the reasoning wrapper.
  std::vector<int> think_end_token_ids;
};

// The endpoint type.
enum class EndpointType { LOCAL, RPC };

// The config of the KsanaLLM gRPC request plane (ksana.engine.KsanaEngine), served by the optional
// libgrpc_endpoint.so plugin next to the Python HTTP service (independent of endpoint_type).
// yaml: setting.grpc_endpoint.{enable, host, port, max_open_requests, max_message_bytes, ...}
struct GrpcEndpointConfig {
  bool enable = false;
  std::string host = "127.0.0.1";
  // 0 binds an ephemeral port; the bound port is published in request_plane.grpc_port.
  uint32_t port = 0;
  uint32_t max_open_requests = 288;
  uint64_t max_message_bytes = 32ULL << 20;
  // Optional served model id advertised in GetServerInfo; empty means the model directory name.
  std::string model_id;
  // Tokenizer contract: tokenizer_dir defaults to the engine tokenizer path.
  std::string tokenizer_dir;
  bool tokenizer_skip_special_tokens = true;
  // Threads converting engine output into gRPC messages (event driven, never blocked on the engine).
  uint32_t output_threads = 2;
  // Grace period for in-flight streams when the endpoint stops.
  uint64_t shutdown_grace_ms = 5000;
  // HTTP (OpenAI) port of the same process, advertised in request_plane.http_port so the
  // Router can send sampled RequestCheck shadows; filled by InferenceService, not yaml.
  uint32_t http_port = 0;
};

// The config of endpoint.
// Parses setting.grpc_endpoint plus the KLLM_GRPC_ENDPOINT_PORT / _HOST overrides
// that serving_server.py --grpc_port / --grpc_host export.
Status ParseGrpcEndpointConfig(YamlReader &yaml_reader, GrpcEndpointConfig &config);

struct CacheEventConfig {
  std::string directory;
  std::string request_host;
  uint32_t ready_timeout_ms = 30000;
};

struct EndpointConfig {
  // The endpoint service type.
  EndpointType type = EndpointType::LOCAL;

  // If the endpoint type is RPC, load the corresponding
  // shared library based on the rpc plugin name.
  std::string rpc_plugin_name;

  // The endpoint service host address.
  std::string host = "0.0.0.0";

  // The endpoint service port.
  uint32_t port = 8080;

  // Whether to enable the endpoint access log.
  bool access_log = true;

  // The gRPC request plane, filled from setting.grpc_endpoint for the gRPC plugin only.
  GrpcEndpointConfig grpc_endpoint;
};

// The config of profiler.
struct ProfilerConfig {
  std::string metrics_export_url;
  uint64_t export_interval_millis = 60000;
  uint64_t export_timeout_millis = 1000;

  // Opentelemetry Resource attributes (from YAML config).
  std::unordered_map<std::string, std::string> resource_attributes;

  // Process identity (set by caller, not from YAML).
  std::string process_role;  // "engine" or "executor"
  int executor_id = -1;
};

class Environment {
 public:
  Environment();
  ~Environment();  // Defined in .cpp.

  void InitializeAttentionBackend();

  // Parse environment from YAML config file.
  // model_dir_override is used to override model_dir and tokenizer_dir in config_file.
  // json_model_override_args: optional JSON string to override config fields after parsing.
  Status ParseConfig(const std::string &config_file, const std::string &model_dir_override = "",
                     const std::string &model_config_filename = "config.json",
                     const std::string &json_model_override_args = "");

  // Get the new unified model config (BaseModelConfig subclass).
  // Returns nullptr if base_model_config_ hasn't been initialized yet.
  const std::shared_ptr<BaseModelConfig> &GetBaseModelConfig() const { return base_model_config_; }

  // Set the new unified model config (BaseModelConfig subclass).
  // Used by tests to inject a custom config.
  void SetBaseModelConfig(std::shared_ptr<BaseModelConfig> base_model_config);

  // Get the config of batch manager.
  Status GetBatchSchedulerConfig(BatchSchedulerConfig &batch_manager_config);

  // Get the config of cached manager.
  Status GetCacheManagerConfig(CacheManagerConfig &cache_manager_config);

  Status GetRuntimeConfig(RuntimeConfig &runtime_config);

  size_t GetTransferLayerChunkSize();

  // Get the config of block manager.
  Status GetBlockManagerConfig(BlockManagerConfig &block_manager_config);

  Status CalculateBlockNumber(size_t device_free, size_t deivce_total);
  Status ResetPipelineBlockNumber();
  size_t GetTotalDeviceBlockNum();
  size_t GetTotalHostBlockNum();
  std::vector<int> GetDataParaGroupDevices(int dp_id);

  // Get the config of profiler.
  Status GetProfilerConfig(ProfilerConfig &profiler_config);

  // Get the config of the gRPC request plane.
  const GrpcEndpointConfig &GetGrpcEndpointConfig() const { return grpc_endpoint_config_; }
  const CacheEventConfig &GetCacheEventConfig() const { return cache_event_config_; }

  const std::string &GetYamlGptqBackend() const { return yaml_gptq_backend_; }

  const std::string &GetYamlWeightQuantMethod() const { return yaml_weight_quant_method_; }

  bool IsReportVersion() { return is_version_report_; }

  size_t GetMaxBatchSize() const { return schedule_config_parser_.GetMaxBatchSize(); }

  Status GetPipelineConfig(PipelineConfig &pipeline_config) const {
    return schedule_config_parser_.GetPipelineConfig(pipeline_config);
  }

  Status GetExpertParallelConfig(ExpertParallelConfig &expert_parallel_config) const {
    return schedule_config_parser_.GetExpertParallelConfig(expert_parallel_config);
  }

  Status GetConnectorConfigs(ConnectorConfig &connector_config) const {
    return schedule_config_parser_.GetConnectorConfigs(connector_config);
  }

  // Calculate block size via model configs.
  Status InitializeBlockManagerConfig(std::shared_ptr<BaseModelCacheLayout> block_cache_layout);

  // Init Expert-Parallel Config from env.
  void InitializeExpertParallelConfig() { schedule_config_parser_.InitializeExpertParallelConfig(); }

 public:  // Used for test.
  // Update model config after batch scheduler config is updated.
  Status UpdateModelConfig();

  void SetBatchSchedulerConfig(BatchSchedulerConfig &batch_manager_config) {
    schedule_config_parser_.SetBatchSchedulerConfig(batch_manager_config);
  }
  void SetCacheManagerConfig(CacheManagerConfig &cache_manager_config) {
    schedule_config_parser_.SetCacheManagerConfig(cache_manager_config);
  }

  void SetTensorParallelSize(size_t tensor_parallel_size) {
    schedule_config_parser_.SetTensorParallelSize(tensor_parallel_size);
  }

  void SetRuntimeConfig(const RuntimeConfig &runtime_config) {
    schedule_config_parser_.SetRuntimeConfig(runtime_config);
  }

  void SetExpertParallelConfig(const ExpertParallelConfig &expert_parallel_config) {
    return schedule_config_parser_.SetExpertParallelConfig(expert_parallel_config);
  }

  void GetAttnBackendConfig(AttnBackendConfig &attn_backend_config) {
    schedule_config_parser_.GetAttnBackendConfig(attn_backend_config);
  }
  void SetAttnBackendConfig(const AttnBackendConfig &attn_backend_config) {
    schedule_config_parser_.SetAttnBackendConfig(attn_backend_config);
  }

  void SetConnectorConfigs(const ConnectorConfig &connector_config) {
    schedule_config_parser_.SetConnectorConfigs(connector_config);
  }

  Status GetGlobalCacheConnectorConfig(GlobalCacheConnectorConfig &config) const {
    return schedule_config_parser_.GetGlobalCacheConnectorConfig(config);
  }

  void SetGlobalCacheConnectorConfig(const GlobalCacheConnectorConfig &config) {
    schedule_config_parser_.SetGlobalCacheConnectorConfig(config);
  }

  int GetLongTaskThreadNum() const { return schedule_config_parser_.GetLongTaskThreadNum(); }

  // IPC 写通道等待超时（ms，setting.ipc.write_timeout_ms），<= 0 表示无限等待。
  int64_t GetIpcWriteTimeoutMs() const { return schedule_config_parser_.GetIpcWriteTimeoutMs(); }

  // pd_v2 runtime config (process-internal). Returns RET_CONFIG_NOT_FOUND
  // unless setting.connector.backend == "v2". See
  // csrc/pd_v2/configure/pd_v2_runtime_config.h.
  Status GetPdV2RuntimeConfig(PdV2RuntimeConfig &config) const {
    return schedule_config_parser_.GetPdV2RuntimeConfig(config);
  }

  void SetPdV2RuntimeConfig(const PdV2RuntimeConfig &config) { schedule_config_parser_.SetPdV2RuntimeConfig(config); }

  // Modify reserved_device_memory_ratio
  void SetReservedDeviceRatio(float reserved_device_memory_ratio);

  // Set and get multiple node pipeline config.
  void SetPipelineConfig(const PipelineConfig &pipeline_config) {
    return schedule_config_parser_.SetPipelineConfig(pipeline_config);
  }

  void SetAttnDataParallelSize(size_t attn_data_parallel_size) {
    schedule_config_parser_.SetAttnDataParallelSize(attn_data_parallel_size);
  }

  void SetExpertParallelSize(size_t expert_parallel_size) {
    schedule_config_parser_.SetExpertParallelSize(expert_parallel_size);
  }

  void SetBlockManagerConfig(const BlockManagerConfig &block_manager_config);

  // Get and set vocab info for structured output
  Status GetVocabInfo(VocabInfo &vocab_info) const {
    if (!vocab_info_.initialized) {
      return Status(RET_RUNTIME_FAILED, "Vocab info not initialized");
    }
    vocab_info = vocab_info_;
    return Status();
  }

  // Get vocab info by const reference (no copy, for read-only access)
  const VocabInfo &GetVocabInfoRef() const { return vocab_info_; }

  void SetVocabInfo(const VocabInfo &vocab_info) { vocab_info_ = vocab_info; }

  void SetThinkEndTokenIds(const std::vector<int>& think_end_token_ids) {
    vocab_info_.think_end_token_ids = think_end_token_ids;
  }

  const std::vector<int>& GetThinkEndTokenIds() const { return vocab_info_.think_end_token_ids; }

  // Get vocab size from model config
  size_t GetVocabSize() const;

 private:
  void Reset();

  // Parse model config from model dir.
  Status ParseModelAndScheduleConfig(YamlReader &yaml_reader, const std::string &model_dir,
                                     const std::string &tokenizer_dir, const std::string &model_config_filename,
                                     const std::string &json_model_override_args);

 private:
  bool model_config_initialized_;
  // Unified model config (BaseModelConfig subclass), created during ParseConfig.
  // Each model's ConfigParser creates the appropriate subclass.
  std::shared_ptr<BaseModelConfig> base_model_config_;

  // The backend of gptq/awq quantization.
  std::string yaml_gptq_backend_;

  // The config of quantization.
  std::string yaml_weight_quant_method_;

  // The config of profiler.
  ProfilerConfig profiler_config_;

  // The gRPC request plane config.
  GrpcEndpointConfig grpc_endpoint_config_;
  CacheEventConfig cache_event_config_;

  bool is_version_report_ = true;

  ScheduleConfigParser schedule_config_parser_;

  // Vocab information for structured output (shared between Engine and Executor)
  VocabInfo vocab_info_;
};

}  // namespace ksana_llm
