/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/schedule_config_parser.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cache_manager/cache_layout/mamba_cache_layout.h"
#include "configure/fp4_moe_backend.h"
#include "configure/global_context.h"
#include "configure/moe_parallel_utils.h"
#include "configure/yaml_reader.h"
#include "device/device_utils.h"
#include "gtest/gtest.h"
#include "loguru.hpp"
#include "models/base/model_input.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#ifdef ENABLE_CUDA
#  include "device/nvidia/cuda_utils.h"
#endif
#include "models/kimi_linear/kimi_linear_config.h"

namespace ksana_llm {

namespace {
class MaxLogVerbosityEnv : public ::testing::Environment {
 public:
  void SetUp() override { loguru::g_stderr_verbosity = loguru::Verbosity_MAX; }
};
static auto *unused_log_env = ::testing::AddGlobalTestEnvironment(new MaxLogVerbosityEnv());

// Restores getenv(name) when the test finishes so later cases are not polluted.
class EnvGuard {
 public:
  explicit EnvGuard(const char *name) : name_(name) {
    const char *v = std::getenv(name);
    if (v != nullptr) {
      old_ = v;
      had_ = true;
    }
  }
  ~EnvGuard() {
    if (had_) {
      setenv(name_.c_str(), old_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::string old_;
  bool had_ = false;
};
}  // namespace

#ifdef ENABLE_KUNLUN
namespace {
class SparseKvFallbackLogCapture {
 public:
  SparseKvFallbackLogCapture() { loguru::add_callback("sparse-kv-fallback-test", OnLog, this, loguru::Verbosity_INFO); }
  ~SparseKvFallbackLogCapture() { loguru::remove_callback("sparse-kv-fallback-test"); }

  std::vector<std::pair<loguru::Verbosity, std::string>> messages;

 private:
  static void OnLog(void *data, const loguru::Message &message) {
    const std::string text = message.message;
    if (text.find("[Kunlun] kv_cache.dtype fallback:") != std::string::npos) {
      static_cast<SparseKvFallbackLogCapture *>(data)->messages.emplace_back(message.verbosity, text);
    }
  }
};
}  // namespace
#endif

class ScheduleConfigParserTest : public ::testing::Test {
 protected:
  void SetUp() override { parser_ = std::make_shared<ScheduleConfigParser>(); }

  void TearDown() override {
    parser_->Reset();
    // Clean up temporary files
    CleanupTempFiles();
  }

  std::string CreateConnectorYamlConfig(const std::string &group_role = "none", const std::string &router_addr = "",
                                        const std::string &communication_type = "",
                                        const std::string &inference_addr = "",
                                        const std::string &coordinator_addr = "",
                                        const std::string &cluster_name = "") {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) return "";

    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "  connector:\n";
    file << "    group_role: " << group_role << "\n";
    if (!router_addr.empty()) {
      file << "    router_addr: \"" << router_addr << "\"\n";
    }
    if (!communication_type.empty()) {
      file << "    communication_type: " << communication_type << "\n";
    }
    if (!inference_addr.empty()) {
      file << "    inference_addr: \"" << inference_addr << "\"\n";
    }
    if (!coordinator_addr.empty()) {
      file << "    coordinator_addr: \"" << coordinator_addr << "\"\n";
    }
    if (!cluster_name.empty()) {
      file << "    cluster_name: " << cluster_name << "\n";
    }
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";
    file.close();
    return temp_file_path.string();
  }

  // Helper function to create a temporary YAML configuration file with an
  // optional swa_block_num_ratio under setting.cache_manager.
  // 负比例默认省略；write_negative_swa_ratio 用于验证显式 -1 及其它负值。
  std::string CreateTempYamlConfigWithSwa(float swa_block_num_ratio = -1.0f,
                                          bool enable_non_contiguous_swa_mode = false,
                                          bool has_enable_non_contiguous_swa_mode = false,
                                          float mamba_block_num_ratio = -1.0f, int kunlun_dummy_block_num = -1,
                                          bool write_negative_swa_ratio = false) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }

    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    if (swa_block_num_ratio >= 0.0f || write_negative_swa_ratio || has_enable_non_contiguous_swa_mode ||
        mamba_block_num_ratio >= 0.0f || kunlun_dummy_block_num >= 0) {
      file << "  cache_manager:\n";
      if (swa_block_num_ratio >= 0.0f || write_negative_swa_ratio) {
        file << "    swa_block_num_ratio: " << swa_block_num_ratio << "\n";
      }
      if (has_enable_non_contiguous_swa_mode) {
        file << "    enable_non_contiguous_swa_mode: " << (enable_non_contiguous_swa_mode ? "true" : "false") << "\n";
      }
      if (mamba_block_num_ratio >= 0.0f) {
        file << "    mamba_block_num_ratio: " << mamba_block_num_ratio << "\n";
      }
      if (kunlun_dummy_block_num >= 0) {
        file << "    kunlun_dummy_block_num: " << kunlun_dummy_block_num << "\n";
      }
    }
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";

    file.close();
    return temp_file_path.string();
  }

  // Helper function to create a temporary YAML configuration file
  std::string CreateTempYamlConfig(bool enable_prefix_caching = false, size_t split_fuse_token_num = 0,
                                   bool use_flashinfer_for_decode = false, size_t max_chunked_kv_tokens = 0,
                                   size_t max_step_tokens = 4096, bool enable_blocked_multi_token_forwarding_kv = false,
                                   bool enable_swa_encoder_replay = false,
                                   bool enable_non_contiguous_swa_mode = false) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    // Create model directory
    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());

    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }

    // Write YAML configuration
    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "    pipeline_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_waiting_queue_len: 100\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: " << max_step_tokens << "\n";
    file << "    max_batch_size: 32\n";
    file << "    enable_auto_prefix_cache: " << (enable_prefix_caching ? "true" : "false") << "\n";
    if (enable_swa_encoder_replay) {
      file << "    enable_swa_encoder_replay: true\n";
    }
    file << "    split_fuse_token_num: " << split_fuse_token_num << "\n";
    if (max_chunked_kv_tokens > 0) {
      file << "    max_chunked_kv_tokens: " << max_chunked_kv_tokens << "\n";
    }
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "  attn_backend:\n";
    file << "    use_flashinfer_for_decode: " << (use_flashinfer_for_decode ? "true" : "false") << "\n";
    file << "    enable_blocked_multi_token_forwarding_kv: "
         << (enable_blocked_multi_token_forwarding_kv ? "true" : "false") << "\n";
    if (enable_non_contiguous_swa_mode) {
      file << "  cache_manager:\n";
      file << "    enable_non_contiguous_swa_mode: true\n";
    }
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";

    file.close();
    return temp_file_path.string();
  }

  // 生成含 enable_intra_batch_prefix_cache 及 flexible cache 开关的临时 YAML，供 BatchShared 冲突拦截
  // 单测使用。split_fuse / auto prefix cache 参数保留（当前不在配置期拦截，仅写入 YAML 验证不被误改）。
  std::string CreateBatchSharedYamlConfig(bool enable_batch_shared, size_t min_flexible_cache_num,
                                          size_t split_fuse_token_num, bool enable_prefix_caching) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }

    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "    enable_intra_batch_prefix_cache: " << (enable_batch_shared ? "true" : "false") << "\n";
    file << "    min_flexible_cache_num: " << min_flexible_cache_num << "\n";
    file << "    split_fuse_token_num: " << split_fuse_token_num << "\n";
    file << "    enable_auto_prefix_cache: " << (enable_prefix_caching ? "true" : "false") << "\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";

    file.close();
    return temp_file_path.string();
  }

  // 生成可指定并行度（tp/dp/cp）的临时 YAML，供 CP 配置校验单测使用。
  // 只写入触发 ParseRuntimeConfig 所需的最小字段，避免其它校验掩盖 CP 校验结果。
  std::string CreateTempYamlConfigWithCp(size_t tensor_para_size, size_t attn_data_para_size, size_t attn_cp_size,
                                         int decode_grouping = 0, bool enable_swa_bounded_replay = false,
                                         int deployment_mode = 0, size_t expert_para_size = 1,
                                         size_t mtp_step_num = 0, bool enable_adaptive_mtp = false,
                                         bool enable_auto_prefix_cache = false) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_cp_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }

    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: " << tensor_para_size << "\n";
    file << "    pipeline_para_size: 1\n";
    file << "    attn_data_para_size: " << attn_data_para_size << "\n";
    file << "    expert_para_size: " << expert_para_size << "\n";
    file << "  context_parallel:\n";
    file << "    attn_cp_size: " << attn_cp_size << "\n";
    file << "    deployment_mode: " << deployment_mode << "\n";
    file << "    decode_grouping: " << decode_grouping << "\n";
    file << "  batch_scheduler:\n";
    file << "    max_waiting_queue_len: 100\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "    mtp_step_num: " << mtp_step_num << "\n";
    file << "    enable_adaptive_mtp: " << (enable_adaptive_mtp ? "true" : "false") << "\n";
    file << "    enable_auto_prefix_cache: " << (enable_auto_prefix_cache ? "true" : "false") << "\n";
    file << "    enable_decoder_swa_bounded_replay: " << (enable_swa_bounded_replay ? "true" : "false") << "\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";

    file.close();
    return temp_file_path.string();
  }

  // 生成含 enable_executor_build_ahead / enable_async 的临时 YAML（fast-path 开关解析单测用）。
  std::string CreateTempYamlConfigWithExecutorBuildAhead(bool enable_executor_build_ahead, bool enable_async = false,
                                                         size_t max_pp_batch_num = 0,
                                                         SchedulerType scheduler_type = SchedulerType::DEFAULT) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }

    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "    pipeline_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_waiting_queue_len: 100\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    if (scheduler_type != SchedulerType::DEFAULT) {
      file << "    scheduler_type: " << static_cast<int>(scheduler_type) << "\n";
    }
    file << "    enable_executor_build_ahead: " << (enable_executor_build_ahead ? "true" : "false") << "\n";
    if (max_pp_batch_num > 0) {
      file << "    max_pp_batch_num: " << max_pp_batch_num << "\n";
    }
    if (enable_async) {
      file << "    enable_async: true\n";
    }
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";
    file.close();
    return temp_file_path.string();
  }

  // yaml for Kunlun Fast BFP16 / XPU-graph env injection (ParseKunlunFastBfp16Fc,
  // InjectXpuGraphRuntimeEnv). use_fast_bfp16_fc == nullptr omits the key.
  // kunlun_mixed_forward: -1 omits the key (parser default true), 0/1 writes it explicitly.
  std::string CreateTempYamlConfigWithKunlunPerf(bool enable_cuda_graph, const char *use_fast_bfp16_fc = nullptr,
                                                 bool enable_prefix_caching = false, int kunlun_mixed_forward = -1,
                                                 size_t split_fuse_token_num = 0,
                                                 bool enable_speculative_decoding = false) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }

    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "    pipeline_para_size: 1\n";
    file << "    enable_cuda_graph: " << (enable_cuda_graph ? "true" : "false") << "\n";
    if (use_fast_bfp16_fc != nullptr) {
      file << "    use_fast_bfp16_fc: " << use_fast_bfp16_fc << "\n";
    }
    if (kunlun_mixed_forward >= 0) {
      file << "    enable_kunlun_mixed_forward: " << (kunlun_mixed_forward ? "true" : "false") << "\n";
    }
    file << "  batch_scheduler:\n";
    file << "    max_waiting_queue_len: 100\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "    enable_auto_prefix_cache: " << (enable_prefix_caching ? "true" : "false") << "\n";
    file << "    split_fuse_token_num: " << split_fuse_token_num << "\n";
    file << "    enable_speculative_decoding: " << (enable_speculative_decoding ? "true" : "false") << "\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";
    file.close();
    return temp_file_path.string();
  }

  // 生成含 setting.attn_backend.flash_attn_impl 的临时 YAML（FlashAttention 实现选择解析单测用）。
  // 生成含 attn_backend / block_manager / kv_cache dtype 的临时 YAML，用于端到端验证
  // ResolveUseHpcAttention 的解析结果（attn_backend_config.use_hpc_attention），而不是只看
  // flash_attn_impl 这个原始开关。
  std::string CreateHpcAttentionYamlConfig(const std::string &flash_attn_impl, size_t block_token_num,
                                           const std::string &kv_cache_dtype) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }

    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "    pipeline_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_waiting_queue_len: 100\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "    enable_auto_prefix_cache: false\n";
    file << "  block_manager:\n";
    file << "    block_token_num: " << block_token_num << "\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "  attn_backend:\n";
    file << "    enable_blocked_multi_token_forwarding_kv: true\n";
    file << "    flash_attn_impl: \"" << flash_attn_impl << "\"\n";
    file << "  quantization_config:\n";
    file << "    kv_cache:\n";
    file << "      dtype: \"" << kv_cache_dtype << "\"\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";
    file.close();
    return temp_file_path.string();
  }

  std::string CreateTempYamlConfigWithFlashAttnImpl(const std::string &flash_attn_impl) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }

    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "    pipeline_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_waiting_queue_len: 100\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "  attn_backend:\n";
    file << "    flash_attn_impl: \"" << flash_attn_impl << "\"\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";
    file.close();
    return temp_file_path.string();
  }

  // 生成含 setting.moe_backend.moe_impl 的临时 YAML（MoE 实现选择解析单测用）。
  std::string CreateTempYamlConfigWithMoeImpl(const std::string &moe_impl) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }

    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "    pipeline_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_waiting_queue_len: 100\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "  moe_backend:\n";
    file << "    moe_impl: \"" << moe_impl << "\"\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";
    file.close();
    return temp_file_path.string();
  }

  // A "pure dense" model config: DeepSeekV4Config's constructor mounts all sub-config
  // pointers, so null out the feature pointers that a dense model does not use.
  std::shared_ptr<DeepSeekV4Config> MakeDenseModelConfig() {
    auto model_config = std::make_shared<DeepSeekV4Config>();
    model_config->moe = nullptr;
    model_config->mla = nullptr;
    model_config->dsv4_attn = nullptr;
    return model_config;
  }

  // Helper function to load model config from config.json
  std::shared_ptr<DeepSeekV4Config> LoadModelConfig(const std::string &model_dir, bool is_visual = false) {
    auto model_config = MakeDenseModelConfig();

    // Directly set is_visual flag instead of parsing full config
    // This avoids dependencies on model loading infrastructure
    model_config->is_visual = is_visual;

    return model_config;
  }

  // 生成含 setting.global.enable_fast_xbfp16_attn 的临时 YAML。
  std::string CreateTempYamlConfigWithFastBf16(bool enable_fast_xbfp16_attn) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) return "";

    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "    enable_fast_xbfp16_attn: " << (enable_fast_xbfp16_attn ? "true" : "false") << "\n";
    file << "  batch_scheduler:\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";
    file.close();
    return temp_file_path.string();
  }

  std::string CreateEagle3YamlConfig(size_t eagle3_step_num, bool enable_speculative_decoding = false) {
    const std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    const std::filesystem::path temp_file_path =
        temp_dir / ("schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml");
    temp_files_.push_back(temp_file_path.string());

    const std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }
    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "    pipeline_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 8\n";
    file << "    eagle3_step_num: " << eagle3_step_num << "\n";
    file << "    enable_speculative_decoding: " << (enable_speculative_decoding ? "true" : "false") << "\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "  attn_backend:\n";
    file << "    enable_blocked_multi_token_forwarding_kv: false\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";
    file.close();
    return temp_file_path.string();
  }

  bool WriteEagle3DraftConfig(const std::filesystem::path &model_dir) {
    const std::filesystem::path draft_dir = model_dir / "draft_model";
    std::filesystem::create_directory(draft_dir);
    std::ofstream file(draft_dir / "config.json");
    if (!file.is_open()) {
      return false;
    }
    file << R"({
  "architectures": ["LlamaForCausalLMEagle3"],
  "hidden_size": 16,
  "intermediate_size": 32,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 8,
  "vocab_size": 64,
  "max_position_embeddings": 4096,
  "rms_norm_eps": 0.000001,
  "rope_theta": 50000.0,
  "rope_scaling": {
    "rope_type": "yarn",
    "factor": 2.0,
    "original_max_position_embeddings": 2048
  },
  "eagle_aux_hidden_state_layer_ids": [1, 5, 10]
})";
    return true;
  }

  std::string CreateDFlashYamlConfig() {
    const std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    const std::filesystem::path yaml_path =
        temp_dir / ("schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml");
    temp_files_.push_back(yaml_path.string());

    const std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    std::filesystem::create_directories(model_dir);
    const std::filesystem::path draft_model_dir = model_dir / "dflash_draft";
    std::filesystem::create_directory(draft_model_dir);

    std::ofstream checkpoint(draft_model_dir / "config.json");
    if (!checkpoint.is_open()) {
      return "";
    }
    checkpoint << R"({
  "architectures": ["DFlash2DraftModel"],
  "dflash_config": {
    "block_size": 16,
    "selector_top_k": 16,
    "selector_rank": 8,
    "conv_group_size": 8,
    "conv_kernel_size": 2,
    "mask_token_id": 63,
    "target_layer_ids": [1, 5]
  },
  "hidden_size": 32,
  "intermediate_size": 64,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "num_target_layers": 8,
  "head_dim": 8,
  "vocab_size": 64,
  "sliding_window": 128,
  "max_position_embeddings": 4096,
  "dtype": "bfloat16",
  "hidden_act": "silu",
  "rms_norm_eps": 0.000001,
  "rope_parameters": {"rope_theta": 1000000.0},
  "layer_types": ["sliding_attention", "full_attention"]
})";
    checkpoint.close();

    std::ofstream yaml(yaml_path);
    if (!yaml.is_open()) {
      return "";
    }
    yaml << "setting:\n";
    yaml << "  global:\n";
    yaml << "    tensor_para_size: 1\n";
    yaml << "    pipeline_para_size: 1\n";
    yaml << "  batch_scheduler:\n";
    yaml << "    max_token_len: 4096\n";
    yaml << "    max_step_tokens: 4096\n";
    yaml << "    max_batch_size: 8\n";
    yaml << "    enable_speculative_decoding: true\n";
    yaml << "    speculative_method: dflash2\n";
    yaml << "    speculative_config:\n";
    yaml << "      draft_model_dir: \"" << draft_model_dir.string() << "\"\n";
    yaml << "      block_size: 8\n";
    yaml << "      candidate_top_k: 12\n";
    yaml << "  block_manager:\n";
    yaml << "    block_token_num: 16\n";
    yaml << "    reserved_device_memory_ratio: 0.01\n";
    yaml << "model_spec:\n";
    yaml << "  base_model:\n";
    yaml << "    model_dir: \"" << model_dir.string() << "\"\n";
    yaml.close();
    return yaml_path.string();
  }

  void CleanupTempFiles() {
    for (const auto &file : temp_files_) {
      try {
        if (std::filesystem::exists(file)) {
          std::filesystem::remove(file);
        }
      } catch (const std::exception &e) {
        std::cerr << "Failed to remove temp file: " << file << ", error: " << e.what() << std::endl;
      }
    }

    for (const auto &dir : temp_dirs_) {
      try {
        if (std::filesystem::exists(dir)) {
          std::filesystem::remove_all(dir);
        }
      } catch (const std::exception &e) {
        std::cerr << "Failed to remove temp dir: " << dir << ", error: " << e.what() << std::endl;
      }
    }

    temp_files_.clear();
    temp_dirs_.clear();
  }

  // 生成带 mtp_step_num / flexible cache 开关的临时 YAML（linear-attn 组合守卫用）。
  std::string CreateLinearAttnSpecYamlConfig(bool enable_prefix_caching, size_t mtp_step_num,
                                             size_t min_flexible_cache_num, size_t eagle3_step_num = 0) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());
    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }
    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "    pipeline_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_waiting_queue_len: 100\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "    enable_auto_prefix_cache: " << (enable_prefix_caching ? "true" : "false") << "\n";
    file << "    min_flexible_cache_num: " << min_flexible_cache_num << "\n";
    if (mtp_step_num > 0) {
      file << "    mtp_step_num: " << mtp_step_num << "\n";
    }
    if (eagle3_step_num > 0) {
      file << "    eagle3_step_num: " << eagle3_step_num << "\n";
    }
    file << "    split_fuse_token_num: 0\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";
    file.close();
    return temp_file_path.string();
  }

  std::shared_ptr<ScheduleConfigParser> parser_;
  std::vector<std::string> temp_files_;
  std::vector<std::string> temp_dirs_;
  static int test_file_counter_;
};

int ScheduleConfigParserTest::test_file_counter_ = 0;

TEST_F(ScheduleConfigParserTest, PromptScorePipelineRequiresAsyncAndExcludesBuildAhead) {
  EXPECT_FALSE(BatchSchedulerConfig{}.enable_prompt_score_pipeline);
  for (bool async : {false, true}) {
    for (bool pipeline : {false, true}) {
      for (bool build_ahead : {false, true}) {
        SCOPED_TRACE(::testing::Message() << async << "/" << pipeline << "/" << build_ahead);
        parser_->Reset();
        YamlReader reader;
        ASSERT_TRUE(reader.LoadFile(CreateTempYamlConfig()).OK());
        YAML::Node root = reader.root_node_;
        root["setting"]["batch_scheduler"]["enable_async"] = async;
        root["setting"]["batch_scheduler"]["enable_prompt_score_pipeline"] = pipeline;
        root["setting"]["batch_scheduler"]["enable_executor_build_ahead"] = build_ahead;
        auto model = MakeDenseModelConfig();
        if (pipeline && (!async || build_ahead)) {
          EXPECT_ANY_THROW(parser_->ParseScheduleConfig(reader, *model));
        } else {
          ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
          BatchSchedulerConfig config;
          ASSERT_TRUE(parser_->GetBatchSchedulerConfig(config).OK());
          EXPECT_EQ(config.enable_prompt_score_pipeline, pipeline);
        }
      }
    }
  }
}

TEST_F(ScheduleConfigParserTest, PromptScoreLateFreezeWaitUs) {
  EXPECT_EQ(BatchSchedulerConfig{}.prompt_score_late_freeze_wait_us, 0);
  const std::vector<std::pair<std::string, int64_t>> cases = {{"", 0},
                                                              {"500", 500},
                                                              {"0", 0},
                                                              {"250", 250},
                                                              {"-1", -1},
                                                              {"1.5", -1},
                                                              {"invalid", -1},
                                                              {"9223372036854775807", -1},
                                                              {"9223372036854775808", -1},
                                                              {"[500]", -1},
                                                              {"{us: 500}", -1},
                                                              {"null", -1}};
  for (const auto &[value, expected] : cases) {
    SCOPED_TRACE(value);
    parser_->Reset();
    const std::string yaml_path = CreateTempYamlConfig();
    ASSERT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    if (!value.empty()) {
      // GetRootNode() returns a clone; update the loaded test configuration.
      YAML::Node root = yaml_reader.root_node_;
      root["setting"]["batch_scheduler"]["prompt_score_late_freeze_wait_us"] = YAML::Load(value);
    }
    auto model_config = MakeDenseModelConfig();
    if (expected < 0) {
      EXPECT_ANY_THROW(parser_->ParseScheduleConfig(yaml_reader, *model_config));
    } else {
      ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
      BatchSchedulerConfig batch_config;
      ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
      EXPECT_EQ(batch_config.prompt_score_late_freeze_wait_us, expected);
    }
  }
}

// Test: 视觉 checkpoint 请求 prefix-cache 类特性时自动转纯文本服务（is_visual=false +
// warning），特性本身保留（review 意见：不再禁用功能、不加 yaml 开关）。
TEST_F(ScheduleConfigParserTest, VisualModelServesTextOnlyWhenPrefixCachingRequested) {
  // Create YAML config with both features enabled
  std::string yaml_path = CreateTempYamlConfig(true, 256);
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  // Create visual model config - just set the flag directly
  auto model_config = LoadModelConfig(model_dir, true);
  EXPECT_TRUE(model_config->is_visual);

  // Parse schedule config（非 const 引用：is_visual 回写在 parser 内）
  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  // 新行为：请求了 prefix-cache 类特性 → is_visual 自动置 false（纯文本服务），
  // 特性保持开启（不被禁用）。
  EXPECT_FALSE(model_config->is_visual) << "Vision-capable checkpoint should serve as text-only";

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(cache_config.enable_prefix_caching) << "PrefixCaching should stay enabled (text-only serving)";

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 256) << "SplitFuse should stay enabled (text-only serving)";
}

// 只开 prefix cache 时视觉模型保持 is_visual，不再被降成纯文本，也不再关掉 prefix cache。
TEST_F(ScheduleConfigParserTest, VisualPrefixCacheKeepsVisual) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/0);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = LoadModelConfig(model_dir, true);
  model_config->type = "qwen2_5_vl";
  ASSERT_TRUE(model_config->is_visual);

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_TRUE(model_config->is_visual);

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(cache_config.enable_prefix_caching);
  EXPECT_FALSE(cache_config.enable_batch_shared);
}

// DeepSeek-V4.1 插件会改写图像占位，开 prefix cache 时不能降成纯文本。
TEST_F(ScheduleConfigParserTest, DeepseekV41PrefixCacheKeepsVisual) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/0);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = LoadModelConfig(model_dir, true);
  model_config->type = "deepseek_v41";
  ASSERT_TRUE(model_config->is_visual);

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_TRUE(model_config->is_visual);

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(cache_config.enable_prefix_caching);
}

// 未改写图像占位的视觉模型开 prefix cache 时仍降成纯文本，避免不同图共享 KV。
TEST_F(ScheduleConfigParserTest, UnwiredVisualPrefixCacheDemotesToTextOnly) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/0);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = LoadModelConfig(model_dir, true);
  model_config->type = "internvl_chat";
  ASSERT_TRUE(model_config->is_visual);

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_FALSE(model_config->is_visual);

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(cache_config.enable_prefix_caching);
}

// 会改写并按块裁 refit 的视觉模型可以同时开 split fuse 与 prefix cache。
TEST_F(ScheduleConfigParserTest, RewritingVisualModelKeepsSplitFuse) {
  for (const char *model_type : {"qwen2_5_vl", "deepseek_v41"}) {
    std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/256);
    ASSERT_FALSE(yaml_path.empty());

    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    std::string model_dir =
        yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
    auto model_config = LoadModelConfig(model_dir, true);
    model_config->type = model_type;

    Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
    EXPECT_TRUE(status.OK()) << status.GetMessage();
    EXPECT_TRUE(model_config->is_visual) << model_type;

    BatchSchedulerConfig batch_config;
    parser_->GetBatchSchedulerConfig(batch_config);
    EXPECT_EQ(batch_config.split_fuse_token_num, 256u) << model_type;

    CacheManagerConfig cache_config;
    parser_->GetCacheManagerConfig(cache_config);
    EXPECT_TRUE(cache_config.enable_prefix_caching) << model_type;
  }
}

// 会改写的视觉模型开 batch shared 时仍降成纯文本。
TEST_F(ScheduleConfigParserTest, RewritingVisualBatchSharedStillTextOnly) {
  std::string yaml_path = CreateBatchSharedYamlConfig(/*enable_batch_shared=*/true, /*min_flexible_cache_num=*/0,
                                                      /*split_fuse_token_num=*/0, /*enable_prefix_caching=*/false);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = LoadModelConfig(model_dir, true);
  model_config->type = "qwen2_5_vl";

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_FALSE(model_config->is_visual);

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(cache_config.enable_batch_shared);
}

// linear-attention 但没绑 GDN 配置（Kimi KDA / GLM5-next 等只置 use_linear_attn）时，
// 其 conv/rec state 没有 batch shared 的 hidden 态对称点 → 解析期直接关掉，避免静默错位。
TEST_F(ScheduleConfigParserTest, BatchSharedDisabledForLinearAttnWithoutGdn) {
  std::string yaml_path = CreateBatchSharedYamlConfig(/*enable_batch_shared=*/true, /*min_flexible_cache_num=*/0,
                                                      /*split_fuse_token_num=*/0, /*enable_prefix_caching=*/false);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = LoadModelConfig(model_dir, false);
  model_config->use_linear_attn = true;
  model_config->gdn = nullptr;  // 非 GDN 的 linear-attn 变体

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_FALSE(cache_config.enable_batch_shared);
}

// GDN 模型（BaseModelConfig::gdn 已绑定 = GatedDeltaNetAttention）保留 batch shared：
// 该 module 已按"投影/out_proj 留 dedup + core 按 full 跑"补齐对称点。
TEST_F(ScheduleConfigParserTest, BatchSharedKeptForGdnModel) {
  std::string yaml_path = CreateBatchSharedYamlConfig(/*enable_batch_shared=*/true, /*min_flexible_cache_num=*/0,
                                                      /*split_fuse_token_num=*/0, /*enable_prefix_caching=*/false);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = LoadModelConfig(model_dir, false);
  GdnConfig gdn;  // 真实模型由 qwen3_5 config parser 绑定
  model_config->use_linear_attn = true;
  model_config->gdn = &gdn;

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(cache_config.enable_batch_shared);
}

TEST_F(ScheduleConfigParserTest, SparseSnapshotsAreBackendSelectedAndResetBetweenModels) {
  for (const bool prefix : {false, true}) {
    for (const int split : {0, 256}) {
      parser_->Reset();
      const std::string path = CreateTempYamlConfig(prefix, split);
      YamlReader reader;
      ASSERT_TRUE(reader.LoadFile(path).OK());
      auto model = MakeDenseModelConfig();
      model->num_key_value_heads = 1;
      model->max_training_seq_len = 4096;
      model->use_linear_attn = true;
      GdnConfig gdn;
      model->gdn = &gdn;
      ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
      // Reuse the same parser without Reset: a previous Qwen model must not enable another model's policy.
      for (const std::string type : {"qwen3_5_moe", "other_linear_model", "qwen3_5_moe_text"}) {
        SCOPED_TRACE(type + "/prefix=" + std::to_string(prefix) + "/split=" + std::to_string(split));
        model->type = type;
        ASSERT_TRUE(parser_->UpdateModelConfig(*model).OK());
        CacheManagerConfig cache;
        ASSERT_TRUE(parser_->GetCacheManagerConfig(cache).OK());
        bool expected = false;
#ifdef ENABLE_DCU
        expected = prefix && type != "other_linear_model";
#endif
        EXPECT_EQ(cache.linear_attn_sparse_snapshot_enabled, expected);
        EXPECT_EQ(cache.linear_attn_prefill_snapshot_enabled, expected && split == 0);
      }
      model->gdn = nullptr;
      ASSERT_TRUE(parser_->UpdateModelConfig(*model).OK());
      CacheManagerConfig cache;
      ASSERT_TRUE(parser_->GetCacheManagerConfig(cache).OK());
      EXPECT_FALSE(cache.linear_attn_sparse_snapshot_enabled);
      EXPECT_FALSE(cache.linear_attn_prefill_snapshot_enabled);
    }
  }
}

// 未改写的视觉模型开 split fuse 仍降成纯文本，split fuse 本身保留。
TEST_F(ScheduleConfigParserTest, VisualSplitFuseStillTextOnly) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/false, /*split_fuse_token_num=*/256);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = LoadModelConfig(model_dir, true);

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_FALSE(model_config->is_visual);

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 256u);

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_FALSE(cache_config.enable_prefix_caching);
}

// intra-batch prefix cache 与视觉仍互斥：降成纯文本，batch shared 本身保留。
TEST_F(ScheduleConfigParserTest, VisualBatchSharedStillTextOnly) {
  std::string yaml_path = CreateBatchSharedYamlConfig(/*enable_batch_shared=*/true, /*min_flexible_cache_num=*/0,
                                                      /*split_fuse_token_num=*/0, /*enable_prefix_caching=*/false);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = LoadModelConfig(model_dir, true);

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_FALSE(model_config->is_visual);

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(cache_config.enable_batch_shared);
  EXPECT_FALSE(cache_config.enable_prefix_caching);
}

TEST(ClipRefitToTailTest, DropsCachedSpanAndShiftsTail) {
  const RefitTailSlice covered = ClipRefitToTail(180, 4, 176, 200);
  EXPECT_FALSE(covered.drop);
  EXPECT_EQ(covered.dst_token, 4u);
  EXPECT_EQ(covered.src_token, 0u);
  EXPECT_EQ(covered.keep_tokens, 4u);

  const RefitTailSlice cached = ClipRefitToTail(10, 4, 176, 200);
  EXPECT_TRUE(cached.drop);

  const RefitTailSlice partial = ClipRefitToTail(170, 16, 176, 200);
  EXPECT_FALSE(partial.drop);
  EXPECT_EQ(partial.src_token, 6u);
  EXPECT_EQ(partial.dst_token, 0u);
  EXPECT_EQ(partial.keep_tokens, 10u);
}

TEST(ClipRefitToTailTest, ClipsToSplitFuseWindowEnd) {
  // span [100,140) 被块 [80,112) 切开：只保留块内 12 个 token，写在块内第 20 位。
  const RefitTailSlice head = ClipRefitToTail(100, 40, 80, 112);
  EXPECT_FALSE(head.drop);
  EXPECT_EQ(head.src_token, 0u);
  EXPECT_EQ(head.dst_token, 20u);
  EXPECT_EQ(head.keep_tokens, 12u);

  // 下一块 [112,144)：接着写剩下的 28 个，源偏移 12，写在块首。
  const RefitTailSlice tail = ClipRefitToTail(100, 40, 112, 144);
  EXPECT_FALSE(tail.drop);
  EXPECT_EQ(tail.src_token, 12u);
  EXPECT_EQ(tail.dst_token, 0u);
  EXPECT_EQ(tail.keep_tokens, 28u);

  EXPECT_TRUE(ClipRefitToTail(0, 40, 80, 112).drop);
  EXPECT_TRUE(ClipRefitToTail(200, 8, 80, 112).drop);
  EXPECT_TRUE(ClipRefitToTail(112, 8, 80, 112).drop);
  EXPECT_TRUE(ClipRefitToTail(100, 8, 112, 112).drop);
}

TEST(FirstChunkMRopeElemsTest, TakesOnlyFirstChunkPositions) {
  EXPECT_EQ(FirstChunkMRopeElems(300, 64, 3), 192u);
  EXPECT_EQ(FirstChunkMRopeElems(300, 100, 3), 300u);
  EXPECT_EQ(FirstChunkMRopeElems(300, 200, 3), 300u);
}

TEST(ClampEmbeddingTokenIdTest, ClampsOutOfVocabAndLeavesForwardingIdsToCaller) {
  EXPECT_EQ(ClampEmbeddingTokenId(3, 100), 3);
  EXPECT_EQ(ClampEmbeddingTokenId(100, 100), 99);
  EXPECT_EQ(ClampEmbeddingTokenId(1000000, 151936), 151935);
  EXPECT_EQ(ClampEmbeddingTokenId(1000000, 0), 1000000);
  // V4.1 的 pad 夹回 image_token_id；低于起点的越界 id 仍夹到词表末位。
  EXPECT_EQ(ClampEmbeddingTokenId(kMmPrefixPadShift + 7, 129280, 129264), 129264);
  EXPECT_EQ(ClampEmbeddingTokenId(1000000, 151936, 129264), 151935);
  EXPECT_EQ(ClampEmbeddingTokenId(kMmPrefixPadShift + 7, 129280, -1), 129279);
}

// Test: enable_intra_batch_prefix_cache (BatchShared) 与 min_flexible_cache_num 冲突时，以 BatchShared
// 为准关闭 flexible cache 并告警（参考 is_visual 的处理方式）。flexible cache 使 token 下标漂移，与
// BatchShared 的 dedup 布局不自洽。split_fuse / auto prefix cache 不在配置期拦截（断言保持原值），
// 由运行期单点决策兜底（model_builder.h ReorderInferRequests）。
TEST_F(ScheduleConfigParserTest, BatchSharedInterceptsFlexibleCache) {
  std::string yaml_path = CreateBatchSharedYamlConfig(/*enable_batch_shared=*/true, /*min_flexible_cache_num=*/8,
                                                      /*split_fuse_token_num=*/256, /*enable_prefix_caching=*/true);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  // 纯文本、非 MLA 模型：不被上游 is_visual/MLA 分支提前关掉 batch_shared。
  auto model_config = LoadModelConfig(model_dir, false);
  ASSERT_FALSE(model_config->is_visual);

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(cache_config.enable_batch_shared) << "BatchShared 应保留（冲突时以它为准）";
  EXPECT_EQ(cache_config.min_flexible_cache_num, 0u) << "flexible cache 应被关闭";
  EXPECT_TRUE(cache_config.enable_prefix_caching) << "auto prefix cache 不在配置期拦截，应保持原值";

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 256u) << "split_fuse 不在配置期拦截，应保持原值";
}

// Test（隔离性）: BatchShared 关闭时，不应触碰 min_flexible_cache_num——保持原值。
TEST_F(ScheduleConfigParserTest, BatchSharedDisabledDoesNotIntercept) {
  std::string yaml_path = CreateBatchSharedYamlConfig(/*enable_batch_shared=*/false, /*min_flexible_cache_num=*/8,
                                                      /*split_fuse_token_num=*/256, /*enable_prefix_caching=*/true);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  ASSERT_FALSE(model_config->is_visual);

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_FALSE(cache_config.enable_batch_shared);
  EXPECT_EQ(cache_config.min_flexible_cache_num, 8u) << "BatchShared 关闭时 flexible cache 应保持原值";
}

// ================================================================
// DSv4 Chunk Prefill: split_fuse_token_num 必须是 block_token_num (256) 的整数倍
// ================================================================
// 说明:
//   - DSv4 启用 use_mla + use_dsv4_attn 时, block_token_num 在 ParseScheduleConfig
//     里被强制设为 256 (见 schedule_config_parser.cpp 中 use_dsv4_attn 分支)。
//   - 之后我们对 split_fuse_token_num 做整除性校验, 不满足直接抛异常。
//   - 校验仅在 use_dsv4_attn=true 且 split_fuse_token_num>0 时触发。

// 合法: split_fuse_token_num == block_token_num (256), 必须通过。
TEST_F(ScheduleConfigParserTest, DSv4ChunkPrefillAcceptsBlockAligned) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/256);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->mla = &model_config->mla_config;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 256u);
}

// 合法: split_fuse_token_num == 2 * block_token_num (512), 必须通过。
TEST_F(ScheduleConfigParserTest, DSv4ChunkPrefillAcceptsMultiBlock) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/512);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->mla = &model_config->mla_config;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 512u);
}

// 非法: 257 不是 256 的倍数, 必须抛异常。
TEST_F(ScheduleConfigParserTest, DSv4ChunkPrefillRejectsNonAligned257) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/257);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->mla = &model_config->mla_config;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;

  EXPECT_ANY_THROW(parser_->ParseScheduleConfig(yaml_reader, *model_config));
}

// 非法: 100 < 256 且不是其整数倍, 必须抛异常。
TEST_F(ScheduleConfigParserTest, DSv4ChunkPrefillRejectsNonAligned100) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/100);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->mla = &model_config->mla_config;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;

  EXPECT_ANY_THROW(parser_->ParseScheduleConfig(yaml_reader, *model_config));
}

// 边界: split_fuse_token_num == 0 表示禁用 split-fuse, 跳过校验, 不抛。
TEST_F(ScheduleConfigParserTest, DSv4ChunkPrefillSkipsCheckWhenDisabled) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/0);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->mla = &model_config->mla_config;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 0u);
}

// 隔离性: 非 DSv4 模型即便 split_fuse_token_num 非整除 block_token_num 也不应触发该 check。
// (此处 yaml 默认 block_token_num=16, 非 DSv4 不会被覆盖, 257 % 16 != 0 但属于非 DSv4 路径, 不应抛。)
TEST_F(ScheduleConfigParserTest, NonDSv4ChunkPrefillSkipsCheck) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/257);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  // 不设置 use_mla / use_dsv4_attn, 保持默认 false。
  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 257u);
}

#ifdef ENABLE_KUNLUN
TEST_F(ScheduleConfigParserTest, KunlunSparseKvDtypeFallbackWarnsOnlyForExplicitRequests) {
  for (const DataType weight_dtype : {TYPE_BF16, TYPE_FP16}) {
    for (const std::string requested : {"auto", "bf16", "int8", "fp8_ds_mla", "fp8_e4m3", "fp8_e5m2"}) {
      SCOPED_TRACE(GetTypeString(weight_dtype) + "/" + requested);
      parser_->Reset();
      const std::string yaml_path = CreateHpcAttentionYamlConfig("auto", 16, requested);
      ASSERT_FALSE(yaml_path.empty());
      YamlReader yaml_reader;
      ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
      auto model_config = MakeDenseModelConfig();
      model_config->weight_data_type = weight_dtype;
      model_config->num_key_value_heads = 1;
      model_config->max_training_seq_len = 4096;
      model_config->mla = &model_config->mla_config;
      model_config->dsa = &model_config->dsa_config;
      model_config->dsa_config.index_kpool = 4;
      ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

      RuntimeConfig runtime_config;
      ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
      ASSERT_EQ(runtime_config.attn_backend_config.kv_cache_dtype_str, requested);
      SparseKvFallbackLogCapture capture;
      parser_->UpdateMembers("", *model_config);
      ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
      EXPECT_EQ(runtime_config.attn_backend_config.kv_cache_dtype_str, "auto");
      EXPECT_EQ(runtime_config.attn_backend_config.kv_cache_dtype, weight_dtype);
      EXPECT_EQ(GetTypeSize(runtime_config.attn_backend_config.kv_cache_dtype), 2u);
      const size_t expected_warnings = requested == "auto" ? 0 : 1;
      ASSERT_EQ(capture.messages.size(), expected_warnings);
      if (expected_warnings != 0) {
        EXPECT_EQ(capture.messages[0].first, loguru::Verbosity_WARNING);
        EXPECT_NE(capture.messages[0].second.find(requested + " -> auto -> " + GetTypeString(weight_dtype)),
                  std::string::npos);
        EXPECT_NE(capture.messages[0].second.find("16-bit latent"), std::string::npos);
        EXPECT_NE(capture.messages[0].second.find("int8 mixed row"), std::string::npos);
      }
      // Re-resolving the resulting auto config must not emit another warning.
      parser_->UpdateMembers("", *model_config);
      EXPECT_EQ(capture.messages.size(), expected_warnings);
    }
  }
}
#endif

// Test: UpdateMembers allows k/v scales equal to 1.0 when FlashInfer is enabled.
TEST_F(ScheduleConfigParserTest, UpdateMembersAllowsKvScalesEqualToOneWhenFlashInferEnabled) {
  std::string yaml_path = CreateTempYamlConfig(false, 0, true);
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->weight_data_type = TYPE_FP16;
  model_config->k_scales = {1.0f, 1.0f};
  model_config->v_scales = {1.0f, 1.0f};

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_NO_THROW(parser_->UpdateMembers(model_dir, *model_config));

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.attn_backend_config.use_flashinfer_for_decode);
  EXPECT_EQ(runtime_config.attn_backend_config.kv_cache_dtype, model_config->weight_data_type);
}

// Test: UpdateMembers rejects k/v scales not equal to 1.0 when FlashInfer is enabled.
TEST_F(ScheduleConfigParserTest, UpdateMembersRejectsKvScalesNotEqualToOneWhenFlashInferEnabled) {
  std::string yaml_path = CreateTempYamlConfig(false, 0, true);
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->weight_data_type = TYPE_FP16;
  model_config->k_scales = {1.0f, 0.5f};
  model_config->v_scales = {1.0f, 1.0f};

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_ANY_THROW(parser_->UpdateMembers(model_dir, *model_config));
}

// Test: UpdateMembers allows k/v scales not equal to 1.0 when FlashInfer is disabled.
TEST_F(ScheduleConfigParserTest, UpdateMembersAllowsKvScalesNotEqualToOneWhenFlashInferDisabled) {
  std::string yaml_path = CreateTempYamlConfig(false, 0, false);
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->weight_data_type = TYPE_FP16;
  model_config->k_scales = {1.0f, 0.5f};
  model_config->v_scales = {1.0f, 1.0f};

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_NO_THROW(parser_->UpdateMembers(model_dir, *model_config));

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.attn_backend_config.use_flashinfer_for_decode);
  EXPECT_EQ(runtime_config.attn_backend_config.kv_cache_dtype, model_config->weight_data_type);
}

// Test: flash_attn_impl='hpc' resolves to HPC when model type is qwen3_moe.
TEST_F(ScheduleConfigParserTest, ParsesFlashAttnImplHpcForQwen3Moe) {
  std::string yaml_path = CreateTempYamlConfigWithFlashAttnImpl("hpc");
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->type = "qwen3_moe";

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.attn_backend_config.flash_attn_impl_choice, AttnBackendConfig::FlashAttnImplChoice::HPC);
}

// Test: flash_attn_impl='hpc' is honored regardless of model type — the switch alone decides,
// there is no model-type second-guessing in the parser.
TEST_F(ScheduleConfigParserTest, FlashAttnImplHpcHonoredRegardlessOfModelType) {
  std::string yaml_path = CreateTempYamlConfigWithFlashAttnImpl("hpc");
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->type = "llama";

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.attn_backend_config.flash_attn_impl_choice, AttnBackendConfig::FlashAttnImplChoice::HPC);
}

// Test: moe_impl='hpc' resolves to HPC when model type is qwen3_moe.
TEST_F(ScheduleConfigParserTest, ParsesMoeImplHpcForQwen3Moe) {
  std::string yaml_path = CreateTempYamlConfigWithMoeImpl("hpc");
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->type = "qwen3_moe";

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.moe_backend_config.moe_impl_choice, MoeBackendConfig::MoeImplChoice::HPC);
}

// Test: moe_impl='hpc' is honored regardless of model type — the switch alone decides,
// there is no model-type second-guessing in the parser.
TEST_F(ScheduleConfigParserTest, MoeImplHpcHonoredRegardlessOfModelType) {
  std::string yaml_path = CreateTempYamlConfigWithMoeImpl("hpc");
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->type = "llama";

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.moe_backend_config.moe_impl_choice, MoeBackendConfig::MoeImplChoice::HPC);
}

// Test: default (no moe_impl key) resolves to AUTO.
TEST_F(ScheduleConfigParserTest, MoeImplDefaultsToAuto) {
  std::string yaml_path = CreateTempYamlConfigWithFlashAttnImpl("auto");
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->type = "qwen3_moe";

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.moe_backend_config.moe_impl_choice, MoeBackendConfig::MoeImplChoice::AUTO);
}

// Test: moe_impl='default' is parsed as an explicit opt-out of the auto resolution.
TEST_F(ScheduleConfigParserTest, ParsesMoeImplDefault) {
  std::string yaml_path = CreateTempYamlConfigWithMoeImpl("default");
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->type = "qwen3_moe";

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.moe_backend_config.moe_impl_choice, MoeBackendConfig::MoeImplChoice::DEFAULT);
}

// Test: an unrecognized moe_impl falls back to 'auto' rather than failing the parse.
TEST_F(ScheduleConfigParserTest, UnknownMoeImplFallsBackToAuto) {
  std::string yaml_path = CreateTempYamlConfigWithMoeImpl("no_such_backend");
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->type = "qwen3_moe";

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.moe_backend_config.moe_impl_choice, MoeBackendConfig::MoeImplChoice::AUTO);
}

// --- ResolveUseHpcMoe: the moe_impl=auto decision matrix ---

namespace {

constexpr int kHopperSm = 90;

// A qwen3_moe-shaped model with blockwise-128x128 FP8 experts: the canonical auto=hpc hit.
std::shared_ptr<DeepSeekV4Config> MakeBlockwiseFp8MoeModelConfig() {
  auto model_config = std::make_shared<DeepSeekV4Config>();
  model_config->type = "qwen3_moe";
  model_config->hidden_units = 2048;
  model_config->weight_data_type = TYPE_BF16;
  // Bind the moe/quant pointers explicitly; ResolveUseHpcMoe keys off
  // moe != nullptr / quant != nullptr.
  model_config->moe = &model_config->moe_config;
  model_config->quant = &model_config->quant_config;
  model_config->moe_config.moe_inter_size = 768;
  // Real qwen3_moe / hy_v3 checkpoints set this on SM90+; the hpc branch lives inside MoeLayer's
  // use_vllm_moe fused path, so ResolveUseHpcMoe requires it.
  model_config->moe_config.use_vllm_moe = true;
  model_config->quant_config.method = QUANT_BLOCK_FP8_E4M3;
  model_config->quant_config.is_fp8_blockwise = true;
  model_config->quant_config.is_checkpoint_fp8_serialized = true;
  model_config->quant_config.weight_block_size = {128, 128};
  return model_config;
}

// The same model quantized per-tensor with a static activation scale.
std::shared_ptr<DeepSeekV4Config> MakePerTensorFp8MoeModelConfig() {
  auto model_config = MakeBlockwiseFp8MoeModelConfig();
  model_config->quant_config.method = QUANT_FP8_E4M3;
  model_config->quant_config.is_fp8_blockwise = false;
  model_config->quant_config.weight_block_size.clear();
  model_config->quant_config.is_activation_scheme_static = true;
  return model_config;
}

bool ResolveAuto(const BaseModelConfig &model_config, size_t moe_tensor_para_size = 1,
                 MoeAllToAllMode mode = MoeAllToAllMode::DISABLED, int sm = kHopperSm) {
  return ResolveUseHpcMoe(MoeBackendConfig::MoeImplChoice::AUTO, model_config, moe_tensor_para_size, mode, sm);
}

}  // namespace

TEST_F(ScheduleConfigParserTest, ResolveUseHpcMoeObeysExplicitChoice) {
  // A model auto would reject (plain bf16 experts) is still forced on by moe_impl=hpc, and a model
  // auto would accept is still forced off by moe_impl=default.
  auto bf16_moe = std::make_shared<DeepSeekV4Config>();
  bf16_moe->type = "qwen3_moe";
  bf16_moe->moe = &bf16_moe->moe_config;
  bf16_moe->moe_config.use_vllm_moe = true;
  EXPECT_TRUE(ResolveUseHpcMoe(MoeBackendConfig::MoeImplChoice::HPC, *bf16_moe, 1, MoeAllToAllMode::DISABLED, 0));
  EXPECT_FALSE(ResolveUseHpcMoe(MoeBackendConfig::MoeImplChoice::DEFAULT, *MakeBlockwiseFp8MoeModelConfig(), 1,
                                MoeAllToAllMode::DISABLED, kHopperSm));
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcMoeHpcRequiresVllmMoePath) {
  // moe_impl=hpc on a model off the use_vllm_moe fused path throws rather than resolving to an
  // hpc that MoeLayer would silently ignore in favour of the cutlass MoE.
  auto cutlass_moe = MakeBlockwiseFp8MoeModelConfig();
  cutlass_moe->moe_config.use_vllm_moe = false;
  EXPECT_ANY_THROW(
      ResolveUseHpcMoe(MoeBackendConfig::MoeImplChoice::HPC, *cutlass_moe, 1, MoeAllToAllMode::DISABLED, kHopperSm));
  // auto declines instead of throwing.
  EXPECT_FALSE(ResolveAuto(*cutlass_moe));
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcMoeAutoAcceptsFp8MoeModels) {
  EXPECT_TRUE(ResolveAuto(*MakeBlockwiseFp8MoeModelConfig()));
  EXPECT_TRUE(ResolveAuto(*MakePerTensorFp8MoeModelConfig()));
  // moe_inter 768 still divides by 128 at moe_tp=2 (384) but not at moe_tp=4 (192).
  EXPECT_TRUE(ResolveAuto(*MakeBlockwiseFp8MoeModelConfig(), /*moe_tensor_para_size=*/2));
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcMoeAutoRejectsUnsupportedShapes) {
  // moe_inter_size_per_rank = 768 / 4 = 192, not a multiple of 128.
  EXPECT_FALSE(ResolveAuto(*MakeBlockwiseFp8MoeModelConfig(), /*moe_tensor_para_size=*/4));

  auto odd_hidden = MakeBlockwiseFp8MoeModelConfig();
  odd_hidden->hidden_units = 2000;
  EXPECT_FALSE(ResolveAuto(*odd_hidden));
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcMoeAutoRejectsNonFp8Quantization) {
  auto bf16_moe = MakeBlockwiseFp8MoeModelConfig();
  bf16_moe->quant_config = QuantConfig{};
  EXPECT_FALSE(ResolveAuto(*bf16_moe));

  // Blockwise FP8 with a non-128 quant block is out of scope.
  auto block64 = MakeBlockwiseFp8MoeModelConfig();
  block64->quant_config.weight_block_size = {64, 64};
  EXPECT_FALSE(ResolveAuto(*block64));

  // Per-tensor FP8 needs a static activation scale (i.e. input_scale in the checkpoint).
  auto dynamic_act = MakePerTensorFp8MoeModelConfig();
  dynamic_act->quant_config.is_activation_scheme_static = false;
  EXPECT_FALSE(ResolveAuto(*dynamic_act));

  // FP8 attention weights but int4/fp4 experts.
  auto moe_int4 = MakeBlockwiseFp8MoeModelConfig();
  moe_int4->quant_config.enable_moe_int4 = true;
  EXPECT_FALSE(ResolveAuto(*moe_int4));

  auto moe_fp4 = MakeBlockwiseFp8MoeModelConfig();
  moe_fp4->quant_config.expert_dtype = "fp4";
  EXPECT_FALSE(ResolveAuto(*moe_fp4));
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcMoeAutoRejectsExcludedModelTypes) {
  for (const std::string &type : {"deepseek_v3", "deepseek_v4", "kimi_k2", "glm4_moe"}) {
    auto model_config = MakeBlockwiseFp8MoeModelConfig();
    model_config->type = type;
    EXPECT_FALSE(ResolveAuto(*model_config)) << "model type " << type << " must not auto-select hpc";
  }
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcMoeAutoRejectsUnsupportedRuntime) {
  // Dense model.
  auto dense = MakeBlockwiseFp8MoeModelConfig();
  dense->moe = nullptr;
  EXPECT_FALSE(ResolveAuto(*dense));

  // fp16 activations: the hpc kernels only emit bf16.
  auto fp16_model = MakeBlockwiseFp8MoeModelConfig();
  fp16_model->weight_data_type = TYPE_FP16;
  EXPECT_FALSE(ResolveAuto(*fp16_model));

  // Non-Hopper device (the hpc-ops kernels are compiled for sm90a only).
  EXPECT_FALSE(ResolveAuto(*MakeBlockwiseFp8MoeModelConfig(), 1, MoeAllToAllMode::DISABLED, /*sm=*/89));
  EXPECT_FALSE(ResolveAuto(*MakeBlockwiseFp8MoeModelConfig(), 1, MoeAllToAllMode::DISABLED, /*sm=*/100));

  // DeepEP reshapes the MoE input into a per-expert batched layout.
  EXPECT_FALSE(ResolveAuto(*MakeBlockwiseFp8MoeModelConfig(), 1, MoeAllToAllMode::DEEPEP_NORMAL));
  EXPECT_FALSE(ResolveAuto(*MakeBlockwiseFp8MoeModelConfig(), 1, MoeAllToAllMode::DEEPEP_LOW_LATENCY));
}

// --- ResolveUseHpcAttention: the flash_attn_impl=auto decision matrix ---

namespace {

using AttnChoice = AttnBackendConfig::FlashAttnImplChoice;

// A model inside the hpc-ops attention envelope: head_dim 128, GQA group 8, plain GQA.
std::shared_ptr<DeepSeekV4Config> MakeHpcAttentionModelConfig() {
  auto model_config = std::make_shared<DeepSeekV4Config>();
  model_config->type = "qwen3_moe";
  model_config->size_per_head = 128;
  model_config->head_num = 32;
  model_config->num_key_value_heads = 4;
  model_config->mla = nullptr;
  model_config->dsa = nullptr;
  return model_config;
}

bool ResolveAttnAuto(const BaseModelConfig &model_config, const std::string &kv_cache_dtype_str = "auto",
                     size_t block_token_num = 64, size_t mtp_step_num = 0, int sm = kHopperSm) {
  return ResolveUseHpcAttention(AttnChoice::AUTO, model_config, kv_cache_dtype_str, block_token_num, sm,
                                /*enable_blocked_multi_token_forwarding_kv=*/true,
                                /*use_flashinfer_for_decode=*/false, mtp_step_num);
}

}  // namespace

TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionObeysExplicitChoice) {
  auto gqa = MakeHpcAttentionModelConfig();
  // A device auto would reject is still forced on by flash_attn_impl=hpc. This pins the *soft*
  // envelope being skipped on the explicit path, not a claim that hpc-ops runs on sm89 — the
  // kernels are sm90a-only, and asking for them elsewhere is the deployer's error to make.
  EXPECT_TRUE(ResolveUseHpcAttention(AttnChoice::HPC, *gqa, "auto", 64, /*sm=*/89, /*blocked_kv=*/true,
                                     /*use_flashinfer_for_decode=*/false, /*mtp_step_num=*/0));
  // ...and a model auto would accept is still forced off by any other explicit backend.
  for (AttnChoice choice :
       {AttnChoice::FA3, AttnChoice::VLLM_V26, AttnChoice::FA2_V26, AttnChoice::FA2_V25, AttnChoice::FA4}) {
    EXPECT_FALSE(ResolveUseHpcAttention(choice, *gqa, "auto", 64, kHopperSm, /*blocked_kv=*/true,
                                        /*use_flashinfer_for_decode=*/false, /*mtp_step_num=*/0));
  }
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionHpcRequiresBlockedMultiTokenKv) {
  // Every hpc path reads K/V through the block table, which PagedAttentionLayer only populates
  // when that layout is on. An explicit hpc must throw rather than run on a null block table.
  auto gqa = MakeHpcAttentionModelConfig();
  EXPECT_TRUE(ResolveUseHpcAttention(AttnChoice::HPC, *gqa, "auto", 64, kHopperSm, /*blocked_kv=*/true,
                                     /*use_flashinfer_for_decode=*/false, /*mtp_step_num=*/0));
  EXPECT_ANY_THROW(ResolveUseHpcAttention(AttnChoice::HPC, *gqa, "auto", 64, kHopperSm, /*blocked_kv=*/false,
                                          /*use_flashinfer_for_decode=*/false, /*mtp_step_num=*/0));
  // auto declines instead of throwing.
  EXPECT_FALSE(ResolveUseHpcAttention(AttnChoice::AUTO, *gqa, "auto", 64, kHopperSm, /*blocked_kv=*/false,
                                      /*use_flashinfer_for_decode=*/false, /*mtp_step_num=*/0));
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionAutoYieldsToFlashInfer) {
  // hpc decode is dispatched ahead of FlashInfer, so auto must not take decode away from a
  // deployment that asked for FlashInfer. An explicit hpc still overrides that request.
  auto gqa = MakeHpcAttentionModelConfig();
  EXPECT_FALSE(ResolveUseHpcAttention(AttnChoice::AUTO, *gqa, "auto", 64, kHopperSm, /*blocked_kv=*/true,
                                      /*use_flashinfer_for_decode=*/true, /*mtp_step_num=*/0));
  EXPECT_TRUE(ResolveUseHpcAttention(AttnChoice::HPC, *gqa, "auto", 64, kHopperSm, /*blocked_kv=*/true,
                                     /*use_flashinfer_for_decode=*/true, /*mtp_step_num=*/0));
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionAutoAcceptsGqaModels) {
  EXPECT_TRUE(ResolveAttnAuto(*MakeHpcAttentionModelConfig()));

  // GQA group 4 is the other supported group size.
  auto group4 = MakeHpcAttentionModelConfig();
  group4->num_key_value_heads = 8;
  EXPECT_TRUE(ResolveAttnAuto(*group4));
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionAutoRejectsUnsupportedGeometry) {
  // hpc-ops attention is dim-128 GQA only.
  auto head_dim_64 = MakeHpcAttentionModelConfig();
  head_dim_64->size_per_head = 64;
  EXPECT_FALSE(ResolveAttnAuto(*head_dim_64));

  auto group2 = MakeHpcAttentionModelConfig();
  group2->num_key_value_heads = 16;
  EXPECT_FALSE(ResolveAttnAuto(*group2));

  auto indivisible = MakeHpcAttentionModelConfig();
  indivisible->num_key_value_heads = 5;
  EXPECT_FALSE(ResolveAttnAuto(*indivisible));

  // MLA/DSA models attend through their own kernels.
  auto mla_config = MakeHpcAttentionModelConfig();
  mla_config->mla = &mla_config->mla_config;
  EXPECT_FALSE(ResolveAttnAuto(*mla_config));

  auto dsa_config = MakeHpcAttentionModelConfig();
  dsa_config->dsa = &dsa_config->dsa_config;
  EXPECT_FALSE(ResolveAttnAuto(*dsa_config));
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionAutoRejectsExcludedModelTypes) {
  for (const std::string &type : {"deepseek_v3", "kimi_k2", "glm4_moe"}) {
    auto model_config = MakeHpcAttentionModelConfig();
    model_config->type = type;
    EXPECT_FALSE(ResolveAttnAuto(*model_config)) << "model type " << type << " must not auto-select hpc";
  }
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionAutoAcceptsBothPagedBlockSizes) {
  auto gqa = MakeHpcAttentionModelConfig();
  // The paged kernels are instantiated for block_token_num 32 and 64, fp8_e4m3 included — see
  // LLM_kernels' hpc_attention_test.cu, which checks both against a CPU reference.
  for (size_t block_token_num : {32, 64}) {
    EXPECT_TRUE(ResolveAttnAuto(*gqa, "auto", block_token_num)) << "bf16 kv cache, block " << block_token_num;
    EXPECT_TRUE(ResolveAttnAuto(*gqa, "fp8_e4m3", block_token_num)) << "fp8 kv cache, block " << block_token_num;
  }
}

// A block size the kernels were not instantiated for reaches no kernel at all and leaves the output
// buffer untouched, so this is a hard requirement: `auto` declines, an explicit `hpc` throws rather
// than serving wrong numbers. ksana's default block_token_num is 16, which makes this reachable
// without anyone opting in.
TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionRejectsUnsupportedBlockSize) {
  auto gqa = MakeHpcAttentionModelConfig();
  for (size_t block_token_num : {1, 16, 31, 48, 128, 256}) {
    EXPECT_FALSE(ResolveAttnAuto(*gqa, "auto", block_token_num)) << "block " << block_token_num;
    EXPECT_FALSE(ResolveAttnAuto(*gqa, "fp8_e4m3", block_token_num)) << "block " << block_token_num;
    EXPECT_ANY_THROW(ResolveUseHpcAttention(AttnChoice::HPC, *gqa, "fp8_e4m3", block_token_num, kHopperSm,
                                            /*blocked_kv=*/true, /*use_flashinfer_for_decode=*/false,
                                            /*mtp_step_num=*/0))
        << "explicit hpc must not accept block " << block_token_num;
  }
}

// Likewise for a KV dtype with no kernel behind it.
TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionRejectsFp8E5M2) {
  auto gqa = MakeHpcAttentionModelConfig();
  EXPECT_FALSE(ResolveAttnAuto(*gqa, "fp8_e5m2", /*block_token_num=*/64));
  EXPECT_ANY_THROW(ResolveUseHpcAttention(AttnChoice::HPC, *gqa, "fp8_e5m2", 64, kHopperSm, /*blocked_kv=*/true,
                                          /*use_flashinfer_for_decode=*/false, /*mtp_step_num=*/0));
}

// Decode q_seq_len is 1 + mtp_step_num, and the two decode kernels reach different depths: fp8
// dispatches 1-4, bf16 only 1-3. Past its own bound a kernel launches nothing, so like the block
// size this binds the explicit path too.
TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionBoundsMtpDepthPerKvCacheDtype) {
  auto gqa = MakeHpcAttentionModelConfig();
  // bf16 (static kernel): q_seq_len <= 3.
  EXPECT_TRUE(ResolveAttnAuto(*gqa, "auto", 64, /*mtp_step_num=*/2));
  EXPECT_FALSE(ResolveAttnAuto(*gqa, "auto", 64, /*mtp_step_num=*/3));
  // fp8_e4m3 (dynamic kernel): one step deeper.
  EXPECT_TRUE(ResolveAttnAuto(*gqa, "fp8_e4m3", 64, /*mtp_step_num=*/3));
  EXPECT_FALSE(ResolveAttnAuto(*gqa, "fp8_e4m3", 64, /*mtp_step_num=*/4));

  EXPECT_ANY_THROW(ResolveUseHpcAttention(AttnChoice::HPC, *gqa, "auto", 64, kHopperSm, /*blocked_kv=*/true,
                                          /*use_flashinfer_for_decode=*/false, /*mtp_step_num=*/3));
}

TEST_F(ScheduleConfigParserTest, ResolveUseHpcAttentionAutoRejectsUnsupportedRuntime) {
  auto gqa = MakeHpcAttentionModelConfig();
  // Non-Hopper device (the hpc-ops kernels are compiled for sm90a only).
  EXPECT_FALSE(ResolveAttnAuto(*gqa, "auto", 64, 0, /*sm=*/89));
  EXPECT_FALSE(ResolveAttnAuto(*gqa, "auto", 64, 0, /*sm=*/100));
}

// --- ResolveUseHpcAttention end-to-end through the yaml parser ---
//
// The matrix above calls ResolveUseHpcAttention directly. These drive the whole parse so the wiring
// is covered too: yaml -> ParseScheduleConfig -> UpdateModelConfig -> the resolved
// attn_backend_config.use_hpc_attention that IsUsingHpcAttention() reads at runtime. A mismatch
// between what the resolver decides and what the field ends up holding is invisible to the matrix.

namespace {

// hpc-ops attention auto-selection needs sm90a; elsewhere the parse legitimately resolves to false.
bool IsHopperDevice() {
#ifdef ENABLE_CUDA
  const int sm = GetCurrentDeviceSmVersion();
  return sm >= 90 && sm < 100;
#else
  return false;
#endif
}

}  // namespace

// A GQA model inside the envelope, with flash_attn_impl left at `auto`, must come out of a full
// parse on hpc-ops — for an fp8_e4m3 KV cache as much as for bf16, at either paged block size.
TEST_F(ScheduleConfigParserTest, AutoResolvesToHpcAttentionEndToEnd) {
  if (!IsHopperDevice()) {
    GTEST_SKIP() << "hpc-ops attention auto-selection requires sm90a.";
  }
  for (const std::string &kv_cache_dtype : {"auto", "fp8_e4m3"}) {
    for (size_t block_token_num : {32, 64}) {
      ScheduleConfigParser parser;
      std::string yaml_path = CreateHpcAttentionYamlConfig("auto", block_token_num, kv_cache_dtype);
      ASSERT_FALSE(yaml_path.empty());

      YamlReader yaml_reader;
      ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
      std::string model_dir =
          yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
      ASSERT_FALSE(model_dir.empty());

      auto model_config = LoadModelConfig(model_dir, false);
      model_config->type = "qwen3_moe";
      model_config->size_per_head = 128;
      model_config->head_num = 32;
      model_config->num_key_value_heads = 4;  // GQA group 8

      Status status = parser.ParseScheduleConfig(yaml_reader, *model_config);
      ASSERT_TRUE(status.OK()) << status.GetMessage();
      // Environment::ParseConfig calls this straight after the parse; it is where
      // use_hpc_attention is resolved. (UpdateMembers, which holds the fp8 downgrade guard, is not
      // callable here: its kv_cache_scales.json lookup goes through OptionalFile, which needs a
      // live Python interpreter this binary does not have.)
      ASSERT_TRUE(parser.UpdateModelConfig(*model_config).OK());

      RuntimeConfig runtime_config;
      ASSERT_TRUE(parser.GetRuntimeConfig(runtime_config).OK());
      EXPECT_TRUE(runtime_config.attn_backend_config.use_hpc_attention)
          << "kv_cache=" << kv_cache_dtype << " block_token_num=" << block_token_num;
      // The requested dtype is what the resolve must have seen: it runs before UpdateMembers
      // finalizes kv_cache_dtype_str, and reading the finalized value instead would make the fp8
      // envelope check depend on its own outcome.
      EXPECT_EQ(runtime_config.attn_backend_config.kv_cache_dtype_str, kv_cache_dtype)
          << "kv_cache=" << kv_cache_dtype << " block_token_num=" << block_token_num;
    }
  }
}

// The same parse at the default block_token_num of 16 must NOT land on hpc-ops: no paged kernel is
// instantiated for it. This is the configuration a deployer reaches by changing nothing at all.
TEST_F(ScheduleConfigParserTest, AutoDeclinesHpcAttentionAtDefaultBlockTokenNumEndToEnd) {
  ScheduleConfigParser parser;
  std::string yaml_path = CreateHpcAttentionYamlConfig("auto", /*block_token_num=*/16, "fp8_e4m3");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->type = "qwen3_moe";
  model_config->size_per_head = 128;
  model_config->head_num = 32;
  model_config->num_key_value_heads = 4;

  Status status = parser.ParseScheduleConfig(yaml_reader, *model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  ASSERT_TRUE(parser.UpdateModelConfig(*model_config).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser.GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.attn_backend_config.use_hpc_attention);
}

// An explicit `flash_attn_impl: hpc` at a block size with no kernel behind it fails the parse rather
// than starting up and serving unwritten output buffers.
TEST_F(ScheduleConfigParserTest, ExplicitHpcAttentionFailsParseAtUnsupportedBlockTokenNum) {
  ScheduleConfigParser parser;
  std::string yaml_path = CreateHpcAttentionYamlConfig("hpc", /*block_token_num=*/16, "fp8_e4m3");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->type = "qwen3_moe";
  model_config->size_per_head = 128;
  model_config->head_num = 32;
  model_config->num_key_value_heads = 4;

  ASSERT_TRUE(parser.ParseScheduleConfig(yaml_reader, *model_config).OK());
  EXPECT_ANY_THROW(parser.UpdateModelConfig(*model_config));
}

// prefill_decode_interval 与 bucketed PP balance（pp_multibatch_wb_strategy）互斥：窗口依赖的
// schedule step 不会在该路径推进，启动期必须拒绝。max_pp_batch_num 需要 >1，bucketed 才会保留。
TEST_F(ScheduleConfigParserTest, PrefillDecodeIntervalRejectsBucketedPpBalance) {
  BatchSchedulerConfig batch_config;
  batch_config.scheduler_type = SchedulerType::EVENT_DRIVEN;
  batch_config.prefill_decode_interval = 2;
  batch_config.pp_multibatch_wb_strategy.enable = true;
  parser_->SetBatchSchedulerConfig(batch_config);

  PipelineConfig pipeline_config;
  pipeline_config.world_size = 2;
  EXPECT_ANY_THROW(parser_->SetPipelineConfig(pipeline_config));
}

TEST_F(ScheduleConfigParserTest, PrefillDecodeIntervalAcceptsWithoutBucketedPpBalance) {
  BatchSchedulerConfig batch_config;
  batch_config.scheduler_type = SchedulerType::EVENT_DRIVEN;
  batch_config.prefill_decode_interval = 2;
  batch_config.pp_multibatch_wb_strategy.enable = false;
  parser_->SetBatchSchedulerConfig(batch_config);

  PipelineConfig pipeline_config;
  pipeline_config.world_size = 2;
  EXPECT_NO_THROW(parser_->SetPipelineConfig(pipeline_config));
}

TEST_F(ScheduleConfigParserTest, ConnectorRoleNoneSkipsConnectorParsing) {
  std::string yaml_path = CreateConnectorYamlConfig("none", "localhost:8080");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  Status get_status = parser_->GetConnectorConfigs(connector_config);
  EXPECT_FALSE(get_status.OK()) << "Connector config should not be initialized when role is none";
}

TEST_F(ScheduleConfigParserTest, ConnectorRolePrefillParsesConfig) {
  std::string yaml_path =
      CreateConnectorYamlConfig("prefill", "http://router.example.com:9000", "tcp", "10.0.0.1:8080", "", "my_cluster");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.group_role, GroupRole::PREFILL);
  EXPECT_EQ(connector_config.router_addr, "http://router.example.com:9000");
  EXPECT_EQ(connector_config.inference_addr, "10.0.0.1:8080");
  EXPECT_EQ(connector_config.cluster_name, "my_cluster");
}

TEST_F(ScheduleConfigParserTest, ConnectorRoleDecodeParsesConfig) {
  std::string yaml_path = CreateConnectorYamlConfig("decode", "10.0.0.1:8080");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.group_role, GroupRole::DECODE);
}

TEST_F(ScheduleConfigParserTest, ConnectorRoleBothParsesConfig) {
  std::string yaml_path = CreateConnectorYamlConfig("both", "10.0.0.1:8080");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.group_role, GroupRole::BOTH);
}

TEST_F(ScheduleConfigParserTest, ConnectorUnknownRoleFallsBackToNone) {
  std::string yaml_path = CreateConnectorYamlConfig("invalid_role", "10.0.0.1:8080");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  Status get_status = parser_->GetConnectorConfigs(connector_config);
  EXPECT_FALSE(get_status.OK()) << "Unknown role should fall back to NONE";
}

TEST_F(ScheduleConfigParserTest, ConnectorRoleCaseInsensitive) {
  std::string yaml_path = CreateConnectorYamlConfig("PREFILL", "10.0.0.1:8080");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.group_role, GroupRole::PREFILL);
}

TEST_F(ScheduleConfigParserTest, RouterAddrHostPortGetHttpPrepended) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "10.0.0.1:8080");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.router_addr, "http://10.0.0.1:8080");
}

TEST_F(ScheduleConfigParserTest, RouterAddrWithSchemeKeptAsIs) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "https://router.example.com:9000");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.router_addr, "https://router.example.com:9000");
}

TEST_F(ScheduleConfigParserTest, RouterAddrEmptyIsAccepted) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  Status get_status = parser_->GetConnectorConfigs(connector_config);
  EXPECT_FALSE(get_status.OK()) << "Empty router_addr should not pass GetConnectorConfigs check";
}

TEST_F(ScheduleConfigParserTest, RouterAddrMissingColonWarns) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "nocolonhere");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.router_addr, "http://nocolonhere");
}

TEST_F(ScheduleConfigParserTest, RouterAddrColonAtStartWarns) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", ":8080");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.router_addr, "http://:8080");
}

TEST_F(ScheduleConfigParserTest, RouterAddrColonAtEndWarns) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "host:");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.router_addr, "http://host:");
}

TEST_F(ScheduleConfigParserTest, RouterAddrPortOutOfRangeWarns) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "host:99999");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.router_addr, "http://host:99999");
}

TEST_F(ScheduleConfigParserTest, RouterAddrPortZeroWarns) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "host:0");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.router_addr, "http://host:0");
}

TEST_F(ScheduleConfigParserTest, RouterAddrNonNumericPortWarns) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "host:abc");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.router_addr, "http://host:abc");
}

TEST_F(ScheduleConfigParserTest, RouterAddrValidPortInRange) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "myhost:443");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.router_addr, "http://myhost:443");
}

TEST_F(ScheduleConfigParserTest, ConnectorCommunicationTypeNccl) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "host:8080", "nccl");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.communication_type, CommunicationType::NCCL);
}

TEST_F(ScheduleConfigParserTest, ConnectorCommunicationTypeZmq) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "host:8080", "zmq");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.communication_type, CommunicationType::ZMQ);
}

TEST_F(ScheduleConfigParserTest, ConnectorCommunicationTypeDefaultIsTcp) {
  std::string yaml_path = CreateConnectorYamlConfig("prefill", "host:8080", "unknown_type");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.communication_type, CommunicationType::TCP);
}

TEST_F(ScheduleConfigParserTest, ConnectorAllFieldsParsedCorrectly) {
  std::string yaml_path =
      CreateConnectorYamlConfig("decode", "10.0.0.1:9090", "zmq", "10.0.0.2:7070", "10.0.0.3:6060", "test_cluster");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig connector_config;
  ASSERT_TRUE(parser_->GetConnectorConfigs(connector_config).OK());
  EXPECT_EQ(connector_config.group_role, GroupRole::DECODE);
  EXPECT_EQ(connector_config.router_addr, "http://10.0.0.1:9090");
  EXPECT_EQ(connector_config.inference_addr, "10.0.0.2:7070");
  EXPECT_EQ(connector_config.coordinator_addr, "10.0.0.3:6060");
  EXPECT_EQ(connector_config.cluster_name, "test_cluster");
  EXPECT_EQ(connector_config.communication_type, CommunicationType::ZMQ);
}

// Prefix cache 与 split fuse 配置解耦：split_fuse 不再依赖 prefix cache 开关。
TEST_F(ScheduleConfigParserTest, SplitFuseOnlyPreservesSplitFuseAndEnablesRuntimePrefixPath) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/false, /*split_fuse_token_num=*/256);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_FALSE(cache_config.enable_prefix_caching);

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 256u);

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.enable_prefix_caching);
}

TEST_F(ScheduleConfigParserTest, PrefixCacheOnlyEnablesRuntimePrefixPath) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/0);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(cache_config.enable_prefix_caching);

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 0u);

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.enable_prefix_caching);
}

TEST_F(ScheduleConfigParserTest, PrefixCacheAndSplitFuseBothDisabled) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/false, /*split_fuse_token_num=*/0);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_FALSE(cache_config.enable_prefix_caching);

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 0u);

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.enable_prefix_caching);
}

TEST_F(ScheduleConfigParserTest, PrefixCacheAndSplitFuseBothEnabled) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/256);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(cache_config.enable_prefix_caching);

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 256u);

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.enable_prefix_caching);
}

TEST_F(ScheduleConfigParserTest, PdV2PrefillPreservesSplitFuseWithPrefixCache) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files_.push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
  temp_dirs_.push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
  std::filesystem::create_directory(model_dir);

  std::ofstream file(temp_file_path);
  ASSERT_TRUE(file.is_open());
  file << "setting:\n";
  file << "  global:\n";
  file << "    tensor_para_size: 1\n";
  file << "  batch_scheduler:\n";
  file << "    scheduler_type: 1\n";  // EVENT_DRIVEN — required for backend=v2.
  file << "    max_token_len: 4096\n";
  file << "    max_step_tokens: 4096\n";
  file << "    max_batch_size: 32\n";
  file << "    enable_auto_prefix_cache: true\n";
  file << "    split_fuse_token_num: 256\n";
  file << "  block_manager:\n";
  file << "    block_token_num: 16\n";
  file << "    reserved_device_memory_ratio: 0.01\n";
  file << "  connector:\n";
  file << "    group_role: prefill\n";
  file << "    backend: v2\n";
  file << "    cluster_name: pd_v2_test_cluster\n";
  file << "    inference_addr: \"127.0.0.1:18091\"\n";
  file << "    router_addr: \"http://127.0.0.1:9080\"\n";
  file << "    metadata_addr: \"redis://127.0.0.1:6379\"\n";
  file << "model_spec:\n";
  file << "  base_model:\n";
  file << "    model_dir: \"" << model_dir.string() << "\"\n";
  file.close();

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(temp_file_path.string()).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  ConnectorConfig cc;
  ASSERT_TRUE(parser_->GetConnectorConfigs(cc).OK());
  EXPECT_TRUE(cc.is_pd_v2);
  EXPECT_EQ(cc.group_role, GroupRole::PREFILL);

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 256u)
      << "split_fuse_token_num should be preserved for pd_v2 Prefill (dispatcher gates KV write on "
         "is_last_prefill_step)";
}

// ==================== GlobalCacheConnector 配置解析测试 ====================

TEST_F(ScheduleConfigParserTest, GlobalCacheConnectorNotConfigured) {
  // 默认 YAML 中没有 global_cache_connector 段
  std::string yaml_path = CreateConnectorYamlConfig("none");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK());

  GlobalCacheConnectorConfig config;
  Status get_status = parser_->GetGlobalCacheConnectorConfig(config);
  EXPECT_FALSE(get_status.OK()) << "Should fail when endpoint is not configured";
}

TEST_F(ScheduleConfigParserTest, GlobalCacheConnectorFullConfig) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files_.push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
  temp_dirs_.push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
  std::filesystem::create_directory(model_dir);

  std::ofstream file(temp_file_path);
  ASSERT_TRUE(file.is_open());

  file << "setting:\n";
  file << "  global:\n";
  file << "    tensor_para_size: 1\n";
  file << "  batch_scheduler:\n";
  file << "    max_token_len: 4096\n";
  file << "    max_step_tokens: 4096\n";
  file << "    max_batch_size: 32\n";
  file << "  block_manager:\n";
  file << "    block_token_num: 16\n";
  file << "    reserved_device_memory_ratio: 0.01\n";
  file << "  global_cache_connector:\n";
  file << "    service_endpoint: \"10.0.0.1:12345\"\n";
  file << "    backend_type: mooncake\n";
  file << "    timeout_ms: 3000\n";
  file << "    max_retry: 5\n";
  file << "    fetch_thread_num: 8\n";
  file << "    role: prefill\n";
  file << "    protocol: rdma\n";
  file << "    rdma_devices: mlx5_0\n";
  file << "    master_server_addr: \"10.0.0.2:50051\"\n";
  file << "    local_buffer_size: 33554432\n";
  file << "model_spec:\n";
  file << "  base_model:\n";
  file << "    model_dir: \"" << model_dir.string() << "\"\n";
  file.close();

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(temp_file_path.string()).OK());
  auto model_config = MakeDenseModelConfig();

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  GlobalCacheConnectorConfig config;
  Status get_status = parser_->GetGlobalCacheConnectorConfig(config);
  ASSERT_TRUE(get_status.OK()) << get_status.GetMessage();

  EXPECT_EQ(config.service_endpoint, "10.0.0.1:12345");
  EXPECT_EQ(config.backend_type, "mooncake");
  EXPECT_EQ(config.timeout_ms, 3000);
  EXPECT_EQ(config.max_retry, 5);
  EXPECT_EQ(config.fetch_thread_num, 8);
  EXPECT_EQ(parser_->GetLongTaskThreadNum(), 8);  // 默认 long_task=4，与 fetch=8 对齐到 8
  EXPECT_EQ(config.role, "prefill");
  EXPECT_EQ(config.protocol, "rdma");
  EXPECT_EQ(config.rdma_devices, "mlx5_0");
  EXPECT_EQ(config.master_server_addr, "10.0.0.2:50051");
  EXPECT_EQ(config.local_buffer_size, 33554432u);
}

TEST_F(ScheduleConfigParserTest, GlobalCacheConnectorDefaults) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files_.push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
  temp_dirs_.push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
  std::filesystem::create_directory(model_dir);

  std::ofstream file(temp_file_path);
  ASSERT_TRUE(file.is_open());

  file << "setting:\n";
  file << "  global:\n";
  file << "    tensor_para_size: 1\n";
  file << "  batch_scheduler:\n";
  file << "    max_token_len: 4096\n";
  file << "    max_step_tokens: 4096\n";
  file << "    max_batch_size: 32\n";
  file << "  block_manager:\n";
  file << "    block_token_num: 16\n";
  file << "    reserved_device_memory_ratio: 0.01\n";
  file << "  global_cache_connector:\n";
  file << "    service_endpoint: \"localhost:9999\"\n";
  file << "model_spec:\n";
  file << "  base_model:\n";
  file << "    model_dir: \"" << model_dir.string() << "\"\n";
  file.close();

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(temp_file_path.string()).OK());
  auto model_config = MakeDenseModelConfig();

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  GlobalCacheConnectorConfig config;
  ASSERT_TRUE(parser_->GetGlobalCacheConnectorConfig(config).OK());

  EXPECT_EQ(config.service_endpoint, "localhost:9999");
  EXPECT_EQ(config.backend_type, "mooncake");
  // get 超时默认 1500 -> 2000ms：commit cd48444b8「get/put 超时预算改为按工作量推导，
  // 默认值大幅下调」，实际预算由 budget_* 模型算出，本字段只是硬上限。
  EXPECT_EQ(config.timeout_ms, global_cache_defaults::kGetTimeoutMs);
  EXPECT_EQ(config.max_retry, 3);
  EXPECT_EQ(config.fetch_thread_num, global_cache_defaults::kFetchThreadNum);
  EXPECT_EQ(parser_->GetLongTaskThreadNum(), 8);
  EXPECT_EQ(config.role, "");
  EXPECT_EQ(config.protocol, "tcp");
  EXPECT_EQ(config.rdma_devices, "");
  EXPECT_EQ(config.master_server_addr, "127.0.0.1:50051");
  EXPECT_EQ(config.local_buffer_size, global_cache_defaults::kLocalBufferSize);
  EXPECT_EQ(config.swa_tail_block_num, global_cache_defaults::kSwaTailBlockNum);
  EXPECT_EQ(config.budget_min_ms, global_cache_defaults::kBudgetMinMs);
}

TEST_F(ScheduleConfigParserTest, LongTaskAndFetchThreadNumAlignToMax) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files_.push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
  temp_dirs_.push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
  std::filesystem::create_directory(model_dir);

  std::ofstream file(temp_file_path);
  ASSERT_TRUE(file.is_open());

  file << "setting:\n";
  file << "  global:\n";
  file << "    tensor_para_size: 1\n";
  file << "  batch_scheduler:\n";
  file << "    max_token_len: 4096\n";
  file << "    max_step_tokens: 4096\n";
  file << "    max_batch_size: 32\n";
  file << "  block_manager:\n";
  file << "    block_token_num: 16\n";
  file << "    reserved_device_memory_ratio: 0.01\n";
  file << "  ipc:\n";
  file << "    long_task_thread_num: 8\n";
  file << "  global_cache_connector:\n";
  file << "    service_endpoint: \"localhost:9999\"\n";
  file << "    fetch_thread_num: 4\n";
  file << "model_spec:\n";
  file << "  base_model:\n";
  file << "    model_dir: \"" << model_dir.string() << "\"\n";
  file.close();

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(temp_file_path.string()).OK());
  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  GlobalCacheConnectorConfig config;
  ASSERT_TRUE(parser_->GetGlobalCacheConnectorConfig(config).OK());
  EXPECT_EQ(config.fetch_thread_num, 8);
  EXPECT_EQ(parser_->GetLongTaskThreadNum(), 8);
}

TEST_F(ScheduleConfigParserTest, LongTaskThreadNumParsedWithoutGlobalCache) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files_.push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
  temp_dirs_.push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
  std::filesystem::create_directory(model_dir);

  std::ofstream file(temp_file_path);
  ASSERT_TRUE(file.is_open());

  file << "setting:\n";
  file << "  global:\n";
  file << "    tensor_para_size: 1\n";
  file << "  batch_scheduler:\n";
  file << "    max_token_len: 4096\n";
  file << "    max_step_tokens: 4096\n";
  file << "    max_batch_size: 32\n";
  file << "  block_manager:\n";
  file << "    block_token_num: 16\n";
  file << "    reserved_device_memory_ratio: 0.01\n";
  file << "  ipc:\n";
  file << "    long_task_thread_num: 8\n";
  file << "model_spec:\n";
  file << "  base_model:\n";
  file << "    model_dir: \"" << model_dir.string() << "\"\n";
  file.close();

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(temp_file_path.string()).OK());
  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  // 未配 global cache 时 fetch 仍为结构体默认 4，与 long_task=8 对齐后两侧均为 8。
  EXPECT_EQ(parser_->GetLongTaskThreadNum(), 8);
  GlobalCacheConnectorConfig unused_config;
  EXPECT_FALSE(parser_->GetGlobalCacheConnectorConfig(unused_config).OK());
}

// ==================== ipc write_timeout_ms 配置解析测试 ====================

namespace {

// 生成只含最小必填项的 schedule yaml，可选写入 setting.ipc.write_timeout_ms。
std::string MakeIpcWriteTimeoutYaml(const std::string& filename, const std::string& model_dir, bool with_timeout,
                                    int write_timeout_ms) {
  std::filesystem::path temp_file_path = std::filesystem::path(filename);
  std::ofstream file(temp_file_path);
  if (!file.is_open()) {
    return "";
  }

  file << "setting:\n";
  file << "  global:\n";
  file << "    tensor_para_size: 1\n";
  file << "  batch_scheduler:\n";
  file << "    max_token_len: 4096\n";
  file << "    max_step_tokens: 4096\n";
  file << "    max_batch_size: 32\n";
  file << "  block_manager:\n";
  file << "    block_token_num: 16\n";
  file << "    reserved_device_memory_ratio: 0.01\n";
  file << "  ipc:\n";
  if (with_timeout) {
    file << "    write_timeout_ms: " << write_timeout_ms << "\n";
  } else {
    file << "    long_task_thread_num: 4\n";
  }
  file << "model_spec:\n";
  file << "  base_model:\n";
  file << "    model_dir: \"" << model_dir << "\"\n";
  file.close();
  return temp_file_path.string();
}

}  // namespace

// 未配置 write_timeout_ms 时使用 30 分钟（1800000ms）默认值。
TEST_F(ScheduleConfigParserTest, IpcWriteTimeoutMsDefaultsTo30Minutes) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files_.push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
  temp_dirs_.push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
  std::filesystem::create_directory(model_dir);

  std::string yaml_path = MakeIpcWriteTimeoutYaml(temp_file_path.string(), model_dir.string(), false, 0);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  EXPECT_EQ(parser_->GetIpcWriteTimeoutMs(), 30 * 60 * 1000);
}

// 配置 write_timeout_ms 时应原样解析，线上通过 yaml 而非环境变量传参。
TEST_F(ScheduleConfigParserTest, IpcWriteTimeoutMsParsedFromYaml) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files_.push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
  temp_dirs_.push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
  std::filesystem::create_directory(model_dir);

  std::string yaml_path = MakeIpcWriteTimeoutYaml(temp_file_path.string(), model_dir.string(), true, 5000);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  EXPECT_EQ(parser_->GetIpcWriteTimeoutMs(), 5000);
}

// write_timeout_ms <= 0 表示保留无限等待语义，解析后原样保留。
TEST_F(ScheduleConfigParserTest, IpcWriteTimeoutMsNonPositiveKeepsUnlimited) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files_.push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
  temp_dirs_.push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
  std::filesystem::create_directory(model_dir);

  std::string yaml_path = MakeIpcWriteTimeoutYaml(temp_file_path.string(), model_dir.string(), true, 0);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  EXPECT_EQ(parser_->GetIpcWriteTimeoutMs(), 0);
}

// 非法 write_timeout_ms（非整数 / 超出 int 范围）应降级为默认值而不是让整个配置解析抛异常。
namespace {

// 生成带原始 write_timeout_ms 文本的 schedule yaml（用于非法值用例）。
std::string MakeIpcWriteTimeoutRawYaml(const std::string& filename, const std::string& model_dir,
                                       const std::string& raw_value) {
  std::filesystem::path temp_file_path = std::filesystem::path(filename);
  std::ofstream file(temp_file_path);
  if (!file.is_open()) {
    return "";
  }
  file << "setting:\n";
  file << "  global:\n";
  file << "    tensor_para_size: 1\n";
  file << "  batch_scheduler:\n";
  file << "    max_token_len: 4096\n";
  file << "    max_step_tokens: 4096\n";
  file << "    max_batch_size: 32\n";
  file << "  block_manager:\n";
  file << "    block_token_num: 16\n";
  file << "    reserved_device_memory_ratio: 0.01\n";
  file << "  ipc:\n";
  file << "    write_timeout_ms: " << raw_value << "\n";
  file << "model_spec:\n";
  file << "  base_model:\n";
  file << "    model_dir: \"" << model_dir << "\"\n";
  file.close();
  return temp_file_path.string();
}

}  // namespace

TEST_F(ScheduleConfigParserTest, IpcWriteTimeoutMsInvalidTextFallsBackToDefault) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files_.push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
  temp_dirs_.push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
  std::filesystem::create_directory(model_dir);

  std::string yaml_path = MakeIpcWriteTimeoutRawYaml(temp_file_path.string(), model_dir.string(), "30s");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  // 关键点：非法值不得抛出异常，整体解析仍成功。
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  EXPECT_EQ(parser_->GetIpcWriteTimeoutMs(), 30 * 60 * 1000);
}

TEST_F(ScheduleConfigParserTest, IpcWriteTimeoutMsOverflowFallsBackToDefault) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files_.push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
  temp_dirs_.push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) std::filesystem::remove_all(model_dir);
  std::filesystem::create_directory(model_dir);

  std::string yaml_path =
      MakeIpcWriteTimeoutRawYaml(temp_file_path.string(), model_dir.string(), "99999999999999");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  EXPECT_EQ(parser_->GetIpcWriteTimeoutMs(), 30 * 60 * 1000);
}

// ==================== swa_block_num_ratio 配置解析与自动调整测试 ====================

// 未配置比例时使用 0.1，不依赖模型是否启用 SWA。
TEST_F(ScheduleConfigParserTest, SwaBlockNumRatioDefaultsToTenPercentWhenNotConfigured) {
  // 测试辅助函数以 -1 表示省略 YAML 配置，解析时应使用默认比例 0.1。
  std::string yaml_path = CreateTempYamlConfigWithSwa(-1.0f);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  // Non-SWA model: use_dsv4_attn=false, sliding_window=0
  // num_key_value_heads=1 bypasses the divisibility check in UpdateModelConfig.
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = nullptr;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_FLOAT_EQ(batch_config.swa_block_num_ratio, 0.1f)
      << "swa_block_num_ratio should default to 0.1 when not configured in YAML";
}

// Test: swa_block_num_ratio is read from YAML when explicitly set.
TEST_F(ScheduleConfigParserTest, SwaBlockNumRatioReadFromYaml) {
  // Explicitly set swa_block_num_ratio to 0.3 in YAML
  std::string yaml_path = CreateTempYamlConfigWithSwa(0.3f);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = nullptr;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_FLOAT_EQ(batch_config.swa_block_num_ratio, 0.3f) << "swa_block_num_ratio should be the value read from YAML";
}

TEST_F(ScheduleConfigParserTest, KunlunDummyBlockNumDefaultsToOneWhenNotConfigured) {
  std::string yaml_path = CreateTempYamlConfigWithSwa(-1.0f);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_EQ(cache_config.kunlun_dummy_block_num, 1u)
      << "kunlun_dummy_block_num should default to 1 (physical 0 reserved for ATB pad)";
}

TEST_F(ScheduleConfigParserTest, KunlunDummyBlockNumReadFromYaml) {
  std::string yaml_path = CreateTempYamlConfigWithSwa(-1.0f, false, false, -1.0f, /*kunlun_dummy_block_num=*/2);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_EQ(cache_config.kunlun_dummy_block_num, 2u);
}

TEST_F(ScheduleConfigParserTest, KunlunDummyBlockNumZeroClampedToOne) {
  std::string yaml_path = CreateTempYamlConfigWithSwa(-1.0f, false, false, -1.0f, /*kunlun_dummy_block_num=*/0);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_EQ(cache_config.kunlun_dummy_block_num, 1u)
      << "kunlun_dummy_block_num==0 must clamp to 1 because unused columns pad ATB page 0";
}

TEST_F(ScheduleConfigParserTest, NonContiguousSwaModeDefaultsToFalseWhenNotConfigured) {
  std::string yaml_path = CreateTempYamlConfigWithSwa(-1.0f);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_FALSE(cache_config.enable_non_contiguous_swa_mode);
}

TEST_F(ScheduleConfigParserTest, NonContiguousSwaModeReadFromYaml) {
  std::string yaml_path = CreateTempYamlConfigWithSwa(-1.0f, true, true);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_TRUE(cache_config.enable_non_contiguous_swa_mode);
}

// SWA 模型未配置比例时也使用默认值 0.1。
TEST_F(ScheduleConfigParserTest, SwaBlockNumRatioDefaultsToTenPercentForSwaModel) {
  // Omit swa_block_num_ratio from YAML
  std::string yaml_path = CreateTempYamlConfigWithSwa(-1.0f);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  // SWA model: use_dsv4_attn=true, sliding_window > 0
  // num_key_value_heads=1 bypasses the divisibility check in UpdateModelConfig.
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;
  model_config->dsv4_attn_config.sliding_window = 4096;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_FLOAT_EQ(batch_config.swa_block_num_ratio, 0.1f)
      << "swa_block_num_ratio should default to 0.1 for SWA model when not configured";
}

TEST_F(ScheduleConfigParserTest, AutomaticSwaResolvesRatioOnceAndUsesProportionalAllocation) {
  const auto path = CreateTempYamlConfigWithSwa(-1.0f, false, false, -1.0f, -1, true);
  YamlReader reader;
  ASSERT_TRUE(reader.LoadFile(path).OK());
  auto model = MakeDenseModelConfig();
  model->num_key_value_heads = 1;
  model->dsv4_attn = &model->dsv4_attn_config;
  model->dsv4_attn_config.sliding_window = 128;
  ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model).OK());
  CacheManagerConfig cache;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache).OK());
  cache.enable_prefix_caching = true;
  cache.enable_request_private_swa = true;
  cache.block_token_num = 256;
  parser_->SetCacheManagerConfig(cache);
  BatchSchedulerConfig batch;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch).OK());
  EXPECT_FLOAT_EQ(batch.swa_block_num_ratio, -1.0f);
  batch.max_batch_size = 16;
  batch.max_pp_batch_num = 1;
  batch.max_step_token_num = 12288;
  batch.launch_block_threshold = 0;
  batch.enable_async = true;
  batch.enable_executor_build_ahead = false;
  batch.mtp_step_num = 5;
  parser_->SetBatchSchedulerConfig(batch);
  BlockManagerConfig block;
  block.block_device_memory_ratio = 1.0;
  block.block_host_memory_factor = 0;
  block.device_allocator_config.block_size = 10;
  block.device_allocator_config.block_token_num = 256;
  block.host_allocator_config.block_size = 10;
  block.swa_device_allocator_config.block_size = 100;
  parser_->SetBlockManagerConfig(block);
  constexpr size_t bytes = 1000000;
  // 自动目标为 225 页；此处使用 10/100 字节的小页，整数成本向上取整后保留 209 页。
  ASSERT_TRUE(parser_->CalculateBlockNumber(bytes, bytes).OK());
  BlockManagerConfig actual;
  ASSERT_TRUE(parser_->GetBlockManagerConfig(actual).OK());
  EXPECT_EQ(actual.swa_device_allocator_config.blocks_num, 209u);
  EXPECT_EQ(actual.device_allocator_config.blocks_num, 90899u);
  BatchSchedulerConfig resolved_batch;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(resolved_batch).OK());
  EXPECT_GT(resolved_batch.swa_block_num_ratio, 0.0f);
  const float resolved_ratio = resolved_batch.swa_block_num_ratio;
  EXPECT_LE((actual.device_allocator_config.blocks_num + 1) * block.device_allocator_config.block_size +
                (actual.swa_device_allocator_config.blocks_num + 1) * block.swa_device_allocator_config.block_size,
            bytes);
  // 后续调用复用已写回的比例，不再保留 -1 或重新计算自动需求。
  ASSERT_TRUE(parser_->CalculateBlockNumber(bytes, bytes).OK());
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(resolved_batch).OK());
  EXPECT_FLOAT_EQ(resolved_batch.swa_block_num_ratio, resolved_ratio);
  ASSERT_TRUE(parser_->GetBlockManagerConfig(actual).OK());
  EXPECT_LE((actual.device_allocator_config.blocks_num + 1) * block.device_allocator_config.block_size +
                (actual.swa_device_allocator_config.blocks_num + 1) * block.swa_device_allocator_config.block_size,
            bytes);
  auto env = Singleton<Environment>::GetInstance();
  PipelineConfig original_pipeline;
  ASSERT_TRUE(env->GetPipelineConfig(original_pipeline).OK());
  PipelineConfig pipeline = original_pipeline;
  pipeline.device_block_num = 90000;
  env->SetPipelineConfig(pipeline);
  EXPECT_TRUE(parser_->ResetPipelineBlockNumber().OK());
  EXPECT_TRUE(parser_->GetBlockManagerConfig(actual).OK());
  EXPECT_EQ(actual.device_allocator_config.blocks_num, 90000u);
  EXPECT_EQ(actual.swa_device_allocator_config.blocks_num, 207u);
  EXPECT_LE((actual.device_allocator_config.blocks_num + 1) * block.device_allocator_config.block_size +
                (actual.swa_device_allocator_config.blocks_num + 1) * block.swa_device_allocator_config.block_size,
            bytes);
  pipeline.device_block_num = 12300;
  env->SetPipelineConfig(pipeline);
  EXPECT_THROW(parser_->ResetPipelineBlockNumber(), std::runtime_error);
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(resolved_batch).OK());
  EXPECT_FLOAT_EQ(resolved_batch.swa_block_num_ratio, resolved_ratio);
  env->SetPipelineConfig(original_pipeline);
  // batch 翻倍增加活跃窗口和 Prefix 余量；step 翻倍增加在途页。
  batch.max_batch_size = 32;
  parser_->SetBatchSchedulerConfig(batch);
  ASSERT_TRUE(parser_->CalculateBlockNumber(bytes, bytes).OK());
  ASSERT_TRUE(parser_->GetBlockManagerConfig(actual).OK());
  EXPECT_EQ(actual.swa_device_allocator_config.blocks_num, 332u);
  batch.max_batch_size = 16;
  batch.max_step_token_num = 24576;
  parser_->SetBatchSchedulerConfig(batch);
  ASSERT_TRUE(parser_->CalculateBlockNumber(bytes, bytes).OK());
  ASSERT_TRUE(parser_->GetBlockManagerConfig(actual).OK());
  EXPECT_EQ(actual.swa_device_allocator_config.blocks_num, 301u);
  parser_->SetBatchSchedulerConfig(batch);
  EXPECT_THROW(parser_->CalculateBlockNumber(100, 100), std::runtime_error);
  // 显式正比例优先；direct cache 中 -1 使用默认比例回退。
  batch.swa_block_num_ratio = 0.25f;
  parser_->SetBatchSchedulerConfig(batch);
  ASSERT_TRUE(parser_->CalculateBlockNumber(bytes, bytes).OK());
  ASSERT_TRUE(parser_->GetBlockManagerConfig(actual).OK());
  EXPECT_EQ(actual.device_allocator_config.blocks_num, 28568u);
  EXPECT_EQ(actual.swa_device_allocator_config.blocks_num, 7142u);
  batch.swa_block_num_ratio = -1.0f;
  parser_->SetBatchSchedulerConfig(batch);
  cache.enable_prefix_caching = false;
  parser_->SetCacheManagerConfig(cache);
  ASSERT_TRUE(parser_->CalculateBlockNumber(bytes, bytes).OK());
  ASSERT_TRUE(parser_->GetBlockManagerConfig(actual).OK());
  EXPECT_EQ(actual.device_allocator_config.blocks_num, 47613u);
  EXPECT_EQ(actual.swa_device_allocator_config.blocks_num, 4761u);
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(resolved_batch).OK());
  EXPECT_FLOAT_EQ(resolved_batch.swa_block_num_ratio, 0.1f);
}

TEST_F(ScheduleConfigParserTest, SwaBlockNumRatioRejectsNegativeValuesExceptMinusOne) {
  const auto path = CreateTempYamlConfigWithSwa(-0.5f, false, false, -1.0f, -1, true);
  YamlReader reader;
  ASSERT_TRUE(reader.LoadFile(path).OK());
  auto model = MakeDenseModelConfig();
  model->num_key_value_heads = 1;
  EXPECT_THROW(parser_->ParseScheduleConfig(reader, *model), std::runtime_error);
}

// Test: when the model has SWA but swa_block_num_ratio is explicitly set to a
// non-zero value in YAML, UpdateModelConfig must NOT override it.
TEST_F(ScheduleConfigParserTest, SwaBlockNumRatioExplicitNonZeroPreservedForSwaModel) {
  // Explicitly set swa_block_num_ratio to 0.25 in YAML
  std::string yaml_path = CreateTempYamlConfigWithSwa(0.25f);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  // SWA model; num_key_value_heads=1 bypasses the divisibility check.
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;
  model_config->dsv4_attn_config.sliding_window = 4096;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_FLOAT_EQ(batch_config.swa_block_num_ratio, 0.25f)
      << "Explicit non-zero swa_block_num_ratio should not be overridden by auto-adjustment";
}

// 显式配置为 0 时回退到默认比例 0.1；-1 仍表示自动预算。
TEST_F(ScheduleConfigParserTest, SwaBlockNumRatioExplicitZeroCorrectedToDefault) {
  // Explicitly set swa_block_num_ratio to 0 in YAML
  std::string yaml_path = CreateTempYamlConfigWithSwa(0.0f);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  // SWA model; num_key_value_heads=1 bypasses the divisibility check.
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;
  model_config->dsv4_attn_config.sliding_window = 4096;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_FLOAT_EQ(batch_config.swa_block_num_ratio, 0.1f)
      << "swa_block_num_ratio=0 in YAML should be corrected to the default 0.1";
}

TEST_F(ScheduleConfigParserTest, MambaBlockNumDerivedFromDeviceBlocks) {
  // Same derivation as SWA: mamba_block_num = device_blocks_num * ratio,
  // with the mamba pool memory cost folded into each KV block.
  BlockManagerConfig block_config;
  block_config.block_device_memory_ratio = 1.0f;
  block_config.reserved_device_memory_ratio = 0.01f;
  block_config.block_host_memory_factor = 0.0f;
  block_config.device_allocator_config.block_size = 10;
  block_config.device_allocator_config.block_token_num = 1;
  block_config.host_allocator_config.block_size = 10;
  block_config.mamba_device_allocator_config.block_size = 100;
  parser_->SetBlockManagerConfig(block_config);

  BatchSchedulerConfig batch_config;
  batch_config.launch_block_threshold = 0;
  batch_config.mamba_block_num_ratio = 0.5f;
  parser_->SetBatchSchedulerConfig(batch_config);

  ASSERT_TRUE(parser_->CalculateBlockNumber(/*device_free=*/1000, /*device_total=*/1000).OK());
  ASSERT_TRUE(parser_->GetBlockManagerConfig(block_config).OK());
  // 主 KV 和 Mamba 各预留一页，剩余 890 字节；每对页占 60 字节。
  EXPECT_EQ(block_config.device_allocator_config.blocks_num, 14u);
  EXPECT_EQ(block_config.mamba_device_allocator_config.blocks_num, 7u);
}

TEST_F(ScheduleConfigParserTest, MambaLayoutPropagatesBlockSize) {
  class TestModelCacheLayout : public BaseModelCacheLayout {
   public:
    TestModelCacheLayout() {
      RegisterBlockCacheLayout("kv-cache", std::make_shared<MambaBlockCacheLayout>(64));
      RegisterBlockCacheLayout("mamba-state", std::make_shared<MambaBlockCacheLayout>(200));
    }
  };

  auto model_config = MakeDenseModelConfig();
  model_config->num_layer = 2;
  ASSERT_TRUE(parser_->InitializeBlockManagerConfig(*model_config, std::make_shared<TestModelCacheLayout>()).OK());

  BlockManagerConfig block_config;
  ASSERT_TRUE(parser_->GetBlockManagerConfig(block_config).OK());
  EXPECT_EQ(block_config.mamba_device_allocator_config.block_size, 200u);
}

TEST_F(ScheduleConfigParserTest, KvCacheLayoutPropagatesBlockMetadata) {
  class TestBlockCacheLayout : public BaseBlockCacheLayout {
   public:
    size_t GetBlockCacheSize() override { return 64; }
    size_t GetLayerNumPerBlock() override { return 17; }
  };

  class TestModelCacheLayout : public BaseModelCacheLayout {
   public:
    TestModelCacheLayout() { RegisterBlockCacheLayout("kv-cache", std::make_shared<TestBlockCacheLayout>()); }
  };

  auto model_config = MakeDenseModelConfig();
  model_config->num_layer = 2;
  ASSERT_TRUE(parser_->InitializeBlockManagerConfig(*model_config, std::make_shared<TestModelCacheLayout>()).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.attn_backend_config.block_size, 64u);
  EXPECT_EQ(runtime_config.attn_backend_config.layer_num_per_block, 17u);
}

TEST_F(ScheduleConfigParserTest, MambaBlockNumRatioReadFromYaml) {
  std::string yaml_path = CreateTempYamlConfigWithSwa(/*swa_block_num_ratio=*/-1.0f,
                                                      /*enable_non_contiguous_swa_mode=*/false,
                                                      /*has_enable_non_contiguous_swa_mode=*/false,
                                                      /*mamba_block_num_ratio=*/0.25f);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  EXPECT_FLOAT_EQ(batch_config.mamba_block_num_ratio, 0.25f);
}

TEST_F(ScheduleConfigParserTest, NonMambaModelAllowsDisabledMambaBlockNumRatio) {
  std::string yaml_path = CreateTempYamlConfigWithSwa(/*swa_block_num_ratio=*/-1.0f,
                                                      /*enable_non_contiguous_swa_mode=*/false,
                                                      /*has_enable_non_contiguous_swa_mode=*/false,
                                                      /*mamba_block_num_ratio=*/0.0f);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;

  Status status;
  EXPECT_NO_THROW(status = parser_->ParseScheduleConfig(yaml_reader, *model_config));
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  EXPECT_FLOAT_EQ(batch_config.mamba_block_num_ratio, 0.0f);
}

// max_chunked_kv_tokens 设置逻辑: 默认→max_step_token_num, 显式设置→保留, 小于 max_token_len→clamp.
TEST_F(ScheduleConfigParserTest, MaxChunkedKvTokensConfig) {
  auto run = [this](size_t yaml_value, size_t expected) {
    std::string yaml_path = CreateTempYamlConfig(false, 0, false, yaml_value);
    EXPECT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    EXPECT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    std::string model_dir =
        yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
    auto model_config = MakeDenseModelConfig();
    model_config->num_key_value_heads = 1;      // bypass TP divisibility check
    model_config->max_training_seq_len = 4096;  // prevent max_token_len from being reduced to 0
    EXPECT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
    EXPECT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
    BatchSchedulerConfig batch_config;
    parser_->GetBatchSchedulerConfig(batch_config);
    RuntimeConfig runtime_config;
    EXPECT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
    EXPECT_EQ(batch_config.max_chunked_kv_tokens, expected);
    EXPECT_EQ(runtime_config.max_chunked_kv_tokens, expected);
  };

  run(0, 4096u);     // 未设置→回退为 max_step_token_num
  run(8192, 8192u);  // >= max_token_len→保留原值
  run(256, 4096u);   // < max_token_len→clamp
}

// max_step_token_num is reset to max_token_len when split-fuse is disabled or
// blocked multi-token forwarding KV is not supported, and max_step < max_token.
TEST_F(ScheduleConfigParserTest, MaxStepTokenNumResetToMaxTokenLen) {
  auto run = [this](size_t split_fuse, size_t max_step_tokens, bool enable_blocked_mtkv, size_t expected) {
    std::string yaml_path = CreateTempYamlConfig(true, split_fuse, false, 0, max_step_tokens, enable_blocked_mtkv);
    EXPECT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    EXPECT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    std::string model_dir =
        yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
    auto model_config = MakeDenseModelConfig();
    model_config->num_key_value_heads = 1;      // bypass TP divisibility check
    model_config->max_training_seq_len = 4096;  // prevent max_token_len from being reduced to 0
    EXPECT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
    EXPECT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
    BatchSchedulerConfig batch_config;
    parser_->GetBatchSchedulerConfig(batch_config);
    EXPECT_EQ(batch_config.max_step_token_num, expected);
  };

  run(0, 2048, false, 4096u);    // split_fuse=0 → reset to max_token_len
  run(256, 2048, false, 4096u);  // blocked_mtkv=false → reset
  run(256, 2048, true, 2048u);   // both enabled → stays
  run(0, 4096, false, 4096u);    // max_step >= max_token → stays
}

// DSv4 compressor state defaults to BF16 unless KLLM_USE_FP32_COMPRESSOR is set.
// Non-DSv4 models keep the BF16 default.
TEST_F(ScheduleConfigParserTest, CompressorStateDtypeConfig) {
  EnvGuard compressor_env("KLLM_USE_FP32_COMPRESSOR");
  auto run = [this](bool use_dsv4_attn, bool use_fp32_compressor, DataType expected) {
    SCOPED_TRACE(::testing::Message() << "use_dsv4_attn=" << use_dsv4_attn
                                      << ", use_fp32_compressor=" << use_fp32_compressor);
    if (use_fp32_compressor) {
      ASSERT_EQ(setenv("KLLM_USE_FP32_COMPRESSOR", "1", 1), 0);
    } else {
      ASSERT_EQ(unsetenv("KLLM_USE_FP32_COMPRESSOR"), 0);
    }
    parser_->Reset();
    std::string yaml_path = CreateTempYamlConfig(false, 0, false);
    ASSERT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    std::string model_dir =
        yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
    auto model_config = LoadModelConfig(model_dir, false);
    model_config->weight_data_type = TYPE_FP16;
    if (use_dsv4_attn) {
      model_config->mla = &model_config->mla_config;
      model_config->dsv4_attn = &model_config->dsv4_attn_config;
    }
    ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
    ASSERT_NO_THROW(parser_->UpdateMembers(model_dir, *model_config));
    RuntimeConfig runtime_config;
    ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
    EXPECT_EQ(runtime_config.compressor_config.state_dtype, expected);
  };

  run(true, false, TYPE_BF16);
  run(true, true, TYPE_FP32);
  run(false, false, TYPE_BF16);
  run(false, true, TYPE_BF16);
}

// enable_executor_build_ahead 缺省为 false，并同步到 RuntimeConfig。
TEST_F(ScheduleConfigParserTest, ExecutorBuildAheadDefaultsFalseWhenOmitted) {
  std::string yaml_path = CreateTempYamlConfig(false, 0, false);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_FALSE(batch_config.enable_executor_build_ahead);

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.enable_executor_build_ahead);
}

// yaml 显式开启时，BatchSchedulerConfig 与 RuntimeConfig 均应带上 enable_executor_build_ahead。
TEST_F(ScheduleConfigParserTest, ExecutorBuildAheadYamlPropagatesToRuntimeConfig) {
  std::string yaml_path = CreateTempYamlConfigWithExecutorBuildAhead(/*enable=*/true, /*enable_async=*/true);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_TRUE(batch_config.enable_executor_build_ahead);
  EXPECT_TRUE(batch_config.enable_async);

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.enable_executor_build_ahead);
  EXPECT_TRUE(runtime_config.enable_async);
}

TEST_F(ScheduleConfigParserTest, EventDrivenPpBatchNumIsDerivedFromPipelineSizeAndBuildAhead) {
  for (size_t pipeline_stage_count : {1u, 2u, 4u}) {
    for (bool enable_build_ahead : {false, true}) {
      parser_->Reset();
      const std::string yaml_path = CreateTempYamlConfigWithExecutorBuildAhead(
          enable_build_ahead, /*enable_async=*/false, /*max_pp_batch_num=*/0, SchedulerType::EVENT_DRIVEN);
      ASSERT_FALSE(yaml_path.empty());

      YamlReader yaml_reader;
      ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
      auto model_config = MakeDenseModelConfig();
      model_config->num_key_value_heads = 1;
      model_config->max_training_seq_len = 4096;
      ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

      PipelineConfig pipeline_config{};
      pipeline_config.world_size = pipeline_stage_count;
      parser_->SetPipelineConfig(pipeline_config);

      const size_t expected_max_pp_batch_num = pipeline_stage_count + static_cast<size_t>(enable_build_ahead);
      BatchSchedulerConfig batch_config;
      ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
      EXPECT_EQ(batch_config.max_pp_batch_num, expected_max_pp_batch_num);
      EXPECT_FALSE(batch_config.max_pp_batch_num_explicitly_set);
      RuntimeConfig runtime_config;
      ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
      EXPECT_EQ(runtime_config.max_pp_batch_num, expected_max_pp_batch_num);
    }
  }
}

TEST_F(ScheduleConfigParserTest, DefaultSchedulerKeepsLegacyPpBatchNumWhenUnset) {
  const std::string yaml_path = CreateTempYamlConfigWithExecutorBuildAhead(
      /*enable_executor_build_ahead=*/true, /*enable_async=*/true);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  PipelineConfig pipeline_config{};
  pipeline_config.world_size = 4;
  parser_->SetPipelineConfig(pipeline_config);

  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  EXPECT_EQ(batch_config.scheduler_type, SchedulerType::DEFAULT);
  EXPECT_EQ(batch_config.max_pp_batch_num, 1u);
  EXPECT_FALSE(batch_config.max_pp_batch_num_explicitly_set);
  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.max_pp_batch_num, 1u);
}

TEST_F(ScheduleConfigParserTest, ExplicitPpBatchNumOverridesAutomaticDerivation) {
  const std::string yaml_path = CreateTempYamlConfigWithExecutorBuildAhead(
      /*enable_executor_build_ahead=*/true, /*enable_async=*/false, /*max_pp_batch_num=*/2,
      SchedulerType::EVENT_DRIVEN);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  PipelineConfig pipeline_config{};
  pipeline_config.world_size = 4;
  parser_->SetPipelineConfig(pipeline_config);

  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  EXPECT_EQ(batch_config.max_pp_batch_num, 2u);
  EXPECT_TRUE(batch_config.max_pp_batch_num_explicitly_set);
  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.max_pp_batch_num, 2u);
}

// SlotPoolCapacity is the single formula backing CompressorSlotResource and
// every GPU state buffer indexed by its slot ids: max_batch_size *
// max(max_pp_batch_num, 1). max_pp_batch_num == 0 (hand-built configs) must
// degrade to a factor of 1 instead of zeroing the pool.
TEST(RuntimeConfigSlotPoolCapacityTest, FormulaAndZeroPpBatchNumFallback) {
  RuntimeConfig rc;
  rc.max_batch_size = 8;

  rc.max_pp_batch_num = 1;
  EXPECT_EQ(rc.SlotPoolCapacity(), 8u);

  rc.max_pp_batch_num = 4;
  EXPECT_EQ(rc.SlotPoolCapacity(), 32u);

  rc.max_pp_batch_num = 0;
  EXPECT_EQ(rc.SlotPoolCapacity(), 8u);
}

// --- PdV2RuntimeConfig tests ---
//
// Build a yaml fixture with backend=v2 + EVENT_DRIVEN scheduler (the latter
// is required by InitConnectorConfig's fail-fast at L662-669). pd_v2 fields
// (metadata_addr, redis_password, transfer_layer_chunk_size,
// pd_v2_executor_rpc_base_port, pd_v2_local_complete_threshold) and shared
// fields (group_role, cluster_name, inference_addr, router_addr,
// coordinator_addr, heartbeat_interval_ms) are populated.
namespace {
std::string WritePdV2YamlConfig(std::vector<std::string> *temp_files, std::vector<std::string> *temp_dirs,
                                int *test_file_counter, const std::string &group_role, const std::string &backend) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::string filename = "pd_v2_runtime_config_test_" + std::to_string((*test_file_counter)++) + ".yaml";
  std::filesystem::path temp_file_path = temp_dir / filename;
  temp_files->push_back(temp_file_path.string());

  std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(*test_file_counter));
  temp_dirs->push_back(model_dir.string());
  if (std::filesystem::exists(model_dir)) {
    std::filesystem::remove_all(model_dir);
  }
  std::filesystem::create_directory(model_dir);

  std::ofstream file(temp_file_path);
  if (!file.is_open()) return "";
  file << "setting:\n";
  file << "  global:\n";
  file << "    tensor_para_size: 1\n";
  file << "  batch_scheduler:\n";
  file << "    scheduler_type: 1\n";  // EVENT_DRIVEN — required for backend=v2.
  file << "    max_token_len: 4096\n";
  file << "    max_step_tokens: 4096\n";
  file << "    max_batch_size: 32\n";
  file << "  block_manager:\n";
  file << "    block_token_num: 16\n";
  file << "    reserved_device_memory_ratio: 0.01\n";
  file << "  connector:\n";
  file << "    group_role: " << group_role << "\n";
  file << "    backend: " << backend << "\n";
  file << "    cluster_name: pd_v2_test_cluster\n";
  file << "    inference_addr: \"127.0.0.1:18091\"\n";
  file << "    router_addr: \"http://127.0.0.1:9080\"\n";
  file << "    coordinator_addr: \"127.0.0.1:11092\"\n";
  file << "    metadata_addr: \"redis://127.0.0.1:6379\"\n";
  file << "    redis_password: \"test_redis_pw\"\n";
  file << "    transfer_layer_chunk_size: 4\n";
  file << "    pd_v2_executor_rpc_base_port: 21000\n";
  file << "    pd_v2_local_complete_threshold: 16\n";
  file << "    heartbeat_interval_ms: 7000\n";
  file << "model_spec:\n";
  file << "  base_model:\n";
  file << "    model_dir: \"" << model_dir.string() << "\"\n";
  file.close();
  return temp_file_path.string();
}
}  // namespace

TEST_F(ScheduleConfigParserTest, PdV2RuntimeConfigPopulatedOnBackendV2) {
  std::string yaml_path = WritePdV2YamlConfig(&temp_files_, &temp_dirs_, &test_file_counter_, "decode", "v2");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  PdV2RuntimeConfig pd_v2;
  ASSERT_TRUE(parser_->GetPdV2RuntimeConfig(pd_v2).OK());
  EXPECT_TRUE(pd_v2.is_pd_v2);
  EXPECT_EQ(pd_v2.group_role, GroupRole::DECODE);
  EXPECT_EQ(pd_v2.cluster_name, "pd_v2_test_cluster");
  EXPECT_EQ(pd_v2.inference_addr, "127.0.0.1:18091");
  EXPECT_EQ(pd_v2.router_addr, "http://127.0.0.1:9080");
  EXPECT_EQ(pd_v2.coordinator_addr, "127.0.0.1:11092");
  EXPECT_EQ(pd_v2.metadata_addr, "redis://127.0.0.1:6379");
  EXPECT_EQ(pd_v2.redis_password, "test_redis_pw");
  EXPECT_EQ(pd_v2.transfer_layer_chunk_size, 4u);
  EXPECT_EQ(pd_v2.pd_v2_executor_rpc_base_port, 21000u);
  EXPECT_EQ(pd_v2.pd_v2_local_complete_threshold, 16);
  EXPECT_EQ(pd_v2.heartbeat_interval_ms, 7000);

  // ConnectorConfig must mirror shared fields for back-compat (parser
  // double-writes during the deprecation window).
  ConnectorConfig cc;
  ASSERT_TRUE(parser_->GetConnectorConfigs(cc).OK());
  EXPECT_TRUE(cc.is_pd_v2);
  EXPECT_EQ(cc.group_role, GroupRole::DECODE);
  EXPECT_EQ(cc.cluster_name, pd_v2.cluster_name);
  EXPECT_EQ(cc.inference_addr, pd_v2.inference_addr);
}

TEST_F(ScheduleConfigParserTest, PdV2RuntimeConfigReturnsNotFoundWhenV1) {
  // V1 yaml — connector.backend defaults to empty (= V1). GetPdV2RuntimeConfig
  // must signal not-initialised so callers downstream can skip pd_v2 paths.
  std::string yaml_path = CreateConnectorYamlConfig("decode", "10.0.0.1:8080");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  PdV2RuntimeConfig pd_v2;
  EXPECT_FALSE(parser_->GetPdV2RuntimeConfig(pd_v2).OK());
}

TEST_F(ScheduleConfigParserTest, PdV2RuntimeConfigReturnsNotFoundWhenNoConnector) {
  // Standalone yaml (group_role=none) — pd_v2 must stay un-initialised.
  std::string yaml_path = CreateConnectorYamlConfig("none", "10.0.0.1:8080");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  PdV2RuntimeConfig pd_v2;
  EXPECT_FALSE(parser_->GetPdV2RuntimeConfig(pd_v2).OK());
}

// ==================== enable_fast_xbfp16_attn 门控测试 ====================
//
// 上一道门 (schedule_config_parser.cpp:1230-1233): inter_data_type 必须 == TYPE_BF16，
// 否则开关被强制关闭并打 WARNING。
// 下一道门 (schedule_config_parser.cpp:1243-1250): use_mla=true 时必须满足
// qk_nope_head_dim >= v_head_dim（否则 deferred merge 会越界 hidden_buffer_1）。
//
// 下面 4 个测试覆盖：
//   1. BF16 + MLA 合法维度 (qk_nope > v_head) → 开关保持 true，无异常。
//   2. 非 BF16 (FP16) → 解析成功但开关被强制关闭（带 WARNING）。
//   3. BF16 + MLA 非法维度 (qk_nope < v_head) → 抛 runtime_error (KLLM_CHECK_WITH_INFO fail-fast)。
//   4. BF16 + 非 MLA 模型 → 跳过维度校验（即使 qk_nope=0 也通过），开关保持 true。

// 1. 合法路径: BF16 + MLA + qk_nope(1536) >= v_head(512) → 开关保持 true。
TEST_F(ScheduleConfigParserTest, FastBf16AttnEnabledWithValidMlaDimsStaysOn) {
  std::string yaml_path = CreateTempYamlConfigWithFastBf16(/*enable_fast_xbfp16_attn=*/true);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = std::make_shared<DeepSeekV4Config>();
  model_config->mla = &model_config->mla_config;
  model_config->weight_data_type = TYPE_BF16;  // inter_data_type 从 weight_data_type 派生
  model_config->num_key_value_heads = 1;       // 通过 UpdateModelConfig 的 kv_heads 整除校验
  // DeepSeek-V3 MLA 标配: qk_nope=1536, v_head=512 → 满足 qk_nope >= v_head
  model_config->mla_config.qk_nope_head_dim = 1536;
  model_config->mla_config.v_head_dim = 512;

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
  // 门控在 UpdateModelConfig 中生效（见 schedule_config_parser.cpp:1225-1250），需完整走该步。
  EXPECT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.enable_fast_xbfp16_attn) << "BF16 + valid MLA dims: switch must stay ON (no auto-disable)";
}

// 2. 非 BF16 路径: FP16 + MLA → 解析成功但开关被强制关闭。
//    校验：第一道门 (inter_data_type != TYPE_BF16) 触发降级；第二道门 (MLA 维度) 因为开关已关
//    被跳过，即便故意给一个 qk_nope < v_head 的非法 MLA 配置也不会抛异常。
TEST_F(ScheduleConfigParserTest, FastBf16AttnDisabledWhenInterDataTypeNotBf16) {
  std::string yaml_path = CreateTempYamlConfigWithFastBf16(/*enable_fast_xbfp16_attn=*/true);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = std::make_shared<DeepSeekV4Config>();
  model_config->mla = &model_config->mla_config;
  model_config->weight_data_type = TYPE_FP16;  // inter_data_type = FP16, 非 BF16
  model_config->num_key_value_heads = 1;       // 通过 UpdateModelConfig 的 kv_heads 整除校验
  // 故意配成 qk_nope < v_head，但因开关已被 BF16 门控关闭，此处的非法维度不应再触发 CHECK。
  model_config->mla_config.qk_nope_head_dim = 64;
  model_config->mla_config.v_head_dim = 128;

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << "Parse should succeed — switch is silently downgraded, not fatal";
  // 第一道门在 UpdateModelConfig 中把开关关掉；关掉后第二道门 (MLA 维度) 被跳过，不应抛异常。
  EXPECT_TRUE(parser_->UpdateModelConfig(*model_config).OK())
      << "Non-BF16 downgrade is silent; MLA dim CHECK is skipped once the switch is off";

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.enable_fast_xbfp16_attn)
      << "Non-BF16 inter_data_type must force the switch off regardless of MLA dims";
}

// 3. 非法路径: BF16 + MLA + qk_nope(64) < v_head(128) → KLLM_CHECK_WITH_INFO 抛异常。
//    这是 fail-fast 行为：运行时 deferred merge 写 2*H*v_head 会越界 hidden_buffer_1。
TEST_F(ScheduleConfigParserTest, FastBf16AttnRejectsMlaDimsViolation) {
  std::string yaml_path = CreateTempYamlConfigWithFastBf16(/*enable_fast_xbfp16_attn=*/true);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = std::make_shared<DeepSeekV4Config>();
  model_config->mla = &model_config->mla_config;
  model_config->weight_data_type = TYPE_BF16;  // 通过第一道门
  model_config->num_key_value_heads = 1;       // 通过 UpdateModelConfig 的 kv_heads 整除校验
  // 故意配成 qk_nope < v_head — 触发第二道门的 CHECK
  model_config->mla_config.qk_nope_head_dim = 64;
  model_config->mla_config.v_head_dim = 128;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  // KLLM_CHECK_WITH_INFO 失败时通过 CheckAssert → ThrowRuntimeError 抛 std::runtime_error。
  // 门控在 UpdateModelConfig 中，故异常应从 UpdateModelConfig 抛出。
  EXPECT_ANY_THROW(parser_->UpdateModelConfig(*model_config))
      << "BF16 + MLA with qk_nope < v_head must fail-fast (deferred merge would overflow hidden_buffer_1)";
}

// 4. 非 MLA 模型: BF16 + use_mla=false → 跳过第二道门 (MLA 维度 CHECK)，开关保持 true。
//    即便 mla_config 字段为默认 0 (qk_nope=0, v_head=0, 0>=0 也不该进入该分支)，开关也不受影响。
TEST_F(ScheduleConfigParserTest, FastBf16AttnSkipsMlaDimCheckForNonMlaModel) {
  std::string yaml_path = CreateTempYamlConfigWithFastBf16(/*enable_fast_xbfp16_attn=*/true);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = std::make_shared<DeepSeekV4Config>();
  model_config->mla = nullptr;  // 非 MLA — 第二道门 (MLA 维度 CHECK) 被跳过
  model_config->weight_data_type = TYPE_BF16;
  model_config->num_key_value_heads = 1;  // 通过 UpdateModelConfig 的 kv_heads 整除校验
  // mla_config 字段保持默认 (qk_nope=0, v_head=0)，不参与校验

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
  // mla=nullptr 时第二道门被 mla!=nullptr guard 跳过，UpdateModelConfig 不应抛异常。
  EXPECT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.enable_fast_xbfp16_attn)
      << "Non-MLA model: switch must stay ON (MLA dim CHECK is skipped via use_mla guard)";
}

TEST_F(ScheduleConfigParserTest, UseFastBfp16FcYamlTrueSetsRuntimeConfig) {
  EnvGuard g_use("USE_FAST_BFP16_FC");
  EnvGuard g_ksana("KSANA_USE_FAST_BFP16_FC");
  EnvGuard g_inter("XSGL_INTERTYPE_BFP16");

  std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(/*enable_cuda_graph=*/false, "true");
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.use_fast_bfp16_fc);
#ifdef ENABLE_KUNLUN
  ASSERT_NE(std::getenv("USE_FAST_BFP16_FC"), nullptr);
  EXPECT_STREQ(std::getenv("USE_FAST_BFP16_FC"), "1");
  ASSERT_NE(std::getenv("KSANA_USE_FAST_BFP16_FC"), nullptr);
  EXPECT_STREQ(std::getenv("KSANA_USE_FAST_BFP16_FC"), "1");
  ASSERT_NE(std::getenv("XSGL_INTERTYPE_BFP16"), nullptr);
#endif
}

TEST_F(ScheduleConfigParserTest, UseFastBfp16FcYamlFalseUnsetsIntertype) {
  EnvGuard g_use("USE_FAST_BFP16_FC");
  EnvGuard g_ksana("KSANA_USE_FAST_BFP16_FC");
  EnvGuard g_inter("XSGL_INTERTYPE_BFP16");
  setenv("XSGL_INTERTYPE_BFP16", "1", 1);

  std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(/*enable_cuda_graph=*/false, "false");
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.use_fast_bfp16_fc);
#ifdef ENABLE_KUNLUN
  ASSERT_NE(std::getenv("USE_FAST_BFP16_FC"), nullptr);
  EXPECT_STREQ(std::getenv("USE_FAST_BFP16_FC"), "0");
  EXPECT_EQ(std::getenv("XSGL_INTERTYPE_BFP16"), nullptr)
      << "yaml false must unset XSGL_INTERTYPE_BFP16, not leave it as 0";
#endif
}

TEST_F(ScheduleConfigParserTest, UseFastBfp16FcOmittedUsesPlatformDefault) {
  EnvGuard g_use("USE_FAST_BFP16_FC");
  EnvGuard g_ksana("KSANA_USE_FAST_BFP16_FC");
  EnvGuard g_inter("XSGL_INTERTYPE_BFP16");

  std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(/*enable_cuda_graph=*/false);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
#ifdef ENABLE_KUNLUN
  EXPECT_TRUE(runtime_config.use_fast_bfp16_fc);
  ASSERT_NE(std::getenv("XSGL_INTERTYPE_BFP16"), nullptr);
#else
  EXPECT_FALSE(runtime_config.use_fast_bfp16_fc);
#endif
}

#ifdef ENABLE_KUNLUN
TEST_F(ScheduleConfigParserTest, EnableCudaGraphInjectsXmlirEnv) {
  EnvGuard g_graph("XMLIR_FORCE_USE_XPU_GRAPH");
  EnvGuard g_dist("XMLIR_DIST_SINGLETON_STREAM");
  EnvGuard g_multi("DIST_MULTI_STREAM");
  EnvGuard g_ctx("XPU_USE_DEFAULT_CTX");
  unsetenv("XMLIR_FORCE_USE_XPU_GRAPH");
  unsetenv("XMLIR_DIST_SINGLETON_STREAM");
  unsetenv("DIST_MULTI_STREAM");
  unsetenv("XPU_USE_DEFAULT_CTX");

  std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(/*enable_cuda_graph=*/true, /*use_fast_bfp16_fc=*/nullptr,
                                                             /*enable_prefix_caching=*/false,
                                                             /*kunlun_mixed_forward=*/false);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.enable_cuda_graph);
  ASSERT_NE(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), nullptr);
  EXPECT_STREQ(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), "1");
  ASSERT_NE(std::getenv("XMLIR_DIST_SINGLETON_STREAM"), nullptr);
  EXPECT_STREQ(std::getenv("XMLIR_DIST_SINGLETON_STREAM"), "true");
  ASSERT_NE(std::getenv("DIST_MULTI_STREAM"), nullptr);
  EXPECT_STREQ(std::getenv("DIST_MULTI_STREAM"), "true");
  ASSERT_NE(std::getenv("XPU_USE_DEFAULT_CTX"), nullptr);
  EXPECT_STREQ(std::getenv("XPU_USE_DEFAULT_CTX"), "1");
}

TEST_F(ScheduleConfigParserTest, EnableCudaGraphRespectsPresetXmlirEnv) {
  EnvGuard g_graph("XMLIR_FORCE_USE_XPU_GRAPH");
  EnvGuard g_dist("XMLIR_DIST_SINGLETON_STREAM");
  EnvGuard g_multi("DIST_MULTI_STREAM");
  EnvGuard g_ctx("XPU_USE_DEFAULT_CTX");
  setenv("XMLIR_FORCE_USE_XPU_GRAPH", "0", 1);

  std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(/*enable_cuda_graph=*/true, /*use_fast_bfp16_fc=*/nullptr,
                                                             /*enable_prefix_caching=*/false,
                                                             /*kunlun_mixed_forward=*/false);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  ASSERT_NE(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), nullptr);
  EXPECT_STREQ(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), "0")
      << "overwrite=0 must keep an operator-provided XMLIR_FORCE_USE_XPU_GRAPH";
}

TEST_F(ScheduleConfigParserTest, EnableCudaGraphWithPrefixCaching) {
  EnvGuard g_graph("XMLIR_FORCE_USE_XPU_GRAPH");
  unsetenv("XMLIR_FORCE_USE_XPU_GRAPH");

  std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(
      /*enable_cuda_graph=*/true, /*use_fast_bfp16_fc=*/nullptr, /*enable_prefix_caching=*/true,
      /*kunlun_mixed_forward=*/false);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.enable_cuda_graph);
  EXPECT_TRUE(runtime_config.enable_prefix_caching);
  EXPECT_FALSE(runtime_config.cuda_graph_bs.empty());
  ASSERT_NE(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), nullptr);
  EXPECT_STREQ(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), "1");
}

TEST_F(ScheduleConfigParserTest, EnableCudaGraphDisabledForSplitFuseOrSpeculative) {
  EnvGuard g_graph("XMLIR_FORCE_USE_XPU_GRAPH");
  for (const auto &config : std::vector<std::tuple<bool, size_t, bool>>{
           {false, 16, false}, {true, 16, false}, {false, 0, true}, {true, 0, true}}) {
    unsetenv("XMLIR_FORCE_USE_XPU_GRAPH");
    const auto [prefix, split_fuse, speculative] = config;
    SCOPED_TRACE("prefix=" + std::to_string(prefix) + " split_fuse=" + std::to_string(split_fuse) +
                 " speculative=" + std::to_string(speculative));
    std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(true, nullptr, prefix, 0, split_fuse, speculative);
    ASSERT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    auto model_config = MakeDenseModelConfig();
    model_config->num_key_value_heads = 1;
    model_config->max_training_seq_len = 4096;
    ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
    RuntimeConfig runtime_config;
    ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
    EXPECT_FALSE(runtime_config.enable_cuda_graph);
    EXPECT_TRUE(runtime_config.cuda_graph_bs.empty());
    ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
    ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
    EXPECT_FALSE(runtime_config.enable_cuda_graph);
    EXPECT_TRUE(runtime_config.cuda_graph_bs.empty());
    EXPECT_EQ(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), nullptr);
  }
}

TEST_F(ScheduleConfigParserTest, EnableCudaGraphDisabledWhenSplitFuseOn) {
  EnvGuard g_graph("XMLIR_FORCE_USE_XPU_GRAPH");
  unsetenv("XMLIR_FORCE_USE_XPU_GRAPH");

  std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(
      /*enable_cuda_graph=*/true, /*use_fast_bfp16_fc=*/nullptr, /*enable_prefix_caching=*/false,
      /*kunlun_mixed_forward=*/false, /*split_fuse_token_num=*/256);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.enable_cuda_graph) << "split-fuse rewrites the decode table; graph must stay off";
  EXPECT_TRUE(runtime_config.enable_prefix_caching) << "split-fuse is folded into the runtime prefix-cache flag";
  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 256) << "the value itself must survive parsing, not just its effect";
  EXPECT_TRUE(runtime_config.cuda_graph_bs.empty());
  EXPECT_EQ(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), nullptr)
      << "a split-fuse config must not leave the graph env vars behind";
}

TEST_F(ScheduleConfigParserTest, EnableCudaGraphFalseSkipsXmlirInject) {
  EnvGuard g_graph("XMLIR_FORCE_USE_XPU_GRAPH");
  unsetenv("XMLIR_FORCE_USE_XPU_GRAPH");

  std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(/*enable_cuda_graph=*/false);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.enable_cuda_graph);
  EXPECT_EQ(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), nullptr);
}

// cuda graph 与 enable_kunlun_mixed_forward 互斥：ParseRuntimeConfig 内 KLLM_CHECK_WITH_INFO
// 经 CheckAssert → ThrowRuntimeError 抛 std::runtime_error（fail-fast，且先于 XMLIR 环境注入）。
TEST_F(ScheduleConfigParserTest, CudaGraphConflictsWithKunlunMixedForward) {
  EnvGuard g_graph("XMLIR_FORCE_USE_XPU_GRAPH");
  unsetenv("XMLIR_FORCE_USE_XPU_GRAPH");

  // 1) 拦截：显式 enable_kunlun_mixed_forward=true + enable_cuda_graph=true。
  {
    std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(
        /*enable_cuda_graph=*/true, /*use_fast_bfp16_fc=*/nullptr, /*enable_prefix_caching=*/false,
        /*kunlun_mixed_forward=*/true);
    ASSERT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    auto model_config = MakeDenseModelConfig();
    model_config->num_key_value_heads = 1;
    model_config->max_training_seq_len = 4096;
    EXPECT_THROW(parser_->ParseScheduleConfig(yaml_reader, *model_config), std::runtime_error)
        << "enable_cuda_graph + enable_kunlun_mixed_forward must fail-fast";
    EXPECT_EQ(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), nullptr)
        << "XMLIR env must not be injected when the mutex check aborts parsing";
  }

  // 2) 拦截：未配置 enable_kunlun_mixed_forward（默认 true）时同样拦截。
  {
    parser_ = std::make_shared<ScheduleConfigParser>();
    std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(
        /*enable_cuda_graph=*/true, /*use_fast_bfp16_fc=*/nullptr, /*enable_prefix_caching=*/false,
        /*kunlun_mixed_forward=*/-1);
    ASSERT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    auto model_config = MakeDenseModelConfig();
    model_config->num_key_value_heads = 1;
    model_config->max_training_seq_len = 4096;
    EXPECT_THROW(parser_->ParseScheduleConfig(yaml_reader, *model_config), std::runtime_error)
        << "default-on enable_kunlun_mixed_forward must also be rejected with cuda graph";
  }

  // 3) 合法组合：cuda graph 开 + mixed forward 关 → 正常解析。
  {
    parser_ = std::make_shared<ScheduleConfigParser>();
    std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(
        /*enable_cuda_graph=*/true, /*use_fast_bfp16_fc=*/nullptr, /*enable_prefix_caching=*/false,
        /*kunlun_mixed_forward=*/false);
    ASSERT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    auto model_config = MakeDenseModelConfig();
    model_config->num_key_value_heads = 1;
    model_config->max_training_seq_len = 4096;
    ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

    RuntimeConfig runtime_config;
    ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
    EXPECT_TRUE(runtime_config.enable_cuda_graph);
    EXPECT_FALSE(runtime_config.enable_kunlun_mixed_forward);
  }
}

#else  // Non-Kunlun: SetupRuntimeEnv is a no-op, so XMLIR env vars are never injected.

TEST_F(ScheduleConfigParserTest, NonKunlunEnableCudaGraphDoesNotInjectXmlirEnv) {
  EnvGuard g_graph("XMLIR_FORCE_USE_XPU_GRAPH");
  unsetenv("XMLIR_FORCE_USE_XPU_GRAPH");

  std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(/*enable_cuda_graph=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  EXPECT_EQ(std::getenv("XMLIR_FORCE_USE_XPU_GRAPH"), nullptr)
      << "XMLIR env must not be injected on non-Kunlun platforms";
}

#endif  // ENABLE_KUNLUN

TEST_F(ScheduleConfigParserTest, Eagle3StepIsDisabledWithoutDiscoveredDraft) {
  const std::string yaml_path = CreateEagle3YamlConfig(/*eagle3_step_num=*/3);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = MakeDenseModelConfig();
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  EXPECT_EQ(batch_config.eagle3_step_num, 0u);
}

TEST_F(ScheduleConfigParserTest, RejectsMtpWithExplicitSpeculativeMethod) {
  const std::string yaml_path = CreateTempYamlConfig();
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  YAML::Node root = yaml_reader.root_node_;
  root["setting"]["batch_scheduler"]["mtp_step_num"] = 3;
  root["setting"]["batch_scheduler"]["enable_speculative_decoding"] = true;
  root["setting"]["batch_scheduler"]["speculative_method"] = "dflash2";

  auto model_config = MakeDenseModelConfig();
  model_config->num_nextn_predict_layers = 1;
  try {
    parser_->ParseScheduleConfig(yaml_reader, *model_config);
    FAIL() << "Expected MTP and DFlash2 configuration to be rejected";
  } catch (const std::runtime_error &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("mtp_step_num=3"), std::string::npos) << message;
    EXPECT_NE(message.find("speculative_method='dflash2'"), std::string::npos) << message;
  }
}

TEST_F(ScheduleConfigParserTest, DFlashConfigFlowsFromYamlToRuntimeConfig) {
  const std::string yaml_path = CreateDFlashYamlConfig();
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());

  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  ASSERT_NE(batch_config.dflash_config, nullptr);
  EXPECT_TRUE(batch_config.enable_speculative_decoding);
  EXPECT_EQ(batch_config.speculative_method, "dflash2");
  EXPECT_EQ(batch_config.speculative_config.at("block_size"), "8");
  EXPECT_EQ(batch_config.speculative_config.at("candidate_top_k"), "12");
  EXPECT_EQ(batch_config.dflash_config->block_size, 8u);
  EXPECT_EQ(batch_config.dflash_config->DraftTokenNum(), 7u);
  EXPECT_EQ(batch_config.dflash_config->selector_top_k, 12u);
  EXPECT_EQ(batch_config.dflash_config->hidden_size, 32u);
  EXPECT_EQ(batch_config.dflash_config->target_layer_ids, (std::vector<size_t>{1, 5}));

  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.enable_speculative_decoding);
  EXPECT_EQ(runtime_config.speculative_method, "dflash2");
  EXPECT_EQ(runtime_config.speculative_config, batch_config.speculative_config);
  EXPECT_EQ(runtime_config.dflash_config, batch_config.dflash_config);
}

TEST_F(ScheduleConfigParserTest, Eagle3RejectsCpuSpeculativeDecoding) {
  const std::string yaml_path = CreateEagle3YamlConfig(/*eagle3_step_num=*/2, /*enable_speculative_decoding=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = MakeDenseModelConfig();
  model_config->eagle3_config.draft_model_path = "/synthetic/eagle3/draft_model";
  model_config->eagle3 = &model_config->eagle3_config;
  EXPECT_ANY_THROW(parser_->ParseScheduleConfig(yaml_reader, *model_config));
}

TEST_F(ScheduleConfigParserTest, Eagle3ConfiguresRuntimeAndPairedDraftKvPool) {
  EnvGuard max_blocks_guard("KLLM_MAX_DEVICE_BLOCKS");
  unsetenv("KLLM_MAX_DEVICE_BLOCKS");

  const std::string yaml_path = CreateEagle3YamlConfig(/*eagle3_step_num=*/2);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  const std::filesystem::path model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());
  ASSERT_TRUE(WriteEagle3DraftConfig(model_dir));

  auto model_config = MakeDenseModelConfig();
  model_config->model_dir = model_dir.string();
  model_config->type = "deepseek_v3";
  model_config->num_layer = 10;
  model_config->hidden_units = 16;
  model_config->vocab_size = 64;
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;
  model_config->weight_data_type = TYPE_BF16;
  model_config->eagle3_config.draft_model_path = (model_dir / "draft_model").string();
  model_config->eagle3 = &model_config->eagle3_config;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv);

  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.eagle3_step_num, 2u);
  EXPECT_EQ(model_config->eagle3_config.draft_layer_idx, 10);
  EXPECT_EQ(model_config->eagle3_config.architecture, Eagle3Architecture::kLlamaForCausalLMEagle3);
  EXPECT_EQ(model_config->eagle3_config.aux_layer_inputs, (std::vector<uint32_t>{1, 5, 10}));

  class TestBlockCacheLayout : public BaseBlockCacheLayout {
   public:
    explicit TestBlockCacheLayout(size_t block_size, size_t layer_num)
        : block_size_(block_size), layer_num_(layer_num) {}
    size_t GetBlockCacheSize() override { return block_size_; }
    size_t GetLayerNumPerBlock() override { return layer_num_; }

   private:
    size_t block_size_;
    size_t layer_num_;
  };
  class TestModelCacheLayout : public BaseModelCacheLayout {
   public:
    TestModelCacheLayout() {
      RegisterBlockCacheLayout("kv-cache", std::make_shared<TestBlockCacheLayout>(64, 10));
      RegisterBlockCacheLayout("draft-kv-cache", std::make_shared<TestBlockCacheLayout>(32, 1));
    }
  };

  ASSERT_TRUE(parser_->InitializeBlockManagerConfig(*model_config, std::make_shared<TestModelCacheLayout>()).OK());
  PipelineConfig pipeline_config;
  ASSERT_TRUE(parser_->GetPipelineConfig(pipeline_config).OK());
  EXPECT_EQ(pipeline_config.lower_nextn_layer_idx, 10);
  EXPECT_EQ(pipeline_config.upper_nextn_layer_idx, 10);

  BlockManagerConfig block_config;
  ASSERT_TRUE(parser_->GetBlockManagerConfig(block_config).OK());
  EXPECT_EQ(block_config.device_allocator_config.block_size, 64u);
  EXPECT_EQ(block_config.draft_device_allocator_config.block_size, 32u);
  EXPECT_EQ(block_config.draft_device_allocator_config.block_token_num, 16u);
  block_config.block_device_memory_ratio = 1.0f;
  block_config.block_host_memory_factor = 0.0f;
  parser_->SetBlockManagerConfig(block_config);

  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  batch_config.launch_block_threshold = 0;
  batch_config.max_step_token_num = 1;
  batch_config.max_token_len = 1;
  batch_config.swa_block_num_ratio = 0.0f;
  batch_config.mamba_block_num_ratio = 0.0f;
  parser_->SetBatchSchedulerConfig(batch_config);

  ASSERT_TRUE(parser_->CalculateBlockNumber(/*device_free=*/960, /*device_total=*/960).OK());
  ASSERT_TRUE(parser_->GetBlockManagerConfig(block_config).OK());
  EXPECT_EQ(block_config.device_allocator_config.blocks_num, 9u);
  EXPECT_LE((block_config.device_allocator_config.blocks_num + 1) * 64 +
                (block_config.draft_device_allocator_config.blocks_num + 1) * 32,
            960u);
  EXPECT_EQ(block_config.draft_device_allocator_config.blocks_num, 9u);
}

TEST_F(ScheduleConfigParserTest, GlobalContextCombinesMtpAndEagle3Steps) {
  auto environment = std::make_shared<Environment>();
  BatchSchedulerConfig batch_config;
  batch_config.mtp_step_num = 2;
  batch_config.eagle3_step_num = 3;
  environment->SetBatchSchedulerConfig(batch_config);

  GlobalContext global_context(/*tensor_parallel_size=*/1, /*attn_data_parallel_size=*/1,
                               /*max_multi_batch_size=*/1, environment);
  EXPECT_EQ(global_context.GetMtpStepNum(), 2u);
  EXPECT_EQ(global_context.GetEagle3StepNum(), 3u);
  EXPECT_EQ(global_context.GetDraftStepNum(), 5u);
}

// Attention parallelism validation on Kunlun. ParseRuntimeConfig runs first inside
// ParseScheduleConfig, so a rejected DP setting throws before any later check.
// num_key_value_heads is set to 1 to skip the kv-head/tp divisibility check.
// Kunlun rejects attention DP only; attention CP is supported (see commit 232a63e9).
#ifdef ENABLE_KUNLUN
TEST_F(ScheduleConfigParserTest, KunlunRejectsUnsupportedAttentionParallelism) {
  for (const bool enable_prefix_cache : {false, true}) {
    const size_t dp = 2, cp = 1;
    SCOPED_TRACE(fmt::format("dp={}, cp={}, prefix_cache={}", dp, cp, enable_prefix_cache));
    std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, dp, cp);
    ASSERT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    YAML::Node root = yaml_reader.GetRootNode();
    root["setting"]["batch_scheduler"]["enable_auto_prefix_cache"] = enable_prefix_cache;
    auto model_config = MakeDenseModelConfig();

    try {
      parser_->ParseScheduleConfig(yaml_reader, *model_config);
      FAIL() << "Kunlun must reject attention DP during config parsing";
    } catch (const std::exception &error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("Kunlun does not support attention DP:"), std::string::npos);
      EXPECT_NE(message.find(fmt::format("setting.global.attn_data_para_size={}", dp)), std::string::npos);
    }
    parser_->Reset();
  }
}

TEST_F(ScheduleConfigParserTest, KunlunAcceptsDisabledAttentionParallelism) {
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/1, /*dp=*/1, /*cp=*/1);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.parallel_basic_config.attn_data_parallel_size, 1u);
  EXPECT_EQ(runtime_config.parallel_basic_config.attn_cp_size, 1u);
  EXPECT_EQ(runtime_config.parallel_basic_config.attn_tensor_parallel_size, 1u);
}
#else
TEST_F(ScheduleConfigParserTest, CpConfigAcceptsValidCombination) {
  // ParseRuntimeConfig's pre-existing device_num >= tensor_parallel_size check runs
  // unconditionally and reads the real visible device count (GetDeviceCount), which this
  // unit test cannot mock -- skip on a runner with fewer than 2 devices rather than failing.
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/2);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_EQ(runtime_config.parallel_basic_config.attn_cp_size, 2u);
}

// Rejected: tensor_para_size must be divisible by attn_cp_size.
TEST_F(ScheduleConfigParserTest, CpConfigRejectsCpNotDividingTp) {
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/3);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  EXPECT_ANY_THROW(parser_->ParseScheduleConfig(yaml_reader, *model_config));
}

// Rejected: CP and DP are not supported together, because attn_tp_size is derived as
// tp/cp for the CP group topology but tp/dp by GlobalContext.
TEST_F(ScheduleConfigParserTest, CpConfigRejectsCpWithDataParallel) {
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/2, /*cp=*/2);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  EXPECT_ANY_THROW(parser_->ParseScheduleConfig(yaml_reader, *model_config));
}
#endif

// CP disabled: both sizes stay 1 and the CP validation block is skipped entirely.
TEST_F(ScheduleConfigParserTest, CpConfigAcceptsDisabledCp) {
  // Same device_num >= tensor_parallel_size constraint as CpConfigAcceptsValidCombination
  // above applies here too (it runs before the CP-specific checks, regardless of cp_size).
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/1);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  EXPECT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
}

// enable_decoder_swa_bounded_replay is incompatible with add-card decode DP grouping
// (IsAddCardDpGrouping(): attn_cp_size > 1 && decode_grouping == 1); the tail row space and the
// DP group offsets disagree, so the parser must reject it.
TEST_F(ScheduleConfigParserTest, DecoderSwaBoundedReplayRejectsAddCardDecodeGrouping) {
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/2, /*decode_grouping=*/1,
                                                     /*enable_swa_bounded_replay=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = std::make_shared<DeepSeekV41Config>();
  model_config->moe = nullptr;
  model_config->mla = nullptr;
  model_config->dsv4_attn = nullptr;
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  try {
    parser_->ParseScheduleConfig(yaml_reader, *model_config);
    FAIL() << "bounded replay must reject add-card decode DP grouping (decode_grouping=1 with attn_cp_size=2)";
  } catch (const std::exception &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("does not support decode_grouping=1"), std::string::npos) << message;
  }
}

// Control for the test above: squeeze CP without decode_grouping parses with bounded replay on both
// CUDA and Kunlun.
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
TEST_F(ScheduleConfigParserTest, DecoderSwaBoundedReplayAcceptsCpWithoutDecodeGrouping) {
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/2, /*decode_grouping=*/0,
                                                     /*enable_swa_bounded_replay=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = std::make_shared<DeepSeekV41Config>();
  model_config->moe = nullptr;
  model_config->mla = nullptr;
  model_config->dsv4_attn = nullptr;
  model_config->num_key_value_heads = 1;
  model_config->max_training_seq_len = 4096;

  EXPECT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
}

// Combined capability matrix: squeeze CP + bounded replay + MTP/DSpark parses cleanly.
TEST_F(ScheduleConfigParserTest, DecoderSwaBoundedReplayAndMtpAcceptsSqueezeCp) {
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/2, /*decode_grouping=*/0,
                                                     /*enable_swa_bounded_replay=*/true, /*deployment_mode=*/0,
                                                     /*expert_para_size=*/1, /*mtp_step_num=*/5);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = std::make_shared<DeepSeekV41Config>();
  model_config->moe = nullptr;
  model_config->mla = nullptr;
  model_config->dsv4_attn = nullptr;
  model_config->num_key_value_heads = 1;
  model_config->num_nextn_predict_layers = 3;
  model_config->dspark_config.dspark_block_size = 5;
  model_config->dspark = &model_config->dspark_config;
  model_config->max_training_seq_len = 4096;

  EXPECT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
}

// Combined capability matrix: add-card deployment_mode=1 is rejected when MTP is active with CP + replay.
TEST_F(ScheduleConfigParserTest, DecoderSwaBoundedReplayAndMtpRejectsAddCardDeploymentMode) {
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/2, /*decode_grouping=*/0,
                                                     /*enable_swa_bounded_replay=*/true, /*deployment_mode=*/1,
                                                     /*expert_para_size=*/2, /*mtp_step_num=*/5);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = std::make_shared<DeepSeekV41Config>();
  model_config->moe = nullptr;
  model_config->mla = nullptr;
  model_config->dsv4_attn = nullptr;
  model_config->num_key_value_heads = 1;
  model_config->num_nextn_predict_layers = 3;
  model_config->dspark_config.dspark_block_size = 5;
  model_config->dspark = &model_config->dspark_config;
  model_config->max_training_seq_len = 4096;

  try {
    parser_->ParseScheduleConfig(yaml_reader, *model_config);
    FAIL() << "bounded replay + MTP must reject deployment_mode=1 (add_card) when attn_cp_size > 1";
  } catch (const std::exception &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("deployment_mode=0"), std::string::npos) << message;
  }
}

// Combined capability matrix: decode_grouping=1 is still rejected when bounded replay + MTP are combined.
TEST_F(ScheduleConfigParserTest, DecoderSwaBoundedReplayAndMtpRejectsAddCardDecodeGrouping) {
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/2, /*decode_grouping=*/1,
                                                     /*enable_swa_bounded_replay=*/true, /*deployment_mode=*/1,
                                                     /*expert_para_size=*/2, /*mtp_step_num=*/5);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = std::make_shared<DeepSeekV41Config>();
  model_config->moe = nullptr;
  model_config->mla = nullptr;
  model_config->dsv4_attn = nullptr;
  model_config->num_key_value_heads = 1;
  model_config->num_nextn_predict_layers = 3;
  model_config->dspark_config.dspark_block_size = 5;
  model_config->dspark = &model_config->dspark_config;
  model_config->max_training_seq_len = 4096;

  try {
    parser_->ParseScheduleConfig(yaml_reader, *model_config);
    FAIL() << "bounded replay + MTP must reject decode_grouping=1 when attn_cp_size > 1";
  } catch (const std::exception &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("decode_grouping=1"), std::string::npos) << message;
  }
}
#endif  // ENABLE_CUDA || ENABLE_KUNLUN

// Verified PCP + DSpark/MTP combination: squeeze CP (deployment_mode=0, decode_grouping=0) parses.
TEST_F(ScheduleConfigParserTest, Eagle3WithContextParallelIsRejected) {
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/2, /*decode_grouping=*/0,
                                                     /*enable_swa_bounded_replay=*/false, /*deployment_mode=*/0,
                                                     /*expert_para_size=*/1, /*mtp_step_num=*/0);
  ASSERT_FALSE(yaml_path.empty());
  std::string content;
  {
    std::ifstream in(yaml_path);
    std::ostringstream ss;
    ss << in.rdbuf();
    content = ss.str();
  }
  const size_t pos = content.find("mtp_step_num: 0");
  ASSERT_NE(pos, std::string::npos);
  content.replace(pos, std::string("mtp_step_num: 0").size(), "mtp_step_num: 0\n    eagle3_step_num: 1");
  {
    std::ofstream out(yaml_path);
    out << content;
  }

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = std::make_shared<DeepSeekV41Config>();
  model_config->moe = nullptr;
  model_config->mla = nullptr;
  model_config->dsv4_attn = nullptr;
  model_config->num_key_value_heads = 1;
  // HasEagle3Draft() keys on the draft checkpoint path, so the rejection must see a real draft model.
  model_config->eagle3_config.draft_model_path = "/synthetic/eagle3/draft_model";
  model_config->eagle3_config.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
  model_config->eagle3 = &model_config->eagle3_config;
  model_config->max_training_seq_len = 4096;

  try {
    parser_->ParseScheduleConfig(yaml_reader, *model_config);
    FAIL() << "eagle3_step_num > 0 must be rejected when attn_cp_size > 1";
  } catch (const std::exception& error) {
    EXPECT_NE(std::string(error.what()).find("eagle3_step_num"), std::string::npos) << error.what();
  }
}

TEST_F(ScheduleConfigParserTest, MtpAcceptsSqueezeCpWithoutDecodeGrouping) {
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/2, /*decode_grouping=*/0,
                                                     /*enable_swa_bounded_replay=*/false, /*deployment_mode=*/0,
                                                     /*expert_para_size=*/1, /*mtp_step_num=*/5);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = std::make_shared<DeepSeekV41Config>();
  model_config->moe = nullptr;
  model_config->mla = nullptr;
  model_config->dsv4_attn = nullptr;
  model_config->num_key_value_heads = 1;
  model_config->num_nextn_predict_layers = 3;
  model_config->dspark_config.dspark_block_size = 5;
  model_config->dspark = &model_config->dspark_config;
  model_config->max_training_seq_len = 4096;

  Status status = parser_->ParseScheduleConfig(yaml_reader, *model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
}

// Rejected: MTP/DSpark under PCP is not supported with deployment_mode=1 (add_card).
TEST_F(ScheduleConfigParserTest, MtpRejectsAddCardCp) {
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/2, /*decode_grouping=*/0,
                                                     /*enable_swa_bounded_replay=*/false, /*deployment_mode=*/1,
                                                     /*expert_para_size=*/2, /*mtp_step_num=*/5);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = std::make_shared<DeepSeekV41Config>();
  model_config->moe = nullptr;
  model_config->mla = nullptr;
  model_config->dsv4_attn = nullptr;
  model_config->num_key_value_heads = 1;
  model_config->num_nextn_predict_layers = 3;
  model_config->dspark_config.dspark_block_size = 5;
  model_config->dspark = &model_config->dspark_config;
  model_config->max_training_seq_len = 4096;

  try {
    parser_->ParseScheduleConfig(yaml_reader, *model_config);
    FAIL() << "MTP/DSpark must reject deployment_mode=1 (add_card) when attn_cp_size > 1";
  } catch (const std::exception &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("deployment_mode=0"), std::string::npos) << message;
  }
}

// Rejected: MTP/DSpark under PCP is not supported with decode_grouping=1.
TEST_F(ScheduleConfigParserTest, MtpRejectsDecodeGroupingCp) {
  int device_num = 0;
  GetDeviceCount(&device_num);
  if (device_num < 2) {
    GTEST_SKIP() << "CP config validation needs tensor_parallel_size=2, but only " << device_num
                 << " device(s) visible.";
  }
  std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/2, /*dp=*/1, /*cp=*/2, /*decode_grouping=*/1,
                                                     /*enable_swa_bounded_replay=*/false, /*deployment_mode=*/1,
                                                     /*expert_para_size=*/2, /*mtp_step_num=*/5);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

  auto model_config = std::make_shared<DeepSeekV41Config>();
  model_config->moe = nullptr;
  model_config->mla = nullptr;
  model_config->dsv4_attn = nullptr;
  model_config->num_key_value_heads = 1;
  model_config->num_nextn_predict_layers = 3;
  model_config->dspark_config.dspark_block_size = 5;
  model_config->dspark = &model_config->dspark_config;
  model_config->max_training_seq_len = 4096;

  try {
    parser_->ParseScheduleConfig(yaml_reader, *model_config);
    FAIL() << "MTP/DSpark must reject decode_grouping=1 when attn_cp_size > 1";
  } catch (const std::exception &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("decode_grouping=0"), std::string::npos) << message;
  }
}

// Accepted: adaptive MTP (dynamic DSpark) is verified with squeeze PCP, i.e. deployment_mode=0 and
// decode_grouping=0. The per-request confidence matrix does not scale with CP (decode rows are
// replicated on every CP rank), so the only CP restrictions that remain are the two squeeze ones.
TEST_F(ScheduleConfigParserTest, AdaptiveMtpAcceptedWithSqueezeCp) {
  int device_num = 0;
  GetDeviceCount(&device_num);

  const auto parse_once = [&](size_t cp_size) {
    SCOPED_TRACE(cp_size);
    if (device_num < static_cast<int>(cp_size)) {
      GTEST_SKIP() << "CP config validation needs tensor_parallel_size=" << cp_size << ", but only " << device_num
                   << " device(s) visible.";
    }
    std::string yaml_path = CreateTempYamlConfigWithCp(/*tp=*/cp_size, /*dp=*/1, /*cp=*/cp_size,
                                                       /*decode_grouping=*/0, /*enable_swa_bounded_replay=*/false,
                                                       /*deployment_mode=*/0, /*expert_para_size=*/1,
                                                       /*mtp_step_num=*/5, /*enable_adaptive_mtp=*/true,
                                                       /*enable_auto_prefix_cache=*/true);
    ASSERT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());

    auto model_config = std::make_shared<DeepSeekV41Config>();
    model_config->moe = nullptr;
    model_config->mla = nullptr;
    model_config->dsv4_attn = nullptr;
    model_config->num_key_value_heads = 1;
    model_config->num_nextn_predict_layers = 3;
    model_config->dspark_config.dspark_block_size = 5;
    model_config->dspark = &model_config->dspark_config;
    model_config->max_training_seq_len = 4096;

    ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
    BatchSchedulerConfig batch_config;
    ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
    // Dynamic DSpark must survive the CP validation unchanged.
    EXPECT_TRUE(batch_config.enable_adaptive_mtp);
    EXPECT_EQ(batch_config.mtp_step_num, 5u);
    EXPECT_EQ(batch_config.dspark_block_size, 5u);
    EXPECT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
  };

  parse_once(/*cp_size=*/2);
  parse_once(/*cp_size=*/4);
}

TEST_F(ScheduleConfigParserTest, SwaEncoderReplayAndApproxAltBothForcedOff) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, 0, false, 0, 4096, false,
                                               /*enable_swa_encoder_replay=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;
  model_config->dsv4_attn_config.sliding_window = 128;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  ASSERT_TRUE(cache_config.enable_swa_encoder_replay);
  cache_config.enable_swa_approx_alt = true;
  parser_->SetCacheManagerConfig(cache_config);
  parser_->FinalizeSwaEncoderReplayConfig(*model_config);
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_FALSE(cache_config.enable_swa_encoder_replay);
  EXPECT_FALSE(cache_config.enable_swa_approx_alt);
}

TEST_F(ScheduleConfigParserTest, SwaEncoderReplayForcedOffWhenPrefixDisabled) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/false, 0, false, 0, 4096, false,
                                               /*enable_swa_encoder_replay=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;
  model_config->dsv4_attn_config.sliding_window = 128;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_FALSE(cache_config.enable_swa_encoder_replay);
}

TEST_F(ScheduleConfigParserTest, SwaEncoderReplayForcedOffWhenSlidingWindowZero) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, 0, false, 0, 4096, false,
                                               /*enable_swa_encoder_replay=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = nullptr;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_FALSE(cache_config.enable_swa_encoder_replay);
}

// ── GDN prefix cache: split_fuse_token_num 必须是 block_token_num (GDN 下钉成 64) 的整数倍 ──
// 校验在 UpdateModelConfig 里（linear_attn_snapshot_enabled = linear-attn 模型 && prefix cache 开 才算出来），
// 故 ParseScheduleConfig 通过后还要看 UpdateModelConfig 是否抛。
// 合法: split_fuse_token_num == block_token_num (64), 必须通过。
TEST_F(ScheduleConfigParserTest, GdnChunkPrefillAcceptsAlignedSplitFuse) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/64);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;  // 绕开 UpdateModelConfig 的 tp 整除检查（它在本用例要走的路径上）
  model_config->use_linear_attn = true;  // 真实模型由 config parser 置位

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  EXPECT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
}

// KDA（linear-attn）的 prefix cache 只是「借用」SWA 池存 state 快照。GetSWADeviceBlockNum 的
// 裁剪公式只允许对 KDA 生效：真实 SWA 模型（DSV4 等，use_linear_attn=false）必须原样返回
// ratio 算出的池量，否则窗口块不够会直接算错输出。
TEST_F(ScheduleConfigParserTest, RealSwaModelKeepsRatioBlockNumUntrimmed) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/false, /*split_fuse_token_num=*/0);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  const std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->use_linear_attn = false;  // 真实 SWA 模型
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  // demand 远小于 ratio：若被裁剪，池子会缩到 256 而不是 2000。
  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  batch_config.split_fuse_token_num = 8192;
  batch_config.max_token_len = 65536;  // snapshot_points = 8
  batch_config.max_batch_size = 32;    // demand = 256
  parser_->SetBatchSchedulerConfig(batch_config);

  // ratio 0.5 * 4000 = 2000, 不被裁剪。
  EXPECT_EQ(parser_->GetSWADeviceBlockNum(/*device_blocks_num=*/4000, /*swa_block_num_ratio=*/0.5f), 2000u);
}

// 同一组参数下，KDA（use_linear_attn=true 且 prefix cache 开）才按快照需求裁剪。
TEST_F(ScheduleConfigParserTest, KdaSnapshotTrimsSwaPoolToDemand) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/64);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  const std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->use_linear_attn = true;  // KDA 借用 SWA
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  batch_config.split_fuse_token_num = 8192;
  batch_config.max_token_len = 65536;  // snapshot_points = 8
  batch_config.max_batch_size = 32;    // demand = 256
  parser_->SetBatchSchedulerConfig(batch_config);

  // ratio 0.5 * 4000 = 2000, 但快照需求只有 256 → 裁到 256。
  EXPECT_EQ(parser_->GetSWADeviceBlockNum(/*device_blocks_num=*/4000, /*swa_block_num_ratio=*/0.5f), 256u);
}

// split_fuse_token_num == 0 是示例 yaml 的取值；此时 stride 跟随 max_step_tokens，池子仍然要被裁剪。
TEST_F(ScheduleConfigParserTest, KdaSnapshotTrimsSwaPoolFromMaxStepTokensWhenSplitFuseIsOff) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/64);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  const std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->use_linear_attn = true;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  batch_config.split_fuse_token_num = 0;
  batch_config.max_step_token_num = 8192;
  batch_config.max_token_len = 65536;
  batch_config.max_batch_size = 32;
  parser_->SetBatchSchedulerConfig(batch_config);

  // With split fuse off the parser resets max_step_token_num to max_token_len, so a "snapshot points" estimate
  // would collapse to one per request. The slots are bound per FA block, so the pool must keep the ratio value.
  EXPECT_EQ(parser_->GetSWADeviceBlockNum(/*device_blocks_num=*/4000, /*swa_block_num_ratio=*/0.5f), 2000u);
}

// 需求超过 ratio 估算量时不得反向放大池子。
TEST_F(ScheduleConfigParserTest, KdaSnapshotLeavesPoolUntouchedWhenDemandExceedsRatio) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/64);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  const std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->use_linear_attn = true;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  BatchSchedulerConfig batch_config;
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
  batch_config.split_fuse_token_num = 8192;
  batch_config.max_token_len = 65536;
  batch_config.max_batch_size = 32;  // demand = 256 > ratio 0.5 * 400 = 200
  parser_->SetBatchSchedulerConfig(batch_config);

  EXPECT_EQ(parser_->GetSWADeviceBlockNum(/*device_blocks_num=*/400, /*swa_block_num_ratio=*/0.5f), 200u);
}

// 非法: 100 不是 64 的倍数, UpdateModelConfig 必须抛。
TEST_F(ScheduleConfigParserTest, GdnChunkPrefillRejectsNonAlignedSplitFuse) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/100);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;  // 绕开 UpdateModelConfig 的 tp 整除检查（它在本用例要走的路径上）
  model_config->use_linear_attn = true;  // 真实模型由 config parser 置位

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  EXPECT_ANY_THROW(parser_->UpdateModelConfig(*model_config));
}

// 边界: split_fuse_token_num == 0（禁用 split-fuse）跳过校验。
TEST_F(ScheduleConfigParserTest, GdnChunkPrefillSkipsCheckWhenSplitFuseDisabled) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, /*split_fuse_token_num=*/0);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;  // 绕开 UpdateModelConfig 的 tp 整除检查（它在本用例要走的路径上）
  model_config->use_linear_attn = true;  // 真实模型由 config parser 置位

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  EXPECT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
}

// 隔离性: GDN 模型但 prefix cache 关（gdn_snapshot=false）时, 非对齐的 split_fuse 不触发该 check。
TEST_F(ScheduleConfigParserTest, GdnWithoutPrefixCacheSkipsCheck) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/false, /*split_fuse_token_num=*/100);
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;  // 绕开 UpdateModelConfig 的 tp 整除检查（它在本用例要走的路径上）
  model_config->use_linear_attn = true;  // 真实模型由 config parser 置位

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  EXPECT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
}

// DeepSeek-V4.1 rejects non-contiguous SWA mode in its MQA flash path, so encoder replay must be
// switched off at parse time instead of aborting the process on the first prefill.
TEST_F(ScheduleConfigParserTest, SwaEncoderReplayForcedOffForV41WithNonContiguousSwa) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, 0, false, 0, 4096, false,
                                               /*enable_swa_encoder_replay=*/true,
                                               /*enable_non_contiguous_swa_mode=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;
  model_config->dsv4_attn_config.sliding_window = 128;
  Dsv41AttnConfig v41_attn_config;
  model_config->dsv41_attn = &v41_attn_config;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_FALSE(cache_config.enable_swa_encoder_replay);
}

// The same YAML stays enabled for DeepSeek-V4: the new validation only applies to V4.1.
TEST_F(ScheduleConfigParserTest, SwaEncoderReplayKeptForV4WithNonContiguousSwa) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, 0, false, 0, 4096, false,
                                               /*enable_swa_encoder_replay=*/true,
                                               /*enable_non_contiguous_swa_mode=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;
  model_config->dsv4_attn_config.sliding_window = 128;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_TRUE(cache_config.enable_swa_encoder_replay);
}

// V4.1 with the default (contiguous) SWA layout and an even block size keeps the feature enabled — the
// V4.1 validation must not disable it unconditionally.
TEST_F(ScheduleConfigParserTest, SwaEncoderReplayKeptForV41WithEvenBlock) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, 0, false, 0, 4096, false,
                                               /*enable_swa_encoder_replay=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;
  model_config->dsv4_attn_config.sliding_window = 128;
  Dsv41AttnConfig v41_attn_config;
  model_config->dsv41_attn = &v41_attn_config;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_TRUE(cache_config.enable_swa_encoder_replay);
}

// V4.1 ratio-1/2 compression pairs tokens, so an odd block size is rejected by the finalize step. The
// parser forces block_token_num=256 for any dsv4 model, so the odd value is injected directly to cover
// the defensive branch.
TEST_F(ScheduleConfigParserTest, SwaEncoderReplayForcedOffForV41WithOddBlockTokenNum) {
  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, 0, false, 0, 4096, false,
                                               /*enable_swa_encoder_replay=*/true);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;
  model_config->dsv4_attn_config.sliding_window = 128;
  Dsv41AttnConfig v41_attn_config;
  model_config->dsv41_attn = &v41_attn_config;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  ASSERT_TRUE(cache_config.enable_swa_encoder_replay);
  cache_config.block_token_num = 15;
  parser_->SetCacheManagerConfig(cache_config);
  parser_->FinalizeSwaEncoderReplayConfig(*model_config);
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_FALSE(cache_config.enable_swa_encoder_replay);
}

// The env-forced non-contiguous SWA path only sets the runtime flag, so the V4.1 finalize step must read
// the effective runtime value; with a yaml-only read the switch would stay on and the V4.1 MQA
// KLLM_CHECK would abort the process instead of degrading gracefully.
TEST_F(ScheduleConfigParserTest, SwaEncoderReplayForcedOffForV41WhenNonContiguousForcedByEnv) {
  EnvGuard g_force("FORCE_NON_CONTIGUOUS_SWA");
  setenv("FORCE_NON_CONTIGUOUS_SWA", "1", 1);

  std::string yaml_path = CreateTempYamlConfig(/*enable_prefix_caching=*/true, 0, false, 0, 4096, false,
                                               /*enable_swa_encoder_replay=*/true,
                                               /*enable_non_contiguous_swa_mode=*/false);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  auto model_config = MakeDenseModelConfig();
  model_config->num_key_value_heads = 1;
  model_config->dsv4_attn = &model_config->dsv4_attn_config;
  model_config->dsv4_attn_config.sliding_window = 128;
  Dsv41AttnConfig v41_attn_config;
  model_config->dsv41_attn = &v41_attn_config;
  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_FALSE(cache_config.enable_non_contiguous_swa_mode) << "yaml keeps the mode off";
  EXPECT_FALSE(cache_config.enable_swa_encoder_replay) << "env-forced mode must switch replay off";
}

TEST_F(ScheduleConfigParserTest, MultiNodeExpertParallelRequiresEpEqualTp) {
  auto model_config = MakeDenseModelConfig();
  for (const auto &[tp, ep] : std::vector<std::pair<size_t, size_t>>{{2, 1}, {4, 2}}) {
    SCOPED_TRACE("tp=" + std::to_string(tp) + ", ep=" + std::to_string(ep));
    parser_->runtime_config_.parallel_basic_config.tensor_parallel_size = tp;
    parser_->runtime_config_.parallel_basic_config.expert_parallel_size = ep;
    parser_->runtime_config_.parallel_basic_config.expert_world_size = 2;
    try {
      parser_->UpdateModelConfig(*model_config);
      FAIL() << "Multi-node EP != TP should be rejected before model validation";
    } catch (const std::exception &error) {
      EXPECT_NE(std::string(error.what()).find("requires expert_para_size"), std::string::npos);
      EXPECT_NE(std::string(error.what()).find("local reduce"), std::string::npos);
    }
  }
}

TEST_F(ScheduleConfigParserTest, ExpertParallelAllowsSupportedSingleAndMultiNodeLayouts) {
  for (const auto &[world, tp, ep] : std::vector<std::tuple<size_t, size_t, size_t>>{{1, 4, 2}, {2, 2, 2}, {2, 1, 1}}) {
    SCOPED_TRACE("world=" + std::to_string(world) + ", tp=" + std::to_string(tp));
    auto model_config = MakeDenseModelConfig();
    model_config->num_key_value_heads = 1;
    const std::string yaml_path = CreateTempYamlConfig();
    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
    auto &parallel = parser_->runtime_config_.parallel_basic_config;
    parallel.tensor_parallel_size = tp;
    parallel.expert_parallel_size = ep;
    parallel.expert_world_size = world;
    ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
  }
}

// ── linear-attn（KDA/GDN）与 prefix cache 的组合守卫 ──────────────────────────────
namespace {

// 只给 parser 判守卫用的最小 KDA 配置：kda_layers 非空即可（守卫只看这一项）。
KimiLinearAttnConfig MakeKdaGuardConfig() {
  KimiLinearAttnConfig cfg;
  cfg.kda_layers = {1};
  return cfg;
}

}  // namespace

// KDA + EAGLE3：树形校验的 version 行序与链式不同，快照会错位，必须连 PC 一起关（只复用 KV 不恢复
// state 会静默算错）；GDN 不受影响。
TEST_F(ScheduleConfigParserTest, KdaEagle3DisablesPrefixCache) {
  std::string yaml_path = CreateLinearAttnSpecYamlConfig(/*enable_prefix_caching=*/true, /*mtp_step_num=*/0,
                                                         /*min_flexible_cache_num=*/0, /*eagle3_step_num=*/2);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->use_linear_attn = true;
  model_config->mla = &model_config->mla_config;
  // Process lifetime: model_config / parser_ are kept past this function, so a stack config would dangle.
  static KimiLinearAttnConfig kda_cfg = MakeKdaGuardConfig();
  model_config->kimi_linear = &kda_cfg;
  // eagle3_step_num 只在发现 draft checkpoint 时才保留（否则会被清零，守卫也就不会触发）；
  // UpdateModelConfig 按 model_dir 去找 draft config，两处都得指向同一份，几何要和假 draft 对齐。
  model_config->model_dir = model_dir;
  model_config->num_layer = 10;
  model_config->hidden_units = 16;
  model_config->vocab_size = 64;
  ASSERT_TRUE(WriteEagle3DraftConfig(model_dir));
  model_config->eagle3_config.draft_model_path = (std::filesystem::path(model_dir) / "draft_model").string();
  model_config->eagle3 = &model_config->eagle3_config;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_FALSE(cache_config.enable_prefix_caching) << "EAGLE3 下 KDA 快照行序不成立，PC 必须关掉";
  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.linear_attn_snapshot_enabled);
}

// KDA + PTP：PTP 会插入占位 token，链式行序不成立，必须连 PC 一起关（与 EAGLE3 同一条门控的另一半）。
TEST_F(ScheduleConfigParserTest, KdaPtpDisablesPrefixCache) {
  std::string yaml_path = CreateLinearAttnSpecYamlConfig(/*enable_prefix_caching=*/true, /*mtp_step_num=*/0,
                                                         /*min_flexible_cache_num=*/0);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->use_linear_attn = true;
  model_config->mla = &model_config->mla_config;
  model_config->ptp_step_num = 2;  // PTP 步数来自模型配置，不是 yaml
  // Process lifetime: model_config / parser_ are kept past this function, so a stack config would dangle.
  static KimiLinearAttnConfig kda_cfg = MakeKdaGuardConfig();
  model_config->kimi_linear = &kda_cfg;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_FALSE(cache_config.enable_prefix_caching) << "PTP 下 KDA 快照行序不成立，PC 必须关掉";
  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.linear_attn_snapshot_enabled);
}

// 纯 linear-attn（无 MLA）+ 推测解码：FA2 paged 要求块大小是 256 的倍数，块被抬到 256 后
// 快照仍按块边界工作（块大小是 kernel chunk 64 的整数倍），所以 PC 不该被关掉。
TEST_F(ScheduleConfigParserTest, KdaWithoutMlaRaisesBlockTo256AndKeepsPrefixCache) {
  std::string yaml_path = CreateLinearAttnSpecYamlConfig(/*enable_prefix_caching=*/true, /*mtp_step_num=*/1,
                                                         /*min_flexible_cache_num=*/0);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->num_nextn_predict_layers = 1;
  model_config->use_linear_attn = true;
  model_config->mla = nullptr;  // 纯 linear-attn：FA2 paged，块必须 %256==0
  // Process lifetime: model_config / parser_ are kept past this function, so a stack config would dangle.
  static KimiLinearAttnConfig kda_cfg = MakeKdaGuardConfig();
  model_config->kimi_linear = &kda_cfg;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  BlockManagerConfig block_config;
  ASSERT_TRUE(parser_->GetBlockManagerConfig(block_config).OK());
  EXPECT_EQ(block_config.device_allocator_config.block_token_num, 256u);
  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_TRUE(cache_config.enable_prefix_caching) << "256 是 kernel chunk 的整数倍，快照照常工作";
  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.linear_attn_snapshot_enabled);
}

// GLM-5.3-Flash 打开 prefix cache 时丢掉用不到的 legacy Mamba 池。关掉时保留原比例。
TEST_F(ScheduleConfigParserTest, Glm5PrefixCacheDropsLegacyMambaPool) {
  auto run = [&](bool enable_prefix_caching, float expect_ratio) {
    std::string yaml_path = CreateLinearAttnSpecYamlConfig(enable_prefix_caching, /*mtp_step_num=*/5,
                                                           /*min_flexible_cache_num=*/0);
    ASSERT_FALSE(yaml_path.empty());
    YamlReader yaml_reader;
    ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
    std::string model_dir =
        yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
    ASSERT_FALSE(model_dir.empty());

    auto model_config = LoadModelConfig(model_dir, false);
    model_config->type = "glm5_next";
    model_config->num_key_value_heads = 1;
    model_config->num_nextn_predict_layers = 1;
    model_config->use_linear_attn = true;
    model_config->mla = &model_config->mla_config;
    KimiLinearAttnConfig kda_cfg = MakeKdaGuardConfig();
    model_config->kimi_linear = &kda_cfg;

    ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
    ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());
    BatchSchedulerConfig batch_config;
    ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch_config).OK());
    EXPECT_FLOAT_EQ(batch_config.mamba_block_num_ratio, expect_ratio);
  };
  run(true, 0.0f);
  run(false, 0.1f);
}

// KDA + 链式 MTP：PC 必须保持开启（状态快照按 version 行逐条发布），快照开关也随之成立。
TEST_F(ScheduleConfigParserTest, KdaMtpKeepsPrefixCache) {
  std::string yaml_path = CreateLinearAttnSpecYamlConfig(/*enable_prefix_caching=*/true, /*mtp_step_num=*/1,
                                                         /*min_flexible_cache_num=*/0);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;       // 绕开 tp 整除检查
  model_config->num_nextn_predict_layers = 1;  // 否则 mtp_step_num 会被清零
  model_config->use_linear_attn = true;
  model_config->mla = &model_config->mla_config;  // KDA 家族是 MLA 混合模型（paged 走 flash_mla）
  // Process lifetime: model_config / parser_ are kept past this function, so a stack config would dangle.
  static KimiLinearAttnConfig kda_cfg = MakeKdaGuardConfig();
  model_config->kimi_linear = &kda_cfg;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_TRUE(cache_config.enable_prefix_caching) << "KDA 链式 MTP 已支持，不应再关 PC";
  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.linear_attn_snapshot_enabled);
}

// 隔离性：linear-attn 但不是 KDA（kimi_linear 为空，即 GDN）时，MTP 不影响 PC。
TEST_F(ScheduleConfigParserTest, GdnMtpKeepsPrefixCache) {
  std::string yaml_path = CreateLinearAttnSpecYamlConfig(/*enable_prefix_caching=*/true, /*mtp_step_num=*/1,
                                                         /*min_flexible_cache_num=*/0);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->num_nextn_predict_layers = 1;
  model_config->use_linear_attn = true;  // kimi_linear 保持为空 = GDN 家族
  model_config->kimi_linear = nullptr;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_TRUE(cache_config.enable_prefix_caching);
}

// linear-attn + flexible cache：命中会让 skip 非 64 对齐 ⇒ 必须被置 0 并告警。
TEST_F(ScheduleConfigParserTest, LinearAttnDisablesFlexibleCache) {
  std::string yaml_path = CreateLinearAttnSpecYamlConfig(/*enable_prefix_caching=*/true, /*mtp_step_num=*/0,
                                                         /*min_flexible_cache_num=*/8);
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  auto model_config = LoadModelConfig(model_dir, false);
  model_config->num_key_value_heads = 1;
  model_config->use_linear_attn = true;
  model_config->mla = &model_config->mla_config;  // KDA 家族是 MLA 混合模型
  // Process lifetime: model_config / parser_ are kept past this function, so a stack config would dangle.
  static KimiLinearAttnConfig kda_cfg = MakeKdaGuardConfig();
  model_config->kimi_linear = &kda_cfg;

  ASSERT_TRUE(parser_->ParseScheduleConfig(yaml_reader, *model_config).OK());
  ASSERT_TRUE(parser_->UpdateModelConfig(*model_config).OK());

  CacheManagerConfig cache_config;
  ASSERT_TRUE(parser_->GetCacheManagerConfig(cache_config).OK());
  EXPECT_EQ(cache_config.min_flexible_cache_num, 0u) << "linear-attn 下 flexible cache 必须被关闭";
}

#ifdef ENABLE_KUNLUN
TEST_F(ScheduleConfigParserTest, KdaMtpGraphRestrictionKeepsOrdinaryModesAndTokenLimits) {
  EnvGuard g_graph("XMLIR_FORCE_USE_XPU_GRAPH");
  // Process lifetime on purpose: parser_ is a fixture member, so it outlives this function and still holds the
  // ModelConfig (and through it this pointer) when TearDown runs. A stack config here is read after its scope ended
  // and corrupts the heap instead of failing an assertion.
  static KimiLinearAttnConfig kda = MakeKdaGuardConfig();
  const std::vector<std::tuple<size_t, bool, size_t>> modes = {
      {0, true, 0}, {2, true, 0}, {2, false, 0}, {2, true, 8192}};
  for (const auto &[mtp_steps, has_kda, split_fuse] : modes) {
    SCOPED_TRACE(::testing::Message() << "mtp_step_num=" << mtp_steps << " has_kda=" << has_kda
                                      << " split_fuse_token_num=" << split_fuse);
    unsetenv("XMLIR_FORCE_USE_XPU_GRAPH");
    parser_ = std::make_shared<ScheduleConfigParser>();
    const std::string yaml_path = CreateTempYamlConfigWithKunlunPerf(true, nullptr, false, false, split_fuse);
    std::ifstream input(yaml_path);
    std::string yaml{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    const std::string token_limit = "    max_token_len: 4096\n";
    const std::string step_limit = "    max_step_tokens: 4096\n";
    const size_t token_pos = yaml.find(token_limit);
    ASSERT_NE(token_pos, std::string::npos) << "template changed, missing: " << token_limit;
    yaml.replace(token_pos, token_limit.size(),
                 "    max_token_len: 147456\n    mtp_step_num: " + std::to_string(mtp_steps) + "\n");
    const size_t step_pos = yaml.find(step_limit);
    ASSERT_NE(step_pos, std::string::npos) << "template changed, missing: " << step_limit;
    yaml.replace(step_pos, step_limit.size(), "    max_step_tokens: 12288\n");
    {
      std::ofstream file(yaml_path);
      file << yaml;
    }
    YamlReader reader;
    ASSERT_TRUE(reader.LoadFile(yaml_path).OK());
    auto config = MakeDenseModelConfig();
    config->num_key_value_heads = 1;
    config->max_training_seq_len = 147456;
    config->num_nextn_predict_layers = 1;
    config->use_linear_attn = true;
    config->mla = &config->mla_config;
    config->kimi_linear = has_kda ? &kda : nullptr;
    ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *config).OK());
    ASSERT_TRUE(parser_->UpdateModelConfig(*config).OK());
    RuntimeConfig runtime;
    BatchSchedulerConfig batch;
    ASSERT_TRUE(parser_->GetRuntimeConfig(runtime).OK());
    ASSERT_TRUE(parser_->GetBatchSchedulerConfig(batch).OK());
    // Only the cases the parser must force off are asserted here. Whether the graph stays available elsewhere
    // depends on the device/driver the test happens to run on, so asserting it would make the case machine-bound.
    if ((mtp_steps > 0 && has_kda) || split_fuse > 0) {
      EXPECT_FALSE(runtime.enable_cuda_graph) << "graph must be off for this configuration";
      EXPECT_TRUE(runtime.cuda_graph_bs.empty()) << "a disabled graph must not keep a capture batch list";
    }
    // Token limits are platform independent: the case exists to prove the restriction leaves them alone.
    EXPECT_EQ(batch.max_token_len, 147456u);
    EXPECT_EQ(batch.split_fuse_token_num, split_fuse);
    // The baseline parser expands max_step_tokens to max_token_len when split-fuse is disabled.
    EXPECT_EQ(runtime.max_step_token_num, split_fuse > 0 ? 12288u : 147456u);
  }
}
#endif

#ifdef ENABLE_DCU
namespace {
// YAML injection uses setenv(overwrite=0), so each case needs its own clean environment.
class DcuGraphEnvGuard {
 public:
  DcuGraphEnvGuard() {
    for (const char *name :
         {"KSANA_DCU_GRAPH_DECODE_MODE", "KSANA_DCU_GRAPH_PREFILL_MODE", "KSANA_DCU_GRAPH_CAPTURE_POLICY",
          "KSANA_DCU_GRAPH_CAPTURE_MODE", "KSANA_DCU_GRAPH_MAX_DECODE_BATCH_SIZE",
          "KSANA_DCU_GRAPH_STARTUP_PREFILL_TOKEN_SIZES", "KSANA_DCU_GRAPH_MAX_PREFILL_TOKENS",
          "KSANA_DCU_GRAPH_WARMUP_STEPS", "KSANA_DCU_GRAPH_MAX_CACHED_PROGRAMS"}) {
      guards_.push_back(std::make_unique<EnvGuard>(name));
      unsetenv(name);
    }
  }

 private:
  std::vector<std::unique_ptr<EnvGuard>> guards_;
};
}  // namespace

TEST_F(ScheduleConfigParserTest, DcuGraphModeMatrixPreservesPrefixAndSplitFuse) {
  const std::vector<std::pair<std::string, GraphExecutionMode>> modes = {{"disabled", GraphExecutionMode::DISABLED},
                                                                         {"piecewise", GraphExecutionMode::PIECEWISE}};
  for (const bool enabled : {false, true})
    for (const auto &mode : modes) {
      SCOPED_TRACE(mode.first + (enabled ? "/on" : "/off"));
      DcuGraphEnvGuard env_guard;
      parser_->Reset();
      const std::string path = CreateTempYamlConfig(true, 256);
      YamlReader reader;
      ASSERT_TRUE(reader.LoadFile(path).OK());
      auto root = reader.GetRootNode();
      root["setting"]["global"]["enable_cuda_graph"] = enabled;
      auto graph = root["setting"]["environment_variable_config"]["hygon"];
      graph["KSANA_DCU_GRAPH_PREFILL_MODE"] = mode.first;
      graph["KSANA_DCU_GRAPH_DECODE_MODE"] = "disabled";
      graph["KSANA_DCU_GRAPH_CAPTURE_POLICY"] = "startup";
      graph["KSANA_DCU_GRAPH_MAX_PREFILL_TOKENS"] = 510;
      {
        std::ofstream file(path);
        file << root;
      }
      ASSERT_TRUE(reader.LoadFile(path).OK());
      auto model = MakeDenseModelConfig();
      model->num_key_value_heads = 1;
      model->max_training_seq_len = 4096;
      ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
      BatchSchedulerConfig schedule;
      ASSERT_TRUE(parser_->GetBatchSchedulerConfig(schedule).OK());
      ASSERT_TRUE(parser_->UpdateModelConfig(*model).OK());
      RuntimeConfig runtime;
      ASSERT_TRUE(parser_->GetRuntimeConfig(runtime).OK());
      EXPECT_EQ(runtime.enable_cuda_graph, enabled);
      EXPECT_EQ(runtime.graph_execution.prefill_mode, mode.second);
      EXPECT_TRUE(runtime.enable_prefix_caching);
    }
}

TEST_F(ScheduleConfigParserTest, DcuLazyDecodeModesParseWithoutChangingPrefix) {
  for (const auto &mode : std::vector<std::pair<std::string, GraphExecutionMode>>{
           {"full", GraphExecutionMode::FULL}, {"piecewise", GraphExecutionMode::PIECEWISE}}) {
    DcuGraphEnvGuard env_guard;
    parser_->Reset();
    const std::string path = CreateTempYamlConfig(true, 0);
    YamlReader reader;
    ASSERT_TRUE(reader.LoadFile(path).OK());
    auto root = reader.GetRootNode();
    root["setting"]["global"]["enable_cuda_graph"] = true;
    auto graph = root["setting"]["environment_variable_config"]["hygon"];
    graph["KSANA_DCU_GRAPH_PREFILL_MODE"] = "disabled";
    graph["KSANA_DCU_GRAPH_DECODE_MODE"] = mode.first;
    graph["KSANA_DCU_GRAPH_CAPTURE_POLICY"] = "lazy";
    graph["KSANA_DCU_GRAPH_MAX_DECODE_BATCH_SIZE"] = 24;
    {
      std::ofstream file(path);
      file << root;
    }
    ASSERT_TRUE(reader.LoadFile(path).OK());
    auto model = MakeDenseModelConfig();
    model->num_key_value_heads = 1;
    model->max_training_seq_len = 4096;
    ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    ASSERT_TRUE(parser_->UpdateModelConfig(*model).OK());
    RuntimeConfig runtime;
    ASSERT_TRUE(parser_->GetRuntimeConfig(runtime).OK());
    EXPECT_TRUE(runtime.enable_prefix_caching);
    EXPECT_EQ(runtime.graph_execution.decode_mode, mode.second);
    EXPECT_EQ(runtime.graph_execution.capture_policy, GraphCapturePolicy::LAZY);
    EXPECT_EQ(runtime.graph_execution.max_decode_batch_size, 24u);
  }
}

TEST_F(ScheduleConfigParserTest, DcuGraphInvalidFieldsReportTheirOwnReason) {
  for (const auto &bad : std::vector<std::pair<std::string, std::string>>{
           {"KSANA_DCU_GRAPH_PREFILL_MODE", "unknown"},
           {"KSANA_DCU_GRAPH_PREFILL_MODE", "full"},
           {"KSANA_DCU_GRAPH_DECODE_MODE", "unknown"},
           {"KSANA_DCU_GRAPH_CAPTURE_MODE", "unknown"},
           {"KSANA_DCU_GRAPH_CAPTURE_POLICY", "unknown"},
           {"KSANA_DCU_GRAPH_MAX_CACHED_PROGRAMS", "0"},
           {"KSANA_DCU_GRAPH_MAX_PREFILL_TOKENS", "-1"},
           {"KSANA_DCU_GRAPH_WARMUP_STEPS", "1x"},
           {"KSANA_DCU_GRAPH_MAX_DECODE_BATCH_SIZE", "18446744073709551616"},
           {"KSANA_DCU_GRAPH_STARTUP_PREFILL_TOKEN_SIZES", "64,0"},
           {"KSANA_DCU_GRAPH_STARTUP_PREFILL_TOKEN_SIZES", "64,"}}) {
    DcuGraphEnvGuard env_guard;
    parser_->Reset();
    const std::string path = CreateTempYamlConfig(false, 0);
    YamlReader reader;
    ASSERT_TRUE(reader.LoadFile(path).OK());
    auto root = reader.GetRootNode();
    root["setting"]["environment_variable_config"]["hygon"][bad.first] = bad.second;
    {
      std::ofstream file(path);
      file << root;
    }
    ASSERT_TRUE(reader.LoadFile(path).OK());
    auto model = MakeDenseModelConfig();
    model->num_key_value_heads = 1;
    model->max_training_seq_len = 4096;
    try {
      parser_->ParseScheduleConfig(reader, *model);
      FAIL() << bad.first;
    } catch (const std::runtime_error &error) {
      EXPECT_NE(std::string(error.what()).find(bad.first), std::string::npos) << error.what();
    }
  }
}

TEST_F(ScheduleConfigParserTest, DcuGraphEnvironmentDefaultsFollowScheduler) {
  DcuGraphEnvGuard env_guard;
  YamlReader reader;
  ASSERT_TRUE(reader.LoadFile(CreateTempYamlConfig(false, 0)).OK());
  auto model = MakeDenseModelConfig();
  model->num_key_value_heads = 1;
  model->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
  RuntimeConfig runtime;
  BatchSchedulerConfig schedule;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime).OK());
  ASSERT_TRUE(parser_->GetBatchSchedulerConfig(schedule).OK());
  const auto &graph = runtime.graph_execution;
  EXPECT_EQ(graph.decode_mode, GraphExecutionMode::DISABLED);
  EXPECT_EQ(graph.prefill_mode, GraphExecutionMode::DISABLED);
  EXPECT_EQ(graph.capture_policy, GraphCapturePolicy::STARTUP);
  EXPECT_EQ(graph.capture_mode, GraphCaptureMode::GLOBAL);
  EXPECT_EQ(graph.max_decode_batch_size, schedule.max_batch_size);
  EXPECT_TRUE(graph.startup_prefill_token_sizes.empty());
  EXPECT_EQ(graph.max_prefill_tokens, 2048u);
  EXPECT_EQ(graph.warmup_steps, 1u);
  EXPECT_EQ(graph.max_cached_programs, 256u);
}

TEST_F(ScheduleConfigParserTest, DcuGraphEnvironmentRespectsShellAndInjectionSwitch) {
  for (const bool inject : {false, true}) {
    DcuGraphEnvGuard env_guard;
    parser_->Reset();
    const std::string path = CreateTempYamlConfig(false, 0);
    YamlReader reader;
    ASSERT_TRUE(reader.LoadFile(path).OK());
    auto root = reader.GetRootNode();
    auto env = root["setting"]["environment_variable_config"];
    env["enable_env_setup"] = inject;
    env["hygon"]["KSANA_DCU_GRAPH_DECODE_MODE"] = "piecewise";
    env["hygon"]["KSANA_DCU_GRAPH_CAPTURE_POLICY"] = "lazy";
    env["hygon"]["KSANA_DCU_GRAPH_MAX_DECODE_BATCH_SIZE"] = "24";
    setenv("KSANA_DCU_GRAPH_DECODE_MODE", "full", 1);
    {
      std::ofstream file(path);
      file << root;
    }
    ASSERT_TRUE(reader.LoadFile(path).OK());
    auto model = MakeDenseModelConfig();
    model->num_key_value_heads = 1;
    model->max_training_seq_len = 4096;
    ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    RuntimeConfig runtime;
    BatchSchedulerConfig schedule;
    ASSERT_TRUE(parser_->GetRuntimeConfig(runtime).OK());
    ASSERT_TRUE(parser_->GetBatchSchedulerConfig(schedule).OK());
    EXPECT_EQ(runtime.graph_execution.decode_mode, GraphExecutionMode::FULL);
    EXPECT_EQ(runtime.graph_execution.capture_policy, inject ? GraphCapturePolicy::LAZY : GraphCapturePolicy::STARTUP);
    EXPECT_EQ(runtime.graph_execution.max_decode_batch_size, inject ? 24u : schedule.max_batch_size);
  }
}

TEST_F(ScheduleConfigParserTest, DcuGraphEnvironmentParsesCaptureSizesAndLimits) {
  DcuGraphEnvGuard env_guard;
  const std::string path = CreateTempYamlConfig(false, 0);
  YamlReader reader;
  ASSERT_TRUE(reader.LoadFile(path).OK());
  auto root = reader.GetRootNode();
  auto env = root["setting"]["environment_variable_config"]["hygon"];
  env["KSANA_DCU_GRAPH_CAPTURE_MODE"] = "stream";
  env["KSANA_DCU_GRAPH_PREFILL_MODE"] = "piecewise";
  env["KSANA_DCU_GRAPH_STARTUP_PREFILL_TOKEN_SIZES"] = "256, 64,128,64";
  env["KSANA_DCU_GRAPH_MAX_PREFILL_TOKENS"] = "8192";
  env["KSANA_DCU_GRAPH_WARMUP_STEPS"] = "0";
  env["KSANA_DCU_GRAPH_MAX_CACHED_PROGRAMS"] = "512";
  {
    std::ofstream file(path);
    file << root;
  }
  ASSERT_TRUE(reader.LoadFile(path).OK());
  auto model = MakeDenseModelConfig();
  model->num_key_value_heads = 1;
  model->max_training_seq_len = 4096;
  ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
  RuntimeConfig runtime;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime).OK());
  EXPECT_EQ(runtime.graph_execution.capture_mode, GraphCaptureMode::THREAD_LOCAL);
  EXPECT_EQ(runtime.graph_execution.prefill_mode, GraphExecutionMode::PIECEWISE);
  EXPECT_EQ(runtime.graph_execution.startup_prefill_token_sizes, (std::vector<size_t>{64, 128, 256}));
  EXPECT_EQ(runtime.graph_execution.max_prefill_tokens, 8192u);
  EXPECT_EQ(runtime.graph_execution.warmup_steps, 0u);
  EXPECT_EQ(runtime.graph_execution.max_cached_programs, 512u);
  setenv("KSANA_DCU_GRAPH_DECODE_MODE", "full", 1);
  setenv("KSANA_DCU_GRAPH_MAX_DECODE_BATCH_SIZE", "0", 1);
  EXPECT_THROW(GraphExecutionConfig::FromEnv(32), std::runtime_error);
}

TEST_F(ScheduleConfigParserTest, DcuKvDtypeResolutionRetainsSharedPrefixFallback) {
  for (const bool prefix : {false, true})
    for (const std::string dtype : {"fp8_e4m3", "fp8_e5m2"}) {
      SCOPED_TRACE(std::to_string(prefix) + "/" + dtype);
      parser_->Reset();
      const std::string path = CreateTempYamlConfig(prefix, 0, false, 0, 4096, true);
      YamlReader reader;
      ASSERT_TRUE(reader.LoadFile(path).OK());
      auto root = reader.GetRootNode();
      root["setting"]["quantization_config"]["kv_cache"]["dtype"] = dtype;
      {
        std::ofstream file(path);
        file << root;
      }
      ASSERT_TRUE(reader.LoadFile(path).OK());
      auto model = MakeDenseModelConfig();
      model->num_key_value_heads = 1;
      model->max_training_seq_len = 4096;
      model->weight_data_type = TYPE_FP16;
      ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
      ASSERT_TRUE(parser_->UpdateModelConfig(*model).OK());
      const std::string model_dir =
          reader.GetScalar<std::string>(reader.GetRootNode(), "model_spec.base_model.model_dir", "");
      ASSERT_FALSE(model_dir.empty());
      ASSERT_NO_THROW(parser_->UpdateMembers(model_dir, *model));
      RuntimeConfig runtime_config;
      ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
      EXPECT_EQ(runtime_config.attn_backend_config.kv_cache_dtype_str, prefix ? "auto" : dtype);
      EXPECT_EQ(runtime_config.attn_backend_config.kv_cache_dtype,
                prefix ? TYPE_FP16 : (dtype == "fp8_e4m3" ? TYPE_FP8_E4M3 : TYPE_FP8_E5M2));
    }
}

TEST_F(ScheduleConfigParserTest, DcuQwenPrefixKeepsEffectiveE5m2KvDtype) {
  for (const std::string type : {"qwen3_5_moe", "qwen3_5_moe_text"}) {
    SCOPED_TRACE(type);
    parser_->Reset();
    const std::string path = CreateTempYamlConfig(true, 0, false, 0, 4096, true);
    YamlReader reader;
    ASSERT_TRUE(reader.LoadFile(path).OK());
    auto root = reader.GetRootNode();
    root["setting"]["quantization_config"]["kv_cache"]["dtype"] = "fp8_e5m2";
    {
      std::ofstream file(path);
      file << root;
    }
    ASSERT_TRUE(reader.LoadFile(path).OK());
    auto model = MakeDenseModelConfig();
    model->type = type;
    model->num_key_value_heads = 1;
    model->max_training_seq_len = 4096;
    model->weight_data_type = TYPE_BF16;
    ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    ASSERT_TRUE(parser_->UpdateModelConfig(*model).OK());
    const std::string model_dir =
        reader.GetScalar<std::string>(reader.GetRootNode(), "model_spec.base_model.model_dir", "");
    ASSERT_NO_THROW(parser_->UpdateMembers(model_dir, *model));
    RuntimeConfig runtime;
    ASSERT_TRUE(parser_->GetRuntimeConfig(runtime).OK());
    EXPECT_EQ(runtime.attn_backend_config.kv_cache_dtype_str, "fp8_e5m2");
    EXPECT_EQ(runtime.attn_backend_config.kv_cache_dtype, TYPE_FP8_E5M2);
    EXPECT_EQ(GetTypeSize(runtime.attn_backend_config.kv_cache_dtype), 1u);
  }
}

TEST_F(ScheduleConfigParserTest, DcuFlexibleCacheConfigurationPreservesTheSharedOption) {
  for (const bool prefix : {false, true}) {
    SCOPED_TRACE(prefix);
    parser_->Reset();
    const std::string path = CreateBatchSharedYamlConfig(false, 8, 0, prefix);
    YamlReader reader;
    ASSERT_TRUE(reader.LoadFile(path).OK());
    auto model = MakeDenseModelConfig();
    model->num_key_value_heads = 1;
    model->max_training_seq_len = 4096;
    ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    ASSERT_TRUE(parser_->UpdateModelConfig(*model).OK());
    RuntimeConfig runtime_config;
    ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
    EXPECT_TRUE(runtime_config.enable_flexible_caching);
  }
}
#endif

TEST(Fp4MoeBackendPolicy, ArchitectureDefaults) {
  EXPECT_EQ(ResolveFp4MoeBackend(nullptr, 120, true).backend, FP4HummingFusedW4A4);
  for (int sm : {0, 80, 90, 100, 121}) {
    EXPECT_EQ(ResolveFp4MoeBackend(nullptr, sm, true).backend, FP4HummingW4A8);
  }
  EXPECT_EQ(ResolveFp4MoeBackend(nullptr, 120, false).backend, FP4HummingW4A8);
  EXPECT_STREQ(ResolveFp4MoeBackend(nullptr, 120, true).source, "architecture_default");
}

TEST(Fp4MoeBackendPolicy, ExplicitOverrides) {
  for (int sm : {90, 120}) {
    EXPECT_EQ(ResolveFp4MoeBackend("humming_w4a8", sm, true).backend, FP4HummingW4A8);
  }
  EXPECT_EQ(ResolveFp4MoeBackend("humming_group_w4a4", 120, true).backend, FP4HummingW4A4);
  EXPECT_EQ(ResolveFp4MoeBackend("humming_fused_w4a4", 120, true).backend, FP4HummingFusedW4A4);
  EXPECT_STREQ(ResolveFp4MoeBackend("humming_group_w4a4", 120, true).source, "explicit");
  EXPECT_EQ(ResolveFp4MoeBackend("marlin", 120, true).backend, FP4Marlin);
  EXPECT_EQ(ResolveFp4MoeBackend("humming_w4a16", 120, true).backend, FP4HummingW4A16);
  EXPECT_EQ(ResolveFp4MoeBackend("triton", 120, true).backend, FP4Triton);
}

TEST(Fp4MoeBackendPolicy, LegacyAliasAndInvalidValues) {
  auto legacy = ResolveFp4MoeBackend("humming_w4a4", 120, true);
  EXPECT_EQ(legacy.backend, FP4HummingW4A4);
  EXPECT_TRUE(legacy.legacy_alias);
  EXPECT_STREQ(legacy.name, "humming_group_w4a4");
  EXPECT_FALSE(ResolveFp4MoeBackend("humming_group_w4a4", 120, true).legacy_alias);
  for (const char *invalid : {"", "humming_group_W4A4", "humming_group_w4a4 ", "bad_backend"}) {
    EXPECT_THROW(ResolveFp4MoeBackend(invalid, 120, true), std::runtime_error);
  }
}

TEST(Fp4MoeBackendPolicy, UnavailableBuild) {
  for (const char *unavailable : {"humming_group_w4a4", "humming_w4a4", "humming_fused_w4a4"}) {
    for (int sm : {0, 90, 100, 120, 121}) {
      EXPECT_ANY_THROW(ResolveFp4MoeBackend(unavailable, sm, false));
      if (sm != 120) EXPECT_ANY_THROW(ResolveFp4MoeBackend(unavailable, sm, true));
    }
  }
  EXPECT_EQ(ResolveFp4MoeBackend("bad_backend", 90, false).backend, FP4Triton);
  EXPECT_STREQ(ResolveFp4MoeBackend("bad_backend", 90, false).source, "legacy_fallback");
  EXPECT_EQ(ResolveFp4MoeBackend("humming_w4a8", 120, false).backend, FP4HummingW4A8);
}

TEST_F(ScheduleConfigParserTest, Fp4BackendDefaultAndExplicitEndToEnd) {
  EnvGuard guard("FP4_MOE_BACKEND");
  const auto yaml_path = CreateTempYamlConfig();
  YamlReader reader;
  ASSERT_TRUE(reader.LoadFile(yaml_path).OK());
  auto model = LoadModelConfig(
      reader.GetScalar<std::string>(reader.GetRootNode(), "model_spec.base_model.model_dir", ""), false);
  int sm = 0;
#ifdef ENABLE_CUDA
  sm = GetCurrentDeviceSmVersion();
#endif
  for (const char *value : {static_cast<const char *>(nullptr), "humming_w4a8", "humming_group_w4a4", "humming_w4a4",
                            "humming_fused_w4a4"}) {
    SCOPED_TRACE(value ? value : "architecture default");
    parser_->Reset();
    if (value)
      setenv("FP4_MOE_BACKEND", value, 1);
    else
      unsetenv("FP4_MOE_BACKEND");
    const bool sm120_backend = value && std::string(value) != "humming_w4a8";
    if (sm120_backend && (!kHasSm120Fp4Moe || sm != 120)) {
      EXPECT_THROW(parser_->ParseScheduleConfig(reader, *model), std::runtime_error);
      continue;
    }
    ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    RuntimeConfig config;
    ASSERT_TRUE(parser_->GetRuntimeConfig(config).OK());
    EXPECT_EQ(config.fp4_moe_backend, ResolveFp4MoeBackend(value, sm).backend);
  }
}

TEST_F(ScheduleConfigParserTest, Fp4BackendInvalidEndToEnd) {
  EnvGuard guard("FP4_MOE_BACKEND");
  setenv("FP4_MOE_BACKEND", "bad_backend", 1);
  const auto yaml_path = CreateTempYamlConfig();
  YamlReader reader;
  ASSERT_TRUE(reader.LoadFile(yaml_path).OK());
  auto model = LoadModelConfig(
      reader.GetScalar<std::string>(reader.GetRootNode(), "model_spec.base_model.model_dir", ""), false);
  if (kHasSm120Fp4Moe) {
    EXPECT_THROW(parser_->ParseScheduleConfig(reader, *model), std::runtime_error);
  } else {
    ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    RuntimeConfig config;
    ASSERT_TRUE(parser_->GetRuntimeConfig(config).OK());
    EXPECT_EQ(config.fp4_moe_backend, FP4Triton);
  }
}

TEST(MoeParallelGeometryTest, RejectsInvalidParallelSizesBeforeDivision) {
  for (const auto &sizes : std::vector<std::pair<size_t, size_t>>{{0, 1}, {8, 0}, {4, 8}, {8, 3}}) {
    EXPECT_ANY_THROW(ResolveMoeTensorParallelSize(sizes.first, sizes.second));
  }
  EXPECT_EQ(ResolveMoeTensorParallelSize(8, 8), 1);
  EXPECT_EQ(ResolveMoeTensorParallelSize(8, 4), 2);
  EXPECT_EQ(ResolveMoeTensorParallelSize(8, 2), 4);
  EXPECT_EQ(ResolveMoeTensorParallelSize(8, 1), 8);
}

#if defined(ENABLE_CUDA) && (defined(HAS_SM120) || defined(HAS_SM120A))
TEST_F(ScheduleConfigParserTest, TensorParallelAutoDetectionPrecedesMoeValidation) {
  int devices = 0;
  GetDeviceCount(&devices);
  ASSERT_GT(devices, 0);
  const auto yaml_path = CreateTempYamlConfig();
  for (bool omitted : {true, false}) {
    parser_->Reset();
    YamlReader reader;
    ASSERT_TRUE(reader.LoadFile(yaml_path).OK());
    auto root = reader.GetRootNode();
    if (omitted)
      root["setting"]["global"].remove("tensor_para_size");
    else
      root["setting"]["global"]["tensor_para_size"] = 0;
    root["setting"]["global"]["expert_para_size"] = devices;
    auto model = LoadModelConfig(root["model_spec"]["base_model"]["model_dir"].as<std::string>(), false);
    auto reload = [&]() {
      std::ofstream(yaml_path) << root;
      ASSERT_TRUE(reader.LoadFile(yaml_path).OK());
    };
    reload();
    ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    RuntimeConfig config;
    ASSERT_TRUE(parser_->GetRuntimeConfig(config).OK());
    EXPECT_EQ(config.parallel_basic_config.tensor_parallel_size, static_cast<size_t>(devices));
    root["setting"]["global"]["expert_para_size"] = devices + 1;
    reload();
    EXPECT_ANY_THROW(parser_->ParseScheduleConfig(reader, *model));
    root["setting"]["global"]["expert_para_size"] = 0;
    reload();
    EXPECT_ANY_THROW(parser_->ParseScheduleConfig(reader, *model));
  }
}
#endif

TEST_F(ScheduleConfigParserTest, Nvfp4CodecGeometry) {
  const auto yaml_path = CreateTempYamlConfig();
  for (const auto &[heads, dtype, has_dsv4, should_pass] :
       std::vector<std::tuple<size_t, DataType, bool, bool>>{{8, TYPE_BF16, true, true},
                                                             {16, TYPE_BF16, true, true},
                                                             {4, TYPE_BF16, true, false},
                                                             {8, TYPE_FP16, true, false},
                                                             {8, TYPE_BF16, false, false}}) {
    SCOPED_TRACE(fmt::format("heads={}, dtype={}, has_dsv4={}", heads, static_cast<int>(dtype), has_dsv4));
    parser_->Reset();
    YamlReader reader;
    ASSERT_TRUE(reader.LoadFile(yaml_path).OK());
    auto root = reader.GetRootNode();
    // Codec geometry is per rank; TP=1 exercises H8/H16 without requiring an eight-device runner.
    root["setting"]["global"]["tensor_para_size"] = 1;
    root["setting"]["quantization_config"]["kv_cache"]["dtype"] = "nvfp4_ds_mla";
    std::ofstream(yaml_path) << root;
    ASSERT_TRUE(reader.LoadFile(yaml_path).OK());
    const auto model_dir = root["model_spec"]["base_model"]["model_dir"].as<std::string>();
    auto model = LoadModelConfig(model_dir, false);
    ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    model->weight_data_type = dtype;
    model->size_per_head = 512;
    model->head_num = heads;
    model->dsv4_attn_config.qk_rope_head_dim = 64;
    model->dsv4_attn = has_dsv4 ? &model->dsv4_attn_config : nullptr;
    bool supported_sm = false;
#if defined(ENABLE_CUDA) && (defined(HAS_SM120) || defined(HAS_SM120A))
    supported_sm = GetCurrentDeviceSmVersion() == 120;
#endif
    if (should_pass && supported_sm) {
      EXPECT_NO_THROW(parser_->UpdateMembers(model_dir, *model));
      RuntimeConfig config;
      ASSERT_TRUE(parser_->GetRuntimeConfig(config).OK());
      EXPECT_EQ(config.attn_backend_config.kv_cache_dtype_str, "nvfp4_ds_mla");
      EXPECT_EQ(config.attn_backend_config.kv_cache_dtype, TYPE_NVFP4_DS_MLA);
    } else {
      EXPECT_ANY_THROW(parser_->UpdateMembers(model_dir, *model));
    }
  }
}

#if defined(ENABLE_CUDA) && (defined(HAS_SM120) || defined(HAS_SM120A))
TEST_F(ScheduleConfigParserTest, Nvfp4CodecContextParallelRejection) {
  if (GetCurrentDeviceSmVersion() != 120) GTEST_SKIP() << "NVFP4 codec requires an SM120 device";
  int devices = 0;
  GetDeviceCount(&devices);
  if (devices < 2) GTEST_SKIP() << "PCP codec rejection requires two visible devices";
  const auto yaml_path = CreateTempYamlConfig();
  {
    parser_->Reset();
    YamlReader reader;
    ASSERT_TRUE(reader.LoadFile(yaml_path).OK());
    auto root = reader.GetRootNode();
    root["setting"]["global"]["tensor_para_size"] = 2;
    root["setting"]["context_parallel"]["attn_cp_size"] = 2;
    root["setting"]["quantization_config"]["kv_cache"]["dtype"] = "nvfp4_ds_mla";
    std::ofstream(yaml_path) << root;
    ASSERT_TRUE(reader.LoadFile(yaml_path).OK());
    const auto model_dir = root["model_spec"]["base_model"]["model_dir"].as<std::string>();
    auto model = LoadModelConfig(model_dir, false);
    ASSERT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    // Valid codec geometry ensures the rejection comes from PCP support, not head shape.
    RuntimeConfig runtime_config;
    ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
    ASSERT_EQ(runtime_config.parallel_basic_config.attn_cp_size, 2);
    model->weight_data_type = TYPE_BF16;
    model->size_per_head = 512;
    model->head_num = 16;
    model->dsv4_attn_config.qk_rope_head_dim = 64;
    model->dsv4_attn = &model->dsv4_attn_config;
    try {
      parser_->UpdateMembers(model_dir, *model);
      FAIL() << "NVFP4 codec must reject PCP";
    } catch (const std::runtime_error &error) {
      EXPECT_NE(std::string(error.what()).find("nvfp4_ds_mla does not support PCP"), std::string::npos);
    }
  }
}
#endif

TEST(MoeParallelGeometryTest, TensorPartnersOwnSameExpertWindow) {
  for (size_t ep : {1UL, 2UL, 4UL, 8UL}) {
    for (size_t rank = 0; rank < 8; ++rank) {
      EXPECT_EQ(MoeGlobalExpertRank(rank, ep, 0), rank % ep);
      EXPECT_EQ(MoeGlobalExpertRank(rank, ep, 1), ep + rank % ep);
      for (size_t other = rank % ep; other < 8; other += ep) {
        EXPECT_EQ(MoeGlobalExpertRank(rank, ep, 0), MoeGlobalExpertRank(other, ep, 0));
      }
    }
  }
  EXPECT_ANY_THROW(MoeGlobalExpertRank(0, 0, 0));
}

TEST(MoeParallelGeometryTest, BackboneAndDraftTileConstraints) {
  for (const auto &layer : std::vector<std::pair<size_t, size_t>>{{384, 6}, {128, 3}}) {
    EXPECT_NO_THROW(ValidateHummingMoeShape(5120, 2304, layer.first, layer.second, 8, 8, 1, 128));
    EXPECT_NO_THROW(ValidateHummingMoeShape(5120, 2304, layer.first, layer.second, 8, 4, 1, 128));
    EXPECT_NO_THROW(ValidateHummingMoeShape(5120, 2304, layer.first, layer.second, 8, 2, 1, 64));
    EXPECT_ANY_THROW(ValidateHummingMoeShape(5120, 2304, layer.first, layer.second, 8, 2, 1, 128));
    EXPECT_ANY_THROW(ValidateHummingMoeShape(5120, 2304, layer.first, layer.second, 8, 1, 1, 64));
  }
  EXPECT_ANY_THROW(ValidateHummingMoeShape(5120, 2305, 384, 6, 8, 4, 1, 128));
  EXPECT_ANY_THROW(ValidateHummingMoeShape(5120, 2304, 383, 6, 8, 4, 1, 128));
  EXPECT_ANY_THROW(ValidateHummingMoeShape(5120, 2304, 128, 129, 8, 4, 1, 128));
  EXPECT_ANY_THROW(ValidateHummingMoeShape(5120, 2304, 384, 6, 8, 4, 0, 128));
}

TEST_F(ScheduleConfigParserTest, DecodeMoeSwitchesDefaultYamlAndEnv) {
  EnvGuard g_fast("KSANA_HUMMING_DECODE_MAX_M");
  EnvGuard g_absorb("KSANA_ENABLE_DECODE_SHARED_ABSORPTION");
  EnvGuard g_residual("KSANA_ENABLE_DECODE_MOE_RESIDUAL_FUSION");
  unsetenv("KSANA_HUMMING_DECODE_MAX_M");
  unsetenv("KSANA_ENABLE_DECODE_SHARED_ABSORPTION");
  unsetenv("KSANA_ENABLE_DECODE_MOE_RESIDUAL_FUSION");

  const std::string yaml_path = CreateTempYamlConfig();
  ASSERT_FALSE(yaml_path.empty());

  auto parse_with = [&](const char *yaml_fast, const char *env_fast, const char *yaml_absorb, const char *env_absorb,
                        const char *yaml_residual, const char *env_residual) {
    parser_->Reset();
    YamlReader reader;
    EXPECT_TRUE(reader.LoadFile(yaml_path).OK());
    YAML::Node root = reader.GetRootNode();
    root["setting"].remove("moe");
    if (yaml_fast != nullptr || yaml_absorb != nullptr || yaml_residual != nullptr) {
      YAML::Node moe;
      if (yaml_fast != nullptr) {
        if (std::string(yaml_fast) == "__bool_false__") {
          moe["decode_fast_moe"] = false;
        } else if (std::string(yaml_fast) == "__bool_true__") {
          moe["decode_fast_moe"] = true;
        } else if (std::string(yaml_fast) == "__int_256__") {
          moe["decode_fast_moe"] = 256;
        } else if (std::string(yaml_fast) == "__int_1024__") {
          moe["decode_fast_moe"] = 1024;
        } else {
          moe["decode_fast_moe"] = yaml_fast;
        }
      }
      if (yaml_absorb != nullptr) {
        moe["enable_decode_shared_expert_absorption"] = (std::string(yaml_absorb) == "true");
      }
      if (yaml_residual != nullptr) {
        moe["enable_decode_moe_residual_fusion"] = (std::string(yaml_residual) == "true");
      }
      root["setting"]["moe"] = moe;
    }
    std::ofstream(yaml_path) << root;
    EXPECT_TRUE(reader.LoadFile(yaml_path).OK());
    const std::string model_dir = root["model_spec"]["base_model"]["model_dir"].as<std::string>();
    auto model = LoadModelConfig(model_dir, false);
    auto set_or_unset = [](const char *name, const char *val) {
      if (val == nullptr) {
        unsetenv(name);
      } else {
        setenv(name, val, 1);
      }
    };
    set_or_unset("KSANA_HUMMING_DECODE_MAX_M", env_fast);
    set_or_unset("KSANA_ENABLE_DECODE_SHARED_ABSORPTION", env_absorb);
    set_or_unset("KSANA_ENABLE_DECODE_MOE_RESIDUAL_FUSION", env_residual);
    EXPECT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    RuntimeConfig rc;
    EXPECT_TRUE(parser_->GetRuntimeConfig(rc).OK());
    return rc;
  };

  // 1. All omitted & env unset -> all three switches default to OFF / false.
  RuntimeConfig rc = parse_with(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, 0);
  EXPECT_EQ(ResolveDecodeFastMoeMaxTokens(rc), 0);
  EXPECT_FALSE(rc.enable_decode_shared_expert_absorption);
  EXPECT_FALSE(ResolveDecodeSharedExpertAbsorption(rc));
  EXPECT_FALSE(rc.enable_decode_moe_residual_fusion);
  EXPECT_FALSE(ResolveDecodeMoeResidualFusion(rc));

  // 2. setting.moe.decode_fast_moe YAML variants & env override.
  rc = parse_with("auto", nullptr, nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, -1);
  EXPECT_EQ(ResolveDecodeFastMoeMaxTokens(rc), -1);

  rc = parse_with("__bool_true__", nullptr, nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, -1);

  rc = parse_with("__bool_false__", nullptr, nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, 0);

  rc = parse_with("__int_256__", nullptr, nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, 256);

  rc = parse_with("__int_1024__", nullptr, nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, 512);

  rc = parse_with("bad_val", nullptr, nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, 0);

  rc = parse_with("auto", "bad_env", nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, -1);

  {
    int32_t out_m = 99;
    EXPECT_FALSE(ParseDecodeFastMoeValue("", out_m));
    EXPECT_FALSE(ParseDecodeFastMoeValue("   ", out_m));
    EXPECT_FALSE(ParseDecodeFastMoeValue("-2", out_m));
  }

  rc = parse_with("off", "auto", nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, -1);
  EXPECT_EQ(ResolveDecodeFastMoeMaxTokens(rc), -1);

  rc = parse_with("auto", "128", nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, 128);

  rc = parse_with("off", "1024", nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, 512);
  EXPECT_EQ(ResolveDecodeFastMoeMaxTokens(rc), 512);

  rc = parse_with("__int_256__", "off", nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, 0);

  rc = parse_with("__int_256__", "invalid_fast", nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, 256);

  rc = parse_with("__int_256__", "99999999999999999999999", nullptr, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc.decode_fast_moe_max_tokens, 256);

  // 3. setting.moe.enable_decode_shared_expert_absorption YAML & env override + decode_fast_moe precondition.
  // When decode_fast_moe is off (0), parsed switch stays true but Resolve* returns false with blocked=true.
  rc = parse_with(nullptr, nullptr, "true", nullptr, nullptr, nullptr);
  EXPECT_TRUE(rc.enable_decode_shared_expert_absorption);
  {
    bool blocked = false;
    EXPECT_FALSE(ResolveDecodeSharedExpertAbsorption(rc, &blocked));
    EXPECT_TRUE(blocked);
  }

  rc = parse_with("auto", nullptr, "true", nullptr, nullptr, nullptr);
  EXPECT_TRUE(rc.enable_decode_shared_expert_absorption);
  {
    bool blocked = true;
    EXPECT_TRUE(ResolveDecodeSharedExpertAbsorption(rc, &blocked));
    EXPECT_FALSE(blocked);
  }

  rc = parse_with("auto", nullptr, "false", "1", nullptr, nullptr);
  EXPECT_TRUE(rc.enable_decode_shared_expert_absorption);
  EXPECT_TRUE(ResolveDecodeSharedExpertAbsorption(rc));

  rc = parse_with("auto", nullptr, "true", "0", nullptr, nullptr);
  EXPECT_FALSE(rc.enable_decode_shared_expert_absorption);
  EXPECT_FALSE(ResolveDecodeSharedExpertAbsorption(rc));

  rc = parse_with("auto", nullptr, "true", "FALSE", nullptr, nullptr);
  EXPECT_FALSE(rc.enable_decode_shared_expert_absorption);

  rc = parse_with("auto", nullptr, "true", "not_a_bool", nullptr, nullptr);
  EXPECT_TRUE(rc.enable_decode_shared_expert_absorption);
  EXPECT_TRUE(ResolveDecodeSharedExpertAbsorption(rc));

  // 4. setting.moe.enable_decode_moe_residual_fusion YAML & env override + decode_fast_moe precondition.
  rc = parse_with(nullptr, nullptr, nullptr, nullptr, "true", nullptr);
  EXPECT_TRUE(rc.enable_decode_moe_residual_fusion);
  {
    bool blocked = false;
    EXPECT_FALSE(ResolveDecodeMoeResidualFusion(rc, &blocked));
    EXPECT_TRUE(blocked);
  }

  rc = parse_with("auto", nullptr, nullptr, nullptr, "true", nullptr);
  EXPECT_TRUE(rc.enable_decode_moe_residual_fusion);
  {
    bool blocked = true;
    EXPECT_TRUE(ResolveDecodeMoeResidualFusion(rc, &blocked));
    EXPECT_FALSE(blocked);
  }

  rc = parse_with("auto", nullptr, nullptr, nullptr, "false", "on");
  EXPECT_TRUE(rc.enable_decode_moe_residual_fusion);
  EXPECT_TRUE(ResolveDecodeMoeResidualFusion(rc));

  rc = parse_with("auto", nullptr, nullptr, nullptr, "true", "off");
  EXPECT_FALSE(rc.enable_decode_moe_residual_fusion);
  EXPECT_FALSE(ResolveDecodeMoeResidualFusion(rc));

  rc = parse_with("auto", nullptr, nullptr, nullptr, "true", "not_a_bool");
  EXPECT_TRUE(rc.enable_decode_moe_residual_fusion);
  EXPECT_TRUE(ResolveDecodeMoeResidualFusion(rc));
}

TEST_F(ScheduleConfigParserTest, SmallNBf16GemmSwitchDefaultAndYaml) {
  const std::string yaml_path = CreateTempYamlConfig();
  ASSERT_FALSE(yaml_path.empty());

  auto parse_small_n = [&](const char *yaml_val) {
    parser_->Reset();
    YamlReader reader;
    EXPECT_TRUE(reader.LoadFile(yaml_path).OK());
    YAML::Node root = reader.GetRootNode();
    if (yaml_val == nullptr) {
      if (root["setting"]["global"]) {
        root["setting"]["global"].remove("enable_small_n_bf16_gemm");
      }
    } else {
      root["setting"]["global"]["enable_small_n_bf16_gemm"] = (std::string(yaml_val) == "true");
    }
    std::ofstream(yaml_path) << root;
    EXPECT_TRUE(reader.LoadFile(yaml_path).OK());
    const std::string model_dir = root["model_spec"]["base_model"]["model_dir"].as<std::string>();
    auto model = LoadModelConfig(model_dir, false);
    EXPECT_TRUE(parser_->ParseScheduleConfig(reader, *model).OK());
    RuntimeConfig rc;
    EXPECT_TRUE(parser_->GetRuntimeConfig(rc).OK());
    return rc;
  };

  EXPECT_FALSE(parse_small_n(nullptr).enable_small_n_bf16_gemm);
  EXPECT_TRUE(parse_small_n("true").enable_small_n_bf16_gemm);
  EXPECT_FALSE(parse_small_n("false").enable_small_n_bf16_gemm);
}

}  // namespace ksana_llm
