/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen/qwen_config_parser.h"

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "models/base/model_arch.h"
#include "models/eagle3/eagle3_draft_config.h"
#include "models/qwen/qwen_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class QwenConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<QwenConfigParser>();
    const auto* test_info = testing::UnitTest::GetInstance()->current_test_info();
    model_dir_ = std::filesystem::temp_directory_path() /
                 ("ksana_qwen_parser_" + std::to_string(getpid()) + "_" + test_info->name());
    std::filesystem::remove_all(model_dir_);
    std::filesystem::create_directories(model_dir_);
  }

  void TearDown() override {
    parser_.reset();
    std::filesystem::remove_all(model_dir_);
  }

  void WriteDraftConfig(const nlohmann::json& draft_json) {
    std::filesystem::create_directories(model_dir_ / "draft_model");
    std::ofstream config_file(model_dir_ / "draft_model" / "config.json");
    ASSERT_TRUE(config_file.is_open());
    config_file << draft_json;
  }

  // Helper: Create realistic config based on Qwen3-32B-W4A8-AWQ
  nlohmann::json CreateBaseConfig() {
    return {{"architectures", {"Qwen3ForCausalLM"}},
            {"bos_token_id", 151643},
            {"eos_token_id", 151645},
            {"head_dim", 128},
            {"hidden_size", 5120},
            {"intermediate_size", 25600},
            {"max_position_embeddings", 40960},
            {"num_attention_heads", 64},
            {"num_hidden_layers", 64},
            {"num_key_value_heads", 8},
            {"rms_norm_eps", 1e-06},
            {"rope_theta", 1000000},
            {"tie_word_embeddings", false},
            {"vocab_size", 151936}};
  }

  // Helper: Parse config and return QwenConfig
  std::shared_ptr<QwenConfig> ParseConfig(const nlohmann::json& config_json, const std::string& model_dir = "") {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, model_dir, model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<QwenConfig>(model_config);
  }

  std::unique_ptr<QwenConfigParser> parser_;
  std::filesystem::path model_dir_;
};

// Test basic model config parsing with and without quantization
TEST_F(QwenConfigParserTest, ParseModelConfigBasic) {
  // Test with quantization
  nlohmann::json config_with_quant = CreateBaseConfig();
  config_with_quant["quantization_config"] = {{"quant_method", "modelopt"},
                                              {"quant_algo", "W4A8_AWQ"},
                                              {"producer", {{"name", "modelopt"}, {"version", "0.33.1"}}}};

  auto qwen_config = ParseConfig(config_with_quant);
  ASSERT_NE(qwen_config, nullptr);

  // Verify basic parameters
  EXPECT_EQ(qwen_config->head_num, 64);
  EXPECT_EQ(qwen_config->num_key_value_heads, 8);
  EXPECT_EQ(qwen_config->inter_size, 25600);
  EXPECT_EQ(qwen_config->vocab_size, 151936);
  EXPECT_EQ(qwen_config->num_layer, 64);
  EXPECT_EQ(qwen_config->hidden_units, 5120);
  EXPECT_FLOAT_EQ(qwen_config->rope_theta, 1000000.0f);
  EXPECT_FLOAT_EQ(qwen_config->layernorm_eps, 1e-6);
  EXPECT_EQ(qwen_config->start_id, 151643);
  EXPECT_EQ(qwen_config->end_id, 151645);
  EXPECT_EQ(qwen_config->max_position_embeddings, 40960);
  EXPECT_EQ(qwen_config->size_per_head, 128);
  EXPECT_FALSE(qwen_config->tie_word_embeddings);
  EXPECT_FALSE(qwen_config->is_visual);

  // Verify quantization
  EXPECT_NE(qwen_config->quant, nullptr);
  EXPECT_EQ(qwen_config->quant_config.method, QUANT_W4A8_AWQ);

  // Test without quantization
  nlohmann::json config_no_quant = CreateBaseConfig();
  auto qwen_config_no_quant = ParseConfig(config_no_quant);
  EXPECT_EQ(qwen_config_no_quant->quant, nullptr);
}

// Test special field handling: head_dim, tie_word_embeddings, visual
TEST_F(QwenConfigParserTest, ParseModelConfigSpecialFields) {
  // Test missing head_dim
  nlohmann::json config = CreateBaseConfig();
  config.erase("head_dim");
  auto qwen_config = ParseConfig(config);
  EXPECT_EQ(qwen_config->size_per_head, 5120u / 64u);  // hidden_units / head_num = 80

  // Test tie_word_embeddings present
  config = CreateBaseConfig();
  config["tie_word_embeddings"] = true;
  qwen_config = ParseConfig(config);
  EXPECT_TRUE(qwen_config->tie_word_embeddings);
  EXPECT_TRUE(qwen_config->exist_tie_embeddings_param);

  // Test tie_word_embeddings absent
  config = CreateBaseConfig();
  config.erase("tie_word_embeddings");
  qwen_config = ParseConfig(config);
  EXPECT_FALSE(qwen_config->exist_tie_embeddings_param);
  EXPECT_FALSE(qwen_config->tie_word_embeddings);

  // Test visual field
  config = CreateBaseConfig();
  config["visual"] = {{"config", "test"}};
  qwen_config = ParseConfig(config);
  EXPECT_TRUE(qwen_config->is_visual);
}

// Test qk-norm / qkv-bias flags derived from model_type (previously patched in model_instance.cpp)
TEST_F(QwenConfigParserTest, ParseModelConfigQkNormFlags) {
  // qwen3 applies pre-RoPE QK-Norm and no QKV bias.
  nlohmann::json qwen3_config = CreateBaseConfig();
  qwen3_config["model_type"] = "qwen3";
  auto qwen3 = ParseConfig(qwen3_config);
  EXPECT_TRUE(qwen3->enable_qk_pre_norm_before_rotary_pos);
  EXPECT_FALSE(qwen3->enable_add_qkv_bias);

  // qwen (default model_type) uses QKV bias and no pre-RoPE QK-Norm.
  nlohmann::json qwen_config = CreateBaseConfig();
  auto qwen = ParseConfig(qwen_config);
  EXPECT_FALSE(qwen->enable_qk_pre_norm_before_rotary_pos);
  EXPECT_TRUE(qwen->enable_add_qkv_bias);

  // qwen2 also uses QKV bias and no pre-RoPE QK-Norm.
  nlohmann::json qwen2_config = CreateBaseConfig();
  qwen2_config["model_type"] = "qwen2";
  auto qwen2 = ParseConfig(qwen2_config);
  EXPECT_FALSE(qwen2->enable_qk_pre_norm_before_rotary_pos);
  EXPECT_TRUE(qwen2->enable_add_qkv_bias);
}

// Test quantization config parsing
TEST_F(QwenConfigParserTest, ParseQuantConfig) {
  std::shared_ptr<QwenConfig> qwen_config = std::make_shared<QwenConfig>();

  // Test W4A8_AWQ quantization
  nlohmann::json config_w4a8 = {
      {"quantization_config",
       {{"quant_method", "modelopt"}, {"quant_algo", "W4A8_AWQ"}, {"producer", {{"name", "modelopt"}}}}}};
  parser_->ParseQuantConfig(config_w4a8, qwen_config, "", "");
  EXPECT_NE(qwen_config->quant, nullptr);
  EXPECT_EQ(qwen_config->quant_config.method, QUANT_W4A8_AWQ);

  // Test no quantization
  qwen_config = std::make_shared<QwenConfig>();
  nlohmann::json config_no_quant = {{"model_type", "qwen3"}};
  parser_->ParseQuantConfig(config_no_quant, qwen_config, "", "");
  EXPECT_EQ(qwen_config->quant, nullptr);

  // Test unsupported quant_method (now logs error instead of throwing)
  qwen_config = std::make_shared<QwenConfig>();
  nlohmann::json config_unsupported = {{"quantization_config", {{"quant_method", "unsupported"}}}};
  parser_->ParseQuantConfig(config_unsupported, qwen_config, "", "");
  EXPECT_NE(qwen_config->quant, nullptr);  // is_quant is set, but quant_config is not properly configured

  // Test unsupported quant_algo in modelopt (now logs error instead of throwing)
  qwen_config = std::make_shared<QwenConfig>();
  nlohmann::json config_bad_algo = {
      {"quantization_config", {{"quant_method", "modelopt"}, {"quant_algo", "UNSUPPORTED"}}}};
  parser_->ParseQuantConfig(config_bad_algo, qwen_config, "", "");
  EXPECT_NE(qwen_config->quant, nullptr);  // is_quant is set, but quant_config is not properly configured

  // Test missing quant_algo in modelopt (will throw due to missing key in json)
  qwen_config = std::make_shared<QwenConfig>();
  nlohmann::json config_missing_algo = {{"quantization_config", {{"quant_method", "modelopt"}}}};
  parser_->ParseQuantConfig(config_missing_algo, qwen_config, "", "");
  EXPECT_NE(qwen_config->quant, nullptr);  // is_quant is set, but quant_config is not properly configured
}

// Test default values and comprehensive config
TEST_F(QwenConfigParserTest, ParseModelConfigDefaultsAndComprehensive) {
  // Test with minimal config (should use defaults)
  nlohmann::json minimal_config = {{"model_type", "qwen3"}};
  auto qwen_config = ParseConfig(minimal_config);
  EXPECT_EQ(qwen_config->head_num, 64);
  EXPECT_EQ(qwen_config->vocab_size, 151936);
  EXPECT_FLOAT_EQ(qwen_config->rope_theta, 1000000.0f);

  // Test comprehensive config with custom values
  nlohmann::json comprehensive_config = {
      {"bos_token_id", 100},
      {"eos_token_id", 101},
      {"pad_token_id", 102},
      {"head_dim", 256},
      {"hidden_size", 1024},
      {"intermediate_size", 4096},
      {"max_position_embeddings", 8192},
      {"num_attention_heads", 16},
      {"num_hidden_layers", 24},
      {"num_key_value_heads", 4},
      {"rms_norm_eps", 1e-5},
      {"rope_theta", 10000.0},
      {"tie_word_embeddings", true},
      {"vocab_size", 50000},
      {"visual", {{"config", "test"}}},
      {"quantization_config",
       {{"quant_method", "modelopt"}, {"quant_algo", "W4A8_AWQ"}, {"producer", {{"name", "modelopt"}}}}}};

  qwen_config = ParseConfig(comprehensive_config);
  EXPECT_EQ(qwen_config->start_id, 100);
  EXPECT_EQ(qwen_config->end_id, 101);
  EXPECT_EQ(qwen_config->pad_id, 102);
  EXPECT_EQ(qwen_config->size_per_head, 256);
  EXPECT_EQ(qwen_config->hidden_units, 1024);
  EXPECT_EQ(qwen_config->inter_size, 4096);
  EXPECT_EQ(qwen_config->max_position_embeddings, 8192);
  EXPECT_EQ(qwen_config->head_num, 16);
  EXPECT_EQ(qwen_config->num_layer, 24);
  EXPECT_EQ(qwen_config->num_key_value_heads, 4);
  EXPECT_FLOAT_EQ(qwen_config->layernorm_eps, 1e-5);
  EXPECT_FLOAT_EQ(qwen_config->rope_theta, 10000.0f);
  EXPECT_TRUE(qwen_config->tie_word_embeddings);
  EXPECT_EQ(qwen_config->vocab_size, 50000);
  EXPECT_TRUE(qwen_config->is_visual);
  EXPECT_NE(qwen_config->quant, nullptr);
  EXPECT_EQ(qwen_config->quant_config.method, QUANT_W4A8_AWQ);
}

// A Qwen target carries EAGLE3 in a sibling draft_model/ directory. Discovery must run unconditionally so
// the schedule parser can decide whether to enable EAGLE3, and must leave the target inactive when absent.
TEST_F(QwenConfigParserTest, ParseModelConfigBindsDiscoveredEagle3DraftAndDefaultsToInactive) {
  const std::string model_dir = model_dir_.string();

  auto without_draft = ParseConfig(CreateBaseConfig(), model_dir);
  ASSERT_NE(without_draft, nullptr);
  EXPECT_EQ(without_draft->eagle3, nullptr);
  EXPECT_FALSE(HasEagle3Draft(without_draft->eagle3_config));

  WriteDraftConfig({{"architectures", {GetEagle3ArchitectureName(Eagle3Architecture::kLlamaForCausalLMEagle3)}},
                    {"hidden_size", 5120},
                    {"vocab_size", 151936}});
  auto with_draft = ParseConfig(CreateBaseConfig(), model_dir);
  ASSERT_NE(with_draft, nullptr);
  ASSERT_NE(with_draft->eagle3, nullptr);
  EXPECT_EQ(with_draft->eagle3, &with_draft->eagle3_config);
  EXPECT_EQ(with_draft->eagle3_config.architecture, Eagle3Architecture::kLlamaForCausalLMEagle3);
  EXPECT_EQ(with_draft->eagle3_config.draft_model_path, (model_dir_ / "draft_model").string());
}

// PytorchConfigParser flattens a Qwen3-VL wrapper to its "qwen3_vl_text" backbone; the parser restores
// "qwen3_vl" so the DeepStack gate and architecture table both route it to the Qwen backbone.
TEST_F(QwenConfigParserTest, ParseModelConfigRestoresQwen3VlWrapperType) {
  auto config = CreateBaseConfig();
  config.erase("visual");
  config["_qwen3_vl_has_visual"] = true;
  config["_qwen3_vl_num_deepstack_layers"] = 3;
  auto qwen_config = ParseConfig(config);
  ASSERT_NE(qwen_config, nullptr);
  EXPECT_EQ(qwen_config->type, "qwen3_vl");
  EXPECT_TRUE(qwen_config->is_visual);
  EXPECT_EQ(qwen_config->num_deepstack_layers, 3);
  EXPECT_TRUE(qwen_config->enable_qk_pre_norm_before_rotary_pos);
  EXPECT_FALSE(qwen_config->enable_add_qkv_bias);

  config["_qwen3_vl_has_visual"] = false;
  qwen_config = ParseConfig(config);
  ASSERT_NE(qwen_config, nullptr);
  EXPECT_EQ(qwen_config->type, "qwen3_vl");
  EXPECT_FALSE(qwen_config->is_visual);

  ModelArchitecture arch = ModelArchitecture::ARCH_LLAMA;
  ASSERT_TRUE(GetModelArchitectureFromString("qwen3_vl", arch).OK());
  EXPECT_EQ(arch, ModelArchitecture::ARCH_QWEN);
}