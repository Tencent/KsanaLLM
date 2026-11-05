/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_moe/qwen3_moe_config_parser.h"

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "models/eagle3/eagle3_draft_config.h"
#include "models/qwen3_moe/qwen3_moe_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class Qwen3MoeConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<Qwen3MoeConfigParser>();
    const auto* test_info = testing::UnitTest::GetInstance()->current_test_info();
    model_dir_ = std::filesystem::temp_directory_path() /
                 ("ksana_qwen3_moe_parser_" + std::to_string(getpid()) + "_" + test_info->name());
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

  // Minimal config for Qwen3-MoE (non-default values to catch regressions).
  nlohmann::json CreateBaseConfig() {
    return {{"model_type", "qwen3_moe"},
            {"hidden_size", 3072},
            {"num_attention_heads", 40},
            {"num_key_value_heads", 8},
            {"intermediate_size", 8192},
            {"vocab_size", 160000},
            {"num_hidden_layers", 56},
            {"max_position_embeddings", 300000},
            {"head_dim", 160},
            {"rope_theta", 10000000.0},
            {"rms_norm_eps", 1e-6},
            {"bos_token_id", 151643},
            {"eos_token_id", 151645},
            {"num_experts", 160},
            {"num_experts_per_tok", 16},
            {"moe_intermediate_size", 1024},
            {"num_shared_experts", 4},
            {"norm_topk_prob", true},
            {"router_aux_loss_coef", 0.01}};
  }

  std::shared_ptr<Qwen3MoeConfig> ParseConfig(const nlohmann::json& config_json,
                                              const std::string& model_dir = "") {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, model_dir, model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<Qwen3MoeConfig>(model_config);
  }

  std::unique_ptr<Qwen3MoeConfigParser> parser_;
  std::filesystem::path model_dir_;
};

// 字段完整性：历史踩坑的 inter_size 必须非默认值。
TEST_F(Qwen3MoeConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // 通用字段
  EXPECT_EQ(cfg->head_num, 40u);
  EXPECT_EQ(cfg->hidden_units, 3072u);
  EXPECT_EQ(cfg->inter_size, 8192u);  // 历史踩坑：曾被注释掉导致 OOM
  EXPECT_EQ(cfg->num_layer, 56u);
  EXPECT_EQ(cfg->vocab_size, 160000u);
  EXPECT_EQ(cfg->max_position_embeddings, 300000);
  EXPECT_EQ(cfg->size_per_head, 160u);

  // MoE 字段
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe->num_experts, 160u);
  EXPECT_EQ(cfg->moe->moe_inter_size, 1024u);
  EXPECT_EQ(cfg->moe->experts_topk, 16u);
  EXPECT_EQ(cfg->moe->num_shared_experts, 4u);
}

// A Qwen3-MoE target carries EAGLE3 in a sibling draft_model/ directory. Discovery must run unconditionally so
// the schedule parser can decide whether to enable EAGLE3, and must leave the target inactive when absent.
TEST_F(Qwen3MoeConfigParserTest, ParseModelConfigBindsDiscoveredEagle3DraftAndDefaultsToInactive) {
  const std::string model_dir = model_dir_.string();

  auto without_draft = ParseConfig(CreateBaseConfig(), model_dir);
  ASSERT_NE(without_draft, nullptr);
  EXPECT_EQ(without_draft->eagle3, nullptr);
  EXPECT_FALSE(HasEagle3Draft(without_draft->eagle3_config));

  WriteDraftConfig({{"architectures", {GetEagle3ArchitectureName(Eagle3Architecture::kLlamaForCausalLMEagle3)}},
                    {"hidden_size", 3072},
                    {"vocab_size", 160000}});
  auto with_draft = ParseConfig(CreateBaseConfig(), model_dir);
  ASSERT_NE(with_draft, nullptr);
  ASSERT_NE(with_draft->eagle3, nullptr);
  EXPECT_EQ(with_draft->eagle3, &with_draft->eagle3_config);
  EXPECT_EQ(with_draft->eagle3_config.architecture, Eagle3Architecture::kLlamaForCausalLMEagle3);
  EXPECT_EQ(with_draft->eagle3_config.draft_model_path, (model_dir_ / "draft_model").string());
}
