/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_moe/qwen3_moe_config_parser.h"

#include <memory>
#include <string>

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
  }

  void TearDown() override { parser_.reset(); }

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

  std::shared_ptr<Qwen3MoeConfig> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<Qwen3MoeConfig>(model_config);
  }

  std::unique_ptr<Qwen3MoeConfigParser> parser_;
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
