/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen2_moe/new_qwen2_moe_config_parser.h"

#include <memory>
#include <string>

#include "models/qwen2_moe/new_qwen2_moe_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class NewQwen2MoeConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<NewQwen2MoeConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config for Qwen2-MoE (non-default values to catch regressions).
  nlohmann::json CreateBaseConfig() {
    return {{"model_type", "qwen2_moe"},
            {"hidden_size", 4096},
            {"num_attention_heads", 32},
            {"num_key_value_heads", 8},
            {"intermediate_size", 22000},
            {"vocab_size", 160000},
            {"num_hidden_layers", 36},
            {"max_position_embeddings", 40000},
            {"head_dim", 144},
            {"rope_theta", 1000000.0},
            {"rms_norm_eps", 1e-6},
            {"bos_token_id", 151643},
            {"eos_token_id", 151643},
            {"num_experts", 80},
            {"num_experts_per_tok", 10},
            {"moe_intermediate_size", 3200},
            {"shared_expert_intermediate_size", 30000},
            {"norm_topk_prob", false},
            {"router_aux_loss_coef", 0.01}};
  }

  std::shared_ptr<NewQwen2MoeConfig> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<NewQwen2MoeConfig>(model_config);
  }

  std::unique_ptr<NewQwen2MoeConfigParser> parser_;
};

// 字段完整性：历史踩坑的 inter_size 必须非默认值。
TEST_F(NewQwen2MoeConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // 通用字段
  EXPECT_EQ(cfg->head_num, 32u);
  EXPECT_EQ(cfg->hidden_units, 4096u);
  EXPECT_EQ(cfg->inter_size, 22000u);  // 历史踩坑：曾被注释掉导致 OOM
  EXPECT_EQ(cfg->num_layer, 36u);
  EXPECT_EQ(cfg->vocab_size, 160000u);
  EXPECT_EQ(cfg->max_position_embeddings, 40000);
  EXPECT_EQ(cfg->size_per_head, 144u);

  // MoE 字段
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe->num_experts, 80u);
  EXPECT_EQ(cfg->moe->moe_inter_size, 3200u);
  EXPECT_EQ(cfg->moe->experts_topk, 10u);

  // 共享专家字段
  EXPECT_EQ(cfg->shared_expert_intermediate_size, 30000u);
}
