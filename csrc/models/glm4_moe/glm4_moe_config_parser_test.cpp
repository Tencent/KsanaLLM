/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm4_moe/glm4_moe_config_parser.h"

#include <memory>
#include <string>

#include "models/glm4_moe/glm4_moe_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class Glm4MoeConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<Glm4MoeConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config for GLM4-MoE (non-default values to catch regressions).
  nlohmann::json CreateBaseConfig() {
    return {{"model_type", "glm4_moe"},
            {"hidden_size", 6144},
            {"num_attention_heads", 100},
            {"num_key_value_heads", 16},
            {"intermediate_size", 15000},
            {"vocab_size", 160000},
            {"num_hidden_layers", 100},
            {"max_position_embeddings", 250000},
            {"head_dim", 144},
            {"partial_rotary_factor", 0.5},
            {"rope_theta", 1000000.0},
            {"rms_norm_eps", 1e-5},
            {"bos_token_id", 1},
            {"eos_token_id", 151329},
            {"n_routed_experts", 200},
            {"num_experts_per_tok", 12},
            {"moe_intermediate_size", 2048},
            {"first_k_dense_replace", 5},
            {"n_group", 2},
            {"topk_group", 2},
            {"topk_method", "noaux_tc"},
            {"norm_topk_prob", true},
            {"routed_scaling_factor", 3.0},
            {"n_shared_experts", 2},
            {"use_qk_norm", true},
            {"attention_bias", true}};
  }

  std::shared_ptr<Glm4MoeConfig> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<Glm4MoeConfig>(model_config);
  }

  std::unique_ptr<Glm4MoeConfigParser> parser_;
};

// 字段完整性：历史踩坑的 inter_size 必须非默认值。
TEST_F(Glm4MoeConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // 通用字段
  EXPECT_EQ(cfg->head_num, 100u);
  EXPECT_EQ(cfg->hidden_units, 6144u);
  EXPECT_EQ(cfg->inter_size, 15000u);  // 历史踩坑：曾被注释掉导致 OOM
  EXPECT_EQ(cfg->num_layer, 100u);
  EXPECT_EQ(cfg->vocab_size, 160000u);
  EXPECT_EQ(cfg->max_position_embeddings, 250000);
  EXPECT_EQ(cfg->size_per_head, 144u);

  // MoE 字段
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe->num_experts, 200u);
  EXPECT_EQ(cfg->moe->moe_inter_size, 2048u);
  EXPECT_EQ(cfg->moe->experts_topk, 12u);
  EXPECT_EQ(cfg->moe->num_shared_experts, 2u);
}
