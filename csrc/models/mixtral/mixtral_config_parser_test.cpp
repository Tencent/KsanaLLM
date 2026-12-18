/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/mixtral/mixtral_config_parser.h"

#include <memory>
#include <string>

#include "models/mixtral/mixtral_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class MixtralConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<MixtralConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config for Mixtral (non-default values to catch regressions).
  nlohmann::json CreateBaseConfig() {
    return {{"model_type", "mixtral"},
            {"hidden_size", 5120},
            {"num_attention_heads", 40},
            {"num_key_value_heads", 8},
            {"intermediate_size", 18000},
            {"vocab_size", 40000},
            {"num_hidden_layers", 40},
            {"max_position_embeddings", 50000},
            {"head_dim", 160},
            {"rope_theta", 1000000.0},
            {"rms_norm_eps", 1e-5},
            {"bos_token_id", 1},
            {"eos_token_id", 2},
            {"hidden_act", "silu"},
            {"initializer_range", 0.02},
            {"num_local_experts", 12},
            {"num_experts_per_tok", 4},
            {"output_router_logits", false},
            {"router_aux_loss_coef", 0.02}};
  }

  std::shared_ptr<MixtralConfig> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<MixtralConfig>(model_config);
  }

  std::unique_ptr<MixtralConfigParser> parser_;
};

// 字段完整性：历史踩坑的 inter_size 必须非默认值。
TEST_F(MixtralConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // 通用字段
  EXPECT_EQ(cfg->head_num, 40u);
  EXPECT_EQ(cfg->hidden_units, 5120u);
  EXPECT_EQ(cfg->inter_size, 18000u);  // 历史踩坑：曾被注释掉导致 OOM
  EXPECT_EQ(cfg->num_layer, 40u);
  EXPECT_EQ(cfg->vocab_size, 40000u);
  EXPECT_EQ(cfg->max_position_embeddings, 50000);
  EXPECT_EQ(cfg->size_per_head, 160u);

  // MoE 字段（Mixtral 的 moe_inter_size 复用 inter_size）
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe->num_experts, 12u);
  EXPECT_EQ(cfg->moe->moe_inter_size, 18000u);
  EXPECT_EQ(cfg->moe->experts_topk, 4u);
}
