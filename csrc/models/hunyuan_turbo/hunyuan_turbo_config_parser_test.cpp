/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/hunyuan_turbo/hunyuan_turbo_config_parser.h"

#include <memory>
#include <string>

#include "models/hunyuan_turbo/hunyuan_turbo_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class HunyuanTurboConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<HunyuanTurboConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config for HunyuanTurbo (non-default values to catch regressions).
  nlohmann::json CreateBaseConfig() {
    return {{"model_type", "hunyuan_turbo"},
            {"hidden_size", 5120},
            {"num_attention_heads", 40},
            {"num_key_value_heads", 40},
            {"intermediate_size", 14000},
            {"vocab_size", 40000},
            {"num_hidden_layers", 40},
            {"max_position_embeddings", 8192},
            {"head_dim", 160},
            {"rope_theta", 10000.0},
            {"rms_norm_eps", 1e-6},
            {"bos_token_id", 1},
            {"eos_token_id", 2},
            {"num_experts", 1},
            {"moe_topk", 0},
            {"moe_intermediate_size", 14000},
            {"num_shared_expert", 0},
            {"cla_share_factor", 2},
            {"use_qk_norm", true},
            {"mlp_bias", true},
            {"use_cla", true}};
  }

  std::shared_ptr<HunyuanTurboConfig> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<HunyuanTurboConfig>(model_config);
  }

  std::unique_ptr<HunyuanTurboConfigParser> parser_;
};

// 字段完整性：历史踩坑的 inter_size 必须非默认值。
TEST_F(HunyuanTurboConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // 通用字段
  EXPECT_EQ(cfg->head_num, 40u);
  EXPECT_EQ(cfg->hidden_units, 5120u);
  EXPECT_EQ(cfg->inter_size, 14000u);  // 历史踩坑：曾被注释掉导致 OOM
  EXPECT_EQ(cfg->num_layer, 40u);
  EXPECT_EQ(cfg->vocab_size, 40000u);
  EXPECT_EQ(cfg->max_position_embeddings, 8192);
  EXPECT_EQ(cfg->size_per_head, 160u);

  // HunyuanTurbo 特有字段
  EXPECT_EQ(cfg->cla_share_factor, 2);
  EXPECT_TRUE(cfg->use_qk_norm);
  EXPECT_TRUE(cfg->mlp_bias);
  EXPECT_TRUE(cfg->use_cla);
}
