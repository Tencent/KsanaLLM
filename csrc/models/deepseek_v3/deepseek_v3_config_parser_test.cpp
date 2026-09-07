/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v3/deepseek_v3_config_parser.h"

#include <memory>
#include <string>

#include "models/deepseek_v3/deepseek_v3_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class DeepSeekV3ConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<DeepSeekV3ConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config based on DeepSeek-V3.
  nlohmann::json CreateBaseConfig() {
    return {{"model_type", "deepseek_v3"},
            {"hidden_size", 7168},
            {"num_attention_heads", 128},
            {"num_key_value_heads", 128},
            {"intermediate_size", 18432},
            {"vocab_size", 129280},
            {"num_hidden_layers", 61},
            {"num_nextn_predict_layers", 1},
            {"max_position_embeddings", 163840},
            {"rope_theta", 10000.0},
            {"rms_norm_eps", 1e-6},
            {"bos_token_id", 0},
            {"eos_token_id", 1},
            {"n_routed_experts", 256},
            {"moe_intermediate_size", 2048},
            {"num_experts_per_tok", 8},
            {"first_k_dense_replace", 1},
            {"n_group", 8},
            {"topk_group", 4},
            {"scoring_func", "sigmoid"},
            {"topk_method", "noaux_tc"},
            {"norm_topk_prob", true},
            {"routed_scaling_factor", 2.5},
            {"n_shared_experts", 1},
            {"q_lora_rank", 1536},
            {"kv_lora_rank", 512},
            {"qk_nope_head_dim", 128},
            {"qk_rope_head_dim", 64},
            {"v_head_dim", 128},
            // quant is nullptr when no quantization_config is present; providing a valid
            // quantization_config forces the parser to bind the quant pointer (fp8 + static
            // avoids the MoE throw path).
            {"quantization_config", {{"quant_method", "fp8"}, {"activation_scheme", "static"}}}};
  }

  std::shared_ptr<DeepSeekV3Config> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<DeepSeekV3Config>(model_config);
  }

  std::unique_ptr<DeepSeekV3ConfigParser> parser_;
};

// 字段完整性：历史踩坑的 inter_size 与 mla_config 必须非默认值。
TEST_F(DeepSeekV3ConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // 通用字段
  EXPECT_EQ(cfg->head_num, 128u);
  EXPECT_EQ(cfg->hidden_units, 7168u);
  EXPECT_EQ(cfg->inter_size, 18432u);  // 历史踩坑：曾被注释掉导致 OOM
  EXPECT_EQ(cfg->num_layer, 61u);
  EXPECT_EQ(cfg->vocab_size, 129280u);
  EXPECT_EQ(cfg->max_position_embeddings, 163840);
  // DeepSeek-V3 MLA: size_per_head = qk_nope_head_dim + qk_rope_head_dim
  EXPECT_EQ(cfg->size_per_head, 192u);

  // MLA 字段（历史踩坑：曾整组缺失导致 illegal memory access）
  ASSERT_NE(cfg->mla, nullptr);
  EXPECT_EQ(cfg->mla->q_lora_rank, 1536u);
  EXPECT_EQ(cfg->mla->kv_lora_rank, 512u);
  EXPECT_EQ(cfg->mla->qk_nope_head_dim, 128u);
  EXPECT_EQ(cfg->mla->qk_rope_head_dim, 64u);
  EXPECT_EQ(cfg->mla->v_head_dim, 128u);

  // MoE 字段
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe->num_experts, 256u);
  EXPECT_EQ(cfg->moe->moe_inter_size, 2048u);
  EXPECT_EQ(cfg->moe->experts_topk, 8u);
  EXPECT_EQ(cfg->moe->num_shared_experts, 1u);

  // Quant 字段（quantization_config 存在，应绑定）
  ASSERT_NE(cfg->quant, nullptr);

  // DSA 仅在 deepseek_v32/glm_moe_dsa 变体启用，deepseek_v3 不绑定。
  ASSERT_EQ(cfg->dsa, nullptr);
}
