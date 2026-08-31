/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "models/common_moe/moe_config.h"
#include "models/qwen3_5_moe/qwen3_5_moe_config.h"
#include "models/qwen3_5_moe/qwen3_5_moe_config_parser.h"
#include "nlohmann/json.hpp"
#include "utils/ret_code.h"

using namespace ksana_llm;

namespace ksana_llm {

// Qwen3_5MoeConfigParser 单测：主干委托 Dense parser，再叠加 MoE FFN 字段，纯 CPU。
class Qwen3_5MoeConfigParserTest : public testing::Test {
 protected:
  void SetUp() override { parser_ = std::make_unique<Qwen3_5MoeConfigParser>(); }

  void TearDown() override { parser_.reset(); }

  // Build a realistic Qwen3.5-MoE text config (fields dense + MoE parsers read).
  nlohmann::json CreateBaseConfig() {
    return {{"num_attention_heads", 24},
            {"num_key_value_heads", 4},
            {"intermediate_size", 17408},
            {"vocab_size", 248320},
            {"num_hidden_layers", 8},
            {"hidden_size", 5120},
            {"rms_norm_eps", 1e-6},
            {"bos_token_id", 100},
            {"eos_token_id", 101},
            {"head_dim", 256},
            {"tie_word_embeddings", false},
            {"linear_num_key_heads", 16},
            {"linear_num_value_heads", 48},
            {"full_attention_interval", 4},
            {"rope_parameters",
             {{"rope_theta", 10000000.0}, {"partial_rotary_factor", 0.25}, {"mrope_interleaved", true},
              {"mrope_section", {11, 11, 10}}}},
            // ---- MoE fields ----
            {"num_experts", 128},
            {"moe_intermediate_size", 768},
            {"num_experts_per_tok", 8},
            {"norm_topk_prob", true},
            {"num_shared_experts", 1},
            {"shared_expert_intermediate_size", 512}};
  }

  // Parse and downcast to Qwen3_5MoeConfig; asserts the parse succeeded.
  std::shared_ptr<Qwen3_5MoeConfig> ParseConfig(const nlohmann::json &config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK()) << status.GetMessage();
    return std::dynamic_pointer_cast<Qwen3_5MoeConfig>(model_config);
  }

  std::unique_ptr<Qwen3_5MoeConfigParser> parser_;
};

// Dense backbone fields are inherited via delegation to Qwen3_5ConfigParser.
TEST_F(Qwen3_5MoeConfigParserTest, InheritsDenseBackboneFields) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // Fields populated by the delegated Dense parser.
  EXPECT_EQ(cfg->head_num, 24u);
  EXPECT_EQ(cfg->num_key_value_heads, 4u);
  EXPECT_EQ(cfg->inter_size, 17408u);
  EXPECT_EQ(cfg->vocab_size, 248320u);
  EXPECT_EQ(cfg->num_layer, 8u);
  EXPECT_EQ(cfg->hidden_units, 5120u);
  EXPECT_EQ(cfg->size_per_head, 256u);
  // rotary_embedding = round(256 * 0.25) = 64.
  EXPECT_EQ(cfg->rotary_embedding, 64u);
  EXPECT_FLOAT_EQ(cfg->rope_theta, 10000000.0f);
  EXPECT_EQ(cfg->linear_num_key_heads, 16u);
  EXPECT_EQ(cfg->linear_num_value_heads, 48u);
}

// MoE FFN fields are parsed from an explicit config.
TEST_F(Qwen3_5MoeConfigParserTest, ParseMoeFieldsExplicit) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  EXPECT_TRUE(cfg->is_moe);
  EXPECT_TRUE(cfg->has_shared_experts);
  EXPECT_EQ(cfg->moe_config.num_experts, 128u);
  EXPECT_EQ(cfg->moe_config.moe_inter_size, 768u);
  EXPECT_EQ(cfg->moe_config.experts_topk, 8u);
  EXPECT_TRUE(cfg->moe_config.norm_topk_prob);
  EXPECT_EQ(cfg->moe_config.num_shared_experts, 1u);
  EXPECT_EQ(cfg->moe_config.shared_expert_inter_size, 512u);
}

// MoE fields fall back to documented defaults when absent.
TEST_F(Qwen3_5MoeConfigParserTest, ParseMoeFieldsDefaults) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json.erase("num_experts");
  cfg_json.erase("num_experts_per_tok");
  cfg_json.erase("norm_topk_prob");
  cfg_json.erase("num_shared_experts");

  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->is_moe);
  // num_experts defaults to 256.
  EXPECT_EQ(cfg->moe_config.num_experts, 256u);
  // experts_topk defaults to 8, norm_topk_prob defaults to true.
  EXPECT_EQ(cfg->moe_config.experts_topk, 8u);
  EXPECT_TRUE(cfg->moe_config.norm_topk_prob);
  // num_shared_experts defaults to 1.
  EXPECT_EQ(cfg->moe_config.num_shared_experts, 1u);
}

// When shared_expert_intermediate_size is absent it falls back to moe_inter_size.
TEST_F(Qwen3_5MoeConfigParserTest, SharedExpertInterSizeFallsBackToMoeInter) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json.erase("shared_expert_intermediate_size");
  cfg_json["moe_intermediate_size"] = 1024;

  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->moe_config.moe_inter_size, 1024u);
  EXPECT_EQ(cfg->moe_config.shared_expert_inter_size, 1024u);
}

// Explicit num_shared_experts=0 disables shared experts (gate mirrors kimi_k3).
TEST_F(Qwen3_5MoeConfigParserTest, ZeroSharedExpertsDisablesSharedExperts) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["num_shared_experts"] = 0;

  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FALSE(cfg->has_shared_experts);
  EXPECT_EQ(cfg->moe_config.num_shared_experts, 0u);
}

// use_vllm_moe is unconditionally true (block-fp8 registers only on the vLLM backend).
TEST_F(Qwen3_5MoeConfigParserTest, UseVllmMoeAlwaysTrue) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->moe_config.use_vllm_moe);
}

// Block-fp8 quant is parsed via delegation to the dense parser.
TEST_F(Qwen3_5MoeConfigParserTest, ParseBlockFp8QuantConfig) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["quantization_config"] = {
      {"quant_method", "fp8"}, {"activation_scheme", "dynamic"}, {"weight_block_size", {128, 128}}};

  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->is_quant);
  EXPECT_EQ(cfg->quant_config.method, QUANT_BLOCK_FP8_E4M3);
  EXPECT_TRUE(cfg->quant_config.is_fp8_blockwise);
}

// PrepareQwen3_5MoeAttributes（engine 路径）直测：MoE 覆盖项 + 委托 Dense 主干。
TEST_F(Qwen3_5MoeConfigParserTest, PrepareMoeAttributesDirect) {
  nlohmann::json cfg_json = CreateBaseConfig();
  ModelConfig model_config;
  PrepareQwen3_5MoeAttributes(cfg_json, model_config);

  // MoE 覆盖项。
  EXPECT_TRUE(model_config.is_moe);
  EXPECT_EQ(model_config.moe_config.num_experts, 128u);
  EXPECT_EQ(model_config.moe_config.moe_inter_size, 768u);
  EXPECT_EQ(model_config.moe_config.experts_topk, 8u);
  EXPECT_TRUE(model_config.has_shared_experts);
  EXPECT_EQ(model_config.moe_config.shared_expert_inter_size, 512u);

  // 委托 Dense 主干：混合层调度表生效（interval=4 → 0-based 层 3/7 full）。
  EXPECT_TRUE(model_config.gdn.IsFullAttentionLayer(3));
  EXPECT_TRUE(model_config.gdn.IsFullAttentionLayer(7));
  EXPECT_FALSE(model_config.gdn.IsFullAttentionLayer(0));
}

}  // namespace ksana_llm
