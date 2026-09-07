/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/gpt_moe/gpt_moe_config_parser.h"

#include <memory>
#include <string>

#include "models/gpt_moe/gpt_moe_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class GptMoeConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<GptMoeConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config for the gpt_moe (GPT-2 style MoE) architecture. Field values are
  // intentionally different from the parser defaults so that a missing parse is caught.
  nlohmann::json CreateBaseConfig() {
    return {{"n_heads", 12},
            {"vocab_size", 50257},
            {"n_layer", 12},
            {"n_embd", 768},
            // Non-default on purpose: parser default n_inner is 4 * n_embd (3072).
            {"n_inner", 4096},
            {"layer_norm_epsilon", 1e-5},
            {"bos_token_id", 0},
            {"eos_token_id", 2},
            {"pad_token_id", 1},
            {"n_positions", 1024},
            {"afn", "gelu_new"},
            {"num_experts", 16},
            {"moe_intermediate_size", 2048},
            {"num_experts_per_tok", 4},
            {"torch_dtype", "float16"}};
  }

  std::shared_ptr<GptMoeConfig> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<GptMoeConfig>(model_config);
  }

  std::unique_ptr<GptMoeConfigParser> parser_;
};

// Field completeness: common fields must be non-default.
TEST_F(GptMoeConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // Common fields.
  EXPECT_EQ(cfg->head_num, 12u);
  EXPECT_EQ(cfg->hidden_units, 768u);
  EXPECT_EQ(cfg->inter_size, 4096u);  // Historical pitfall: was commented out, causing OOM.
  EXPECT_EQ(cfg->num_layer, 12u);
  EXPECT_EQ(cfg->vocab_size, 50257u);
  EXPECT_EQ(cfg->max_position_embeddings, 1024);  // n_positions.
  EXPECT_EQ(cfg->size_per_head, 64u);             // hidden_units / head_num.
  EXPECT_EQ(cfg->weight_data_type, DataType::TYPE_FP16);

  // GptMoe specific fields.
  EXPECT_EQ(cfg->num_key_value_heads, 12u);
  EXPECT_EQ(cfg->activation_function, "gelu_new");
  EXPECT_TRUE(cfg->tie_word_embeddings);

  // MoE fields.
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe->num_experts, 16u);
  EXPECT_EQ(cfg->moe->moe_inter_size, 2048u);
  EXPECT_EQ(cfg->moe->experts_topk, 4u);
}
