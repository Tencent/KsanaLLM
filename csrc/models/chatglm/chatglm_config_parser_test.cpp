/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/chatglm/chatglm_config_parser.h"

#include <memory>
#include <string>

#include "models/chatglm/chatglm_model_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class ChatglmConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<ChatglmConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config for the ChatGLM architecture. Field values are intentionally
  // different from the parser defaults so that a missing parse is caught.
  nlohmann::json CreateBaseConfig() {
    return {{"num_attention_heads", 40},
            {"multi_query_group_num", 8},
            {"ffn_hidden_size", 14336},
            {"vocab_size", 70000},
            {"num_layers", 36},
            {"hidden_size", 5120},
            {"rope_theta", 10000.0},
            {"layernorm_epsilon", 1e-5},
            {"bos_token_id", 1},
            {"eos_token_id", 2},
            {"pad_token_id", 0},
            {"seq_length", 8192},
            {"tie_word_embeddings", false},
            {"torch_dtype", "float16"}};
  }

  std::shared_ptr<ChatglmModelConfig> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<ChatglmModelConfig>(model_config);
  }

  std::unique_ptr<ChatglmConfigParser> parser_;
};

// Field completeness: common fields must be non-default.
TEST_F(ChatglmConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // Common fields.
  EXPECT_EQ(cfg->head_num, 40u);
  EXPECT_EQ(cfg->hidden_units, 5120u);
  EXPECT_EQ(cfg->inter_size, 14336u);  // Historical pitfall: was commented out, causing OOM.
  EXPECT_EQ(cfg->num_layer, 36u);
  EXPECT_EQ(cfg->vocab_size, 70000u);
  EXPECT_EQ(cfg->max_position_embeddings, 8192);  // seq_length, not max_position_embeddings.
  EXPECT_EQ(cfg->size_per_head, 128u);            // hidden_units / head_num.
  EXPECT_EQ(cfg->weight_data_type, DataType::TYPE_FP16);

  // GQA / rotary: ChatGLM uses half of size_per_head for rotary embedding.
  EXPECT_EQ(cfg->num_key_value_heads, 8u);
  EXPECT_EQ(cfg->rotary_embedding, 64u);
  EXPECT_FLOAT_EQ(cfg->rope_theta, 10000.0f);
}
