/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/llama/llama_model_config_parser.h"

#include <memory>
#include <string>

#include "models/llama/llama_model_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class LlamaConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<LlamaModelConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config for the Llama architecture. Field values are intentionally
  // different from the parser defaults so that a missing parse is caught.
  nlohmann::json CreateBaseConfig() {
    return {{"num_attention_heads", 40},
            {"num_key_value_heads", 8},
            // Non-default on purpose: parser default intermediate_size is 11008.
            {"intermediate_size", 8192},
            {"vocab_size", 128256},
            {"num_hidden_layers", 40},
            {"hidden_size", 5120},
            {"rope_theta", 10000.0},
            {"rms_norm_eps", 1e-6},
            {"bos_token_id", 1},
            {"eos_token_id", 2},
            {"pad_token_id", 0},
            {"max_position_embeddings", 4096},
            {"tie_word_embeddings", false},
            {"torch_dtype", "float16"}};
  }

  std::shared_ptr<LlamaModelConfig> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<LlamaModelConfig>(model_config);
  }

  std::unique_ptr<LlamaModelConfigParser> parser_;
};

// Field completeness: common fields must be non-default.
TEST_F(LlamaConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // Common fields.
  EXPECT_EQ(cfg->head_num, 40u);
  EXPECT_EQ(cfg->hidden_units, 5120u);
  EXPECT_EQ(cfg->inter_size, 8192u);  // Historical pitfall: was commented out, causing OOM.
  EXPECT_EQ(cfg->num_layer, 40u);
  EXPECT_EQ(cfg->vocab_size, 128256u);
  EXPECT_EQ(cfg->max_position_embeddings, 4096);
  EXPECT_EQ(cfg->size_per_head, 128u);  // hidden_units / head_num.
  EXPECT_EQ(cfg->weight_data_type, DataType::TYPE_FP16);

  // GQA fields.
  EXPECT_EQ(cfg->num_key_value_heads, 8u);
  EXPECT_EQ(cfg->rotary_embedding, 128u);
  EXPECT_FALSE(cfg->is_visual);
}
