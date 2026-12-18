/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <memory>
#include <string>

#include "models/internlm2/new_internlm2_config_parser.h"

#include "models/internlm2/internlm2_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class Internlm2ConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<Internlm2ConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config for the Internlm2 architecture. Field values are intentionally
  // different from the parser defaults so that a missing parse is caught.
  nlohmann::json CreateBaseConfig() {
    return {{"num_attention_heads", 48},
            {"num_key_value_heads", 12},
            // Non-default on purpose: parser default intermediate_size is 8960.
            {"intermediate_size", 12288},
            {"vocab_size", 100000},
            {"num_hidden_layers", 48},
            {"hidden_size", 6144},
            {"rope_theta", 1000000.0},
            {"rms_norm_eps", 1e-5},
            {"bos_token_id", 1},
            {"eos_token_id", 3},
            {"pad_token_id", 3},
            {"max_position_embeddings", 65536},
            {"tie_word_embeddings", false},
            {"torch_dtype", "float16"}};
  }

  std::shared_ptr<Internlm2Config> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<Internlm2Config>(model_config);
  }

  std::unique_ptr<Internlm2ConfigParser> parser_;
};

// Field completeness: common fields must be non-default.
TEST_F(Internlm2ConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // Common fields.
  EXPECT_EQ(cfg->head_num, 48u);
  EXPECT_EQ(cfg->hidden_units, 6144u);
  EXPECT_EQ(cfg->inter_size, 12288u);  // Historical pitfall: was commented out, causing OOM.
  EXPECT_EQ(cfg->num_layer, 48u);
  EXPECT_EQ(cfg->vocab_size, 100000u);
  EXPECT_EQ(cfg->max_position_embeddings, 65536);
  EXPECT_EQ(cfg->size_per_head, 128u);  // hidden_units / head_num (no head_dim key).
  EXPECT_EQ(cfg->weight_data_type, DataType::TYPE_FP16);

  // GQA / token ids.
  EXPECT_EQ(cfg->num_key_value_heads, 12u);
  EXPECT_EQ(cfg->end_id, 3u);
  EXPECT_EQ(cfg->pad_id, 3u);
}
