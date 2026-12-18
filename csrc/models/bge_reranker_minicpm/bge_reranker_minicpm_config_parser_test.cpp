/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/bge_reranker_minicpm/bge_reranker_minicpm_config_parser.h"

#include <memory>
#include <string>

#include "models/bge_reranker_minicpm/bge_reranker_minicpm_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class BgeRerankerMinicpmConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<BgeRerankerMinicpmConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config for the bge-reranker-minicpm architecture. Field values are
  // intentionally different from the parser defaults so that a missing parse is caught.
  nlohmann::json CreateBaseConfig() {
    return {{"num_attention_heads", 40},
            {"num_key_value_heads", 40},
            // Non-default on purpose: parser default intermediate_size is 5760.
            {"intermediate_size", 6144},
            {"vocab_size", 150000},
            {"num_hidden_layers", 44},
            {"hidden_size", 2560},
            {"rope_theta", 10000.0},
            {"rms_norm_eps", 1e-5},
            {"bos_token_id", 1},
            {"eos_token_id", 2},
            {"max_position_embeddings", 4096},
            {"scale_emb", 2.0},
            {"scale_depth", 3.0},
            {"start_layer", 8},
            {"torch_dtype", "float16"}};
  }

  std::shared_ptr<BgeRerankerMinicpmConfig> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<BgeRerankerMinicpmConfig>(model_config);
  }

  std::unique_ptr<BgeRerankerMinicpmConfigParser> parser_;
};

// Field completeness: common fields must be non-default.
TEST_F(BgeRerankerMinicpmConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // Common fields.
  EXPECT_EQ(cfg->head_num, 40u);
  EXPECT_EQ(cfg->hidden_units, 2560u);
  EXPECT_EQ(cfg->inter_size, 6144u);  // Historical pitfall: was commented out, causing OOM.
  EXPECT_EQ(cfg->num_layer, 44u);
  EXPECT_EQ(cfg->vocab_size, 150000u);
  EXPECT_EQ(cfg->max_position_embeddings, 4096);
  EXPECT_EQ(cfg->weight_data_type, DataType::TYPE_FP16);
  EXPECT_EQ(cfg->num_key_value_heads, 40u);

  // Layerwise-reranker specific fields.
  EXPECT_FLOAT_EQ(cfg->emb_scale, 2.0f);
  EXPECT_FLOAT_EQ(cfg->scale_depth, 3.0f);
  EXPECT_EQ(cfg->start_layer, 8);
  EXPECT_EQ(cfg->end_id, 2u);
  EXPECT_EQ(cfg->quant, nullptr);
}
