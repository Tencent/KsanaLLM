/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/hy_v3/hy_v3_config_parser.h"

#include <memory>
#include <string>
#include <vector>

#include "models/hy_v3/hy_v3_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

nlohmann::json MakeW8A8Json() {
  return {{"model_type", "hy_v3"},
          {"num_hidden_layers", 2},
          {"num_nextn_predict_layers", 1},
          {"hidden_size", 4096},
          {"num_attention_heads", 64},
          {"num_key_value_heads", 8},
          {"head_dim", 128},
          {"vocab_size", 120832},
          {"intermediate_size", 13312},
          {"num_experts", 192},
          {"num_experts_per_tok", 8},
          {"moe_intermediate_size", 1536},
          {"first_k_dense_replace", 1},
          {"n_group", 1},
          {"topk_group", 1},
          {"route_norm", true},
          {"router_scaling_factor", 2.826},
          {"quantization_config", {{"quant_method", "w8a8_int8"}, {"ignore", {"lm_head", "model.embed_tokens"}}}}};
}

}  // namespace

class HyV3W8A8ConfigParserTest : public testing::Test {
 protected:
  void SetUp() override { InitLoguru(); }

  Status Parse(const nlohmann::json& config_json, const ParallelismBasicConfig& parallel_basic_config,
               std::shared_ptr<HyV3Config>& hy_v3_config) {
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_.ParseModelConfig(config_json, parallel_basic_config, /*model_dir=*/"", model_config);
    hy_v3_config = std::dynamic_pointer_cast<HyV3Config>(model_config);
    return status;
  }

  HyV3ConfigParser parser_;
};

#ifdef ENABLE_KUNLUN

TEST_F(HyV3W8A8ConfigParserTest, ParsesW8A8CheckpointConfig) {
  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 2;
  parallel_basic_config.expert_parallel_size = 1;

  std::shared_ptr<HyV3Config> config;
  const Status status = Parse(MakeW8A8Json(), parallel_basic_config, config);
  ASSERT_TRUE(status.OK()) << status.ToString();
  ASSERT_NE(config, nullptr);

  ASSERT_NE(config->quant, nullptr);
  EXPECT_EQ(config->quant_config.method, QUANT_W8A8_KLX);
  EXPECT_EQ(GetQuantModeString(config->quant_config.method), "W8A8_KLX");
  EXPECT_EQ(config->quant_config.bits, 8u);
  EXPECT_EQ(config->quant_config.backend, DEFAULT_LINEAR_BACKEND);
  EXPECT_EQ(config->quant_config.ignored_layers, (std::vector<std::string>{"lm_head", "model.embed_tokens"}));

  EXPECT_EQ(config->weight_data_type, TYPE_FP16);
  EXPECT_EQ(config->num_nextn_predict_layers, 0u);

  EXPECT_EQ(config->type, "hy_v3");
  EXPECT_EQ(config->num_layer, 2u);
  EXPECT_EQ(config->hidden_units, 4096u);
  EXPECT_EQ(config->size_per_head, 128u);
  EXPECT_EQ(config->rotary_embedding, 128u);
  ASSERT_NE(config->moe, nullptr);
  EXPECT_EQ(config->moe_config.num_experts, 192u);
  EXPECT_EQ(config->moe_config.experts_topk, 8u);
  EXPECT_EQ(config->moe_config.moe_inter_size, 1536u);
  EXPECT_EQ(config->moe_config.scoring_func, "sigmoid");
  EXPECT_TRUE(config->moe_config.use_e_score_correction_bias);
  EXPECT_TRUE(config->has_shared_experts);
}

TEST_F(HyV3W8A8ConfigParserTest, ExplicitDtypeOverridesTheW8A8Default) {
  nlohmann::json config_json = MakeW8A8Json();
  config_json["torch_dtype"] = "bfloat16";

  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 1;
  parallel_basic_config.expert_parallel_size = 1;

  std::shared_ptr<HyV3Config> config;
  const Status status = Parse(config_json, parallel_basic_config, config);
  ASSERT_TRUE(status.OK()) << status.ToString();
  ASSERT_NE(config, nullptr);
  EXPECT_EQ(config->weight_data_type, TYPE_BF16);
  EXPECT_EQ(config->num_nextn_predict_layers, 0u);
}

TEST_F(HyV3W8A8ConfigParserTest, RejectsIgnoreEntriesForQuantizedModules) {
  auto json = MakeW8A8Json();
  json["quantization_config"]["ignore"] = {"model.layers.0.self_attn.q_proj"};
  ParallelismBasicConfig parallel;
  parallel.tensor_parallel_size = 1;
  parallel.expert_parallel_size = 1;
  std::shared_ptr<HyV3Config> config;
  const auto status = Parse(json, parallel, config);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.ToString().find("unsupported quantization ignore entry"), std::string::npos);
}

TEST_F(HyV3W8A8ConfigParserTest, RejectsUnsupportedComputeDtype) {
  ParallelismBasicConfig parallel;
  parallel.tensor_parallel_size = 1;
  parallel.expert_parallel_size = 1;
  auto json = MakeW8A8Json();
  json["torch_dtype"] = "float32";
  std::shared_ptr<HyV3Config> config;
  const Status status = Parse(json, parallel, config);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.ToString().find("hy_v3 w8a8_int8"), std::string::npos);
}

#else  // ENABLE_KUNLUN

TEST_F(HyV3W8A8ConfigParserTest, W8A8RequiresKunlunBuild) {
  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 1;
  parallel_basic_config.expert_parallel_size = 1;

  std::shared_ptr<HyV3Config> config;
  const Status status = Parse(MakeW8A8Json(), parallel_basic_config, config);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.ToString().find("requires a Kunlun build"), std::string::npos) << status.ToString();
}

#endif  // ENABLE_KUNLUN

}  // namespace ksana_llm
