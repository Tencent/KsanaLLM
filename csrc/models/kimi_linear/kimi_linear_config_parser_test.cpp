/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_linear/kimi_linear_config_parser.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/kimi_linear/kimi_linear_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

namespace {

nlohmann::json MakeBaseJson() {
  return {{"torch_dtype", "bfloat16"},
          {"num_hidden_layers", 6},
          {"hidden_size", 32},
          {"vocab_size", 128},
          {"num_attention_heads", 4},
          {"num_key_value_heads", 4},
          {"intermediate_size", 64},
          {"rms_norm_eps", 1e-5},
          {"rope_theta", 10000.0},
          {"bos_token_id", 1},
          {"eos_token_id", 2},
          {"pad_token_id", 0},
          {"max_position_embeddings", 4096},
          {"tie_word_embeddings", false},
          {"first_k_dense_replace", 1},
          {"moe_layer_freq", 1},
          {"kv_lora_rank", 8},
          {"qk_nope_head_dim", 16},
          {"qk_rope_head_dim", 8},
          {"v_head_dim", 16},
          {"num_experts", 8},
          {"num_experts_per_token", 2},
          {"num_expert_group", 1},
          {"topk_group", 1},
          {"num_shared_experts", 1},
          {"moe_intermediate_size", 16},
          {"routed_scaling_factor", 1.0},
          {"hidden_act", "silu"},
          {"linear_attn_config",
           {{"num_heads", 4},
            {"head_dim", 16},
            {"short_conv_kernel_size", 4},
            {"kda_layers", {1, 3, 5}},
            {"full_attn_layers", {2, 4, 6}}}}};
}

}  // namespace

class KimiLinearConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<KimiLinearConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  std::shared_ptr<KimiLinearConfig> ParseConfig(const nlohmann::json& config_json,
                                                size_t tensor_parallel_size = 1, size_t expert_parallel_size = 1) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = tensor_parallel_size;
    parallel_basic_config.expert_parallel_size = expert_parallel_size;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<KimiLinearConfig>(model_config);
  }

  ModelConfig ParseSchedulerConfig(const nlohmann::json& config_json) {
    ModelConfig model_config;
    ParseKimiLinearAttributes(config_json, model_config);
    return model_config;
  }

  std::unique_ptr<KimiLinearConfigParser> parser_;
};

TEST_F(KimiLinearConfigParserTest, ParseModelConfigBasic) {
  auto cfg = ParseConfig(MakeBaseJson());
  ASSERT_NE(cfg, nullptr);

  EXPECT_EQ(cfg->type, "kimi_linear");
  EXPECT_EQ(cfg->head_num, 4u);
  EXPECT_EQ(cfg->num_key_value_heads, 4u);
  EXPECT_EQ(cfg->inter_size, 64u);
  EXPECT_EQ(cfg->vocab_size, 128u);
  EXPECT_EQ(cfg->num_layer, 6u);
  EXPECT_EQ(cfg->hidden_units, 32u);
  EXPECT_FLOAT_EQ(cfg->rope_theta, 10000.0f);
  EXPECT_FLOAT_EQ(cfg->layernorm_eps, 1e-5f);
  EXPECT_EQ(cfg->start_id, 1u);
  EXPECT_EQ(cfg->end_ids, std::vector<uint32_t>{2u});
  EXPECT_EQ(cfg->pad_id, 0u);
  EXPECT_EQ(cfg->max_position_embeddings, 4096);
  EXPECT_FALSE(cfg->tie_word_embeddings);
  EXPECT_TRUE(cfg->exist_tie_embeddings_param);
  EXPECT_EQ(cfg->weight_data_type, TYPE_BF16);
  EXPECT_FALSE(cfg->is_quant);

  EXPECT_EQ(cfg->activation_function, "silu");
  EXPECT_TRUE(cfg->use_mla);
  EXPECT_TRUE(cfg->kimi_linear_config.IsKdaLayer(0));
  EXPECT_FALSE(cfg->kimi_linear_config.IsKdaLayer(1));
  EXPECT_EQ(cfg->mla_config.kv_lora_rank, 8u);
  EXPECT_EQ(cfg->mla_config.qk_nope_head_dim, 16u);
  EXPECT_EQ(cfg->mla_config.qk_rope_head_dim, 8u);
  EXPECT_EQ(cfg->mla_config.v_head_dim, 16u);
  EXPECT_EQ(cfg->size_per_head, 24u);
  EXPECT_EQ(cfg->rotary_embedding, 8u);

  EXPECT_TRUE(cfg->is_moe);
  EXPECT_EQ(cfg->moe_config.num_experts, 8u);
  EXPECT_EQ(cfg->moe_config.moe_inter_size, 16u);
  EXPECT_EQ(cfg->moe_config.experts_topk, 2u);
  EXPECT_EQ(cfg->moe_config.first_k_dense_replace, 1u);
  EXPECT_EQ(cfg->moe_config.moe_layers, (std::vector<size_t>{1, 2, 3, 4, 5}));
  EXPECT_TRUE(cfg->has_shared_experts);
  EXPECT_EQ(cfg->moe_config.shared_expert_inter_size, 16u);

  EXPECT_EQ(cfg->kimi_linear_config.kda_layers.size(), 3u);
  EXPECT_EQ(cfg->kimi_linear_config.short_conv_kernel_size, 4u);
  EXPECT_EQ(cfg->kimi_linear_config.head_dim, 16u);
  EXPECT_FALSE(cfg->kimi_linear_config.use_full_rank_gate);
  EXPECT_FALSE(cfg->kimi_linear_config.gate_lower_bound.has_value());

  EXPECT_EQ(cfg->tensor_para_size, 1);
  EXPECT_EQ(cfg->expert_para_size, 1);
  EXPECT_EQ(cfg->moe_tensor_para_size, 1);
}

TEST_F(KimiLinearConfigParserTest, ParseModelConfigOptionalKeysUseLinearDefaults) {
  nlohmann::json config = MakeBaseJson();
  config.erase("hidden_act");
  config.erase("rope_theta");
  config.erase("bos_token_id");
  config.erase("eos_token_id");
  config.erase("pad_token_id");
  config.erase("max_position_embeddings");
  config.erase("tie_word_embeddings");
  config.erase("torch_dtype");
  config["linear_attn_config"].erase("use_full_rank_gate");

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->activation_function, "silu");
  EXPECT_FLOAT_EQ(cfg->rope_theta, 10000.0f);
  EXPECT_EQ(cfg->start_id, 1u);
  EXPECT_EQ(cfg->end_ids, std::vector<uint32_t>{2u});
  EXPECT_EQ(cfg->pad_id, 0u);
  EXPECT_EQ(cfg->max_position_embeddings, 0);
  EXPECT_FALSE(cfg->tie_word_embeddings);
  EXPECT_FALSE(cfg->exist_tie_embeddings_param);
  EXPECT_EQ(cfg->weight_data_type, TYPE_FP16);
  EXPECT_FALSE(cfg->kimi_linear_config.use_full_rank_gate);
}

TEST_F(KimiLinearConfigParserTest, ParseModelConfigEosTokenIdArray) {
  nlohmann::json config = MakeBaseJson();
  config["eos_token_id"] = {2, 3};

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->end_ids, (std::vector<uint32_t>{2u, 3u}));
}

TEST_F(KimiLinearConfigParserTest, ParseModelConfigModelMaxLengthFallback) {
  nlohmann::json config = MakeBaseJson();
  config.erase("max_position_embeddings");
  config["model_max_length"] = 8192;

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->max_position_embeddings, 8192);
}

TEST_F(KimiLinearConfigParserTest, ParseModelConfigExpertParaSizeZeroBecomesOne) {
  auto cfg = ParseConfig(MakeBaseJson(), /*tensor_parallel_size=*/2, /*expert_parallel_size=*/0);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->tensor_para_size, 2);
  EXPECT_EQ(cfg->expert_para_size, 1);
  EXPECT_EQ(cfg->moe_tensor_para_size, 2);
}

TEST_F(KimiLinearConfigParserTest, ParseModelConfigTensorParaMustDivideExpertPara) {
  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 2;
  parallel_basic_config.expert_parallel_size = 3;
  std::shared_ptr<BaseModelConfig> model_config;
  EXPECT_THROW(parser_->ParseModelConfig(MakeBaseJson(), parallel_basic_config, "", model_config), std::runtime_error);
}

TEST_F(KimiLinearConfigParserTest, FullRankGateRejectedByStandaloneParser) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["use_full_rank_gate"] = true;
  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 1;
  std::shared_ptr<BaseModelConfig> model_config;
  try {
    parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    FAIL() << "expected standalone full-rank gate to be rejected";
  } catch (const std::runtime_error& err) {
    EXPECT_NE(std::string(err.what()).find("low-rank gate"), std::string::npos);
  }
}

TEST_F(KimiLinearConfigParserTest, QuantizationRejectedByStandaloneParser) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["quantization_config"] = {{"quant_method", "fp8"}};
  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 1;
  std::shared_ptr<BaseModelConfig> model_config;
  EXPECT_THROW(parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config), std::runtime_error);
}

TEST_F(KimiLinearConfigParserTest, SharedParseAcceptsExplicitFullRankGate) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["use_full_rank_gate"] = true;

  const ModelConfig model_config = ParseSchedulerConfig(config_json);
  EXPECT_TRUE(model_config.kimi_linear_config.use_full_rank_gate);
}

TEST_F(KimiLinearConfigParserTest, ExplicitLowRankGateAndBoundAccepted) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["use_full_rank_gate"] = false;
  config_json["linear_attn_config"]["gate_lower_bound"] = -5.0;

  auto cfg = ParseConfig(config_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FALSE(cfg->kimi_linear_config.use_full_rank_gate);
  ASSERT_TRUE(cfg->kimi_linear_config.gate_lower_bound.has_value());
  EXPECT_FLOAT_EQ(*cfg->kimi_linear_config.gate_lower_bound, -5.0f);
}

TEST_F(KimiLinearConfigParserTest, MoeLayerFreqDefaultIncludesEveryLayerAfterDense) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["first_k_dense_replace"] = 1;
  config_json.erase("moe_layer_freq");

  auto cfg = ParseConfig(config_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->moe_config.moe_layers, (std::vector<size_t>{1, 2, 3, 4, 5}));
}

TEST_F(KimiLinearConfigParserTest, MoeLayerFreqTwoSkipsOddLayersAfterDense) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["first_k_dense_replace"] = 1;
  config_json["moe_layer_freq"] = 2;

  auto cfg = ParseConfig(config_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->moe_config.moe_layers, (std::vector<size_t>{2, 4}));
}

TEST_F(KimiLinearConfigParserTest, MoeLayerFreqThreeWithNonMultipleFirstK) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["num_hidden_layers"] = 10;
  config_json["linear_attn_config"]["kda_layers"] = {1, 3, 5, 7, 9};
  config_json["linear_attn_config"]["full_attn_layers"] = {2, 4, 6, 8, 10};
  config_json["first_k_dense_replace"] = 2;
  config_json["moe_layer_freq"] = 3;

  auto cfg = ParseConfig(config_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->moe_config.moe_layers, (std::vector<size_t>{3, 6, 9}));
}

TEST_F(KimiLinearConfigParserTest, MoeLayerFreqSkippedWhenSingleExpert) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["num_experts"] = 1;
  config_json["moe_layer_freq"] = 2;

  auto cfg = ParseConfig(config_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FALSE(cfg->is_moe);
  EXPECT_TRUE(cfg->moe_config.moe_layers.empty());
}

TEST_F(KimiLinearConfigParserTest, MoeLayerFreqZeroRejected) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["moe_layer_freq"] = 0;
  EXPECT_THROW(ParseConfig(config_json), std::runtime_error);
}

TEST_F(KimiLinearConfigParserTest, HybridLayerListsCoverEveryDecoderLayer) {
  auto cfg = ParseConfig(MakeBaseJson());
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->kimi_linear_config.IsKdaLayer(0));
  EXPECT_FALSE(cfg->kimi_linear_config.IsKdaLayer(1));
  EXPECT_TRUE(cfg->kimi_linear_config.IsKdaLayer(2));
  EXPECT_FALSE(cfg->kimi_linear_config.IsKdaLayer(5));
  EXPECT_TRUE(cfg->use_mla);

  const ModelConfig scheduler_config = ParseSchedulerConfig(MakeBaseJson());
  EXPECT_TRUE(scheduler_config.use_linear_attn);
  EXPECT_TRUE(scheduler_config.use_mla);
  EXPECT_EQ(scheduler_config.model_attributes.at("layer_types"), "LFLFLF");
}

TEST_F(KimiLinearConfigParserTest, PureKdaDisablesMla) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["kda_layers"] = {1, 2, 3, 4, 5, 6};
  config_json["linear_attn_config"]["full_attn_layers"] = nlohmann::json::array();

  auto cfg = ParseConfig(config_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FALSE(cfg->use_mla);
}

TEST_F(KimiLinearConfigParserTest, PureMlaDisablesLinearAttn) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["kda_layers"] = nlohmann::json::array();
  config_json["linear_attn_config"]["full_attn_layers"] = {1, 2, 3, 4, 5, 6};

  auto cfg = ParseConfig(config_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->use_mla);

  const ModelConfig scheduler_config = ParseSchedulerConfig(config_json);
  EXPECT_FALSE(scheduler_config.use_linear_attn);
  EXPECT_TRUE(scheduler_config.use_mla);
}

TEST_F(KimiLinearConfigParserTest, LayerIdZeroRejected) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["kda_layers"] = {0, 3, 5};
  EXPECT_THROW(ParseConfig(config_json), std::runtime_error);
}

TEST_F(KimiLinearConfigParserTest, LayerIdPastNumHiddenRejected) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["kda_layers"] = {1, 3, 7};
  EXPECT_THROW(ParseConfig(config_json), std::runtime_error);
}

TEST_F(KimiLinearConfigParserTest, OverlappingLayerListsRejected) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["kda_layers"] = {1, 3, 5};
  config_json["linear_attn_config"]["full_attn_layers"] = {2, 3, 4, 6};
  EXPECT_THROW(ParseConfig(config_json), std::runtime_error);
}

TEST_F(KimiLinearConfigParserTest, IncompleteLayerListsRejected) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["kda_layers"] = {1, 3};
  config_json["linear_attn_config"]["full_attn_layers"] = {2, 4};
  EXPECT_THROW(ParseConfig(config_json), std::runtime_error);
}

TEST_F(KimiLinearConfigParserTest, DuplicateLayerIdRejected) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["kda_layers"] = {1, 1, 5};
  EXPECT_THROW(ParseConfig(config_json), std::runtime_error);
}

TEST_F(KimiLinearConfigParserTest, RecurringStateDtypeMustBeFloat32) {
  nlohmann::json config_json = MakeBaseJson();
  config_json["linear_attn_config"]["recurrent_state_dtype"] = "bfloat16";
  EXPECT_THROW(ParseConfig(config_json), std::runtime_error);
}
