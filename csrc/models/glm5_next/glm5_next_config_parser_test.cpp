/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/glm5_next_config_parser.h"

#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/glm5_next/glm5_next_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/logger.h"
#include "utils/singleton.h"

using namespace ksana_llm;

namespace {

nlohmann::json MakeBaseJson() {
  return {{"torch_dtype", "bfloat16"},
          {"num_hidden_layers", 6},
          {"num_nextn_predict_layers", 1},
          {"hidden_size", 32},
          {"vocab_size", 128},
          {"num_attention_heads", 4},
          {"num_key_value_heads", 4},
          {"intermediate_size", 64},
          {"rms_norm_eps", 1e-5},
          {"bos_token_id", 1},
          {"eos_token_id", 2},
          {"pad_token_id", 0},
          {"max_position_embeddings", 4096},
          {"tie_word_embeddings", false},
          {"swiglu_limit", 7.0},
          // MoE: GLM-5-next uses the DeepSeek field names.
          {"n_routed_experts", 8},
          {"n_shared_experts", 1},
          {"moe_intermediate_size", 16},
          {"first_k_dense_replace", 1},
          {"num_experts_per_tok", 2},
          {"routed_scaling_factor", 1.0},
          {"topk_method", "noaux_tc"},
          // Pure-nope MLA: qk_rope_head_dim is 0.
          {"q_lora_rank", 8},
          {"kv_lora_rank", 8},
          {"qk_nope_head_dim", 16},
          {"qk_rope_head_dim", 0},
          {"qk_head_dim", 16},
          {"v_head_dim", 16},
          {"mla_use_output_gate", true},
          // DSA indexer.
          {"index_head_dim", 64},
          {"index_n_heads", 8},
          {"index_topk", 512},
          {"index_kpool", 4},
          // Hyper-connections (mHC).
          {"mhc", true},
          {"hc_mult", 4},
          {"hc_sinkhorn_iters", 20},
          {"hc_eps", 1e-6},
          // KDA linear attention. Layer ids are 0-based (Kimi-Linear uses 1-based).
          {"linear_attn_config",
           {{"num_heads", 4},
            {"head_dim", 16},
            {"short_conv_kernel_size", 4},
            {"kda_layers", {0, 2, 4}},
            {"full_attn_layers", {1, 3, 5}}}}};
}

}  // namespace

class Glm5NextConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<Glm5NextConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  std::shared_ptr<Glm5NextConfig> ParseConfig(const nlohmann::json& config_json, size_t tensor_parallel_size = 1,
                                              size_t expert_parallel_size = 1) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = tensor_parallel_size;
    parallel_basic_config.expert_parallel_size = expert_parallel_size;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<Glm5NextConfig>(model_config);
  }

  std::unique_ptr<Glm5NextConfigParser> parser_;
};

TEST_F(Glm5NextConfigParserTest, ParseModelConfigBasic) {
  auto cfg = ParseConfig(MakeBaseJson());
  ASSERT_NE(cfg, nullptr);

  EXPECT_EQ(cfg->type, "glm5_next");
  EXPECT_EQ(cfg->head_num, 4u);
  EXPECT_EQ(cfg->num_key_value_heads, 4u);
  EXPECT_EQ(cfg->hidden_units, 32u);
  EXPECT_EQ(cfg->inter_size, 64u);
  EXPECT_EQ(cfg->num_layer, 6u);
  EXPECT_EQ(cfg->num_nextn_predict_layers, 1u);
  EXPECT_EQ(cfg->vocab_size, 128u);
  EXPECT_FLOAT_EQ(cfg->layernorm_eps, 1e-5f);
  EXPECT_EQ(cfg->activation_function, "swiglu");
  EXPECT_FLOAT_EQ(cfg->swiglu_limit, 7.0f);
  EXPECT_EQ(cfg->start_id, 1u);
  EXPECT_EQ(cfg->end_ids, std::vector<uint32_t>{2u});
  EXPECT_EQ(cfg->pad_id, 0u);
  EXPECT_EQ(cfg->max_position_embeddings, 4096);
  EXPECT_FALSE(cfg->tie_word_embeddings);
  EXPECT_TRUE(cfg->exist_tie_embeddings_param);
  EXPECT_EQ(cfg->weight_data_type, TYPE_BF16);
  EXPECT_FALSE(cfg->is_visual);
  EXPECT_EQ(cfg->quant, nullptr);

  // MoE.
  EXPECT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe_config.num_experts, 8u);
  EXPECT_EQ(cfg->moe_config.moe_inter_size, 16u);
  EXPECT_EQ(cfg->moe_config.experts_topk, 2u);
  EXPECT_EQ(cfg->moe_config.first_k_dense_replace, 1u);
  EXPECT_EQ(cfg->moe_config.moe_layers, (std::vector<size_t>{1, 2, 3, 4, 5}));
  EXPECT_TRUE(cfg->moe_config.use_vllm_moe);
  EXPECT_TRUE(cfg->moe_config.use_e_score_correction_bias);
  EXPECT_TRUE(cfg->has_shared_experts);
  EXPECT_EQ(cfg->moe_config.shared_expert_inter_size, 16u);

  // Pure-nope MLA.
  EXPECT_NE(cfg->mla, nullptr);
  EXPECT_EQ(cfg->mla_config.q_lora_rank, 8u);
  EXPECT_EQ(cfg->mla_config.kv_lora_rank, 8u);
  EXPECT_EQ(cfg->mla_config.qk_nope_head_dim, 16u);
  EXPECT_EQ(cfg->mla_config.qk_rope_head_dim, 0u);
  EXPECT_EQ(cfg->mla_config.v_head_dim, 16u);
  EXPECT_TRUE(cfg->mla_config.mla_use_nope);
  EXPECT_TRUE(cfg->mla_config.mla_use_output_gate);
  EXPECT_EQ(cfg->size_per_head, 16u);
  EXPECT_EQ(cfg->rotary_embedding, 0u);

  // KDA layer ids are 0-based: layer 0/2/4 are KDA, 1/3/5 are full attention.
  EXPECT_TRUE(cfg->kimi_linear_config.IsKdaLayer(0));
  EXPECT_FALSE(cfg->kimi_linear_config.IsKdaLayer(1));
  EXPECT_TRUE(cfg->kimi_linear_config.IsKdaLayer(4));
  EXPECT_FALSE(cfg->kimi_linear_config.IsKdaLayer(5));
  EXPECT_EQ(cfg->kimi_linear_config.head_dim, 16u);
  EXPECT_EQ(cfg->kimi_linear_config.short_conv_kernel_size, 4u);

  // DSA + mHC.
  EXPECT_NE(cfg->dsa, nullptr);
  EXPECT_EQ(cfg->dsa_config.index_head_dim, 64u);
  EXPECT_EQ(cfg->dsa_config.index_n_heads, 8u);
  EXPECT_EQ(cfg->dsa_config.index_topk, 512u);
  EXPECT_EQ(cfg->dsa_config.index_kpool, 4u);
  EXPECT_NE(cfg->mhc, nullptr);
  EXPECT_EQ(cfg->mhc_config.hc_mult, 4u);
  EXPECT_EQ(cfg->mhc_config.hc_sinkhorn_iters, 20u);
  EXPECT_FLOAT_EQ(cfg->mhc_config.hc_eps, 1e-6f);

  EXPECT_EQ(cfg->tensor_para_size, 1);
  EXPECT_EQ(cfg->expert_para_size, 1);
  EXPECT_EQ(cfg->moe_tensor_para_size, 1);
}

// GLM-5-next is multimodal: the backbone lives in text_config, the vision
// tower is dropped by the loader.
TEST_F(Glm5NextConfigParserTest, MultimodalConfigReadsTextConfig) {
  nlohmann::json config = {{"vision_config", {{"depth", 2}}}, {"text_config", MakeBaseJson()}};
  config["text_config"]["eos_token_id"] = {2, 3};
  config["text_config"]["torch_dtype"] = "float16";

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->is_visual);
  EXPECT_EQ(cfg->num_layer, 6u);
  EXPECT_EQ(cfg->end_ids, (std::vector<uint32_t>{2u, 3u}));
  EXPECT_EQ(cfg->weight_data_type, TYPE_FP16);
}

TEST_F(Glm5NextConfigParserTest, ParseModelConfigExpertParaSizeZeroBecomesOne) {
  auto cfg = ParseConfig(MakeBaseJson(), /*tensor_parallel_size=*/2, /*expert_parallel_size=*/0);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->tensor_para_size, 2);
  EXPECT_EQ(cfg->expert_para_size, 1);
  EXPECT_EQ(cfg->moe_tensor_para_size, 2);
}

TEST_F(Glm5NextConfigParserTest, ParseModelConfigTensorParaMustDivideExpertPara) {
  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 2;
  parallel_basic_config.expert_parallel_size = 3;
  std::shared_ptr<BaseModelConfig> model_config;
  EXPECT_THROW(parser_->ParseModelConfig(MakeBaseJson(), parallel_basic_config, "", model_config), std::runtime_error);
}

// Unlike Kimi-Linear (BF16-only), the GLM parser accepts quantized checkpoints;
// quantization_config stays at the top level even for multimodal models.
TEST_F(Glm5NextConfigParserTest, W4A8Int4ClassifiesExpertsInt8AndBf16) {
  nlohmann::json config = MakeBaseJson();
  config["quantization_config"] = {
      {"quant_method", "w4a8"},
      {"modules_to_not_convert",
       {"mlp.down_proj", "mlp.shared_experts.down_proj", "self_attn.q_a_proj", "self_attn.o_proj"}},
      {"ignore", {"model.layers.0.self_attn.o_proj", "model.embed_tokens", "lm_head"}}};

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  ASSERT_NE(cfg->quant, nullptr);
  EXPECT_EQ(cfg->quant_config.method, QUANT_W4A8_KLX);
  EXPECT_EQ(cfg->quant_config.bits, 4u);
  EXPECT_EQ(cfg->quant_config.group_size, 0u);
  EXPECT_FALSE(cfg->quant_config.input_scale);
  EXPECT_FALSE(cfg->quant_config.desc_act);
  EXPECT_TRUE(cfg->quant_config.enable_moe_int4);
  EXPECT_EQ(cfg->quant_config.expert_dtype, "w4a8_int4");
  EXPECT_EQ(cfg->quant_config.pattern_layers.size(), 4u);
  EXPECT_EQ(cfg->quant_config.ignored_layers.size(), 3u);

  const QuantConfig& quant = cfg->quant_config;
  // KDA o_proj is listed in ignore, so it stays BF16 even though o_proj is also an INT8 pattern.
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.0.self_attn.o_proj.weight", quant),
            Glm5NextW4A8Kind::kBf16);
  // DSA q_a_proj is unpacked INT8. The scale tensor follows the weight.
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.11.self_attn.q_a_proj.weight", quant),
            Glm5NextW4A8Kind::kInt8PerChannel);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.11.self_attn.q_a_proj.weight_scale", quant),
            Glm5NextW4A8Kind::kInt8PerChannel);
  // Dense MLP and shared experts are unpacked INT8. Routed experts are packed INT4.
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.0.mlp.down_proj.weight", quant),
            Glm5NextW4A8Kind::kInt8PerChannel);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.10.mlp.shared_experts.down_proj.weight", quant),
            Glm5NextW4A8Kind::kInt8PerChannel);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.10.mlp.experts.0.down_proj.weight", quant),
            Glm5NextW4A8Kind::kInt4Packed);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.10.mlp.experts.0.down_proj.weight_scale", quant),
            Glm5NextW4A8Kind::kInt4Packed);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.embed_tokens.weight", quant), Glm5NextW4A8Kind::kBf16);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("lm_head.weight", quant), Glm5NextW4A8Kind::kBf16);
}

// The on-box GLM-5.3-Flash w4a8 export. Skipped when the checkpoint is absent.
TEST_F(Glm5NextConfigParserTest, RealW4A8CheckpointConfig) {
  const std::string config_path = "/data1/lavili/market_08bcb98384649cbe/20260918165512/config.json";
  std::ifstream input(config_path);
  if (!input) {
    GTEST_SKIP() << "GLM-5.3-Flash w4a8 config not found at " << config_path;
  }
  nlohmann::json config = nlohmann::json::parse(input);
  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  ASSERT_NE(cfg->quant, nullptr);
  EXPECT_EQ(cfg->type, "glm5_next");
  EXPECT_EQ(cfg->num_layer, 45u);
  EXPECT_EQ(cfg->quant_config.method, QUANT_W4A8_KLX);
  EXPECT_EQ(cfg->quant_config.expert_dtype, "w4a8_int4");
  EXPECT_EQ(cfg->quant_config.pattern_layers.size(), 10u);
  EXPECT_GT(cfg->quant_config.ignored_layers.size(), 1000u);

  const QuantConfig& quant = cfg->quant_config;
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.0.self_attn.o_proj.weight", quant),
            Glm5NextW4A8Kind::kBf16);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.11.self_attn.q_a_proj.weight", quant),
            Glm5NextW4A8Kind::kInt8PerChannel);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.11.self_attn.o_proj.weight", quant),
            Glm5NextW4A8Kind::kInt8PerChannel);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.11.self_attn.kv_b_proj.weight", quant),
            Glm5NextW4A8Kind::kBf16);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.0.mlp.down_proj.weight_scale", quant),
            Glm5NextW4A8Kind::kInt8PerChannel);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.10.mlp.shared_experts.down_proj.weight", quant),
            Glm5NextW4A8Kind::kInt8PerChannel);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.10.mlp.experts.0.gate_proj.weight", quant),
            Glm5NextW4A8Kind::kInt4Packed);
  EXPECT_EQ(ClassifyGlm5NextW4A8Weight("model.language_model.layers.10.mlp.experts.0.down_proj.weight", quant),
            Glm5NextW4A8Kind::kInt4Packed);
}

TEST_F(Glm5NextConfigParserTest, QuantizationConfigParsedFromTopLevel) {
  nlohmann::json config = MakeBaseJson();
  config["quantization_config"] = {{"quant_method", "fp8"}, {"activation_scheme", "static"}};

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_NE(cfg->quant, nullptr);
  EXPECT_EQ(cfg->quant_config.method, QUANT_FP8_E4M3);
  EXPECT_TRUE(cfg->quant_config.is_checkpoint_fp8_serialized);
  EXPECT_TRUE(cfg->quant_config.is_activation_scheme_static);
}

// The model layer unconditionally creates and forwards a SharedExpertLayer on
// every layer >= first_k_dense_replace, so a MoE topology without shared
// experts is rejected at config parse time.
TEST_F(Glm5NextConfigParserTest, SharedExpertsRequiredForMoeLayers) {
  nlohmann::json no_shared = MakeBaseJson();
  no_shared["n_shared_experts"] = 0;
  EXPECT_THROW(ParseConfig(no_shared), std::runtime_error);

  // No MoE layers (first_k_dense_replace >= num_hidden_layers): the shared
  // expert requirement does not apply.
  nlohmann::json dense_only = MakeBaseJson();
  dense_only["first_k_dense_replace"] = 6;
  dense_only["n_shared_experts"] = 0;
  auto cfg = ParseConfig(dense_only);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->moe, nullptr);
  EXPECT_FALSE(cfg->has_shared_experts);
}

// GLM-5-next architecturally requires hyper-connections.
TEST_F(Glm5NextConfigParserTest, MhcExplicitFalseRejected) {
  nlohmann::json config = MakeBaseJson();
  config["mhc"] = false;

  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 1;
  parallel_basic_config.expert_parallel_size = 1;
  std::shared_ptr<BaseModelConfig> model_config;
  EXPECT_THROW(parser_->ParseModelConfig(config, parallel_basic_config, "", model_config), std::runtime_error);
}

// Omitting "mhc" keeps hyper-connections enabled: GLM-5-next architecturally
// requires them, so the field only exists to be fail-fast checked.
TEST_F(Glm5NextConfigParserTest, MhcOmittedDefaultsToTrue) {
  nlohmann::json config = MakeBaseJson();
  config.erase("mhc");

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_NE(cfg->mhc, nullptr);
}

// GLM-5-next architecturally requires the k-pool tail-selection and
// compression behaviour; both flags only exist to be fail-fast checked.
TEST_F(Glm5NextConfigParserTest, KpoolFlagsExplicitFalseRejected) {
  nlohmann::json no_tail = MakeBaseJson();
  no_tail["index_kpool_always_select_tail"] = false;
  EXPECT_THROW(ParseConfig(no_tail), std::runtime_error);

  nlohmann::json no_compress = MakeBaseJson();
  no_compress["index_kpool_compress"] = false;
  EXPECT_THROW(ParseConfig(no_compress), std::runtime_error);
}

// Omitting the k-pool flags keeps the required behaviour enabled.
TEST_F(Glm5NextConfigParserTest, KpoolFlagsOmittedDefaultToTrue) {
  nlohmann::json config = MakeBaseJson();
  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_NE(cfg->dsa, nullptr);
  EXPECT_EQ(cfg->dsa_config.index_kpool, 4u);
}

// GLM-5-next architecturally requires a real pool size; index_kpool <= 1
// (including the implicit default of 1) is rejected fail-fast.
TEST_F(Glm5NextConfigParserTest, KpoolTooSmallRejected) {
  nlohmann::json zero = MakeBaseJson();
  zero["index_kpool"] = 0;
  EXPECT_THROW(ParseConfig(zero), std::runtime_error);

  nlohmann::json one = MakeBaseJson();
  one["index_kpool"] = 1;
  EXPECT_THROW(ParseConfig(one), std::runtime_error);

  // Omitting index_kpool falls back to the default of 1, which is also rejected.
  nlohmann::json omitted = MakeBaseJson();
  omitted.erase("index_kpool");
  EXPECT_THROW(ParseConfig(omitted), std::runtime_error);
}

// full_attn_layers is optional: it defaults to the complement of kda_layers.
TEST_F(Glm5NextConfigParserTest, FullAttnLayersAutoDerivedFromKda) {
  nlohmann::json config = MakeBaseJson();
  config["linear_attn_config"].erase("full_attn_layers");

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->kimi_linear_config.IsKdaLayer(0));
  EXPECT_FALSE(cfg->kimi_linear_config.IsKdaLayer(1));
  EXPECT_TRUE(cfg->kimi_linear_config.IsKdaLayer(2));
  EXPECT_NE(cfg->mla, nullptr);
}

TEST_F(Glm5NextConfigParserTest, MlaGeometryValidation) {
  // qk_head_dim must equal qk_nope_head_dim + qk_rope_head_dim.
  nlohmann::json sum_mismatch = MakeBaseJson();
  sum_mismatch["qk_head_dim"] = 32;
  EXPECT_THROW(ParseConfig(sum_mismatch), std::runtime_error);

  // Pure-nope MLA requires qk_rope_head_dim == 0.
  nlohmann::json rope_dim = MakeBaseJson();
  rope_dim["qk_rope_head_dim"] = 8;
  rope_dim["qk_head_dim"] = 24;  // Keep the sum check satisfied.
  EXPECT_THROW(ParseConfig(rope_dim), std::runtime_error);
}

TEST_F(Glm5NextConfigParserTest, LayerListValidation) {
  // Out-of-range 0-based layer id (num_layer == 6).
  nlohmann::json out_of_range = MakeBaseJson();
  out_of_range["linear_attn_config"]["kda_layers"] = {0, 2, 6};
  EXPECT_THROW(ParseConfig(out_of_range), std::runtime_error);

  // Overlapping kda/full-attn lists.
  nlohmann::json overlapping = MakeBaseJson();
  overlapping["linear_attn_config"]["full_attn_layers"] = {1, 2, 3, 5};
  EXPECT_THROW(ParseConfig(overlapping), std::runtime_error);

  // Incomplete coverage (layer 5 missing).
  nlohmann::json incomplete = MakeBaseJson();
  incomplete["linear_attn_config"]["full_attn_layers"] = {1, 3};
  EXPECT_THROW(ParseConfig(incomplete), std::runtime_error);
}

// ParseGlm5NextAttributes sets use_linear_attn and the dsa/mla/kimi_linear/mhc
// sub-config pointers on Glm5NextConfig.
TEST_F(Glm5NextConfigParserTest, BackboneTopologyAttributes) {
  Glm5NextConfig model_config;
  ParseGlm5NextAttributes(MakeBaseJson(), model_config);
  EXPECT_TRUE(model_config.use_linear_attn);
  EXPECT_NE(model_config.dsa, nullptr);
  EXPECT_NE(model_config.mla, nullptr);
  EXPECT_NE(model_config.kimi_linear, nullptr);
  EXPECT_NE(model_config.mhc, nullptr);
}
