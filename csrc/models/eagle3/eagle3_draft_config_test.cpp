/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_draft_config.h"

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "test.h"

namespace ksana_llm {
namespace {

class Eagle3DraftConfigTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    const auto* test_info = testing::UnitTest::GetInstance()->current_test_info();
    model_dir_ = std::filesystem::temp_directory_path() /
                 ("ksana_eagle3_config_" + std::to_string(getpid()) + "_" + test_info->name());
    std::filesystem::remove_all(model_dir_);
    std::filesystem::create_directories(model_dir_ / "draft_model");
  }

  void TearDown() override { std::filesystem::remove_all(model_dir_); }

  void WriteDraftConfig(const nlohmann::json& config_json) {
    std::ofstream config_file(model_dir_ / "draft_model" / "config.json");
    ASSERT_TRUE(config_file.is_open());
    config_file << config_json;
  }

  nlohmann::json MakeDraftConfig() const {
    return {{"architectures", {GetEagle3ArchitectureName(Eagle3Architecture::kLlamaForCausalLMEagle3)}},
            {"hidden_size", 16},
            {"intermediate_size", 32},
            {"num_attention_heads", 4},
            {"num_key_value_heads", 2},
            {"head_dim", 4},
            {"vocab_size", 64},
            {"max_position_embeddings", 8192},
            {"rms_norm_eps", 1e-5f},
            {"rope_theta", 1000000.0f},
            {"aux_hidden_state_layer_ids", {2, 5, 8}}};
  }

  std::filesystem::path model_dir_;
};

TEST_F(Eagle3DraftConfigTest, DiscoveryDefersTargetDependentValidation) {
  WriteDraftConfig({{"architectures", {GetEagle3ArchitectureName(Eagle3Architecture::kLlamaForCausalLMEagle3)}},
                    {"hidden_size", 16},
                    {"vocab_size", 32}});

  Eagle3DraftConfig config;
  EXPECT_NO_THROW(DiscoverEagle3DraftConfig(model_dir_.string(), config));
  EXPECT_EQ(config.draft_model_path, (model_dir_ / "draft_model").string());
  EXPECT_EQ(config.architecture, Eagle3Architecture::kLlamaForCausalLMEagle3);
  EXPECT_TRUE(config.aux_layer_inputs.empty());
  EXPECT_EQ(config.hidden_size, 0u);

  try {
    ParseEagle3DraftConfig(model_dir_.string(), 2, 16, 32, config);
    FAIL() << "Enabled EAGLE3 must reject a target that cannot provide three default aux layers.";
  } catch (const std::runtime_error& error) {
    EXPECT_THAT(error.what(), testing::HasSubstr("at least 7 layers"));
    EXPECT_THAT(error.what(), testing::Not(testing::HasSubstr("4294967295")));
  }
  EXPECT_EQ(config.draft_model_path, (model_dir_ / "draft_model").string());
}

TEST_F(Eagle3DraftConfigTest, DiscoveryResetsStateAndIgnoresMissingOrForeignDrafts) {
  Eagle3DraftConfig config;
  config.draft_model_path = "stale";
  config.hidden_size = 123;

  EXPECT_NO_THROW(DiscoverEagle3DraftConfig(model_dir_.string(), config));
  EXPECT_FALSE(HasEagle3Draft(config));
  EXPECT_EQ(config.hidden_size, 0u);
  EXPECT_EQ(config.architecture, Eagle3Architecture::kNone);

  WriteDraftConfig({{"architectures", {"DeepseekV32ForCausalLMNextN"}}});
  config.draft_model_path = "stale";
  EXPECT_NO_THROW(DiscoverEagle3DraftConfig(model_dir_.string(), config));
  EXPECT_FALSE(HasEagle3Draft(config));

  WriteDraftConfig({{"architectures", nlohmann::json::array({7})}});
  EXPECT_NO_THROW(DiscoverEagle3DraftConfig(model_dir_.string(), config));
  EXPECT_FALSE(HasEagle3Draft(config));
}

TEST_F(Eagle3DraftConfigTest, ParsePopulatesAllFieldsAndYarnAttentionFactor) {
  auto config_json = MakeDraftConfig();
  config_json["rope_scaling"] = {
      {"rope_type", "yarn"},   {"factor", 64.0f},   {"original_max_position_embeddings", 4096},
      {"beta_fast", 16.0f},    {"beta_slow", 2.0f}, {"mscale", 0.5f},
      {"mscale_all_dim", 1.0f}};
  WriteDraftConfig(config_json);

  Eagle3DraftConfig config;
  ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, config);

  EXPECT_EQ(config.draft_model_path, (model_dir_ / "draft_model").string());
  EXPECT_EQ(config.architecture, Eagle3Architecture::kLlamaForCausalLMEagle3);
  EXPECT_EQ(config.draft_layer_idx, 10);
  EXPECT_EQ(config.hidden_size, 16u);
  EXPECT_EQ(config.intermediate_size, 32u);
  EXPECT_EQ(config.head_num, 4u);
  EXPECT_EQ(config.kv_head_num, 2u);
  EXPECT_EQ(config.size_per_head, 4u);
  EXPECT_EQ(config.vocab_size, 64u);
  EXPECT_EQ(config.max_position_embeddings, 8192);
  EXPECT_FLOAT_EQ(config.rms_norm_eps, 1e-5f);
  EXPECT_FLOAT_EQ(config.rope_theta, 1000000.0f);
  EXPECT_EQ(config.aux_layer_inputs, (std::vector<uint32_t>{2, 5, 8}));

  const auto& rope = config.rope_scaling_factor_config;
  EXPECT_EQ(rope.type, "yarn");
  EXPECT_FLOAT_EQ(rope.factor, 64.0f);
  EXPECT_EQ(rope.original_max_position_embeddings, 4096);
  EXPECT_FLOAT_EQ(rope.beta_fast, 16.0f);
  EXPECT_FLOAT_EQ(rope.beta_slow, 2.0f);
  EXPECT_FLOAT_EQ(rope.mscale, 0.5f);
  EXPECT_FLOAT_EQ(rope.mscale_all_dim, 1.0f);
  const float numerator = 0.1f * 0.5f * std::log(64.0f) + 1.0f;
  const float denominator = 0.1f * std::log(64.0f) + 1.0f;
  EXPECT_NEAR(rope.yarn_attention_factor, numerator / denominator, 1e-6f);
  EXPECT_FALSE(rope.use_deepseek_rope);
  EXPECT_FALSE(rope.use_deepseek_v4_rope);
}

TEST_F(Eagle3DraftConfigTest, ParseUsesGeometryDefaultsAndPlainYarnSentinel) {
  auto config_json = MakeDraftConfig();
  config_json.erase("num_key_value_heads");
  config_json.erase("head_dim");
  config_json.erase("max_position_embeddings");
  config_json.erase("rms_norm_eps");
  config_json.erase("rope_theta");
  config_json.erase("aux_hidden_state_layer_ids");
  config_json["rope_scaling"] = {{"type", "yarn"}, {"factor", 4.0f}};
  WriteDraftConfig(config_json);

  Eagle3DraftConfig config;
  ParseEagle3DraftConfig(model_dir_.string(), 12, 16, 64, config);

  EXPECT_EQ(config.kv_head_num, 4u);
  EXPECT_EQ(config.size_per_head, 4u);
  EXPECT_EQ(config.max_position_embeddings, 0);
  EXPECT_FLOAT_EQ(config.rms_norm_eps, 1e-6f);
  EXPECT_FLOAT_EQ(config.rope_theta, 50000.0f);
  EXPECT_EQ(config.aux_layer_inputs, (std::vector<uint32_t>{2, 6, 9}));
  EXPECT_LT(config.rope_scaling_factor_config.yarn_attention_factor, 0.0f);
}

// A Qwen3-VL target ships an M-RoPE draft, so the parser rewrites the rope type and prefix-sums
// mrope_section for the MRotaryEmbedding kernel, exactly like ParseRopeScaling does for the target.
TEST_F(Eagle3DraftConfigTest, ParsePrefixSumsMropeSectionAndKeepsInterleavedFlag) {
  auto config_json = MakeDraftConfig();
  config_json["rope_scaling"] = {
      {"type", "mrope"}, {"mrope_section", {24, 20, 20}}, {"mrope_interleaved", true}};
  WriteDraftConfig(config_json);

  Eagle3DraftConfig config;
  ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, config);

  const auto& rope = config.rope_scaling_factor_config;
  EXPECT_EQ(rope.type, "mrope");
  EXPECT_EQ(rope.mrope_section, (std::vector<int>{24, 44, 64}));
  EXPECT_TRUE(rope.mrope_interleaved);
  // M-RoPE is a position layout, not a scaling scheme: no YaRN attention factor is synthesized.
  EXPECT_LT(rope.yarn_attention_factor, 0.0f);
}

TEST_F(Eagle3DraftConfigTest, ParseRejectsMalformedMropeSection) {
  Eagle3DraftConfig config;

  // The rotary kernel consumes exactly three sections (temporal/height/width).
  auto config_json = MakeDraftConfig();
  config_json["rope_scaling"] = {{"type", "mrope"}, {"mrope_section", {24, 20}}};
  WriteDraftConfig(config_json);
  EXPECT_THROW(ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, config), std::runtime_error);

  // mrope_section only coexists with the unscaled default/mrope layout, not YaRN.
  config_json = MakeDraftConfig();
  config_json["rope_scaling"] = {{"type", "yarn"}, {"factor", 4.0f}, {"mrope_section", {24, 20, 20}}};
  WriteDraftConfig(config_json);
  EXPECT_THROW(ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, config), std::runtime_error);
}

TEST_F(Eagle3DraftConfigTest, ResolveAuxLayerInputsUsesValidDefaultSplit) {
  EXPECT_EQ(eagle3_internal::ResolveAuxLayerInputs(nlohmann::json::object(), 61), (std::vector<uint32_t>{2, 30, 58}));
}

TEST_F(Eagle3DraftConfigTest, ResolveAuxLayerInputsValidatesFixedWidthContract) {
  const nlohmann::json ordered = {{"aux_hidden_state_layer_ids", {8, 2, 5}}};
  EXPECT_EQ(eagle3_internal::ResolveAuxLayerInputs(ordered, 10), (std::vector<uint32_t>{8, 2, 5}));

  const nlohmann::json too_few = {{"aux_hidden_state_layer_ids", {1, 2}}};
  EXPECT_THROW(eagle3_internal::ResolveAuxLayerInputs(too_few, 10), std::runtime_error);

  const nlohmann::json duplicate = {{"aux_hidden_state_layer_ids", {1, 2, 2}}};
  EXPECT_THROW(eagle3_internal::ResolveAuxLayerInputs(duplicate, 10), std::runtime_error);

  const nlohmann::json out_of_range = {{"aux_hidden_state_layer_ids", {1, 2, 11}}};
  EXPECT_THROW(eagle3_internal::ResolveAuxLayerInputs(out_of_range, 10), std::runtime_error);

  const nlohmann::json zero = {{"aux_hidden_state_layer_ids", {0, 2, 3}}};
  EXPECT_THROW(eagle3_internal::ResolveAuxLayerInputs(zero, 10), std::runtime_error);

  const nlohmann::json empty = {{"aux_hidden_state_layer_ids", nlohmann::json::array()}};
  EXPECT_THROW(eagle3_internal::ResolveAuxLayerInputs(empty, 10), std::runtime_error);

  EXPECT_THROW(eagle3_internal::ResolveAuxLayerInputs(nlohmann::json::object(), 6), std::runtime_error);
}

TEST_F(Eagle3DraftConfigTest, ResolveAuxLayerInputsAcceptsLegacyKeyAndPrefersEagleKey) {
  const nlohmann::json legacy = {{"eagle_aux_hidden_state_layer_ids", {1, 4, 9}}};
  EXPECT_EQ(eagle3_internal::ResolveAuxLayerInputs(legacy, 10), (std::vector<uint32_t>{1, 4, 9}));

  const nlohmann::json both = {{"eagle_aux_hidden_state_layer_ids", {1, 3, 7}},
                               {"aux_hidden_state_layer_ids", {2, 5, 8}}};
  EXPECT_EQ(eagle3_internal::ResolveAuxLayerInputs(both, 10), (std::vector<uint32_t>{1, 3, 7}));
}

TEST_F(Eagle3DraftConfigTest, ParseRejectsRecognizedButIncompatibleDraft) {
  Eagle3DraftConfig config;

  EXPECT_THROW(ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, config), std::runtime_error);

  auto config_json = MakeDraftConfig();
  config_json["hidden_size"] = 15;
  WriteDraftConfig(config_json);
  EXPECT_THROW(ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, config), std::runtime_error);

  config_json = MakeDraftConfig();
  config_json["vocab_size"] = 63;
  WriteDraftConfig(config_json);
  EXPECT_THROW(ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, config), std::runtime_error);
}

// Explicit draft_vocab_size (pruned hot-token draft) parses through; an absent field falls back to
// vocab_size (full-vocab draft); a value exceeding vocab_size is rejected at parse time.
TEST_F(Eagle3DraftConfigTest, ParsesDraftVocabSizeWithFallbackAndRangeCheck) {
  auto config_json = MakeDraftConfig();
  config_json["draft_vocab_size"] = 32;
  WriteDraftConfig(config_json);
  Eagle3DraftConfig config;
  ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, config);
  EXPECT_EQ(config.draft_vocab_size, 32u);
  EXPECT_NE(config.draft_vocab_size, config.vocab_size);

  config_json = MakeDraftConfig();
  WriteDraftConfig(config_json);
  Eagle3DraftConfig fallback_config;
  ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, fallback_config);
  EXPECT_EQ(fallback_config.draft_vocab_size, fallback_config.vocab_size);

  config_json = MakeDraftConfig();
  config_json["draft_vocab_size"] = 65;
  WriteDraftConfig(config_json);
  Eagle3DraftConfig oversized_config;
  EXPECT_THROW(ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, oversized_config), std::runtime_error);
}

// Default rope (kunlun custom draft: "rope_scaling": null): parse leaves the rope struct at its
// defaults (type "default"), and FillEagle3DraftModelConfig accepts it alongside yarn. The rope_scaling
// object path already has coverage via the yarn tests.
TEST_F(Eagle3DraftConfigTest, AcceptsDefaultRopeDraft) {
  auto config_json = MakeDraftConfig();
  config_json["rope_scaling"] = nullptr;
  config_json["draft_vocab_size"] = 32;
  WriteDraftConfig(config_json);

  Eagle3DraftConfig config;
  ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, config);
  EXPECT_EQ(config.rope_scaling_factor_config.type, "default");
  EXPECT_FLOAT_EQ(config.rope_scaling_factor_config.factor, 1.0f);
  EXPECT_EQ(config.max_position_embeddings, 8192);

  // Fill must not throw for the default-rope draft (previously yarn-only).
  QuantConfig quant;
  MlaConfig mla;
  MoeConfig moe;
  BaseModelConfig target;
  target.eagle3 = &config;
  target.quant = &quant;
  target.mla = &mla;
  target.moe = &moe;
  target.weight_data_type = TYPE_BF16;
  target.model_format = ModelFormat::PYTORCH_BIN;
  target.model_dir = "/synthetic";
  LlamaModelConfig draft_cfg;
  FillEagle3DraftModelConfig(target, draft_cfg);
  EXPECT_EQ(draft_cfg.max_position_embeddings, config.max_position_embeddings);
  EXPECT_EQ(draft_cfg.rope_scaling_factor_config.type, "default");
}

TEST_F(Eagle3DraftConfigTest, ActiveHelpersRequireBothDraftAndPositiveStepCount) {
  Eagle3DraftConfig config;
  EXPECT_FALSE(HasEagle3Draft(config));
  EXPECT_FALSE(HasEagle3Draft(nullptr));
  EXPECT_FALSE(IsEagle3Active(config, 1));
  EXPECT_FALSE(IsEagle3Active(&config, 1));

  config.draft_model_path = "/synthetic/draft_model";
  EXPECT_TRUE(HasEagle3Draft(config));
  EXPECT_TRUE(HasEagle3Draft(&config));
  EXPECT_FALSE(IsEagle3Active(config, 0));
  EXPECT_FALSE(IsEagle3Active(&config, 0));
  EXPECT_TRUE(IsEagle3Active(config, 2));
  EXPECT_TRUE(IsEagle3Active(&config, 2));
}

TEST_F(Eagle3DraftConfigTest, FillDraftModelConfigMapsDraftGeometryAndUsesLocalLayerScales) {
  Eagle3DraftConfig eagle3;
  eagle3.draft_model_path = "/synthetic/draft_model";
  eagle3.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
  eagle3.hidden_size = 16;
  eagle3.intermediate_size = 32;
  eagle3.head_num = 4;
  eagle3.kv_head_num = 2;
  eagle3.size_per_head = 4;
  eagle3.vocab_size = 64;
  eagle3.max_position_embeddings = 8192;
  eagle3.rms_norm_eps = 1e-5f;
  eagle3.rope_theta = 1000000.0f;
  eagle3.draft_layer_idx = 10;
  eagle3.rope_scaling_factor_config.type = "yarn";
  eagle3.rope_scaling_factor_config.factor = 8.0f;

  QuantConfig quant;
  MlaConfig mla;
  MoeConfig moe;
  BaseModelConfig target;
  target.eagle3 = &eagle3;
  target.quant = &quant;
  target.mla = &mla;
  target.moe = &moe;
  target.weight_data_type = TYPE_BF16;
  target.model_format = ModelFormat::PYTORCH_BIN;
  target.model_dir = "/synthetic";
  target.path = "/synthetic/config.json";
  target.num_layer = 10;
  target.k_scales = {0.25f, 0.5f};
  target.v_scales = {0.75f};

  LlamaModelConfig draft;
  FillEagle3DraftModelConfig(target, draft);

  EXPECT_EQ(draft.type, "llama");
  EXPECT_EQ(draft.weight_data_type, TYPE_BF16);
  EXPECT_EQ(draft.model_format, ModelFormat::PYTORCH_BIN);
  EXPECT_EQ(draft.model_dir, target.model_dir);
  EXPECT_EQ(draft.path, target.path);
  EXPECT_EQ(draft.hidden_units, 16u);
  EXPECT_EQ(draft.inter_size, 32u);
  EXPECT_EQ(draft.head_num, 4u);
  EXPECT_EQ(draft.num_key_value_heads, 2u);
  EXPECT_EQ(draft.size_per_head, 4u);
  EXPECT_EQ(draft.rotary_embedding, 4u);
  EXPECT_FLOAT_EQ(draft.rope_theta, 1000000.0f);
  EXPECT_FLOAT_EQ(draft.layernorm_eps, 1e-5f);
  EXPECT_EQ(draft.max_position_embeddings, 8192);
  EXPECT_EQ(draft.vocab_size, 64u);
  EXPECT_EQ(draft.num_layer, 1u);
  EXPECT_EQ(draft.eagle3, &eagle3);
  EXPECT_EQ(draft.quant, &quant);
  EXPECT_EQ(draft.mla, nullptr);
  EXPECT_EQ(draft.moe, nullptr);
  ASSERT_EQ(draft.k_scales.size(), 1u);
  ASSERT_EQ(draft.v_scales.size(), 1u);
  EXPECT_FLOAT_EQ(draft.k_scales[0], 1.0f);
  EXPECT_FLOAT_EQ(draft.v_scales[0], 1.0f);

  eagle3.rope_scaling_factor_config.type = "linear";
  EXPECT_THROW(FillEagle3DraftModelConfig(target, draft), std::runtime_error);

  eagle3.rope_scaling_factor_config.type = "yarn";
  eagle3.architecture = Eagle3Architecture::kEagle3DeepseekV2ForCausalLM;
  EXPECT_THROW(FillEagle3DraftModelConfig(target, draft), std::runtime_error);
}

TEST_F(Eagle3DraftConfigTest, DiscoveryRecordsUnimplementedArchitectureWithoutParsingGeometry) {
  WriteDraftConfig({{"architectures", {GetEagle3ArchitectureName(Eagle3Architecture::kEagle3DeepseekV2ForCausalLM)}},
                    {"hidden_size", 16}});

  Eagle3DraftConfig config;
  EXPECT_NO_THROW(DiscoverEagle3DraftConfig(model_dir_.string(), config));
  EXPECT_TRUE(HasEagle3Draft(config));
  EXPECT_EQ(config.architecture, Eagle3Architecture::kEagle3DeepseekV2ForCausalLM);
  EXPECT_EQ(config.hidden_size, 0u);

  try {
    ParseEagle3DraftConfig(model_dir_.string(), 10, 16, 64, config);
    FAIL() << "Enabled EAGLE3 must fail fast on a recognized but unimplemented draft architecture.";
  } catch (const std::runtime_error& error) {
    EXPECT_THAT(error.what(), testing::HasSubstr("not implemented"));
  }
}

}  // namespace
}  // namespace ksana_llm
