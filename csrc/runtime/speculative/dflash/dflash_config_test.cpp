/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "configure/dflash_config.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>

#include <nlohmann/json.hpp>

#include "models/base/attention_meta/attention_meta_builder.h"
#include "runtime/speculative/dflash/dflash_cache_layout.h"
#include "runtime/speculative/dflash/dflash_decoder_layer.h"
#include "runtime/speculative/dflash/dflash_model_config.h"
#include "test.h"

namespace ksana_llm {
namespace {

class FakeDFlashTargetBlockLayout final : public BaseBlockCacheLayout {
 public:
  size_t GetBlockCacheSize() override { return 4096; }
  size_t GetKvCacheBlockStrideInPages() const override { return 64; }
  bool HasDFlashKvCache() const override { return true; }
  KvCacheLayerOffsets GetDFlashKvCacheLayerOffsets(int32_t layer_index) override {
    if (layer_index < 0 || layer_index >= 2) throw std::out_of_range("draft layer");
    return {1024 + static_cast<size_t>(layer_index) * 512, 1280 + static_cast<size_t>(layer_index) * 512};
  }
  size_t GetDFlashKvCacheBlockStrideInPages() const override { return 16; }
  size_t GetDFlashKvCachePageSize() const override { return 256; }
};

class FakeDFlashTargetModelLayout final : public BaseModelCacheLayout {
 public:
  FakeDFlashTargetModelLayout() {
    RegisterBlockCacheLayout("kv-cache", std::make_shared<FakeDFlashTargetBlockLayout>());
  }
};

}  // namespace
namespace {

class DFlashConfigTest : public testing::Test {
 protected:
  void SetUp() override {
    model_dir_ = std::filesystem::temp_directory_path() /
                 ("ksana_dflash_config_test_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
    std::filesystem::create_directories(model_dir_);
  }

  void TearDown() override { std::filesystem::remove_all(model_dir_); }

  void WriteConfig(nlohmann::json config = ValidConfig()) {
    std::ofstream output(model_dir_ / "config.json");
    output << config.dump(2);
  }

  std::unordered_map<std::string, std::string> SpeculativeConfig() const {
    std::unordered_map<std::string, std::string> config;
    config["draft_model_dir"] = model_dir_.string();
    return config;
  }

  static nlohmann::json ValidConfig() {
    return {
        {"architectures", {"DFlash2DraftModel"}},
        {"dflash_config",
         {{"block_size", 16},
          {"conv_group_size", 16},
          {"conv_kernel_size", 2},
          {"mask_token_id", 248077},
          {"selector_rank", 256},
          {"selector_top_k", 16},
          {"target_layer_ids", {1, 6, 11, 16, 22, 27, 32, 37}}}},
        {"head_dim", 128},
        {"dtype", "bfloat16"},
        {"hidden_act", "silu"},
        {"hidden_size", 2048},
        {"intermediate_size", 6144},
        {"layer_types",
         {"sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
          "full_attention"}},
        {"num_hidden_layers", 6},
        {"num_attention_heads", 32},
        {"num_key_value_heads", 8},
        {"num_target_layers", 40},
        {"max_position_embeddings", 262144},
        {"rms_norm_eps", 1e-6},
        {"rope_parameters", {{"rope_theta", 10000000.0}}},
        {"sliding_window", 4096},
        {"vocab_size", 248320},
    };
  }

  static nlohmann::json W8A8Config() {
    auto config = ValidConfig();
    config["compression_config"] = {{"quant_method", "compressed-tensors"},
                                    {"format", "int-quantized"},
                                    {"config_groups",
                                     {{"group_0",
                                       {{"targets", {"Linear"}},
                                        {"weights",
                                         {{"num_bits", 8},
                                          {"type", "int"},
                                          {"group_size", nullptr},
                                          {"strategy", "channel"},
                                          {"dynamic", false},
                                          {"symmetric", true}}},
                                        {"input_activations",
                                         {{"num_bits", 8},
                                          {"type", "int"},
                                          {"group_size", nullptr},
                                          {"strategy", "token"},
                                          {"dynamic", true},
                                          {"symmetric", true}}}}}}},
                                    {"ignore", {"fc.weight", "candidate_selector.hidden_projection.weight"}}};
    return config;
  }

  std::filesystem::path model_dir_;
};

TEST_F(DFlashConfigTest, ParsesCheckpointAndDeploymentOverrides) {
  WriteConfig();
  auto speculative_config = SpeculativeConfig();
  speculative_config["block_size"] = "8";
  speculative_config["candidate_top_k"] = "12";

  DFlashConfig config;
  ASSERT_TRUE(ParseDFlashConfig(speculative_config, &config).OK());
  EXPECT_EQ(config.block_size, 8u);
  EXPECT_EQ(config.DraftTokenNum(), 7u);
  EXPECT_EQ(config.selector_top_k, 12u);
  EXPECT_EQ(config.target_layer_ids, (std::vector<size_t>{1, 6, 11, 16, 22, 27, 32, 37}));
  EXPECT_EQ(config.layer_types.back(), "full_attention");
  EXPECT_EQ(config.weight_data_type, TYPE_BF16);
}

TEST_F(DFlashConfigTest, ParsesW8A8DraftQuantization) {
  WriteConfig(W8A8Config());
  auto speculative_config = SpeculativeConfig();
  speculative_config["draft_quantization"] = "w8a8_int8";

  DFlashConfig config;
  ASSERT_TRUE(ParseDFlashConfig(speculative_config, &config).OK());
  EXPECT_TRUE(config.is_w8a8_int8);
  EXPECT_EQ(config.quant_config.method, QUANT_W8A8_DCU);
  EXPECT_EQ(config.quant_config.ignored_layers,
            (std::vector<std::string>{"fc.weight", "candidate_selector.hidden_projection.weight"}));
  const auto model_config = CreateDFlashBaseModelConfig(config);
  ASSERT_NE(model_config->quant, nullptr);
  EXPECT_EQ(model_config->quant->method, QUANT_W8A8_DCU);
}

TEST_F(DFlashConfigTest, RejectsArchitectureMismatch) {
  auto json = ValidConfig();
  json["architectures"] = {"SomeOtherModel"};
  WriteConfig(std::move(json));
  DFlashConfig config;
  const Status status = ParseDFlashConfig(SpeculativeConfig(), &config);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.GetMessage().find("DFlash2DraftModel"), std::string::npos);
}

TEST_F(DFlashConfigTest, RejectsInvalidLayerAndConvolutionGeometry) {
  auto json = ValidConfig();
  json["layer_types"][5] = "causal_but_unknown";
  WriteConfig(std::move(json));
  DFlashConfig config;
  EXPECT_FALSE(ParseDFlashConfig(SpeculativeConfig(), &config).OK());

  json = ValidConfig();
  json["dflash_config"]["conv_group_size"] = 15;
  WriteConfig(std::move(json));
  EXPECT_FALSE(ParseDFlashConfig(SpeculativeConfig(), &config).OK());
}

TEST_F(DFlashConfigTest, RequiresPositiveTargetLayerCountAndBoundsTargetLayers) {
  auto expect_invalid = [this](nlohmann::json json, const std::string& message) {
    WriteConfig(std::move(json));
    DFlashConfig config;
    Status status;
    EXPECT_NO_THROW(status = ParseDFlashConfig(SpeculativeConfig(), &config));
    EXPECT_FALSE(status.OK());
    EXPECT_NE(status.GetMessage().find(message), std::string::npos) << status.GetMessage();
  };

  // Without the target model's layer count, even obviously out-of-range IDs
  // cannot be validated safely.
  auto json = ValidConfig();
  json.erase("num_target_layers");
  json["dflash_config"]["target_layer_ids"] = {0, 100};
  expect_invalid(std::move(json), "num_target_layers");

  json = ValidConfig();
  json["num_target_layers"] = 0;
  expect_invalid(std::move(json), "num_target_layers");

  // Layer IDs are zero-based, so num_target_layers itself is already out of
  // range.
  json = ValidConfig();
  json["dflash_config"]["target_layer_ids"] = {0, json["num_target_layers"]};
  expect_invalid(std::move(json), "out-of-range");
}

TEST_F(DFlashConfigTest, RejectsWrongJsonFieldTypesWithoutThrowing) {
  auto expect_invalid = [this](nlohmann::json json, const std::string& field) {
    WriteConfig(std::move(json));
    DFlashConfig config;
    Status status;
    EXPECT_NO_THROW(status = ParseDFlashConfig(SpeculativeConfig(), &config));
    EXPECT_FALSE(status.OK());
    EXPECT_NE(status.GetMessage().find(field), std::string::npos) << status.GetMessage();
  };

  auto json = ValidConfig();
  json["dtype"] = 1;
  expect_invalid(std::move(json), "dtype");

  json = ValidConfig();
  json["hidden_act"] = nlohmann::json::array();
  expect_invalid(std::move(json), "hidden_act");

  json = ValidConfig();
  json["rms_norm_eps"] = "small";
  expect_invalid(std::move(json), "rms_norm_eps");

  json = ValidConfig();
  json["rope_parameters"]["rope_theta"] = "fast";
  expect_invalid(std::move(json), "rope_parameters.rope_theta");

  json = ValidConfig();
  json["num_target_layers"] = "forty";
  expect_invalid(std::move(json), "num_target_layers");

  json = ValidConfig();
  json["layer_types"][0] = 1;
  expect_invalid(std::move(json), "layer_types");

  json = W8A8Config();
  json["compression_config"]["quant_method"] = 1;
  expect_invalid(std::move(json), "compression_config");
}

TEST_F(DFlashConfigTest, ConvertsNestedQuantizationJsonTypeErrorToStatus) {
  auto json = W8A8Config();
  json["compression_config"]["format"] = 1;
  WriteConfig(std::move(json));

  DFlashConfig config;
  Status status;
  EXPECT_NO_THROW(status = ParseDFlashConfig(SpeculativeConfig(), &config));
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.GetMessage().find("invalid JSON field"), std::string::npos) << status.GetMessage();
}

TEST_F(DFlashConfigTest, RejectsMalformedOverride) {
  WriteConfig();
  const std::vector<std::pair<std::string, std::string>> invalid_overrides = {
      {"block_size", "-5"},      {"block_size", " -5"},
      {"block_size", "+5"},      {"block_size", "5 "},
      {"block_size", "8tokens"}, {"block_size", "0"},
      {"block_size", ""},        {"block_size", std::to_string(std::numeric_limits<size_t>::max()) + "0"},
      {"candidate_top_k", "-5"},
  };
  for (const auto& [key, value] : invalid_overrides) {
    SCOPED_TRACE(key + "=" + value);
    auto speculative_config = SpeculativeConfig();
    speculative_config[key] = value;
    DFlashConfig config;
    const Status status = ParseDFlashConfig(speculative_config, &config);
    EXPECT_FALSE(status.OK());
    EXPECT_NE(status.GetMessage().find("must be a positive integer"), std::string::npos);
  }
}

TEST_F(DFlashConfigTest, RejectsBlockSizeOutsideDownstreamIntegerRange) {
  WriteConfig();
  auto speculative_config = SpeculativeConfig();
  speculative_config["block_size"] =
      std::to_string(static_cast<uint64_t>(std::numeric_limits<int>::max()) + 1);
  DFlashConfig config;
  const Status status = ParseDFlashConfig(speculative_config, &config);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.GetMessage().find("block_size exceeds supported range"), std::string::npos);
}

TEST_F(DFlashConfigTest, AdaptsToStandaloneBaseModelConfig) {
  WriteConfig();
  DFlashConfig config;
  ASSERT_TRUE(ParseDFlashConfig(SpeculativeConfig(), &config).OK());

  const auto model_config = CreateDFlashBaseModelConfig(config);
  ASSERT_NE(model_config, nullptr);
  EXPECT_EQ(model_config->type, "dflash2");
  EXPECT_EQ(model_config->weight_data_type, TYPE_BF16);
  EXPECT_EQ(model_config->hidden_units, 2048u);
  EXPECT_EQ(model_config->inter_size, 6144u);
  EXPECT_EQ(model_config->head_num, 32u);
  EXPECT_EQ(model_config->num_key_value_heads, 8u);
  EXPECT_EQ(model_config->size_per_head, 128u);
  EXPECT_EQ(model_config->num_layer, 6u);
  EXPECT_EQ(model_config->max_position_embeddings, 262144);
  EXPECT_FLOAT_EQ(model_config->rope_theta, 10000000.0f);
  EXPECT_EQ(model_config->activation_function, "swiglu");
  EXPECT_TRUE(model_config->enable_qk_pre_norm_before_rotary_pos);
  EXPECT_TRUE(model_config->use_qk_norm);
  EXPECT_EQ(model_config->k_scales.size(), 6u);
  EXPECT_EQ(model_config->v_scales.size(), 6u);

  ModelCreationConfig creation_config;
  ASSERT_TRUE(ConfigureDFlashAttentionLayer(config, 0, &creation_config).OK());
  EXPECT_EQ(creation_config.attn_config.idx, 0);
  EXPECT_EQ(creation_config.attn_config.sliding_window, 4096);
  EXPECT_TRUE(creation_config.attn_config.is_causal);
  ASSERT_TRUE(ConfigureDFlashAttentionLayer(config, 5, &creation_config).OK());
  EXPECT_EQ(creation_config.attn_config.idx, 5);
  EXPECT_EQ(creation_config.attn_config.sliding_window, -1);
  EXPECT_FALSE(creation_config.attn_config.is_causal);
  EXPECT_FALSE(ConfigureDFlashAttentionLayer(config, 6, &creation_config).OK());
}

TEST_F(DFlashConfigTest, ValidatesSharedDecoderWorkspaceGeometry) {
  WriteConfig();
  DFlashConfig config;
  ASSERT_TRUE(ParseDFlashConfig(SpeculativeConfig(), &config).OK());

  auto scratch = [](size_t elements) {
    Tensor tensor;
    tensor.dtype = TYPE_BF16;
    tensor.shape = {elements};
    return tensor;
  };
  constexpr size_t kTokens = 3;
  constexpr size_t kTpSize = 2;
  const size_t hidden_elements = kTokens * config.hidden_size;
  const size_t intermediate_elements = kTokens * config.intermediate_size / kTpSize;
  const size_t delta_elements = kTokens * 2 * config.conv_kernel_size * (config.hidden_size / config.conv_group_size);
  DFlashDecoderWorkspace workspace;
  workspace.residual = scratch(hidden_elements);
  workspace.hidden_a = scratch(hidden_elements);
  workspace.hidden_b = scratch(hidden_elements);
  workspace.reduce = scratch(hidden_elements);
  workspace.reduced = scratch(hidden_elements);
  workspace.conv_delta = scratch(delta_elements);
  workspace.mlp_gate_up = scratch(2 * intermediate_elements);
  workspace.mlp_activated = scratch(intermediate_elements);
  EXPECT_TRUE(ValidateDFlashDecoderWorkspace(config, kTpSize, kTokens, workspace).OK());

  workspace.conv_delta.shape = {delta_elements - 1};
  const Status too_small = ValidateDFlashDecoderWorkspace(config, kTpSize, kTokens, workspace);
  EXPECT_FALSE(too_small.OK());
  EXPECT_NE(too_small.GetMessage().find("conv_delta"), std::string::npos);
  EXPECT_FALSE(ValidateDFlashDecoderWorkspace(config, kTpSize, 0, workspace).OK());
}

TEST_F(DFlashConfigTest, DraftCacheViewUsesDraftOffsetsAndPageStride) {
  auto target = std::make_shared<FakeDFlashTargetModelLayout>();
  DFlashModelCacheLayoutView draft(target, 2);
  auto layout = draft.GetBlockCacheLayout("kv-cache");

  EXPECT_EQ(layout->GetBlockCacheSize(), 4096u);
  EXPECT_EQ(layout->GetLayerNumPerBlock(), 2u);
  EXPECT_EQ(layout->GetActiveKvCacheTypes(), (std::vector<std::string>{"attention"}));
  EXPECT_EQ(layout->GetKvCacheBlockStrideInPages(), 16u);
  EXPECT_EQ(layout->GetExternalKvCacheBlockStrideInPages(), 64u);
  EXPECT_EQ(layout->GetKvCacheLayerOffsets(0, "attention").k_offset, 1024u);
  EXPECT_EQ(layout->GetKvCacheLayerOffsets(1, "attention").v_offset, 1792u);
  EXPECT_THROW(layout->GetKvCacheLayerOffsets(0, "indexer"), std::invalid_argument);
  EXPECT_THROW(layout->GetKvCacheLayerOffsets(2, "attention"), std::out_of_range);
}

TEST_F(DFlashConfigTest, DerivesStandaloneDraftRuntimeAndPipeline) {
  WriteConfig();
  DFlashConfig config;
  ASSERT_TRUE(ParseDFlashConfig(SpeculativeConfig(), &config).OK());

  RuntimeConfig target_runtime;
  target_runtime.inter_data_type = TYPE_FP16;
  target_runtime.attn_backend_config.kv_cache_dtype = TYPE_FP8_E5M2;
  target_runtime.attn_backend_config.kv_cache_dtype_str = "fp8_e5m2";
  target_runtime.attn_backend_config.block_size = 123456;
  target_runtime.dflash_config = std::make_shared<DFlashConfig>(config);
  const RuntimeConfig draft_runtime = CreateDFlashRuntimeConfig(target_runtime);
  EXPECT_EQ(draft_runtime.inter_data_type, TYPE_BF16);
  EXPECT_EQ(draft_runtime.attn_backend_config.kv_cache_dtype, TYPE_BF16);
  EXPECT_EQ(draft_runtime.attn_backend_config.kv_cache_dtype_str, "bfloat16");
  EXPECT_EQ(draft_runtime.attn_backend_config.block_size, 123456u);
  EXPECT_EQ(draft_runtime.dflash_config, nullptr);

  PipelineConfig target_pipeline;
  target_pipeline.world_size = 2;
  target_pipeline.node_rank = 1;
  target_pipeline.lower_layer_idx = 20;
  target_pipeline.upper_layer_idx = 39;
  target_pipeline.lower_nextn_layer_idx = 40;
  target_pipeline.upper_nextn_layer_idx = 42;
  const PipelineConfig draft_pipeline = CreateDFlashPipelineConfig(config, target_pipeline);
  EXPECT_EQ(draft_pipeline.world_size, 2u);
  EXPECT_EQ(draft_pipeline.node_rank, 1u);
  EXPECT_EQ(draft_pipeline.lower_layer_idx, 0);
  EXPECT_EQ(draft_pipeline.upper_layer_idx, 5);
  EXPECT_EQ(draft_pipeline.lower_nextn_layer_idx, -1);
  EXPECT_EQ(draft_pipeline.upper_nextn_layer_idx, -1);
}

TEST_F(DFlashConfigTest, ConvertsTargetBlockIdsToDraftPageUnits) {
  using attention_meta_builder_detail::ConvertKvCacheBlockId;
  EXPECT_EQ(ConvertKvCacheBlockId(0, 68, 17), 0);
  EXPECT_EQ(ConvertKvCacheBlockId(68, 68, 17), 17);
  EXPECT_EQ(ConvertKvCacheBlockId(136, 68, 17), 34);
  EXPECT_EQ(ConvertKvCacheBlockId(5, 0, 17), 5);
  EXPECT_THROW(ConvertKvCacheBlockId(69, 68, 17), std::invalid_argument);
}

}  // namespace
}  // namespace ksana_llm
