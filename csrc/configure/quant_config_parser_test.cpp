/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/quant_config_parser.h"
#include <gtest/gtest.h>
#include <vector>
#include "models/deepseek_v3/deepseek_v3_config.h"
#include "models/deepseek_v3/deepseek_v3_config_parser.h"

namespace ksana_llm {

TEST(QuantConfigParser, TestParseAndConvertQuantConfig) {
  // 构建数据
  std::string json_str = R"(
    {
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": null
        }
    })";
  nlohmann::json hf_quant_config = nlohmann::json::parse(json_str);

  // 解析
  nlohmann::json quantization_config = ParseAndConvertQuantConfig(hf_quant_config);

  // 校验
  EXPECT_EQ(quantization_config["quant_method"], "mixed");
  EXPECT_EQ(quantization_config["configs"]["fp8"]["method"], "fp8");
  EXPECT_EQ(quantization_config["configs"]["w4a8"]["method"], "rtn");
  EXPECT_EQ(quantization_config["layer_mapping"]["fp8"]["default_config"], true);
  EXPECT_EQ(quantization_config["layer_mapping"]["w4a8"]["default_config"], false);
}

// ============================================================================
// Tests for compressed-tensors config parsing
// These tests call the REAL production code paths:
//   - EnvModelConfigParser::ParseModelQuantConfig (model_config_parser.cpp L112-142)
//   - DeepSeekV3ConfigParser::ParseQuantConfig (deepseek_v3_config_parser.cpp L164-201)
// ============================================================================

// Helper: build a Kimi-K2.5 style compressed-tensors quantization_config JSON
static nlohmann::json BuildCompressedTensorsConfig(int num_bits = 4, int group_size = 32, bool with_ignore = true) {
  nlohmann::json config;
  config["quantization_config"] = {
      {"quant_method", "compressed-tensors"},
      {"config_groups",
       {{"group_0",
         {{"weights", {{"num_bits", num_bits}, {"group_size", group_size}, {"strategy", "group"}, {"type", "int"}}},
          {"targets", {"Linear"}}}}}}};
  if (with_ignore) {
    config["quantization_config"]["ignore"] = {"lm_head", "re:.*embed_tokens"};
  }
  return config;
}

// ---------------------------------------------------------------------------
// DeepSeekV3ConfigParser tests (deepseek_v3_config_parser.cpp compressed-tensors path)
// ---------------------------------------------------------------------------

// Test: basic compressed-tensors parsing via DeepSeekV3ConfigParser::ParseQuantConfig
TEST(QuantConfigParser, DeepSeekV3Path_CompressedTensorsBasic) {
  nlohmann::json config_json = BuildCompressedTensorsConfig(4, 32, /*with_ignore=*/false);

  DeepSeekV3ConfigParser parser;
  auto ds_config = std::make_shared<DeepSeekV3Config>();
  ds_config->moe = &ds_config->moe_config;
  ds_config->model_dir = "/tmp/nonexistent_model_dir";
  std::string yaml_quant = "auto";
  std::string yaml_gptq = "cutlass";

  Status status = parser.ParseQuantConfig(config_json, ds_config, yaml_quant, yaml_gptq);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_NE(ds_config->quant, nullptr);
  EXPECT_TRUE(ds_config->is_compressed_tensors);
  EXPECT_EQ(ds_config->quant_config.method, QUANT_GPTQ);
  EXPECT_EQ(ds_config->quant_config.bits, 4u);
  EXPECT_EQ(ds_config->quant_config.group_size, 32u);
  EXPECT_TRUE(ds_config->quant_config.is_compressed_tensors);
}

// Test: compressed-tensors with ignore list via DeepSeekV3 path
TEST(QuantConfigParser, DeepSeekV3Path_CompressedTensorsWithIgnoreList) {
  nlohmann::json config_json = BuildCompressedTensorsConfig(4, 32, /*with_ignore=*/true);

  DeepSeekV3ConfigParser parser;
  auto ds_config = std::make_shared<DeepSeekV3Config>();
  ds_config->moe = &ds_config->moe_config;
  ds_config->model_dir = "/tmp/nonexistent_model_dir";
  std::string yaml_quant = "auto";
  std::string yaml_gptq = "cutlass";

  Status status = parser.ParseQuantConfig(config_json, ds_config, yaml_quant, yaml_gptq);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_TRUE(ds_config->is_compressed_tensors);
  EXPECT_TRUE(ds_config->quant_config.enable_moe_int4);
  EXPECT_TRUE(ds_config->quant_config.is_compressed_tensors);
  EXPECT_EQ(ds_config->quant_config.method, QUANT_NONE);
  EXPECT_EQ(ds_config->quant_config.bits, 4u);
  EXPECT_EQ(ds_config->quant_config.group_size, 32u);

  ASSERT_EQ(ds_config->sub_quant_configs.size(), 1u);
  EXPECT_EQ(ds_config->sub_quant_configs[0].method, QUANT_GPTQ);
  EXPECT_TRUE(ds_config->sub_quant_configs[0].is_compressed_tensors);
  EXPECT_EQ(ds_config->sub_quant_configs[0].pattern_layers[0], ".mlp.experts.");
}

// Test: empty config_groups throws in DeepSeekV3 path
TEST(QuantConfigParser, DeepSeekV3Path_CompressedTensorsEmptyConfigGroupsThrows) {
  nlohmann::json config_json;
  config_json["quantization_config"] = {{"quant_method", "compressed-tensors"},
                                        {"config_groups", nlohmann::json::object()}};

  DeepSeekV3ConfigParser parser;
  auto ds_config = std::make_shared<DeepSeekV3Config>();
  ds_config->moe = &ds_config->moe_config;
  ds_config->model_dir = "/tmp/nonexistent_model_dir";
  std::string yaml_quant = "auto";
  std::string yaml_gptq = "cutlass";

  EXPECT_ANY_THROW(parser.ParseQuantConfig(config_json, ds_config, yaml_quant, yaml_gptq));
}

// Test: standard GPTQ still works (regression check)
TEST(QuantConfigParser, DeepSeekV3Path_GptqStillWorks) {
  nlohmann::json config_json;
  config_json["quantization_config"] = {
      {"quant_method", "gptq"}, {"bits", 4}, {"group_size", 128}, {"desc_act", false}};

  DeepSeekV3ConfigParser parser;
  auto ds_config = std::make_shared<DeepSeekV3Config>();
  ds_config->moe = &ds_config->moe_config;
  ds_config->model_dir = "/tmp/nonexistent_model_dir";
  std::string yaml_quant = "auto";
  std::string yaml_gptq = "cutlass";

  Status status = parser.ParseQuantConfig(config_json, ds_config, yaml_quant, yaml_gptq);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_FALSE(ds_config->is_compressed_tensors);
  EXPECT_EQ(ds_config->quant_config.method, QUANT_GPTQ);
  EXPECT_EQ(ds_config->quant_config.bits, 4u);
  EXPECT_EQ(ds_config->quant_config.group_size, 128u);
  EXPECT_FALSE(ds_config->quant_config.is_compressed_tensors);
}

// ============================================================================
// Tests for ParseFP8QuantConfig (quant_config_parser.cpp)
// ============================================================================

// Per-tensor static FP8 (e.g. Qwen3 dense FP8 with activation_scheme=static)
TEST(QuantConfigParser, ParseFP8_PerTensorStatic) {
  nlohmann::json config_json = {{"quant_method", "fp8"}, {"activation_scheme", "static"}};

  QuantConfig quant_config;
  ParseFP8QuantConfig(config_json, /*is_moe=*/false, quant_config);

  EXPECT_EQ(quant_config.method, QUANT_FP8_E4M3);
  EXPECT_TRUE(quant_config.is_checkpoint_fp8_serialized);
  EXPECT_TRUE(quant_config.is_activation_scheme_static);
  EXPECT_FALSE(quant_config.is_fp8_blockwise);
}

// Blockwise FP8 (e.g. Qwen3-32B-FP8): weight_block_size present, dynamic activation
TEST(QuantConfigParser, ParseFP8_Blockwise) {
  nlohmann::json config_json = {
      {"quant_method", "fp8"}, {"activation_scheme", "dynamic"}, {"weight_block_size", {128, 128}}};

  QuantConfig quant_config;
  ParseFP8QuantConfig(config_json, /*is_moe=*/false, quant_config);

  EXPECT_EQ(quant_config.method, QUANT_BLOCK_FP8_E4M3);
  EXPECT_TRUE(quant_config.is_fp8_blockwise);
  EXPECT_FALSE(quant_config.is_activation_scheme_static);
  ASSERT_EQ(quant_config.weight_block_size.size(), 2u);
  EXPECT_EQ(quant_config.weight_block_size[0], 128u);
  EXPECT_EQ(quant_config.weight_block_size[1], 128u);
}

// activation_scheme may be omitted by non-standard checkpoints: must not throw, treated as dynamic.
TEST(QuantConfigParser, ParseFP8_MissingActivationScheme) {
  nlohmann::json config_json = {{"quant_method", "fp8"}, {"weight_block_size", {128, 128}}};

  QuantConfig quant_config;
  ASSERT_NO_THROW(ParseFP8QuantConfig(config_json, /*is_moe=*/false, quant_config));

  EXPECT_EQ(quant_config.method, QUANT_BLOCK_FP8_E4M3);
  EXPECT_FALSE(quant_config.is_activation_scheme_static);
}

// The no-quantization_config auto-detection must not treat a block-wise FP8 checkpoint as W4A8_KLX:
// "weight_scale_inv" contains ".weight_scale" as a substring, so a plain substring match misfires.
TEST(QuantConfigParser, W4A8KlxAutoDetectRejectsFp8WeightScaleInv) {
  EXPECT_TRUE(IsW4A8KlxWeightScaleKey("model.layers.0.self_attn.q_proj.weight_scale"));
  EXPECT_TRUE(IsW4A8KlxWeightScaleKey("layers.1.mlp.shared_experts.w1.weight_scale"));
  // Block-wise FP8 scales: must not trigger W4A8_KLX.
  EXPECT_FALSE(IsW4A8KlxWeightScaleKey("model.layers.0.self_attn.q_proj.weight_scale_inv"));
  EXPECT_FALSE(IsW4A8KlxWeightScaleKey("layers.1.ffn.experts.0.w1.weight_scale_inv"));
  // Norm scales and unrelated names.
  EXPECT_FALSE(IsW4A8KlxWeightScaleKey("model.layers.0.attn_norm.weight"));
  EXPECT_FALSE(IsW4A8KlxWeightScaleKey("model.layers.0.self_attn.q_proj.weight"));
}

// The explicit "w4a8_int4" checkpoint format maps to QUANT_W4A8_KLX. It must not set is_fp8_blockwise: the V4 loader
// gates the W4A8_KLX path on the method instead, and FP8-only consumers rely on that flag staying false.
TEST(QuantConfigParser, W4A8KlxParseSetsMethodWithoutFp8Blockwise) {
  QuantConfig quant_config;
  ParseW4A8KlxQuantConfig(quant_config);
  EXPECT_EQ(quant_config.method, QUANT_W4A8_KLX);
  EXPECT_FALSE(quant_config.is_fp8_blockwise);
  EXPECT_TRUE(quant_config.weight_block_size.empty());
}

TEST(QuantConfigParser, W8A8FormatPreservesIgnoreAndValidatesScaleContract) {
  nlohmann::json config = {
      {"format", "int-quantized"},
      {"ignore", {"lm_head"}},
      {"config_groups",
       {{"group_0",
         {{"weights",
           {{"num_bits", 8}, {"type", "int"}, {"strategy", "channel"}, {"dynamic", false}, {"symmetric", true}}},
          {"input_activations",
           {{"num_bits", 8}, {"type", "int"}, {"strategy", "token"}, {"dynamic", true}, {"symmetric", true}}}}}}}};
  QuantConfig quant;
  ParseW8A8DcuQuantConfig(config, quant);
  EXPECT_EQ(quant.method, QUANT_W8A8_DCU);
  EXPECT_EQ(quant.bits, 8u);
  EXPECT_EQ(quant.group_size, 0u);
  EXPECT_EQ(quant.ignored_layers, std::vector<std::string>{"lm_head"});

  // Preserve the generic entry's existing interpretation, not support for this W8A8 checkpoint.
  QuantConfig generic_quant;
  std::vector<QuantConfig> generic_sub_configs;
  ParseCompressedTensorsQuantConfig(config, true, generic_quant, generic_sub_configs);
  EXPECT_EQ(generic_quant.method, QUANT_NONE);
  EXPECT_TRUE(generic_quant.enable_moe_int4);
  ASSERT_EQ(generic_sub_configs.size(), 1u);
  EXPECT_EQ(generic_sub_configs[0].method, QUANT_GPTQ);
  EXPECT_EQ(generic_sub_configs[0].bits, 8u);
  EXPECT_EQ(generic_sub_configs[0].group_size, 32u);

  auto unsupported_format = config;
  unsupported_format["format"] = "pack-quantized";
  EXPECT_THROW(ParseW8A8DcuQuantConfig(unsupported_format, quant), std::runtime_error);
  auto unsupported_bits = config;
  unsupported_bits["config_groups"]["group_0"]["weights"]["num_bits"] = 4;
  EXPECT_THROW(ParseW8A8DcuQuantConfig(unsupported_bits, quant), std::runtime_error);

  // Omitted fields use the compressed-tensors defaults: static and symmetric.
  auto implicit_defaults = config;
  auto& group = implicit_defaults["config_groups"]["group_0"];
  group["weights"].erase("dynamic");
  group["weights"].erase("symmetric");
  group["input_activations"].erase("symmetric");
  QuantConfig implicit_quant;
  ParseW8A8DcuQuantConfig(implicit_defaults, implicit_quant);
  EXPECT_EQ(implicit_quant.method, quant.method);
  EXPECT_EQ(implicit_quant.bits, quant.bits);
  EXPECT_EQ(implicit_quant.group_size, quant.group_size);
  EXPECT_EQ(implicit_quant.ignored_layers, quant.ignored_layers);

  for (const char* field : {"weights", "input_activations"}) {
    auto invalid = config;
    invalid["config_groups"]["group_0"][field]["symmetric"] = false;
    EXPECT_THROW(ParseW8A8DcuQuantConfig(invalid, quant), std::runtime_error);
    invalid = config;
    invalid["config_groups"]["group_0"][field]["dynamic"] = std::string(field) == "weights";
    EXPECT_THROW(ParseW8A8DcuQuantConfig(invalid, quant), std::runtime_error);
  }
  // Per-token activation quantization still requires dynamic=true explicitly.
  group["input_activations"].erase("dynamic");
  EXPECT_THROW(ParseW8A8DcuQuantConfig(implicit_defaults, quant), std::runtime_error);
}

TEST(QuantConfigParser, CompressedTensorsRetainsInt4Defaults) {
  const nlohmann::json config = {{"config_groups", {{"group_0", {{"weights", nlohmann::json::object()}}}}}};
  QuantConfig quant;
  std::vector<QuantConfig> sub_configs;
  ParseCompressedTensorsQuantConfig(config, false, quant, sub_configs);
  EXPECT_EQ(quant.method, QUANT_GPTQ);
  EXPECT_EQ(quant.bits, 4u);
  EXPECT_EQ(quant.group_size, 32u);
  EXPECT_TRUE(sub_configs.empty());
}

}  // namespace ksana_llm
