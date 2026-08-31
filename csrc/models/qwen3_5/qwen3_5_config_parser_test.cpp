/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "configure/model_config.h"
#include "model_loader/config_parser/model_config_parser_factory.h"
#include "model_loader/config_parser/pytorch_config_parser.h"
#include "models/base/model_arch.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "models/qwen3_5/qwen3_5_config_parser.h"
#include "models/qwen3_5_moe/qwen3_5_moe_config_parser.h"
#include "nlohmann/json.hpp"
#include "utils/ret_code.h"

using namespace ksana_llm;

namespace ksana_llm {

// Qwen3_5ConfigParser 单测：直接喂已展平的顶层 JSON 字面量，纯 CPU 逻辑。
class Qwen3_5ConfigParserTest : public testing::Test {
 protected:
  void SetUp() override { parser_ = std::make_unique<Qwen3_5ConfigParser>(); }

  void TearDown() override { parser_.reset(); }

  // Build a realistic Qwen3.5/3.6 text config (fields the parser reads).
  nlohmann::json CreateBaseConfig() {
    return {{"num_attention_heads", 24},
            {"num_key_value_heads", 4},
            {"intermediate_size", 17408},
            {"vocab_size", 248320},
            {"num_hidden_layers", 8},
            {"hidden_size", 5120},
            {"rms_norm_eps", 1e-6},
            {"bos_token_id", 100},
            {"eos_token_id", 101},
            {"head_dim", 256},
            {"tie_word_embeddings", false},
            {"attn_output_gate", true},
            {"output_gate_type", "swish"},
            {"linear_num_key_heads", 16},
            {"linear_num_value_heads", 48},
            {"linear_key_head_dim", 128},
            {"linear_value_head_dim", 128},
            {"linear_conv_kernel_dim", 4},
            {"mamba_ssm_dtype", "float32"},
            {"full_attention_interval", 4},
            {"rope_parameters",
             {{"rope_theta", 10000000.0}, {"partial_rotary_factor", 0.25}, {"mrope_interleaved", true},
              {"mrope_section", {11, 11, 10}}}}};
  }

  // Parse and downcast to Qwen3_5Config; asserts the parse succeeded.
  std::shared_ptr<Qwen3_5Config> ParseConfig(const nlohmann::json &config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK()) << status.GetMessage();
    return std::dynamic_pointer_cast<Qwen3_5Config>(model_config);
  }

  std::unique_ptr<Qwen3_5ConfigParser> parser_;
};

// Basic field parsing from an explicit config.
TEST_F(Qwen3_5ConfigParserTest, ParseModelConfigBasic) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  EXPECT_EQ(cfg->head_num, 24u);
  EXPECT_EQ(cfg->num_key_value_heads, 4u);
  EXPECT_EQ(cfg->inter_size, 17408u);
  EXPECT_EQ(cfg->vocab_size, 248320u);
  EXPECT_EQ(cfg->num_layer, 8u);
  EXPECT_EQ(cfg->hidden_units, 5120u);
  EXPECT_FLOAT_EQ(cfg->layernorm_eps, 1e-6f);
  EXPECT_EQ(cfg->start_id, 100u);
  EXPECT_EQ(cfg->end_id, 101u);
  // pad_token_id defaults to eos_token_id when absent.
  EXPECT_EQ(cfg->pad_id, 101u);
  EXPECT_EQ(cfg->size_per_head, 256u);
  EXPECT_FALSE(cfg->tie_word_embeddings);
  EXPECT_FALSE(cfg->is_visual);  // no vision_config

  // rotary_embedding = round(head_dim * partial_rotary_factor) = round(256 * 0.25) = 64.
  EXPECT_EQ(cfg->rotary_embedding, 64u);
  EXPECT_FLOAT_EQ(cfg->rope_theta, 10000000.0f);
  EXPECT_FLOAT_EQ(cfg->partial_rotary_factor, 0.25f);
  EXPECT_TRUE(cfg->mrope_interleaved);
  ASSERT_EQ(cfg->mrope_section.size(), 3u);
  EXPECT_EQ(cfg->mrope_section[0], 11);
  EXPECT_EQ(cfg->mrope_section[1], 11);
  EXPECT_EQ(cfg->mrope_section[2], 10);

  // DeltaNet linear-attention fields.
  EXPECT_EQ(cfg->linear_num_key_heads, 16u);
  EXPECT_EQ(cfg->linear_num_value_heads, 48u);
  EXPECT_EQ(cfg->linear_key_head_dim, 128u);
  EXPECT_EQ(cfg->linear_value_head_dim, 128u);
  EXPECT_EQ(cfg->linear_conv_kernel_dim, 4u);
  EXPECT_EQ(cfg->mamba_ssm_dtype, "float32");

  // Full-attention output gate.
  EXPECT_TRUE(cfg->attn_output_gate);
  EXPECT_EQ(cfg->output_gate_type, "swish");
}

// Minimal config falls back to documented defaults.
TEST_F(Qwen3_5ConfigParserTest, ParseModelConfigDefaults) {
  nlohmann::json minimal = {{"num_hidden_layers", 4}};
  auto cfg = ParseConfig(minimal);
  ASSERT_NE(cfg, nullptr);

  EXPECT_EQ(cfg->head_num, 24u);
  EXPECT_EQ(cfg->num_key_value_heads, 4u);
  EXPECT_EQ(cfg->inter_size, 17408u);
  EXPECT_EQ(cfg->vocab_size, 248320u);
  EXPECT_EQ(cfg->hidden_units, 5120u);
  EXPECT_EQ(cfg->size_per_head, 256u);
  EXPECT_EQ(cfg->max_position_embeddings, 262144);
  // No rope_parameters => rope_theta falls back to inline default.
  EXPECT_FLOAT_EQ(cfg->rope_theta, 10000000.0f);
  EXPECT_FLOAT_EQ(cfg->partial_rotary_factor, 0.25f);
  // DeltaNet defaults.
  EXPECT_EQ(cfg->linear_num_key_heads, 16u);
  EXPECT_EQ(cfg->linear_num_value_heads, 48u);
  EXPECT_EQ(cfg->mamba_ssm_dtype, "float32");
  EXPECT_EQ(cfg->num_nextn_predict_layers, 0u);
}

// safe_int: explicit null values must fall back rather than propagate null.
TEST_F(Qwen3_5ConfigParserTest, SafeIntHandlesExplicitNull) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["bos_token_id"] = nullptr;
  cfg_json["eos_token_id"] = nullptr;
  cfg_json["max_position_embeddings"] = nullptr;
  cfg_json["head_dim"] = nullptr;

  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->start_id, 0u);                    // bos fallback
  EXPECT_EQ(cfg->end_id, 0u);                      // eos fallback
  EXPECT_EQ(cfg->pad_id, 0u);                      // pad defaults to (fallback) eos
  EXPECT_EQ(cfg->max_position_embeddings, 262144);  // mpe fallback
  EXPECT_EQ(cfg->size_per_head, 256u);              // head_dim fallback
}

// pad_token_id present overrides the eos-derived default.
TEST_F(Qwen3_5ConfigParserTest, PadTokenIdExplicit) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["pad_token_id"] = 42;
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->pad_id, 42u);
}

// tie_word_embeddings present (true) => flag set and param marked existing.
TEST_F(Qwen3_5ConfigParserTest, TieWordEmbeddingsPresentTrue) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["tie_word_embeddings"] = true;
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->tie_word_embeddings);
  EXPECT_TRUE(cfg->exist_tie_embeddings_param);
}

// tie_word_embeddings absent => param marked non-existing, flag false.
TEST_F(Qwen3_5ConfigParserTest, TieWordEmbeddingsAbsent) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json.erase("tie_word_embeddings");
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FALSE(cfg->exist_tie_embeddings_param);
  EXPECT_FALSE(cfg->tie_word_embeddings);
}

// Older configs may inline rope_theta instead of nesting it under rope_parameters.
TEST_F(Qwen3_5ConfigParserTest, RopeThetaInlineFallback) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json.erase("rope_parameters");
  cfg_json["rope_theta"] = 500000.0;
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FLOAT_EQ(cfg->rope_theta, 500000.0f);
  // partial_rotary_factor may still be read from top level (default here).
  EXPECT_FLOAT_EQ(cfg->partial_rotary_factor, 0.25f);
  // mrope_section stays empty when rope_parameters is absent.
  EXPECT_TRUE(cfg->mrope_section.empty());
}

// top-level partial_rotary_factor is honored when rope_parameters is absent.
TEST_F(Qwen3_5ConfigParserTest, PartialRotaryFactorTopLevel) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json.erase("rope_parameters");
  cfg_json["partial_rotary_factor"] = 0.5;
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FLOAT_EQ(cfg->partial_rotary_factor, 0.5f);
  // rotary_embedding = round(256 * 0.5) = 128.
  EXPECT_EQ(cfg->rotary_embedding, 128u);
}

// 混合层调度表由 PrepareQwen3_5Attributes 归一化进 ModelConfig::gdn（对齐 K3 集合式，
// 只存 full-attention 层索引；Qwen3_5ConfigParser 不再重复解析）。
TEST_F(Qwen3_5ConfigParserTest, LayerTableExplicitArray) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["num_hidden_layers"] = 4;
  cfg_json["layer_types"] = {"linear_attention", "linear_attention", "full_attention", "linear_attention"};
  ModelConfig model_config;
  PrepareQwen3_5Attributes(cfg_json, model_config);
  EXPECT_TRUE(model_config.gdn.IsFullAttentionLayer(2));
  EXPECT_FALSE(model_config.gdn.IsFullAttentionLayer(0));
  EXPECT_FALSE(model_config.gdn.IsFullAttentionLayer(3));
  EXPECT_EQ(model_config.gdn.full_attention_layers.size(), 1u);
  // 存在 GDN linear 层 → use_linear_attn 置位。
  EXPECT_TRUE(model_config.use_linear_attn);
}

// Missing layer_types falls back to the interval pattern: every Nth layer is full.
TEST_F(Qwen3_5ConfigParserTest, LayerTableIntervalFallback) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["num_hidden_layers"] = 8;
  cfg_json["full_attention_interval"] = 4;
  cfg_json.erase("layer_types");
  ModelConfig model_config;
  PrepareQwen3_5Attributes(cfg_json, model_config);
  // (i+1) % 4 == 0 => layers 3 and 7 (0-based) are full attention.
  EXPECT_TRUE(model_config.gdn.IsFullAttentionLayer(3));
  EXPECT_TRUE(model_config.gdn.IsFullAttentionLayer(7));
  EXPECT_EQ(model_config.gdn.full_attention_layers.size(), 2u);
  for (uint32_t i = 0; i < 8; ++i) {
    if (i != 3 && i != 7) {
      EXPECT_FALSE(model_config.gdn.IsFullAttentionLayer(i)) << "layer " << i;
    }
  }
}

// Interval of 1 makes every layer full attention (interval clamped to >=1).
TEST_F(Qwen3_5ConfigParserTest, LayerTableIntervalOne) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["num_hidden_layers"] = 3;
  cfg_json["full_attention_interval"] = 1;
  cfg_json.erase("layer_types");
  ModelConfig model_config;
  PrepareQwen3_5Attributes(cfg_json, model_config);
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_TRUE(model_config.gdn.IsFullAttentionLayer(i));
  }
  // 全 full → 无 linear 层，use_linear_attn 不置位（对齐 K3 动态判定）。
  EXPECT_FALSE(model_config.use_linear_attn);
}

TEST_F(Qwen3_5ConfigParserTest, ParseBlockFp8QuantConfig) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["quantization_config"] = {
      {"quant_method", "fp8"}, {"activation_scheme", "dynamic"}, {"weight_block_size", {128, 128}}};

  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->is_quant);
  EXPECT_EQ(cfg->quant_config.method, QUANT_BLOCK_FP8_E4M3);
  EXPECT_TRUE(cfg->quant_config.is_checkpoint_fp8_serialized);
  EXPECT_TRUE(cfg->quant_config.is_fp8_blockwise);
  EXPECT_FALSE(cfg->quant_config.is_activation_scheme_static);
  EXPECT_EQ(cfg->quant_config.weight_block_size, (std::vector<size_t>{128, 128}));
}

TEST_F(Qwen3_5ConfigParserTest, UnsupportedQuantConfigFails) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["quantization_config"] = {{"quant_method", "modelopt"}, {"quant_algo", "W4A8_AWQ"}};

  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 1;
  std::shared_ptr<BaseModelConfig> model_config;
  Status status = parser_->ParseModelConfig(cfg_json, parallel_basic_config, "", model_config);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_MODEL_LOAD_FAILED);
}

TEST_F(Qwen3_5ConfigParserTest, QuantConfigMissingQuantMethodFails) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["quantization_config"] = {{"activation_scheme", "dynamic"}};

  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 1;
  std::shared_ptr<BaseModelConfig> model_config;
  Status status = parser_->ParseModelConfig(cfg_json, parallel_basic_config, "", model_config);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);
}

TEST_F(Qwen3_5ConfigParserTest, IsVisualFromVisionConfig) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["vision_config"] = {{"depth", 16}};
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->is_visual);
}

// HF 键名 mtp_num_hidden_layers is parsed into num_nextn_predict_layers when present.
TEST_F(Qwen3_5ConfigParserTest, MtpNumHiddenLayers) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["mtp_num_hidden_layers"] = 2;
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->num_nextn_predict_layers, 2u);
}

// Wiring: model_arch <-> model_type mapping, config-parser factory resolution,
// and PytorchConfigParser text_config flattening for the Qwen3.5 wrapper.
// Pure CPU logic (env + GlobalContext only); no CUDA, no device tensors.
class Qwen3_5WiringTest : public testing::Test {};

// model_type <-> architecture mapping for the two new Qwen3.5 archs.
TEST_F(Qwen3_5WiringTest, ModelArchMapping) {
  ModelArchitecture arch;
  ASSERT_TRUE(GetModelArchitectureFromString("qwen3_5", arch).OK());
  EXPECT_EQ(arch, ModelArchitecture::ARCH_QWEN3_5);
  ASSERT_TRUE(GetModelArchitectureFromString("qwen3_5_moe", arch).OK());
  EXPECT_EQ(arch, ModelArchitecture::ARCH_QWEN3_5_MOE);

  std::string model_type;
  ASSERT_TRUE(GetModelTypeFromArchitecture(ModelArchitecture::ARCH_QWEN3_5, model_type).OK());
  EXPECT_EQ(model_type, "qwen3_5");
  ASSERT_TRUE(GetModelTypeFromArchitecture(ModelArchitecture::ARCH_QWEN3_5_MOE, model_type).OK());
  EXPECT_EQ(model_type, "qwen3_5_moe");
}

// Config-parser factory resolves both archs to their concrete parsers.
TEST_F(Qwen3_5WiringTest, ConfigParserFactory) {
  std::shared_ptr<BaseModelConfigParser> parser;
  ASSERT_TRUE(ModelConfigParserFactory::CreateModelConfigParser(ModelArchitecture::ARCH_QWEN3_5, parser).OK());
  EXPECT_NE(std::dynamic_pointer_cast<Qwen3_5ConfigParser>(parser), nullptr);

  ASSERT_TRUE(ModelConfigParserFactory::CreateModelConfigParser(ModelArchitecture::ARCH_QWEN3_5_MOE, parser).OK());
  EXPECT_NE(std::dynamic_pointer_cast<Qwen3_5MoeConfigParser>(parser), nullptr);
}

// GetJsonConfig flattens the multimodal text_config for qwen3_5 wrappers.
TEST_F(Qwen3_5WiringTest, GetJsonConfigFlattensTextConfig) {
  const std::string dir = "/tmp/qwen3_5_config_parser_test";
  std::filesystem::create_directories(dir);
  nlohmann::json wrapper = {{"model_type", "qwen3_5"},
                            {"architectures", {"Qwen3_5ForConditionalGeneration"}},
                            {"vision_config", {{"depth", 16}}},
                            {"text_config",
                             {{"model_type", "qwen3_5"},
                              {"num_hidden_layers", 4},
                              {"hidden_size", 5120},
                              {"tie_word_embeddings", true}}}};
  {
    std::ofstream out(dir + "/config.json");
    out << wrapper.dump();
  }

  nlohmann::json config_json;
  ModelArchitecture model_arch;
  PytorchConfigParser parser;
  ASSERT_TRUE(parser.GetJsonConfig(dir, config_json, model_arch).OK());
  EXPECT_EQ(model_arch, ModelArchitecture::ARCH_QWEN3_5);
  EXPECT_EQ(config_json["num_hidden_layers"].get<int>(), 4);
  EXPECT_EQ(config_json["hidden_size"].get<int>(), 5120);
  EXPECT_TRUE(config_json.contains("tie_word_embeddings"));
  EXPECT_TRUE(config_json.contains("vision_config"));  // refilled alongside quantization_config

  // std::filesystem::remove_all binds to a broken symbol inside libtorch.so
  // under the torch LD_LIBRARY_PATH; clean up via the C library instead.
  std::remove((dir + "/config.json").c_str());
  std::remove(dir.c_str());
}

}  // namespace ksana_llm
