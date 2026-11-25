/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "model_loader/config_parser/model_config_parser.h"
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

// Qwen35ConfigParser 单测：直接喂已展平的顶层 JSON 字面量，纯 CPU 逻辑。
class Qwen35ConfigParserTest : public testing::Test {
 protected:
  void SetUp() override { parser_ = std::make_unique<Qwen35ConfigParser>(); }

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
            {"full_attention_interval", 4},
            {"rope_parameters",
             {{"rope_theta", 10000000.0},
              {"partial_rotary_factor", 0.25},
              {"mrope_interleaved", true},
              {"mrope_section", {11, 11, 10}}}}};
  }

  // Parse and downcast to Qwen35Config; asserts the parse succeeded.
  std::shared_ptr<Qwen35Config> ParseConfig(const nlohmann::json &config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK()) << status.GetMessage();
    return std::dynamic_pointer_cast<Qwen35Config>(model_config);
  }

  std::unique_ptr<Qwen35ConfigParser> parser_;
};

// Basic field parsing from an explicit config.
TEST_F(Qwen35ConfigParserTest, ParseModelConfigBasic) {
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

  // Full-attention output gate.
  EXPECT_TRUE(cfg->attn_output_gate);
  EXPECT_EQ(cfg->output_gate_type, "swish");
}

// Minimal config falls back to documented defaults.
TEST_F(Qwen35ConfigParserTest, ParseModelConfigDefaults) {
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
  EXPECT_EQ(cfg->num_nextn_predict_layers, 0u);
}

// safe_int: explicit null values must fall back rather than propagate null.
TEST_F(Qwen35ConfigParserTest, SafeIntHandlesExplicitNull) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["bos_token_id"] = nullptr;
  cfg_json["eos_token_id"] = nullptr;
  cfg_json["max_position_embeddings"] = nullptr;
  cfg_json["head_dim"] = nullptr;

  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->start_id, 0u);                     // bos fallback
  EXPECT_EQ(cfg->end_id, 0u);                       // eos fallback
  EXPECT_EQ(cfg->pad_id, 0u);                       // pad defaults to (fallback) eos
  EXPECT_EQ(cfg->max_position_embeddings, 262144);  // mpe fallback
  EXPECT_EQ(cfg->size_per_head, 256u);              // head_dim fallback
}

// pad_token_id present overrides the eos-derived default.
TEST_F(Qwen35ConfigParserTest, PadTokenIdExplicit) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["pad_token_id"] = 42;
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->pad_id, 42u);
}

// tie_word_embeddings present (true) => flag set and param marked existing.
TEST_F(Qwen35ConfigParserTest, TieWordEmbeddingsPresentTrue) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["tie_word_embeddings"] = true;
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->tie_word_embeddings);
  EXPECT_TRUE(cfg->exist_tie_embeddings_param);
}

// tie_word_embeddings absent => param marked non-existing, flag false.
TEST_F(Qwen35ConfigParserTest, TieWordEmbeddingsAbsent) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json.erase("tie_word_embeddings");
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FALSE(cfg->exist_tie_embeddings_param);
  EXPECT_FALSE(cfg->tie_word_embeddings);
}

// Older configs may inline rope_theta instead of nesting it under rope_parameters.
TEST_F(Qwen35ConfigParserTest, RopeThetaInlineFallback) {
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
TEST_F(Qwen35ConfigParserTest, PartialRotaryFactorTopLevel) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json.erase("rope_parameters");
  cfg_json["partial_rotary_factor"] = 0.5;
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FLOAT_EQ(cfg->partial_rotary_factor, 0.5f);
  // rotary_embedding = round(256 * 0.5) = 128.
  EXPECT_EQ(cfg->rotary_embedding, 128u);
}

// The hybrid layer table is normalized into BaseModelConfig::gdn (K3-style set:
// only full-attention layer indices are stored; the parser does not re-parse it).
TEST_F(Qwen35ConfigParserTest, LayerTableExplicitArray) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["num_hidden_layers"] = 4;
  cfg_json["layer_types"] = {"linear_attention", "linear_attention", "full_attention", "linear_attention"};

  auto cfg = ParseConfig(cfg_json);
  EXPECT_TRUE(cfg->gdn->IsFullAttentionLayer(2));
  EXPECT_FALSE(cfg->gdn->IsFullAttentionLayer(0));
  EXPECT_FALSE(cfg->gdn->IsFullAttentionLayer(3));
  EXPECT_EQ(cfg->gdn->full_attention_layers.size(), 1u);
  // 存在 GDN linear 层 → use_linear_attn 置位。
  EXPECT_TRUE(cfg->use_linear_attn);
}

// Missing layer_types falls back to the interval pattern: every Nth layer is full.
TEST_F(Qwen35ConfigParserTest, LayerTableIntervalFallback) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["num_hidden_layers"] = 8;
  cfg_json["full_attention_interval"] = 4;
  cfg_json.erase("layer_types");

  auto cfg = ParseConfig(cfg_json);
  // (i+1) % 4 == 0 => layers 3 and 7 (0-based) are full attention.
  EXPECT_TRUE(cfg->gdn->IsFullAttentionLayer(3));
  EXPECT_TRUE(cfg->gdn->IsFullAttentionLayer(7));
  EXPECT_EQ(cfg->gdn->full_attention_layers.size(), 2u);
  for (uint32_t i = 0; i < 8; ++i) {
    if (i != 3 && i != 7) {
      EXPECT_FALSE(cfg->gdn->IsFullAttentionLayer(i)) << "layer " << i;
    }
  }
}

// Interval of 1 makes every layer full attention (interval clamped to >=1).
TEST_F(Qwen35ConfigParserTest, LayerTableIntervalOne) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["num_hidden_layers"] = 3;
  cfg_json["full_attention_interval"] = 1;
  cfg_json.erase("layer_types");

  auto cfg = ParseConfig(cfg_json);
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_TRUE(cfg->gdn->IsFullAttentionLayer(i));
  }
  // 全 full → 无 linear 层，use_linear_attn 不置位（对齐 K3 动态判定）。
  EXPECT_FALSE(cfg->use_linear_attn);
}

TEST_F(Qwen35ConfigParserTest, ParseBlockFp8QuantConfig) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["quantization_config"] = {
      {"quant_method", "fp8"}, {"activation_scheme", "dynamic"}, {"weight_block_size", {128, 128}}};

  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_NE(cfg->quant, nullptr);
  EXPECT_EQ(cfg->quant_config.method, QUANT_BLOCK_FP8_E4M3);
  EXPECT_TRUE(cfg->quant_config.is_checkpoint_fp8_serialized);
  EXPECT_TRUE(cfg->quant_config.is_fp8_blockwise);
  EXPECT_FALSE(cfg->quant_config.is_activation_scheme_static);
  EXPECT_EQ(cfg->quant_config.weight_block_size, (std::vector<size_t>{128, 128}));
}

TEST_F(Qwen35ConfigParserTest, UnsupportedQuantConfigFails) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["quantization_config"] = {{"quant_method", "modelopt"}, {"quant_algo", "W4A8_AWQ"}};

  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 1;
  std::shared_ptr<BaseModelConfig> model_config;
  Status status = parser_->ParseModelConfig(cfg_json, parallel_basic_config, "", model_config);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_MODEL_LOAD_FAILED);
}

TEST_F(Qwen35ConfigParserTest, QuantConfigMissingQuantMethodFails) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["quantization_config"] = {{"activation_scheme", "dynamic"}};

  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 1;
  std::shared_ptr<BaseModelConfig> model_config;
  Status status = parser_->ParseModelConfig(cfg_json, parallel_basic_config, "", model_config);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);
}

TEST_F(Qwen35ConfigParserTest, IsVisualFromVisionConfig) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["vision_config"] = {{"depth", 16}};
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->is_visual);
}

// HF 键名 mtp_num_hidden_layers is parsed into num_nextn_predict_layers when present.
TEST_F(Qwen35ConfigParserTest, MtpNumHiddenLayers) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["mtp_num_hidden_layers"] = 2;
  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->num_nextn_predict_layers, 2u);
}

// Wiring: model_arch <-> model_type mapping, config-parser factory resolution,
// and PytorchConfigParser text_config flattening for the Qwen3.5 wrapper.
// Pure CPU logic (env + GlobalContext only); no CUDA, no device tensors.
class Qwen35WiringTest : public testing::Test {};

// model_type <-> architecture mapping for the two new Qwen3.5 archs.
TEST_F(Qwen35WiringTest, ModelArchMapping) {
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
TEST_F(Qwen35WiringTest, ConfigParserFactory) {
  std::shared_ptr<BaseModelConfigParser> parser;
  ASSERT_TRUE(ModelConfigParserFactory::CreateModelConfigParser(ModelArchitecture::ARCH_QWEN3_5, parser).OK());
  EXPECT_NE(std::dynamic_pointer_cast<Qwen35ConfigParser>(parser), nullptr);

  ASSERT_TRUE(ModelConfigParserFactory::CreateModelConfigParser(ModelArchitecture::ARCH_QWEN3_5_MOE, parser).OK());
  EXPECT_NE(std::dynamic_pointer_cast<Qwen35MoeConfigParser>(parser), nullptr);
}

// GetJsonConfig flattens the multimodal text_config for qwen3_5 wrappers.
TEST_F(Qwen35WiringTest, GetJsonConfigFlattensTextConfig) {
  const std::string dir = "/tmp/qwen3_5_config_parser_test";
  std::filesystem::create_directories(dir);
  nlohmann::json wrapper = {
      {"model_type", "qwen3_5"},
      {"architectures", {"Qwen35ForConditionalGeneration"}},
      {"vision_config", {{"depth", 16}}},
      {"compression_config", {{"quant_method", "compressed-tensors"}}},
      {"text_config",
       {{"model_type", "qwen3_5"}, {"num_hidden_layers", 4}, {"hidden_size", 5120}, {"tie_word_embeddings", true}}}};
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
  EXPECT_TRUE(config_json.contains("compression_config"));

  // std::filesystem::remove_all binds to a broken symbol inside libtorch.so
  // under the torch LD_LIBRARY_PATH; clean up via the C library instead.
  std::remove((dir + "/config.json").c_str());
  std::remove(dir.c_str());
}

// qwen3_5_text（纯文本 Qwen3.5 checkpoint）直接按 qwen3_5 分派：model_arch 归一化为
// ARCH_QWEN3_5，且必须回写 config_json["model_type"]，使下游 parser 写入的
// base_cfg_->type（及 model_instance 的字符串分派）识别为 qwen3_5。
TEST_F(Qwen35WiringTest, GetJsonConfigMapsQwen35TextToQwen35) {
  const std::string dir = "/tmp/qwen3_5_text_config_parser_test";
  std::filesystem::create_directories(dir);
  // 纯文本 checkpoint：无 text_config / vision_config，LLM 字段全在顶层。
  nlohmann::json text_only = {{"model_type", "qwen3_5_text"},
                              {"architectures", {"Qwen35TextForCausalLM"}},
                              {"num_hidden_layers", 4},
                              {"hidden_size", 5120},
                              {"vocab_size", 151936},
                              {"torch_dtype", "bfloat16"}};
  {
    std::ofstream out(dir + "/config.json");
    out << text_only.dump();
  }

  nlohmann::json config_json;
  ModelArchitecture model_arch;
  PytorchConfigParser parser;
  ASSERT_TRUE(parser.GetJsonConfig(dir, config_json, model_arch).OK());
  // 架构归一化：qwen3_5_text -> qwen3_5。
  EXPECT_EQ(model_arch, ModelArchitecture::ARCH_QWEN3_5);
  // 除修改本地变量外还须回写 config_json，下游读到的 model_type 已是 qwen3_5。
  EXPECT_EQ(config_json["model_type"].get<std::string>(), "qwen3_5");
  // 纯文本 checkpoint 无 text_config，顶层字段保持原样（不做展平/回填）。
  EXPECT_EQ(config_json["num_hidden_layers"].get<int>(), 4);
  EXPECT_EQ(config_json["hidden_size"].get<int>(), 5120);
  EXPECT_FALSE(config_json.contains("text_config"));
  EXPECT_FALSE(config_json.contains("vision_config"));

  // std::filesystem::remove_all binds to a broken symbol inside libtorch.so
  // under the torch LD_LIBRARY_PATH; clean up via the C library instead.
  std::remove((dir + "/config.json").c_str());
  std::remove(dir.c_str());
}

// End-to-end：目录只有 config.json 时 ModelConfigParser 回退 PYTORCH_SAFETENSOR，
// qwen3_5_text 经归一化后路由到 Qwen35ConfigParser，且写入的 type 为 qwen3_5。
TEST_F(Qwen35WiringTest, ModelConfigParserEndToEndQwen35Text) {
  const std::string dir = "/tmp/qwen3_5_text_e2e_config_parser_test";
  std::filesystem::create_directories(dir);
  nlohmann::json text_only = {{"model_type", "qwen3_5_text"},
                              {"architectures", {"Qwen35TextForCausalLM"}},
                              {"num_hidden_layers", 4},
                              {"hidden_size", 5120},
                              {"vocab_size", 151936},
                              {"torch_dtype", "bfloat16"}};
  {
    std::ofstream out(dir + "/config.json");
    out << text_only.dump();
  }

  ParallelismBasicConfig parallel_basic_config;
  parallel_basic_config.tensor_parallel_size = 1;
  std::shared_ptr<BaseModelConfig> model_config;
  ModelConfigParser parser;
  ASSERT_TRUE(parser.ParseModelConfig(dir, parallel_basic_config, model_config).OK());

  // 归一化后的架构与格式。
  EXPECT_EQ(model_config->model_arch, ModelArchitecture::ARCH_QWEN3_5);
  EXPECT_EQ(model_config->model_format, ModelFormat::PYTORCH_SAFETENSOR);
  // 下游 parser 写入的 type 已识别为 qwen3_5（而非原始的 qwen3_5_text）。
  EXPECT_EQ(model_config->type, "qwen3_5");

  auto cfg = std::dynamic_pointer_cast<Qwen35Config>(model_config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->num_layer, 4u);
  EXPECT_EQ(cfg->hidden_units, 5120u);
  EXPECT_EQ(cfg->vocab_size, 151936u);
  EXPECT_FALSE(cfg->is_visual);  // 纯文本 checkpoint，无 vision_config
  EXPECT_EQ(cfg->weight_data_type, DataType::TYPE_BF16);

  // std::filesystem::remove_all binds to a broken symbol inside libtorch.so
  // under the torch LD_LIBRARY_PATH; clean up via the C library instead.
  std::remove((dir + "/config.json").c_str());
  std::remove(dir.c_str());
}

TEST_F(Qwen35ConfigParserTest, ParseCompressedTensorsW8A8Config) {
  nlohmann::json cfg_json = CreateBaseConfig();
  cfg_json["compression_config"] = {
      {"quant_method", "compressed-tensors"},
      {"format", "int-quantized"},
      {"config_groups",
       {{"group_0",
         {{"input_activations",
           {{"dynamic", true}, {"num_bits", 8}, {"strategy", "token"}, {"symmetric", true}, {"type", "int"}}},
          {"targets", {"Linear"}},
          {"weights",
           {{"dynamic", false}, {"num_bits", 8}, {"strategy", "channel"}, {"symmetric", true}, {"type", "int"}}}}}}}};

  auto cfg = ParseConfig(cfg_json);
  ASSERT_NE(cfg, nullptr);
  ASSERT_NE(cfg->quant, nullptr);
  EXPECT_EQ(cfg->quant_config.method, QUANT_W8A8_DCU);
  EXPECT_EQ(cfg->quant_config.bits, 8u);
  EXPECT_EQ(cfg->quant_config.group_size, 0u);
  EXPECT_TRUE(cfg->quant_config.is_compressed_tensors);
}

}  // namespace ksana_llm
