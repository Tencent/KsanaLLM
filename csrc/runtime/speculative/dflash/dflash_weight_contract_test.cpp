/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_weight_contract.h"

#include <gtest/gtest.h>

#include <cstdlib>

#include "configure/global_context.h"
#include "device/device_context.h"
#include "device/device_utils.h"
#include "runtime/speculative/dflash/dflash_weight_loader.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

DFlashConfig TinyConfig() {
  DFlashConfig config;
  config.hidden_size = 32;
  config.intermediate_size = 64;
  config.num_hidden_layers = 2;
  config.num_attention_heads = 4;
  config.num_key_value_heads = 2;
  config.head_dim = 8;
  config.vocab_size = 128;
  config.selector_rank = 16;
  config.conv_group_size = 8;
  config.conv_kernel_size = 2;
  config.target_layer_ids = {1, 3, 5};
  config.weight_data_type = TYPE_BF16;
  config.max_position_embeddings = 1024;
  config.hidden_act = "silu";
  return config;
}

DFlashWeightMetadataMap ValidMetadata(const DFlashConfig& config) {
  DFlashWeightMetadataMap metadata;
  for (const auto& spec : BuildDFlashWeightSpecs(config)) {
    metadata.emplace(spec.name, DFlashWeightMetadata{spec.expected_dtype, spec.shape});
  }
  return metadata;
}

DFlashConfig TinyW8A8Config() {
  DFlashConfig config = TinyConfig();
  config.is_w8a8_int8 = true;
  config.quant_config.method = QUANT_W8A8_DCU;
  config.quant_config.ignored_layers = {"fc.weight",
                                        "candidate_selector.hidden_projection.weight",
                                        "layers.0.attention_conv.kernel_projection.weight",
                                        "layers.0.mlp_conv.kernel_projection.weight",
                                        "layers.1.attention_conv.kernel_projection.weight",
                                        "layers.1.mlp_conv.kernel_projection.weight"};
  return config;
}

TEST(DFlashWeightContractTest, BuildsExactProjectionAndTpShapes) {
  const auto config = TinyConfig();
  const auto specs = BuildDFlashWeightSpecs(config);
  std::unordered_map<std::string, DFlashWeightSpec> by_name;
  for (const auto& spec : specs) by_name.emplace(spec.name, spec);

  EXPECT_EQ(by_name.at("fc.weight").shape, (std::vector<size_t>{32, 96}));
  EXPECT_EQ(by_name.at("layers.0.self_attn.q_proj.weight").LocalShape(2), (std::vector<size_t>{16, 32}));
  EXPECT_EQ(by_name.at("layers.0.self_attn.o_proj.weight").LocalShape(2), (std::vector<size_t>{32, 16}));
  EXPECT_EQ(by_name.at("layers.0.attention_conv.kernel_projection.weight").shape, (std::vector<size_t>{16, 32}));
  EXPECT_EQ(by_name.at("candidate_selector.predecessor_codebook").LocalShape(2), (std::vector<size_t>{128, 16}));
}

TEST(DFlashWeightContractTest, AcceptsCompleteTp2Checkpoint) {
  const auto config = TinyConfig();
  EXPECT_TRUE(ValidateDFlashWeightMetadata(config, ValidMetadata(config), 2).OK());
}

TEST(DFlashWeightContractTest, AcceptsMixedW8A8CheckpointAndScales) {
  const auto config = TinyW8A8Config();
  const auto specs = BuildDFlashWeightSpecs(config);
  std::unordered_map<std::string, DFlashWeightSpec> by_name;
  for (const auto& spec : specs) by_name.emplace(spec.name, spec);

  EXPECT_EQ(by_name.at("fc.weight").expected_dtype, TYPE_BF16);
  EXPECT_EQ(by_name.at("layers.0.self_attn.q_proj.weight").expected_dtype, TYPE_INT8);
  EXPECT_EQ(by_name.at("layers.0.self_attn.q_proj.weight_scale").expected_dtype, TYPE_FP32);
  EXPECT_EQ(by_name.at("layers.0.self_attn.q_proj.weight_scale").LocalShape(2), (std::vector<size_t>{16, 1}));
  EXPECT_EQ(by_name.at("layers.0.self_attn.o_proj.weight_scale").LocalShape(2), (std::vector<size_t>{32, 1}));
  EXPECT_TRUE(ValidateDFlashWeightMetadata(config, ValidMetadata(config), 2).OK());
}

TEST(DFlashWeightContractTest, RejectsMissingOrWrongShape) {
  const auto config = TinyConfig();
  auto missing = ValidMetadata(config);
  missing.erase("norm.weight");
  EXPECT_FALSE(ValidateDFlashWeightMetadata(config, missing, 2).OK());

  auto wrong = ValidMetadata(config);
  wrong.at("fc.weight").shape[1] = 64;
  EXPECT_FALSE(ValidateDFlashWeightMetadata(config, wrong, 2).OK());
}

TEST(DFlashWeightContractTest, RejectsWrongDtypeAndInvalidTp) {
  auto config = TinyConfig();
  auto metadata = ValidMetadata(config);
  metadata.at("norm.weight").dtype = TYPE_FP16;
  EXPECT_FALSE(ValidateDFlashWeightMetadata(config, metadata, 2).OK());

  config.num_attention_heads = 3;
  EXPECT_FALSE(ValidateDFlashWeightMetadata(config, ValidMetadata(config), 2).OK());
}

TEST(DFlashWeightContractTest, InspectCheckpointFromEnvironment) {
  const char* model_dir = std::getenv("DFLASH2_TEST_MODEL_DIR");
  if (model_dir == nullptr || model_dir[0] == '\0') GTEST_SKIP() << "DFLASH2_TEST_MODEL_DIR is not set";
  DFlashConfig config;
  ASSERT_TRUE(ParseDFlashConfig({{"draft_model_dir", model_dir}, {"block_size", "8"}}, &config).OK());
  DFlashWeightMetadataMap metadata;
  const Status status = InspectDFlashCheckpoint(config, 2, &metadata);
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_EQ(metadata.size(), BuildDFlashWeightSpecs(config).size());
}

TEST(DFlashWeightContractTest, LoadCheckpointRankZeroFromEnvironment) {
  const char* model_dir = std::getenv("DFLASH2_TEST_MODEL_DIR");
  if (model_dir == nullptr || model_dir[0] == '\0') GTEST_SKIP() << "DFLASH2_TEST_MODEL_DIR is not set";
  const char* device_text = std::getenv("DFLASH2_TEST_DEVICE");
  const int device_id = device_text == nullptr ? 2 : std::stoi(device_text);

  DFlashConfig config;
  ASSERT_TRUE(ParseDFlashConfig({{"draft_model_dir", model_dir}, {"block_size", "8"}}, &config).OK());
  auto env = Singleton<Environment>::GetInstance();
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(2, 1, 1, env);
  SetDevice(device_id);
  context->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_DCU
  ncclUniqueId unused{};
  context->device->ext->InitNcclParam(unused);
#endif

  std::shared_ptr<DFlashWeight> weight;
  DFlashWeightLoader loader(env, context);
  const Status status = loader.Load(config, &weight);
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  ASSERT_NE(weight, nullptr);
  EXPECT_EQ(weight->Size(), BuildDFlashWeightSpecs(config).size() + 2);
  EXPECT_EQ(weight->GetModelWeights("fc.weight").shape,
            (std::vector<size_t>{config.target_layer_ids.size() * config.hidden_size, config.hidden_size}));
  EXPECT_EQ(weight->GetModelWeights("layers.0.self_attn.q_proj.weight").GetElementNumber(), 0);
  EXPECT_EQ(weight->GetModelWeights("layers.0.self_attn.o_proj.weight").shape,
            (std::vector<size_t>{config.num_attention_heads * config.head_dim / 2, config.hidden_size}));
  EXPECT_EQ(weight->GetModelWeights("model.layers.0.self_attn.query_key_value.weight").shape,
            (std::vector<size_t>{config.hidden_size,
                                 (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim / 2}));
  EXPECT_EQ(weight->GetModelWeights("layers.0.self_attn.kv_proj.weight").GetElementNumber(), 0);
  EXPECT_EQ(weight->GetModelWeights("context_kv_proj.weight").shape,
            (std::vector<size_t>{config.hidden_size,
                                 config.num_hidden_layers * 2 * config.num_key_value_heads * config.head_dim / 2}));
  EXPECT_EQ(weight->GetModelWeights("context_k_norm.weight").shape,
            (std::vector<size_t>{config.num_hidden_layers, config.head_dim}));
  EXPECT_EQ(weight->GetModelWeights("layers.0.mlp.gate_up_proj.weight").shape,
            (std::vector<size_t>{config.hidden_size, 2 * config.intermediate_size / 2}));
  EXPECT_EQ(weight->GetModelWeights("layers.0.mlp.gate_proj.weight").GetElementNumber(), 0);
  EXPECT_EQ(weight->GetModelWeights("candidate_selector.predecessor_codebook").shape,
            (std::vector<size_t>{config.vocab_size, config.selector_rank}));
}

}  // namespace
}  // namespace ksana_llm
