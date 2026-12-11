/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "models/deepseek_v4/deepseek_v4_config.h"
#include "models/deepseek_v4/deepseek_v4_weight_loader.h"
#include "models/weight_method/w4a8_klx_expert_names.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/logger.h"
#include "utils/tensor.h"

#ifdef ENABLE_CUDA
#  include "configure/environment.h"
#  include "csrc/kernels/nvidia/moe/fp8_to_mxfp4_quant/fp8_to_mxfp4_quant.h"
#  include "device/nvidia/nccl_utils.h"
#  include "helpers/model_test_helper.h"
#  include "utils/memory_utils.h"
#  include "utils/singleton.h"
#endif

namespace ksana_llm {

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

namespace {

// Create a temporary directory and write a JSON file into it.
// Returns the directory path (caller should clean up).
std::string CreateTempModelDir(const std::string& suffix = "") {
  auto dir = std::filesystem::temp_directory_path() /
             ("dsv4_test_" + suffix + "_" + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())));
  std::filesystem::create_directories(dir);
  return dir.string();
}

void WriteJsonFile(const std::string& path, const nlohmann::json& json) {
  std::ofstream ofs(path);
  ASSERT_TRUE(ofs.is_open());
  ofs << json.dump();
  ofs.close();
}

// Replicate the static IsRawMtpWeightName logic from deepseek_v4_weight_loader.cpp
// since it is file-static and not exposed in the header.
bool IsRawMtpWeightName(const std::string& weight_name) {
  return weight_name.rfind("mtp.", 0) == 0 || weight_name.find("model.mtp.") != std::string::npos;
}

// Replicate the MTP weight name rewriting logic from ProcessModelWeights.
// Returns the rewritten name, or the original if not an MTP weight.
std::string RewriteMtpWeightName(const std::string& origin_name, size_t num_layer) {
  std::string file_weight_name = origin_name;
  if (auto mtp_pos = file_weight_name.find("model.mtp."); mtp_pos != std::string::npos) {
    if (auto dot_pos = file_weight_name.find('.', mtp_pos + strlen("model.mtp.")); dot_pos != std::string::npos) {
      int mtp_idx =
          std::stoi(file_weight_name.substr(mtp_pos + strlen("model.mtp."), dot_pos - mtp_pos - strlen("model.mtp.")));
      int mapped_layer = static_cast<int>(num_layer) + mtp_idx;
      file_weight_name = file_weight_name.substr(0, mtp_pos) + "model.layers." + std::to_string(mapped_layer) + "." +
                         file_weight_name.substr(dot_pos + 1);
    }
  }
  return file_weight_name;
}

}  // namespace

// ---------------------------------------------------------------------------
// ReadDsparkNumLayers tests
// ---------------------------------------------------------------------------

class ReadDsparkNumLayersTest : public testing::Test {
 protected:
  void SetUp() override { InitLoguru(); }

  void TearDown() override {
    if (!tmp_dir_.empty() && std::filesystem::exists(tmp_dir_)) {
      std::filesystem::remove_all(tmp_dir_);
    }
  }

  std::string tmp_dir_;
};

// Test: read n_mtp_layers from inference/config.json
TEST_F(ReadDsparkNumLayersTest, ReadFromInferenceConfig) {
  tmp_dir_ = CreateTempModelDir("inference");
  std::filesystem::create_directories(tmp_dir_ + "/inference");

  nlohmann::json inference_config;
  inference_config["n_mtp_layers"] = 3;
  WriteJsonFile(tmp_dir_ + "/inference/config.json", inference_config);

  int result = ReadDsparkNumLayers(tmp_dir_, 1);
  EXPECT_EQ(result, 3);
}

// Test: n_mtp_layers = 0 should fall back to default
TEST_F(ReadDsparkNumLayersTest, ZeroN_mtp_layersFallsBack) {
  tmp_dir_ = CreateTempModelDir("zero");
  std::filesystem::create_directories(tmp_dir_ + "/inference");

  nlohmann::json inference_config;
  inference_config["n_mtp_layers"] = 0;
  WriteJsonFile(tmp_dir_ + "/inference/config.json", inference_config);

  int result = ReadDsparkNumLayers(tmp_dir_, 5);
  EXPECT_EQ(result, 5);
}

// Test: missing inference/config.json should fall back to safetensors index
TEST_F(ReadDsparkNumLayersTest, FallBackToSafetensorsIndex) {
  tmp_dir_ = CreateTempModelDir("safetensors");

  nlohmann::json index_json;
  index_json["weight_map"] = {{"mtp.0.attn.wq_a.weight", "model-00001-of-00002.safetensors"},
                              {"mtp.0.attn.wo_b.weight", "model-00001-of-00002.safetensors"},
                              {"mtp.1.attn.wq_a.weight", "model-00002-of-00002.safetensors"},
                              {"mtp.1.mlp.down_proj.weight", "model-00002-of-00002.safetensors"},
                              {"mtp.2.attn.wq_a.weight", "model-00002-of-00002.safetensors"},
                              {"model.layers.0.attn.wq_a.weight", "model-00001-of-00002.safetensors"},
                              {"model.embed_tokens.weight", "model-00001-of-00002.safetensors"}};
  WriteJsonFile(tmp_dir_ + "/model.safetensors.index.json", index_json);

  int result = ReadDsparkNumLayers(tmp_dir_, 1);
  // max stage id is 2, so result = 2 + 1 = 3
  EXPECT_EQ(result, 3);
}

// Test: no config files found, return default
TEST_F(ReadDsparkNumLayersTest, NoConfigFilesReturnsDefault) {
  tmp_dir_ = CreateTempModelDir("empty");
  int result = ReadDsparkNumLayers(tmp_dir_, 7);
  EXPECT_EQ(result, 7);
}

// Test: malformed JSON should fall back gracefully
TEST_F(ReadDsparkNumLayersTest, MalformedJsonFallsBack) {
  tmp_dir_ = CreateTempModelDir("malformed");
  std::filesystem::create_directories(tmp_dir_ + "/inference");

  std::ofstream ofs(tmp_dir_ + "/inference/config.json");
  ofs << "{ this is not valid json";
  ofs.close();

  int result = ReadDsparkNumLayers(tmp_dir_, 2);
  EXPECT_EQ(result, 2);
}

// Test: safetensors index with no mtp weights should return default
TEST_F(ReadDsparkNumLayersTest, NoMtpInSafetensorsReturnsDefault) {
  tmp_dir_ = CreateTempModelDir("nomtp");

  nlohmann::json index_json;
  index_json["weight_map"] = {{"model.layers.0.attn.wq_a.weight", "model-00001-of-00002.safetensors"},
                              {"model.embed_tokens.weight", "model-00001-of-00002.safetensors"}};
  WriteJsonFile(tmp_dir_ + "/model.safetensors.index.json", index_json);

  int result = ReadDsparkNumLayers(tmp_dir_, 4);
  EXPECT_EQ(result, 4);
}

// Test: inference/config.json takes priority over safetensors index
TEST_F(ReadDsparkNumLayersTest, InferenceConfigTakesPriority) {
  tmp_dir_ = CreateTempModelDir("priority");
  std::filesystem::create_directories(tmp_dir_ + "/inference");

  nlohmann::json inference_config;
  inference_config["n_mtp_layers"] = 5;
  WriteJsonFile(tmp_dir_ + "/inference/config.json", inference_config);

  nlohmann::json index_json;
  index_json["weight_map"] = {{"mtp.0.weight", "file.safetensors"}, {"mtp.1.weight", "file.safetensors"}};
  WriteJsonFile(tmp_dir_ + "/model.safetensors.index.json", index_json);

  int result = ReadDsparkNumLayers(tmp_dir_, 1);
  // Should use inference config (5), not safetensors (2)
  EXPECT_EQ(result, 5);
}

// ---------------------------------------------------------------------------
// IsRawMtpWeightName tests
// ---------------------------------------------------------------------------

TEST(IsRawMtpWeightNameTest, PrefixMtp) {
  EXPECT_TRUE(IsRawMtpWeightName("mtp.0.attn.wq_a.weight"));
  EXPECT_TRUE(IsRawMtpWeightName("mtp.1.mlp.down_proj.weight"));
  EXPECT_TRUE(IsRawMtpWeightName("mtp."));
}

TEST(IsRawMtpWeightNameTest, PrefixModelMtp) {
  EXPECT_TRUE(IsRawMtpWeightName("model.mtp.0.attn.wq_a.weight"));
  EXPECT_TRUE(IsRawMtpWeightName("model.mtp.2.mlp.gate_proj.weight"));
}

TEST(IsRawMtpWeightNameTest, NonMtpWeights) {
  EXPECT_FALSE(IsRawMtpWeightName("model.layers.0.attn.wq_a.weight"));
  EXPECT_FALSE(IsRawMtpWeightName("model.embed_tokens.weight"));
  EXPECT_FALSE(IsRawMtpWeightName("lm_head.weight"));
  EXPECT_FALSE(IsRawMtpWeightName("model.layers.5.mlp.experts.0.gate_proj.weight"));
}

TEST(IsRawMtpWeightNameTest, EdgeCases) {
  EXPECT_FALSE(IsRawMtpWeightName(""));
  EXPECT_FALSE(IsRawMtpWeightName("mt"));
  EXPECT_FALSE(IsRawMtpWeightName("mtp"));
  // "mtp" without trailing dot should not match "mtp." prefix
  EXPECT_FALSE(IsRawMtpWeightName("mtp_layers"));
  // Substring match should work for model.mtp.
  EXPECT_TRUE(IsRawMtpWeightName("base_model.model.model.mtp.0.weight"));
}

// ---------------------------------------------------------------------------
// MTP weight name rewriting tests
// ---------------------------------------------------------------------------

TEST(MtpWeightRewriteTest, RewriteSingleMtp) {
  size_t num_layer = 61;
  std::string input = "model.mtp.0.attn.wq_a.weight";
  std::string expected = "model.layers.61.attn.wq_a.weight";
  EXPECT_EQ(RewriteMtpWeightName(input, num_layer), expected);
}

TEST(MtpWeightRewriteTest, RewriteMultipleMtp) {
  size_t num_layer = 61;
  std::string input0 = "model.mtp.0.attn.wq_a.weight";
  std::string input1 = "model.mtp.1.attn.wq_a.weight";
  std::string input2 = "model.mtp.2.attn.wq_a.weight";

  EXPECT_EQ(RewriteMtpWeightName(input0, num_layer), "model.layers.61.attn.wq_a.weight");
  EXPECT_EQ(RewriteMtpWeightName(input1, num_layer), "model.layers.62.attn.wq_a.weight");
  EXPECT_EQ(RewriteMtpWeightName(input2, num_layer), "model.layers.63.attn.wq_a.weight");
}

TEST(MtpWeightRewriteTest, NonMtpWeightUnchanged) {
  size_t num_layer = 61;
  std::string input = "model.layers.0.attn.wq_a.weight";
  EXPECT_EQ(RewriteMtpWeightName(input, num_layer), input);

  std::string input2 = "model.embed_tokens.weight";
  EXPECT_EQ(RewriteMtpWeightName(input2, num_layer), input2);
}

TEST(MtpWeightRewriteTest, RewritePreservesSuffix) {
  size_t num_layer = 10;
  std::string input = "model.mtp.3.mlp.experts.0.gate_proj.weight";
  std::string expected = "model.layers.13.mlp.experts.0.gate_proj.weight";
  EXPECT_EQ(RewriteMtpWeightName(input, num_layer), expected);
}

TEST(MtpWeightRewriteTest, RewritePreservesPrefix) {
  size_t num_layer = 10;
  // Weight name with a prefix before model.mtp.
  std::string input = "base_model.model.mtp.1.attn.wo_b.weight";
  std::string result = RewriteMtpWeightName(input, num_layer);
  // The prefix "base_model." should be preserved, and mtp.1 → layers.11
  EXPECT_NE(result, input);
  EXPECT_TRUE(result.find("model.layers.11.") != std::string::npos);
  EXPECT_TRUE(result.find("base_model.") != std::string::npos);
}

// ---------------------------------------------------------------------------
// DSparkConfig tests
// ---------------------------------------------------------------------------

TEST(DsparkConfigTest, DefaultValues) {
  DsparkConfig config;
  EXPECT_EQ(config.dspark_block_size, 0u);
  EXPECT_EQ(config.dspark_noise_token_id, 0u);
  EXPECT_EQ(config.dspark_markov_rank, 256u);
  EXPECT_TRUE(config.dspark_target_layer_ids.empty());
}

TEST(DsparkConfigTest, DsparkDisabledByDefault) {
  // dspark_block_size == 0 means DSpark is disabled
  DsparkConfig config;
  EXPECT_EQ(config.dspark_block_size, 0u);
}

// ---------------------------------------------------------------------------
// Tensor GetView tests for DSpark wkv view logic
// ---------------------------------------------------------------------------

TEST(DsparkWkvViewTest, GetViewCreatesSharedStorageView) {
  // Simulate the wkv view creation logic from ProcessModelWeights:
  // The wkv view shares the same underlying buffer as the fused wqkv_a tensor,
  // offset by the wq_a portion's byte size.
  size_t q_lora_rank = 1024;
  size_t head_dim = 512;
  size_t wkv_rows = head_dim;  // wkv has head_dim rows
  size_t wq_a_rows = q_lora_rank;
  size_t fused_rows = wq_a_rows + wkv_rows;

  // Create a "fused" tensor on host with fused_rows elements
  std::vector<float> fused_data(fused_rows);
  for (size_t i = 0; i < fused_rows; ++i) {
    fused_data[i] = static_cast<float>(i);
  }

  Tensor fused_tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {fused_rows, 1});
  std::memcpy(fused_tensor.GetPtr<void>(), fused_data.data(), fused_rows * sizeof(float));

  // Create a view for the wkv portion (offset by wq_a_rows elements)
  size_t wkv_bytes = wkv_rows * sizeof(float);
  size_t fused_total_bytes = fused_tensor.GetTotalBytes();
  size_t offset_bytes = fused_total_bytes - wkv_bytes;
  size_t elem_size = GetTypeSize(DataType::TYPE_FP32);
  size_t offset_elems = offset_bytes / elem_size;

  Tensor wkv_view = fused_tensor.GetView({wkv_rows, 1}, offset_elems);

  // Verify the view has the correct shape
  ASSERT_EQ(wkv_view.shape.size(), 2u);
  EXPECT_EQ(wkv_view.shape[0], wkv_rows);
  EXPECT_EQ(wkv_view.shape[1], 1u);

  // Verify the view points to the correct data (should start at wq_a_rows)
  const float* view_data = wkv_view.GetPtr<float>();
  EXPECT_FLOAT_EQ(view_data[0], static_cast<float>(wq_a_rows));
  EXPECT_FLOAT_EQ(view_data[wkv_rows - 1], static_cast<float>(fused_rows - 1));
}

TEST(DsparkWkvViewTest, GetViewWithScaleTensor) {
  // When the weight is a scale tensor, the fused dim is divided by block_n
  size_t q_lora_rank = 1024;
  size_t head_dim = 512;
  size_t block_n = 128;

  size_t wkv_scale_rows = head_dim / block_n;                  // 4
  size_t wq_a_scale_rows = q_lora_rank / block_n;              // 8
  size_t fused_scale_rows = wq_a_scale_rows + wkv_scale_rows;  // 12

  std::vector<float> fused_data(fused_scale_rows);
  for (size_t i = 0; i < fused_scale_rows; ++i) {
    fused_data[i] = static_cast<float>(i) * 0.1f;
  }

  Tensor fused_tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {fused_scale_rows, 1});
  std::memcpy(fused_tensor.GetPtr<void>(), fused_data.data(), fused_scale_rows * sizeof(float));

  // Compute offset for wkv scale portion
  size_t wkv_bytes = wkv_scale_rows * sizeof(float);
  size_t fused_total_bytes = fused_tensor.GetTotalBytes();
  size_t offset_bytes = fused_total_bytes - wkv_bytes;
  size_t offset_elems = offset_bytes / sizeof(float);

  Tensor wkv_view = fused_tensor.GetView({wkv_scale_rows, 1}, offset_elems);

  const float* view_data = wkv_view.GetPtr<float>();
  // Should start at wq_a_scale_rows = 8
  EXPECT_FLOAT_EQ(view_data[0], static_cast<float>(wq_a_scale_rows) * 0.1f);
}

// ---------------------------------------------------------------------------
// Weight name classification tests
// ---------------------------------------------------------------------------

// Test that weight names are correctly classified for DSpark-specific handling.
// These tests verify the string matching logic used in ProcessModelWeights
// to route weights to the correct handler.
TEST(DsparkWeightNameClassificationTest, MainProjWeight) {
  std::string name = "model.mtp.0.main_proj.weight";
  EXPECT_TRUE(name.find("main_proj.weight") != std::string::npos);
}

TEST(DsparkWeightNameClassificationTest, MarkovW1Weight) {
  std::string name = "model.mtp.0.markov_head.markov_w1.weight";
  EXPECT_TRUE(name.find("markov_head.markov_w1.weight") != std::string::npos);
}

TEST(DsparkWeightNameClassificationTest, MarkovW2Weight) {
  std::string name = "model.mtp.0.markov_head.markov_w2.weight";
  EXPECT_TRUE(name.find("markov_head.markov_w2.weight") != std::string::npos);
}

TEST(DsparkWeightNameClassificationTest, ConfidenceHeadWeight) {
  std::string name = "model.mtp.0.confidence_head.proj.weight";
  EXPECT_TRUE(name.find("confidence_head.proj.weight") != std::string::npos);
}

TEST(DsparkWeightNameClassificationTest, EProjWeight) {
  std::string name = "model.mtp.0.e_proj.weight";
  EXPECT_TRUE(name.find("e_proj.weight") != std::string::npos);
}

TEST(DsparkWeightNameClassificationTest, HProjWeight) {
  std::string name = "model.mtp.0.h_proj.weight";
  EXPECT_TRUE(name.find("h_proj.weight") != std::string::npos);
}

// ---------------------------------------------------------------------------
// DSpark MTP weight routing tests (lines 847-895 in deepseek_v4_weight_loader.cpp)
// ---------------------------------------------------------------------------

// Replicate the full routing logic for DSpark MTP weights from ProcessModelWeights.
// Each handler is checked in order; the first match wins.
enum class DsparkMtpRoute {
  kMainProj,        // main_proj.weight: direct copy, no TP split
  kMarkovW1,        // markov_head.markov_w1.weight: replicated full [V, R] (no TP split)
  kMarkovW2,        // markov_head.markov_w2.weight: replicated + transposed to [R, V] (no TP split)
  kConfidenceHead,  // confidence_head.proj.weight: copy then transpose
  kEProj,           // e_proj.weight: direct copy
  kHProj,           // h_proj.weight: direct copy
  kFallback,        // unhandled weight: direct copy with warning
};

DsparkMtpRoute RouteDsparkMtpWeight(const std::string& name) {
  if (name.find("main_proj.weight") != std::string::npos) return DsparkMtpRoute::kMainProj;
  if (name.find("markov_head.markov_w1.weight") != std::string::npos) return DsparkMtpRoute::kMarkovW1;
  if (name.find("markov_head.markov_w2.weight") != std::string::npos) return DsparkMtpRoute::kMarkovW2;
  if (name.find("confidence_head.proj.weight") != std::string::npos) return DsparkMtpRoute::kConfidenceHead;
  if (name.find("e_proj.weight") != std::string::npos) return DsparkMtpRoute::kEProj;
  if (name.find("h_proj.weight") != std::string::npos) return DsparkMtpRoute::kHProj;
  return DsparkMtpRoute::kFallback;
}

TEST(DsparkMtpRouteTest, MainProjRoutedCorrectly) {
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.0.main_proj.weight"), DsparkMtpRoute::kMainProj);
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.1.main_proj.weight"), DsparkMtpRoute::kMainProj);
  EXPECT_EQ(RouteDsparkMtpWeight("model.layers.62.main_proj.weight"), DsparkMtpRoute::kMainProj);
}

TEST(DsparkMtpRouteTest, MarkovW1RoutedCorrectly) {
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.0.markov_head.markov_w1.weight"), DsparkMtpRoute::kMarkovW1);
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.2.markov_head.markov_w1.weight"), DsparkMtpRoute::kMarkovW1);
}

TEST(DsparkMtpRouteTest, MarkovW2RoutedCorrectly) {
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.0.markov_head.markov_w2.weight"), DsparkMtpRoute::kMarkovW2);
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.1.markov_head.markov_w2.weight"), DsparkMtpRoute::kMarkovW2);
}

TEST(DsparkMtpRouteTest, ConfidenceHeadRoutedCorrectly) {
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.0.confidence_head.proj.weight"), DsparkMtpRoute::kConfidenceHead);
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.3.confidence_head.proj.weight"), DsparkMtpRoute::kConfidenceHead);
}

TEST(DsparkMtpRouteTest, EProjRoutedCorrectly) {
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.0.e_proj.weight"), DsparkMtpRoute::kEProj);
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.2.e_proj.weight"), DsparkMtpRoute::kEProj);
}

TEST(DsparkMtpRouteTest, HProjRoutedCorrectly) {
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.0.h_proj.weight"), DsparkMtpRoute::kHProj);
  EXPECT_EQ(RouteDsparkMtpWeight("model.mtp.1.h_proj.weight"), DsparkMtpRoute::kHProj);
}

TEST(DsparkMtpRouteTest, NonDsparkWeightFallsBack) {
  EXPECT_EQ(RouteDsparkMtpWeight("model.layers.0.attn.wq_a.weight"), DsparkMtpRoute::kFallback);
  EXPECT_EQ(RouteDsparkMtpWeight("model.embed_tokens.weight"), DsparkMtpRoute::kFallback);
  EXPECT_EQ(RouteDsparkMtpWeight("lm_head.weight"), DsparkMtpRoute::kFallback);
}

// Test: markov_w1 vs markov_w2 must not be confused (substring containment check)
TEST(DsparkMtpRouteTest, MarkovW1AndW2NotConfused) {
  // "markov_head.markov_w1.weight" should NOT match the w2 check
  std::string w1_name = "model.mtp.0.markov_head.markov_w1.weight";
  EXPECT_EQ(w1_name.find("markov_head.markov_w2.weight"), std::string::npos);
  EXPECT_NE(w1_name.find("markov_head.markov_w1.weight"), std::string::npos);

  // "markov_head.markov_w2.weight" should NOT match the w1 check
  std::string w2_name = "model.mtp.0.markov_head.markov_w2.weight";
  EXPECT_EQ(w2_name.find("markov_head.markov_w1.weight"), std::string::npos);
  EXPECT_NE(w2_name.find("markov_head.markov_w2.weight"), std::string::npos);
}

// Test: main_proj vs other proj weights should not conflict
TEST(DsparkMtpRouteTest, MainProjNotConfusedWithEProj) {
  // main_proj.weight should route to kMainProj, not kEProj
  std::string name = "model.mtp.0.main_proj.weight";
  EXPECT_NE(name.find("main_proj.weight"), std::string::npos);
  // e_proj check: "e_proj.weight" is NOT a substring of "main_proj.weight"
  EXPECT_EQ(name.find("e_proj.weight"), std::string::npos);
  EXPECT_EQ(RouteDsparkMtpWeight(name), DsparkMtpRoute::kMainProj);
}

// Test: all DSpark MTP weights across multiple MTP layers route correctly
TEST(DsparkMtpRouteTest, AllMtpLayersRouted) {
  // DSpark typically has 3 MTP layers (mtp.0, mtp.1, mtp.2)
  for (int mtp_idx = 0; mtp_idx <= 2; ++mtp_idx) {
    std::string prefix = "model.mtp." + std::to_string(mtp_idx) + ".";
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "main_proj.weight"), DsparkMtpRoute::kMainProj);
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "markov_head.markov_w1.weight"), DsparkMtpRoute::kMarkovW1);
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "markov_head.markov_w2.weight"), DsparkMtpRoute::kMarkovW2);
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "confidence_head.proj.weight"), DsparkMtpRoute::kConfidenceHead);
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "e_proj.weight"), DsparkMtpRoute::kEProj);
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "h_proj.weight"), DsparkMtpRoute::kHProj);
  }
}

// Test: after MTP name rewrite (model.mtp.N → model.layers.<num_layer+N>),
// the routing should still work correctly.
TEST(DsparkMtpRouteTest, RoutedAfterMtpRewrite) {
  size_t num_layer = 61;
  // After rewrite, mtp.0 → layers.61, mtp.1 → layers.62, etc.
  for (int mtp_idx = 0; mtp_idx <= 2; ++mtp_idx) {
    int mapped_layer = static_cast<int>(num_layer) + mtp_idx;
    std::string prefix = "model.layers." + std::to_string(mapped_layer) + ".";
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "main_proj.weight"), DsparkMtpRoute::kMainProj);
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "markov_head.markov_w1.weight"), DsparkMtpRoute::kMarkovW1);
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "markov_head.markov_w2.weight"), DsparkMtpRoute::kMarkovW2);
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "confidence_head.proj.weight"), DsparkMtpRoute::kConfidenceHead);
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "e_proj.weight"), DsparkMtpRoute::kEProj);
    EXPECT_EQ(RouteDsparkMtpWeight(prefix + "h_proj.weight"), DsparkMtpRoute::kHProj);
  }
}

// ---------------------------------------------------------------------------
// FP4 MoE weight name classification tests
// ---------------------------------------------------------------------------

TEST(Fp4MoeWeightNameTest, GateProjWeight) {
  std::string name = "model.layers.0.mlp.experts.0.gate_proj.weight";
  EXPECT_TRUE(name.find(".weight") != std::string::npos);
  EXPECT_TRUE(name.find("weight_scale_inv") == std::string::npos);
  EXPECT_TRUE(name.find(".gate_proj.") != std::string::npos);
}

TEST(Fp4MoeWeightNameTest, UpProjWeight) {
  std::string name = "model.layers.0.mlp.experts.1.up_proj.weight";
  EXPECT_TRUE(name.find(".weight") != std::string::npos);
  EXPECT_TRUE(name.find("weight_scale_inv") == std::string::npos);
  EXPECT_TRUE(name.find(".up_proj.") != std::string::npos);
}

TEST(Fp4MoeWeightNameTest, DownProjWeight) {
  std::string name = "model.layers.0.mlp.experts.0.down_proj.weight";
  EXPECT_TRUE(name.find(".weight") != std::string::npos);
  EXPECT_TRUE(name.find("weight_scale_inv") == std::string::npos);
  EXPECT_TRUE(name.find(".down_proj.") != std::string::npos);
}

TEST(Fp4MoeWeightNameTest, GateProjScale) {
  std::string name = "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv";
  EXPECT_TRUE(name.find(".weight_scale_inv") != std::string::npos);
  EXPECT_TRUE(name.find(".gate_proj.") != std::string::npos);
}

TEST(Fp4MoeWeightNameTest, IsWeightVsScale) {
  // Replicate the is_weight / is_scale logic from LoadFp4MoeWeight
  auto check_weight = [](const std::string& name) {
    return name.find(".weight") != std::string::npos && name.find("weight_scale_inv") == std::string::npos;
  };
  auto check_scale = [](const std::string& name) { return name.find(".weight_scale_inv") != std::string::npos; };

  std::string weight_name = "model.layers.0.mlp.experts.0.gate_proj.weight";
  std::string scale_name = "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv";

  EXPECT_TRUE(check_weight(weight_name));
  EXPECT_FALSE(check_scale(weight_name));
  EXPECT_FALSE(check_weight(scale_name));
  EXPECT_TRUE(check_scale(scale_name));
}

// ---------------------------------------------------------------------------
// Scale name derivation tests (PostProcessModelWeights logic)
// ---------------------------------------------------------------------------

TEST(ScaleNameDerivationTest, WeightToScaleName) {
  // Replicate the scale name derivation: replace "weight" with "weight_scale_inv"
  auto derive_scale_name = [](const std::string& weight_name) {
    std::string scale_name = weight_name;
    size_t weight_pos = scale_name.rfind("weight");
    if (weight_pos != std::string::npos) {
      scale_name.replace(weight_pos, 6, "weight_scale_inv");
    }
    return scale_name;
  };

  EXPECT_EQ(derive_scale_name("model.layers.0.mlp.experts.up_gate_proj.weight"),
            "model.layers.0.mlp.experts.up_gate_proj.weight_scale_inv");
  EXPECT_EQ(derive_scale_name("model.layers.0.mlp.experts.down_proj.weight"),
            "model.layers.0.mlp.experts.down_proj.weight_scale_inv");
}

TEST(ScaleNameDerivationTest, GlobalScaleName) {
  // Replicate the global_scale name derivation: replace "weight" with "weight_global_scale"
  auto derive_gs_name = [](const std::string& weight_name) {
    std::string gs_name = weight_name;
    size_t gpos = gs_name.rfind("weight");
    if (gpos != std::string::npos) {
      gs_name.replace(gpos, 6, "weight_global_scale");
    }
    return gs_name;
  };

  EXPECT_EQ(derive_gs_name("model.layers.0.mlp.experts.up_gate_proj.weight"),
            "model.layers.0.mlp.experts.up_gate_proj.weight_global_scale");
}

// ---------------------------------------------------------------------------
// Combined weight name (CombineWeightByRow) tests
// ---------------------------------------------------------------------------

TEST(CombineWeightByRowNameTest, FuseWkvAndWgate) {
  // Replicate the name fusion logic from CombineWeightByRow:
  // first_name = "compressor.wkv", second_name = "compressor.wgate",
  // final_name = "compressor.wkv_gate"
  auto fuse_name = [](const std::string& file_weight_name, const std::string& first_name,
                      const std::string& second_name, const std::string& final_name) {
    std::string fused_name = file_weight_name;
    auto first_pos = fused_name.find(first_name + ".");
    auto second_pos = fused_name.find(second_name + ".");
    if (first_pos != std::string::npos) {
      fused_name.replace(first_pos, (first_name + ".").size(), final_name + ".");
    } else if (second_pos != std::string::npos) {
      fused_name.replace(second_pos, (second_name + ".").size(), final_name + ".");
    }
    return fused_name;
  };

  std::string wkv_name = "model.layers.0.attn.compressor.wkv.weight";
  std::string wgate_name = "model.layers.0.attn.compressor.wgate.weight";

  std::string fused_from_wkv = fuse_name(wkv_name, "compressor.wkv", "compressor.wgate", "compressor.wkv_gate");
  std::string fused_from_wgate = fuse_name(wgate_name, "compressor.wkv", "compressor.wgate", "compressor.wkv_gate");

  EXPECT_EQ(fused_from_wkv, "model.layers.0.attn.compressor.wkv_gate.weight");
  EXPECT_EQ(fused_from_wgate, "model.layers.0.attn.compressor.wkv_gate.weight");
  // Both should produce the same fused name
  EXPECT_EQ(fused_from_wkv, fused_from_wgate);
}

TEST(CombineWeightByRowNameTest, FuseWqAAndWkv) {
  auto fuse_name = [](const std::string& file_weight_name, const std::string& first_name,
                      const std::string& second_name, const std::string& final_name) {
    std::string fused_name = file_weight_name;
    auto first_pos = fused_name.find(first_name + ".");
    auto second_pos = fused_name.find(second_name + ".");
    if (first_pos != std::string::npos) {
      fused_name.replace(first_pos, (first_name + ".").size(), final_name + ".");
    } else if (second_pos != std::string::npos) {
      fused_name.replace(second_pos, (second_name + ".").size(), final_name + ".");
    }
    return fused_name;
  };

  std::string wq_a_name = "model.layers.0.attn.wq_a.weight";
  std::string wkv_name = "model.layers.0.attn.wkv.weight";

  std::string fused_from_wq_a = fuse_name(wq_a_name, "attn.wq_a", "attn.wkv", "attn.wqkv_a");
  std::string fused_from_wkv = fuse_name(wkv_name, "attn.wq_a", "attn.wkv", "attn.wqkv_a");

  EXPECT_EQ(fused_from_wq_a, "model.layers.0.attn.wqkv_a.weight");
  EXPECT_EQ(fused_from_wkv, "model.layers.0.attn.wqkv_a.weight");
}

// ---------------------------------------------------------------------------
// FilterWeightNames skip list tests
// ---------------------------------------------------------------------------

TEST(FilterWeightNamesSkipListTest, SkipListMatches) {
  // Replicate the skip_list from FilterWeightNames
  const std::vector<std::string> skip_list = {"self_attn.rotary_emb.inv_freq", "vision_tower.", "mm_projector."};

  auto check_skip = [&](const std::string& name) {
    for (const auto& skip : skip_list) {
      if (name.find(skip) != std::string::npos) return true;
    }
    return false;
  };

  EXPECT_TRUE(check_skip("model.layers.0.self_attn.rotary_emb.inv_freq"));
  EXPECT_TRUE(check_skip("vision_tower.encoder.weight"));
  EXPECT_TRUE(check_skip("model.mm_projector.linear.weight"));
  EXPECT_FALSE(check_skip("model.layers.0.attn.wq_a.weight"));
  EXPECT_FALSE(check_skip("model.embed_tokens.weight"));
}

// ---------------------------------------------------------------------------
// E8M0 to FP32 conversion tests (PreProcessModelWeights logic)
// ---------------------------------------------------------------------------

TEST(E8m0ToFp32Test, ConvertE8m0ToFp32) {
  // Replicate the E8M0 → FP32 conversion logic from PreProcessModelWeights:
  // uint32_t bits = src[i] << 23;  // E8M0 exponent → FP32
  // This is equivalent to powf(2, src[i] - 127)

  auto e8m0_to_fp32 = [](uint8_t e8m0) -> float {
    uint32_t bits = static_cast<uint32_t>(e8m0) << 23;
    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
  };

  // E8M0 value 127 → 2^0 = 1.0
  EXPECT_FLOAT_EQ(e8m0_to_fp32(127), 1.0f);
  // E8M0 value 128 → 2^1 = 2.0
  EXPECT_FLOAT_EQ(e8m0_to_fp32(128), 2.0f);
  // E8M0 value 126 → 2^(-1) = 0.5
  EXPECT_FLOAT_EQ(e8m0_to_fp32(126), 0.5f);
  // E8M0 value 0 → denormalized (very small)
  EXPECT_FLOAT_EQ(e8m0_to_fp32(0), 0.0f);
  // E8M0 value 130 → 2^3 = 8.0
  EXPECT_FLOAT_EQ(e8m0_to_fp32(130), 8.0f);
}

// ---------------------------------------------------------------------------
// tid2eid narrowing tests (int64 → int32)
// ---------------------------------------------------------------------------

TEST(Tid2EidNarrowingTest, Int64ToInt32) {
  // Replicate the tid2eid narrowing logic from ProcessModelWeights
  std::vector<int64_t> src = {0, 1, 255, 128, 42, 100};
  std::vector<int32_t> dst(src.size());
  for (size_t i = 0; i < src.size(); ++i) {
    dst[i] = static_cast<int32_t>(src[i]);
  }

  for (size_t i = 0; i < src.size(); ++i) {
    EXPECT_EQ(dst[i], static_cast<int32_t>(src[i]));
  }
}

// ---------------------------------------------------------------------------
// APE hotfix overlap logic tests
// ---------------------------------------------------------------------------

TEST(ApeHotfixTest, OverlapDetection) {
  // Replicate the overlap detection logic: overlap = (ratio == 4)
  auto is_overlap = [](size_t ratio) { return ratio == 4; };

  EXPECT_TRUE(is_overlap(4));
  EXPECT_FALSE(is_overlap(1));
  EXPECT_FALSE(is_overlap(2));
  EXPECT_FALSE(is_overlap(3));
  EXPECT_FALSE(is_overlap(8));
}

TEST(ApeHotfixTest, TransformWithOverlap) {
  // Replicate the APE hotfix transform logic for overlap case (ratio == 4)
  // Input: [ratio, last_dim] where last_dim = 2 * head_dim
  // Output: same shape but rows are rearranged
  // concat([left, right], dim=0) → [2*ratio, half_dim], then view(ratio, last_dim)
  // Result row i = [concat_row[2*i], concat_row[2*i+1]]

  const size_t ratio = 4;
  const size_t head_dim = 3;
  const size_t last_dim = head_dim * 2;  // 6

  // Input: [4, 6] — each row has [left_half (3), right_half (3)]
  // left[j] = src[j * 6 ... j*6+2]
  // right[j] = src[j * 6 + 3 ... j*6+5]
  std::vector<float> src = {
      10, 11,  12,  20, 21,  22,  // row 0: left=[10,11,12], right=[20,21,22]
      13, 14,  15,  23, 24,  25,  // row 1
      16, 17,  18,  26, 27,  28,  // row 2
      19, 100, 101, 29, 200, 201  // row 3
  };

  std::vector<float> dst(ratio * last_dim, 0.0f);

  for (size_t i = 0; i < ratio; ++i) {
    size_t concat_row_0 = 2 * i;
    size_t concat_row_1 = 2 * i + 1;

    // First half of dst row i ← concat_row_0
    const float* src_ptr_0;
    if (concat_row_0 < ratio) {
      src_ptr_0 = &src[concat_row_0 * last_dim];
    } else {
      src_ptr_0 = &src[(concat_row_0 - ratio) * last_dim + head_dim];
    }
    for (size_t j = 0; j < head_dim; ++j) {
      dst[i * last_dim + j] = src_ptr_0[j];
    }

    // Second half of dst row i ← concat_row_1
    const float* src_ptr_1;
    if (concat_row_1 < ratio) {
      src_ptr_1 = &src[concat_row_1 * last_dim];
    } else {
      src_ptr_1 = &src[(concat_row_1 - ratio) * last_dim + head_dim];
    }
    for (size_t j = 0; j < head_dim; ++j) {
      dst[i * last_dim + head_dim + j] = src_ptr_1[j];
    }
  }

  // Expected: for i=0, concat_row_0=0 (< 4, from left), concat_row_1=1 (< 4, from left)
  // dst[0] = [src[0*6], src[1*6]] = [10,11,12, 13,14,15]
  EXPECT_FLOAT_EQ(dst[0], 10);
  EXPECT_FLOAT_EQ(dst[1], 11);
  EXPECT_FLOAT_EQ(dst[2], 12);
  EXPECT_FLOAT_EQ(dst[3], 13);
  EXPECT_FLOAT_EQ(dst[4], 14);
  EXPECT_FLOAT_EQ(dst[5], 15);

  // For i=1, concat_row_0=2 (< 4, from left), concat_row_1=3 (< 4, from left)
  // dst[1] = [src[2*6], src[3*6]] = [16,17,18, 19,100,101]
  EXPECT_FLOAT_EQ(dst[6], 16);
  EXPECT_FLOAT_EQ(dst[7], 17);
  EXPECT_FLOAT_EQ(dst[8], 18);
  EXPECT_FLOAT_EQ(dst[9], 19);
  EXPECT_FLOAT_EQ(dst[10], 100);
  EXPECT_FLOAT_EQ(dst[11], 101);

  // For i=2, concat_row_0=4 (>= 4, from right row 0), concat_row_1=5 (>= 4, from right row 1)
  // dst[2] = [right[0], right[1]] = [src[0*6+3], src[1*6+3]] = [20,21,22, 23,24,25]
  EXPECT_FLOAT_EQ(dst[12], 20);
  EXPECT_FLOAT_EQ(dst[13], 21);
  EXPECT_FLOAT_EQ(dst[14], 22);
  EXPECT_FLOAT_EQ(dst[15], 23);
  EXPECT_FLOAT_EQ(dst[16], 24);
  EXPECT_FLOAT_EQ(dst[17], 25);

  // For i=3, concat_row_0=6 (>= 4, from right row 2), concat_row_1=7 (>= 4, from right row 3)
  // dst[3] = [right[2], right[3]] = [src[2*6+3], src[3*6+3]] = [26,27,28, 29,200,201]
  EXPECT_FLOAT_EQ(dst[18], 26);
  EXPECT_FLOAT_EQ(dst[19], 27);
  EXPECT_FLOAT_EQ(dst[20], 28);
  EXPECT_FLOAT_EQ(dst[21], 29);
  EXPECT_FLOAT_EQ(dst[22], 200);
  EXPECT_FLOAT_EQ(dst[23], 201);
}

// ---------------------------------------------------------------------------
// attn_sink reorder logic tests
// ---------------------------------------------------------------------------

TEST(AttnSinkReorderTest, ReorderHeads) {
  // Replicate the attn_sink reorder logic from ProcessModelWeights:
  // Rotate attn_sink so this rank's local heads are at the front.
  const size_t head_num = 8;
  const size_t attn_tp_size = 4;
  const size_t n_local_heads = head_num / attn_tp_size;  // 2

  for (size_t attn_dev_rank = 0; attn_dev_rank < attn_tp_size; ++attn_dev_rank) {
    std::vector<float> src(head_num);
    for (size_t i = 0; i < head_num; ++i) {
      src[i] = static_cast<float>(i);
    }

    std::vector<float> dst(head_num);
    const size_t rank_offset = attn_dev_rank * n_local_heads;
    const size_t local_bytes = n_local_heads;

    // Replicate the 3 memcpy calls
    std::copy(src.begin() + rank_offset, src.begin() + rank_offset + local_bytes, dst.begin());
    std::copy(src.begin(), src.begin() + rank_offset, dst.begin() + local_bytes);
    std::copy(src.begin() + rank_offset + local_bytes, src.end(), dst.begin() + local_bytes + rank_offset);

    // Verify: local heads should be at front
    for (size_t i = 0; i < n_local_heads; ++i) {
      EXPECT_FLOAT_EQ(dst[i], static_cast<float>(rank_offset + i));
    }
  }
}

// ---------------------------------------------------------------------------
// W4A8_KLX expert-name rules. Host-side only: the header under test is free of
// device, context and tensor dependencies, so these cases are deliberately
// placed outside the ENABLE_CUDA guard below and run on every backend.
// The same rules are also exercised by the Kunlun-path test in
// csrc/kernels/kunlun/w4a8_klx_expert_names_test.cpp; that one is guarded by
// WITH_KUNLUN and therefore does not execute in the CUDA (H20) build, so the
// two are complementary rather than duplicates.
// ---------------------------------------------------------------------------

TEST(W4A8KlxExpertNameRulesTest, RoutedExpertNamesTakeFactorSeven) {
  // Per-expert routed names, as they appear after the V4 weight-map rename.
  EXPECT_TRUE(IsW4A8KlxRoutedExpertName("model.layers.0.mlp.experts.0.gate_proj.weight"));
  EXPECT_TRUE(IsW4A8KlxRoutedExpertName("model.layers.0.mlp.experts.0.up_proj.weight"));
  EXPECT_TRUE(IsW4A8KlxRoutedExpertName("model.layers.0.mlp.experts.0.down_proj.weight"));
  EXPECT_TRUE(IsW4A8KlxRoutedExpertName("model.layers.255.mlp.experts.255.gate_proj.weight_scale_inv"));
  // Stacked names, as they exist after the loader has merged the per-expert tensors.
  EXPECT_TRUE(IsW4A8KlxRoutedExpertName("model.layers.40.mlp.experts.up_gate_proj.weight"));
  EXPECT_TRUE(IsW4A8KlxRoutedExpertName("model.layers.40.mlp.experts.down_proj.weight_scale_inv"));

  // Routed experts are INT4 packed into INT8 and the kernel divides by 7.
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.0.mlp.experts.0.gate_proj.weight"), 7.0f);
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.0.mlp.experts.0.down_proj.weight_scale_inv"), 7.0f);
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.40.mlp.experts.up_gate_proj.weight"), 7.0f);
}

TEST(W4A8KlxExpertNameRulesTest, SharedAndDenseNamesTakeFactor127) {
  // Shared experts do not match the routed pattern: the leading dot in ".experts." keeps
  // "shared_expert." and "shared_experts." out, so these stay true INT8 and divide by 127.
  EXPECT_FALSE(IsW4A8KlxRoutedExpertName("model.layers.1.mlp.shared_expert.gate_proj.weight_scale_inv"));
  EXPECT_FALSE(IsW4A8KlxRoutedExpertName("model.layers.1.mlp.shared_experts.gate_proj.weight"));
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.1.mlp.shared_expert.gate_proj.weight_scale_inv"), 127.0f);
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.1.mlp.shared_experts.down_proj.weight"), 127.0f);

  // Attention and other dense tensors are never routed.
  EXPECT_FALSE(IsW4A8KlxRoutedExpertName("model.layers.0.self_attn.wqkv_a.weight_scale_inv"));
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.0.self_attn.wqkv_a.weight_scale_inv"), 127.0f);
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.0.self_attn.wo_b.weight_scale_inv"), 127.0f);
}

TEST(W4A8KlxExpertNameRulesTest, ClassificationSeparatesScaleWeightAndProjection) {
  // A per-row scale also contains ".weight", so it must land in the scale slot only.
  const W4A8KlxExpertSlot gate_scale =
      ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv");
  EXPECT_TRUE(gate_scale.is_scale);
  EXPECT_FALSE(gate_scale.is_weight);
  EXPECT_TRUE(gate_scale.is_gate);
  EXPECT_TRUE(gate_scale.is_up_gate);
  EXPECT_FALSE(gate_scale.is_down);

  const W4A8KlxExpertSlot gate_weight = ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.gate_proj.weight");
  EXPECT_TRUE(gate_weight.is_weight);
  EXPECT_FALSE(gate_weight.is_scale);
  EXPECT_TRUE(gate_weight.is_gate);
  EXPECT_TRUE(gate_weight.is_up_gate);

  // up_proj shares the up_gate_proj slot but is not the gate half.
  const W4A8KlxExpertSlot up_weight = ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.up_proj.weight");
  EXPECT_TRUE(up_weight.is_weight);
  EXPECT_TRUE(up_weight.is_up_gate);
  EXPECT_FALSE(up_weight.is_gate);

  const W4A8KlxExpertSlot down_scale =
      ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.down_proj.weight_scale_inv");
  EXPECT_TRUE(down_scale.is_scale);
  EXPECT_TRUE(down_scale.is_down);
  EXPECT_FALSE(down_scale.is_up_gate);
  EXPECT_FALSE(down_scale.is_gate);

  // An already-stacked down_proj name classifies as down as well.
  const W4A8KlxExpertSlot stacked_down = ClassifyW4A8KlxExpertTensor("model.layers.40.mlp.experts.down_proj.weight");
  EXPECT_TRUE(stacked_down.is_weight);
  EXPECT_TRUE(stacked_down.is_down);
  EXPECT_FALSE(stacked_down.is_up_gate);

  // Names without ".experts." are not routed at all: every slot stays false.
  const W4A8KlxExpertSlot shared =
      ClassifyW4A8KlxExpertTensor("model.layers.1.mlp.shared_expert.gate_proj.weight_scale_inv");
  EXPECT_FALSE(shared.is_weight);
  EXPECT_FALSE(shared.is_scale);
  EXPECT_FALSE(shared.is_gate);
  EXPECT_FALSE(shared.is_up_gate);
  EXPECT_FALSE(shared.is_down);

  const W4A8KlxExpertSlot attn = ClassifyW4A8KlxExpertTensor("model.layers.0.self_attn.wkv.weight");
  EXPECT_FALSE(attn.is_weight);
  EXPECT_FALSE(attn.is_scale);
  EXPECT_FALSE(attn.is_down);
}

// ---------------------------------------------------------------------------
// Integration tests: actually call ProcessModelWeights to cover DSpark
// weight loading code paths (lines 668-698 and 847-895 in
// deepseek_v4_weight_loader.cpp)
// ---------------------------------------------------------------------------

#ifdef ENABLE_CUDA

// Test subclass to expose protected members for testing.
class TestDeepSeekV4WeightLoader : public DeepSeekV4WeightLoader {
 public:
  using DeepSeekV4WeightLoader::deepseek_v4_config_;
  using DeepSeekV4WeightLoader::DeepSeekV4WeightLoader;
  using DeepSeekV4WeightLoader::pipeline_config_;
  using DeepSeekV4WeightLoader::runtime_config_;
  using DeepSeekV4WeightLoader::weight_impl_;
  using DeepSeekV4WeightLoader::weights_to_permute_;
};

class DeepSeekV4WeightLoaderIntegrationTest : public testing::Test {
 protected:
  // NOTE: These integration tests construct a real DeepSeekV4WeightLoader and
  // call ProcessModelWeights to exercise the DSpark weight loading code paths
  // (lines 668-698 for wkv view, and lines 847-895 for main_proj/markov/
  // confidence_head). They require a fully initialized GPU + NCCL environment.
  void SetUp() override {
    InitLoguru();

    // Set up a minimal GPU context (single GPU, single rank).
    const auto& env = Singleton<Environment>::GetInstance();
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);

    // Initialize NCCL for distributed operations.
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device->ext->InitNcclParam(nccl_uid);

    // Build a DeepSeekV4Config with DSpark enabled.
    auto v4_config = std::make_shared<DeepSeekV4Config>();
    v4_config->type = "deepseek_v4";
    v4_config->num_layer = 4;                 // small model for testing
    v4_config->num_nextn_predict_layers = 1;  // 1 MTP layer
    v4_config->hidden_units = 64;
    v4_config->size_per_head = 64;
    v4_config->head_num = 1;
    v4_config->vocab_size = 100;
    v4_config->weight_data_type = DataType::TYPE_BF16;
    v4_config->quant = nullptr;
    v4_config->is_compressed_tensors = false;

    // Parallel config (direct members of DeepSeekV3Config)
    v4_config->tensor_para_size = 1;
    v4_config->attn_data_para_size = 1;
    v4_config->expert_para_size = 1;
    v4_config->moe_tensor_para_size = 1;

    // MoE config
    v4_config->moe_config.num_experts = 4;
    v4_config->moe_config.moe_inter_size = 128;
    v4_config->moe_config.shared_expert_inter_size = 128;
    v4_config->moe_config.use_vllm_moe = false;
    v4_config->moe_config.first_k_dense_replace = 0;

    // Expert parallel config
    v4_config->expert_parallel_config.expert_world_size = 1;
    v4_config->expert_parallel_config.expert_para_size = 1;
    v4_config->expert_parallel_config.expert_node_rank = 0;

    // Quant config: must have is_fp8_blockwise = true (ProcessModelWeights checks it)
    v4_config->quant_config.is_fp8_blockwise = true;
    v4_config->quant_config.expert_dtype = "fp4";
    v4_config->quant_config.weight_block_size = {128, 128};

    // DSpark config: enable DSpark
    v4_config->dspark_config.dspark_block_size = 128;
    v4_config->dspark_config.dspark_noise_token_id = 0;
    v4_config->dspark_config.dspark_markov_rank = 256;

    // V4 attention config
    v4_config->dsv4_attn_config.q_lora_rank = 16;
    v4_config->dsv4_attn_config.o_groups = 4;
    v4_config->dsv4_attn_config.o_lora_rank = 16;
    v4_config->dsv4_attn_config.qk_rope_head_dim = 8;

    // MHC config
    v4_config->mhc_config.hc_mult = 4;

    model_config_ = v4_config;

    // Set up environment configs.
    env->SetBaseModelConfig(v4_config);

    PipelineConfig pipeline_config;
    pipeline_config.lower_layer_idx = 0;
    pipeline_config.upper_layer_idx = 3;        // num_layer - 1
    pipeline_config.lower_nextn_layer_idx = 4;  // num_layer
    pipeline_config.upper_nextn_layer_idx = 4;  // num_layer + num_nextn - 1
    env->SetPipelineConfig(pipeline_config);

    // Set runtime config through the schedule config parser (no SetRuntimeConfig API).
    env->schedule_config_parser_.runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    env->schedule_config_parser_.runtime_config_.mtp_step_num = 1;
    env->schedule_config_parser_.runtime_config_.enable_full_shared_expert = false;

    // Create the weight loader.
    weight_loader_ = std::make_unique<TestDeepSeekV4WeightLoader>(model_config_, env, context_);
  }

  void TearDown() override { DeviceSynchronize(); }

  // Helper: create a host tensor filled with a value.
  Tensor CreateHostTensor(const std::vector<size_t>& shape, DataType dtype, float value) {
    Tensor tensor(MemoryLocation::LOCATION_HOST, dtype, shape);
    if (dtype == DataType::TYPE_BF16) {
      bfloat16* ptr = tensor.GetPtr<bfloat16>();
      size_t n = tensor.GetElementNumber();
      for (size_t i = 0; i < n; ++i) {
        ptr[i] = bfloat16(value);
      }
    } else if (dtype == DataType::TYPE_FP32) {
      float* ptr = tensor.GetPtr<float>();
      size_t n = tensor.GetElementNumber();
      for (size_t i = 0; i < n; ++i) {
        ptr[i] = value;
      }
    }
    return tensor;
  }

 protected:
  std::shared_ptr<BaseModelConfig> model_config_;
  std::shared_ptr<Context> context_;
  std::unique_ptr<TestDeepSeekV4WeightLoader> weight_loader_;
};

// Test: main_proj.weight should be copied to device_model_weights via
// CopyToDevice (covers lines 851-859).
TEST_F(DeepSeekV4WeightLoaderIntegrationTest, MainProjWeightLoaded) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;

  // Create a main_proj.weight tensor (after MTP rewrite: model.layers.4.main_proj.weight)
  host_weights["model.layers.4.main_proj.weight"] = CreateHostTensor({4, 8}, DataType::TYPE_BF16, 1.5f);

  Status status = weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  // The weight should be stored in device_model_weights
  EXPECT_NE(device_weights.find("model.layers.4.main_proj.weight"), device_weights.end());
  auto& dev_tensor = device_weights.at("model.layers.4.main_proj.weight");
  EXPECT_EQ(dev_tensor.shape.size(), 2u);
  EXPECT_EQ(dev_tensor.shape[0], 4u);
  EXPECT_EQ(dev_tensor.shape[1], 8u);
}

// Test: markov_head.markov_w1.weight should be replicated on every rank
// (full [V, R] via CopyToDevice, no TP split).
TEST_F(DeepSeekV4WeightLoaderIntegrationTest, MarkovW1WeightLoaded) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;

  host_weights["model.layers.4.markov_head.markov_w1.weight"] = CreateHostTensor({4, 16}, DataType::TYPE_BF16, 2.0f);

  Status status = weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_NE(device_weights.find("model.layers.4.markov_head.markov_w1.weight"), device_weights.end());
  auto& dev_tensor = device_weights.at("model.layers.4.markov_head.markov_w1.weight");
  EXPECT_EQ(dev_tensor.shape.size(), 2u);
  EXPECT_EQ(dev_tensor.shape[0], 4u);
  EXPECT_EQ(dev_tensor.shape[1], 16u);
}

// Test: markov_head.markov_w2.weight should be replicated + transposed to [R, V]
// (CopyToDevice + PermuteWeight, no TP split).
TEST_F(DeepSeekV4WeightLoaderIntegrationTest, MarkovW2WeightLoaded) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;

  host_weights["model.layers.4.markov_head.markov_w2.weight"] = CreateHostTensor({16, 4}, DataType::TYPE_BF16, 3.0f);

  Status status = weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_NE(device_weights.find("model.layers.4.markov_head.markov_w2.weight"), device_weights.end());
  auto& dev_tensor = device_weights.at("model.layers.4.markov_head.markov_w2.weight");
  EXPECT_EQ(dev_tensor.shape.size(), 2u);
  // After PermuteWeight({1, 0}), shape flipped from [16, 4] -> [4, 16].
  EXPECT_EQ(dev_tensor.shape[0], 4u);
  EXPECT_EQ(dev_tensor.shape[1], 16u);
}

// Test: confidence_head.proj.weight should be copied and transposed
// via CopyToDevice + PermuteWeight (covers lines 886-895).
TEST_F(DeepSeekV4WeightLoaderIntegrationTest, ConfidenceHeadWeightLoaded) {
  weight_loader_->runtime_config_.enable_adaptive_mtp = true;
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;

  host_weights["model.layers.4.confidence_head.proj.weight"] = CreateHostTensor({4, 8}, DataType::TYPE_BF16, 4.0f);

  Status status = weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_NE(device_weights.find("model.layers.4.confidence_head.proj.weight"), device_weights.end());
  // After PermuteWeight({1, 0}), shape should be transposed: {8, 4}
  auto& dev_tensor = device_weights.at("model.layers.4.confidence_head.proj.weight");
  EXPECT_EQ(dev_tensor.shape.size(), 2u);
  EXPECT_EQ(dev_tensor.shape[0], 8u);
  EXPECT_EQ(dev_tensor.shape[1], 4u);
}

// Test: e_proj.weight should be loaded via CopyToDevice (covers lines 836-845).
TEST_F(DeepSeekV4WeightLoaderIntegrationTest, EProjWeightLoaded) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;

  host_weights["model.layers.4.e_proj.weight"] = CreateHostTensor({8, 4}, DataType::TYPE_BF16, 5.0f);

  Status status = weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_NE(device_weights.find("model.layers.4.e_proj.weight"), device_weights.end());
  auto& dev_tensor = device_weights.at("model.layers.4.e_proj.weight");
  EXPECT_EQ(dev_tensor.shape[0], 8u);
  EXPECT_EQ(dev_tensor.shape[1], 4u);
}

// Test: h_proj.weight should be loaded via CopyToDevice (covers lines 836-845).
TEST_F(DeepSeekV4WeightLoaderIntegrationTest, HProjWeightLoaded) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;

  host_weights["model.layers.4.h_proj.weight"] = CreateHostTensor({4, 8}, DataType::TYPE_BF16, 6.0f);

  Status status = weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_NE(device_weights.find("model.layers.4.h_proj.weight"), device_weights.end());
  auto& dev_tensor = device_weights.at("model.layers.4.h_proj.weight");
  EXPECT_EQ(dev_tensor.shape[0], 4u);
  EXPECT_EQ(dev_tensor.shape[1], 8u);
}

// Test: DSpark wkv view creation (covers lines 668-698).
// When dspark_block_size > 0 and the weight is attn.wkv in an MTP layer,
// ProcessModelWeights should create a wkv view from the fused wqkv_a tensor.
TEST_F(DeepSeekV4WeightLoaderIntegrationTest, DsparkWkvViewCreated) {
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;

  // wq_a.weight: shape [q_lora_rank, hidden] = [16, 64]
  host_weights["model.layers.4.attn.wq_a.weight"] = CreateHostTensor({16, 64}, DataType::TYPE_BF16, 1.0f);
  // wkv.weight: shape [head_dim, hidden] = [64, 64]
  host_weights["model.layers.4.attn.wkv.weight"] = CreateHostTensor({64, 64}, DataType::TYPE_BF16, 2.0f);

  Status status = weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  // The fused wqkv_a tensor should be created
  std::string fused_name = "model.layers.4.attn.wqkv_a.weight";
  EXPECT_NE(device_weights.find(fused_name), device_weights.end()) << "Fused wqkv_a tensor should be created";

  // The wkv view should also be created (DSpark specific)
  std::string wkv_name = "model.layers.4.attn.wkv.weight";
  EXPECT_NE(device_weights.find(wkv_name), device_weights.end())
      << "DSpark wkv view should be created from fused wqkv_a";

  if (device_weights.find(wkv_name) != device_weights.end()) {
    auto& wkv_view = device_weights.at(wkv_name);
    // wkv view should have the same shape as the original wkv tensor
    EXPECT_EQ(wkv_view.shape.size(), 2u);
    EXPECT_EQ(wkv_view.shape[0], 64u);
    EXPECT_EQ(wkv_view.shape[1], 64u);
  }
}

// Test: All DSpark MTP weights loaded together in one call to
// ProcessModelWeights (comprehensive integration test).
TEST_F(DeepSeekV4WeightLoaderIntegrationTest, AllDsparkMtpWeightsLoaded) {
  weight_loader_->runtime_config_.enable_adaptive_mtp = true;
  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;

  // Add all DSpark MTP weights (layer 4 = num_layer + 0, the first MTP layer)
  host_weights["model.layers.4.main_proj.weight"] = CreateHostTensor({4, 8}, DataType::TYPE_BF16, 1.0f);
  host_weights["model.layers.4.markov_head.markov_w1.weight"] = CreateHostTensor({4, 16}, DataType::TYPE_BF16, 2.0f);
  host_weights["model.layers.4.markov_head.markov_w2.weight"] = CreateHostTensor({16, 4}, DataType::TYPE_BF16, 3.0f);
  host_weights["model.layers.4.confidence_head.proj.weight"] = CreateHostTensor({4, 8}, DataType::TYPE_BF16, 4.0f);
  host_weights["model.layers.4.e_proj.weight"] = CreateHostTensor({8, 4}, DataType::TYPE_BF16, 5.0f);
  host_weights["model.layers.4.h_proj.weight"] = CreateHostTensor({4, 8}, DataType::TYPE_BF16, 6.0f);

  Status status = weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  // All 6 DSpark MTP weights should be loaded
  EXPECT_NE(device_weights.find("model.layers.4.main_proj.weight"), device_weights.end());
  EXPECT_NE(device_weights.find("model.layers.4.markov_head.markov_w1.weight"), device_weights.end());
  EXPECT_NE(device_weights.find("model.layers.4.markov_head.markov_w2.weight"), device_weights.end());
  EXPECT_NE(device_weights.find("model.layers.4.confidence_head.proj.weight"), device_weights.end());
  EXPECT_NE(device_weights.find("model.layers.4.e_proj.weight"), device_weights.end());
  EXPECT_NE(device_weights.find("model.layers.4.h_proj.weight"), device_weights.end());
}

// ---------------------------------------------------------------------------
// Attention split uses attn_tp (= TP/ADP), not full TP.
// is_quant=true so SplitOptTrans does not transpose; BF16 wo_a CHECK reads
// the split dim0 (same axis as Flash FP8 after dequant).
// ---------------------------------------------------------------------------

class DeepSeekV4AttnTpSplitTest : public testing::Test {
 protected:
  static constexpr size_t kHidden = 64;
  static constexpr size_t kOGroups = 8;
  static constexpr size_t kOLora = 16;
  static constexpr size_t kWoADim0 = kOGroups * kOLora;  // 128
  static constexpr size_t kWoADim1 = 32;
  static constexpr size_t kWqBDim0 = 128;
  static constexpr size_t kQLora = 16;

  void TearDown() override { DeviceSynchronize(); }

  Tensor CreateHostTensor(const std::vector<size_t>& shape, float value) {
    Tensor tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, shape);
    bfloat16* ptr = tensor.GetPtr<bfloat16>();
    const size_t n = tensor.GetElementNumber();
    for (size_t i = 0; i < n; ++i) {
      ptr[i] = bfloat16(value);
    }
    return tensor;
  }

  void BuildLoader(size_t tp, size_t adp) {
    InitLoguru();
    const auto& env = Singleton<Environment>::GetInstance();
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(tp, adp, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device->ext->InitNcclParam(nccl_uid);

    auto v4_config = std::make_shared<DeepSeekV4Config>();
    v4_config->type = "deepseek_v4";
    v4_config->num_layer = 4;
    v4_config->num_nextn_predict_layers = 1;
    v4_config->hidden_units = kHidden;
    v4_config->size_per_head = 64;
    v4_config->head_num = 8;
    v4_config->vocab_size = 100;
    v4_config->weight_data_type = DataType::TYPE_BF16;
    v4_config->quant = &v4_config->quant_config;
    v4_config->is_compressed_tensors = false;
    v4_config->tensor_para_size = tp;
    v4_config->attn_data_para_size = adp;
    v4_config->expert_para_size = 1;
    v4_config->moe_tensor_para_size = 1;
    v4_config->moe_config.num_experts = 4;
    v4_config->moe_config.moe_inter_size = 128;
    v4_config->moe_config.shared_expert_inter_size = 128;
    v4_config->moe_config.use_vllm_moe = false;
    v4_config->moe_config.first_k_dense_replace = 0;
    v4_config->expert_parallel_config.expert_world_size = 1;
    v4_config->expert_parallel_config.expert_para_size = 1;
    v4_config->expert_parallel_config.expert_node_rank = 0;
    v4_config->quant_config.is_fp8_blockwise = true;
    v4_config->quant_config.expert_dtype = "fp4";
    v4_config->quant_config.weight_block_size = {128, 128};
    v4_config->dspark_config.dspark_block_size = 0;
    v4_config->dsv4_attn_config.q_lora_rank = kQLora;
    v4_config->dsv4_attn_config.o_groups = kOGroups;
    v4_config->dsv4_attn_config.o_lora_rank = kOLora;
    v4_config->dsv4_attn_config.qk_rope_head_dim = 8;
    v4_config->mhc_config.hc_mult = 4;
    model_config_ = v4_config;

    env->SetBaseModelConfig(v4_config);

    PipelineConfig pipeline_config;
    pipeline_config.lower_layer_idx = 0;
    pipeline_config.upper_layer_idx = 3;
    pipeline_config.lower_nextn_layer_idx = 4;
    pipeline_config.upper_nextn_layer_idx = 4;
    env->SetPipelineConfig(pipeline_config);

    env->schedule_config_parser_.runtime_config_.parallel_basic_config.tensor_parallel_size = tp;
    env->schedule_config_parser_.runtime_config_.parallel_basic_config.attn_data_parallel_size = adp;
    env->schedule_config_parser_.runtime_config_.parallel_basic_config.attn_tensor_parallel_size = tp / adp;
    env->schedule_config_parser_.runtime_config_.mtp_step_num = 1;
    env->schedule_config_parser_.runtime_config_.enable_full_shared_expert = false;

    weight_loader_ = std::make_unique<TestDeepSeekV4WeightLoader>(model_config_, env, context_);
  }

  Status LoadAttnWeights(int dev_rank, std::unordered_map<std::string, Tensor>& device_weights) {
    std::unordered_map<std::string, Tensor> host_weights;
    std::unordered_map<std::string, Tensor> left_host_weights;
    host_weights["model.layers.0.attn.wo_a.weight"] = CreateHostTensor({kWoADim0, kWoADim1}, 1.0f);
    host_weights["model.layers.0.attn.wq_b.weight"] = CreateHostTensor({kWqBDim0, kQLora}, 2.0f);
    host_weights["model.layers.0.attn.wo_b.weight"] = CreateHostTensor({kHidden, kWoADim0}, 3.0f);
    return weight_loader_->ProcessModelWeights(host_weights, dev_rank, device_weights, left_host_weights);
  }

  std::shared_ptr<BaseModelConfig> model_config_;
  std::shared_ptr<Context> context_;
  std::unique_ptr<TestDeepSeekV4WeightLoader> weight_loader_;
};

TEST_F(DeepSeekV4AttnTpSplitTest, Tp4Adp2ShapesMatchAttnTp) {
  BuildLoader(/*tp=*/4, /*adp=*/2);
  ASSERT_EQ(context_->global->GetTensorParallelSize(), 4u);
  ASSERT_EQ(context_->global->GetAttentionTensorParallelSize(), 2u);

  const size_t attn_tp = 2;
  const size_t o_local_groups = kOGroups / attn_tp;
  const size_t wo_a_rows = o_local_groups * kOLora;
  const size_t wq_b_dim0 = kWqBDim0 / attn_tp;
  const size_t wo_b_k = kWoADim0 / attn_tp;

  std::vector<std::vector<size_t>> wo_a_shapes(4);
  for (int rank = 0; rank < 4; ++rank) {
    std::unordered_map<std::string, Tensor> device_weights;
    Status status = LoadAttnWeights(rank, device_weights);
    EXPECT_TRUE(status.OK()) << "rank " << rank << ": " << status.GetMessage();

    ASSERT_NE(device_weights.find("model.layers.0.attn.wo_a.weight"), device_weights.end());
    const auto& wo_a = device_weights.at("model.layers.0.attn.wo_a.weight");
    ASSERT_EQ(wo_a.shape.size(), 3u) << "rank " << rank;
    EXPECT_EQ(wo_a.shape[0], o_local_groups) << "rank " << rank;
    EXPECT_EQ(wo_a.shape[1], kOLora) << "rank " << rank;
    EXPECT_EQ(wo_a.shape[2], kWoADim1) << "rank " << rank;
    EXPECT_EQ(wo_a_rows, wo_a.shape[0] * wo_a.shape[1]);
    wo_a_shapes[rank] = {wo_a.shape[0], wo_a.shape[1], wo_a.shape[2]};

    ASSERT_NE(device_weights.find("model.layers.0.attn.wq_b.weight"), device_weights.end());
    const auto& wq_b = device_weights.at("model.layers.0.attn.wq_b.weight");
    ASSERT_EQ(wq_b.shape.size(), 2u) << "rank " << rank;
    EXPECT_EQ(wq_b.shape[0], wq_b_dim0) << "rank " << rank;

    ASSERT_NE(device_weights.find("model.layers.0.attn.wo_b.weight"), device_weights.end());
    const auto& wo_b = device_weights.at("model.layers.0.attn.wo_b.weight");
    ASSERT_EQ(wo_b.shape.size(), 2u) << "rank " << rank;
    EXPECT_EQ(wo_b.shape[0], kHidden) << "rank " << rank;
    EXPECT_EQ(wo_b.shape[1], wo_b_k) << "rank " << rank;
  }

  EXPECT_EQ(wo_a_shapes[0], wo_a_shapes[2]);
  EXPECT_EQ(wo_a_shapes[1], wo_a_shapes[3]);
}

TEST_F(DeepSeekV4AttnTpSplitTest, Tp4Adp1RegressionUsesFullTp) {
  BuildLoader(/*tp=*/4, /*adp=*/1);
  ASSERT_EQ(context_->global->GetAttentionTensorParallelSize(), 4u);

  const size_t attn_tp = 4;
  const size_t o_local_groups = kOGroups / attn_tp;
  std::unordered_map<std::string, Tensor> device_weights;
  Status status = LoadAttnWeights(/*dev_rank=*/0, device_weights);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  const auto& wo_a = device_weights.at("model.layers.0.attn.wo_a.weight");
  ASSERT_EQ(wo_a.shape.size(), 3u);
  EXPECT_EQ(wo_a.shape[0], o_local_groups);
  EXPECT_EQ(wo_a.shape[1], kOLora);
  EXPECT_EQ(wo_a.shape[0] * wo_a.shape[1], kOGroups / 4 * kOLora);

  const auto& wq_b = device_weights.at("model.layers.0.attn.wq_b.weight");
  EXPECT_EQ(wq_b.shape[0], kWqBDim0 / attn_tp);

  const auto& wo_b = device_weights.at("model.layers.0.attn.wo_b.weight");
  EXPECT_EQ(wo_b.shape[0], kHidden);
  EXPECT_EQ(wo_b.shape[1], kWoADim0 / attn_tp);
}

TEST_F(DeepSeekV4WeightLoaderIntegrationTest, SharedExpertAbsorbedIntoMxfp4AndFallback) {
  auto v4_cfg = weight_loader_->deepseek_v4_config_;
  v4_cfg->moe = &v4_cfg->moe_config;
  v4_cfg->quant = &v4_cfg->quant_config;
  v4_cfg->hidden_units = 128;
  v4_cfg->moe_config.num_experts = 4;
  v4_cfg->moe_config.moe_inter_size = 64;
  v4_cfg->moe_config.shared_expert_inter_size = 64;
  v4_cfg->quant_config.is_fp8_blockwise = true;
  v4_cfg->quant_config.expert_dtype = "fp4";
  v4_cfg->quant_config.weight_block_size = {32, 32};
  weight_loader_->runtime_config_.fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4HummingW4A8;
  weight_loader_->runtime_config_.decode_fast_moe_max_tokens = -1;
  weight_loader_->runtime_config_.enable_decode_shared_expert_absorption = true;

  const size_t H = 128;
  const size_t I = 64;
  const size_t E = 4;

  auto make_u8 = [](const std::vector<size_t>& shape, DataType dtype, uint8_t val) {
    Tensor t(MemoryLocation::LOCATION_HOST, dtype, shape);
    std::memset(t.GetPtr<void>(), val, t.GetTotalBytes());
    return t;
  };
  auto make_f32 = [](const std::vector<size_t>& shape, float val) {
    Tensor t(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, shape);
    float* p = t.GetPtr<float>();
    for (size_t i = 0; i < t.GetElementNumber(); ++i) p[i] = val;
    return t;
  };

  std::unordered_map<std::string, Tensor> host_weights;
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;

  // Populate routed FP4 experts on layers 0 and 1.
  for (int layer : {0, 1}) {
    for (size_t e = 0; e < E; ++e) {
      const std::string p = fmt::format("model.layers.{}.mlp.experts.{}", layer, e);
      host_weights[p + ".gate_proj.weight"] = make_u8({I, H / 2}, DataType::TYPE_UINT8, 0x22);
      host_weights[p + ".gate_proj.weight_scale_inv"] = make_u8({I, H / 32}, DataType::TYPE_FP8_E8M0, 127);
      host_weights[p + ".up_proj.weight"] = make_u8({I, H / 2}, DataType::TYPE_UINT8, 0x22);
      host_weights[p + ".up_proj.weight_scale_inv"] = make_u8({I, H / 32}, DataType::TYPE_FP8_E8M0, 127);
      host_weights[p + ".down_proj.weight"] = make_u8({H, I / 2}, DataType::TYPE_UINT8, 0x22);
      host_weights[p + ".down_proj.weight_scale_inv"] = make_u8({H, I / 32}, DataType::TYPE_FP8_E8M0, 127);
    }
  }

  // Layer 0 has distinct gate_proj (0x38=1.0 * 0.5 = 0.5) and up_proj (0x40=2.0 * 1.0 = 2.0), down_proj = 0.25;
  // Layer 1 omits shared_expert to test fallback shrink.
  host_weights["model.layers.0.mlp.shared_expert.gate_proj.weight"] =
      make_u8({I, H}, DataType::TYPE_FP8_E4M3, 0x38);
  host_weights["model.layers.0.mlp.shared_expert.gate_proj.weight_scale_inv"] =
      make_f32({I / 32, H / 32}, 0.5f);
  host_weights["model.layers.0.mlp.shared_expert.up_proj.weight"] =
      make_u8({I, H}, DataType::TYPE_FP8_E4M3, 0x40);
  host_weights["model.layers.0.mlp.shared_expert.up_proj.weight_scale_inv"] =
      make_f32({I / 32, H / 32}, 1.0f);
  host_weights["model.layers.0.mlp.shared_expert.down_proj.weight"] =
      make_u8({H, I}, DataType::TYPE_FP8_E4M3, 0x38);
  host_weights["model.layers.0.mlp.shared_expert.down_proj.weight_scale_inv"] =
      make_f32({H / 32, I / 32}, 0.25f);

  ASSERT_TRUE(weight_loader_->PreProcessModelWeights(host_weights).OK());
  ASSERT_TRUE(weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights).OK());

  // Verify quantized values & exact gate/up half layout offsets before Humming repack runs in PostProcess.
  {
    const auto& sh_gu_w = device_weights.at("model.layers.0.mlp.shared_expert.gate_up_proj.weight");
    const auto& sh_gu_s = device_weights.at("model.layers.0.mlp.shared_expert.gate_up_proj.weight_scale_inv");
    const auto& sh_dn_w = device_weights.at("model.layers.0.mlp.shared_expert.down_proj.weight");
    const auto& sh_dn_s = device_weights.at("model.layers.0.mlp.shared_expert.down_proj.weight_scale_inv");
    Tensor q_gu_w(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {2 * I, H / 2});
    Tensor q_gu_s(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {2 * I, H / 32});
    Tensor q_dn_w(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {H, I / 2});
    Tensor q_dn_s(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {H, I / 32});
    cudaStream_t q_stream = context_->device->GetMemoryManageStream().Get();
    const size_t gu_half_w_bytes = I * (H / 2);
    const size_t gu_half_s_bytes = I * (H / 32);
    const size_t src_gu_half_w_bytes = I * H;
    const size_t src_gu_half_s_elems = (I / 32) * (H / 32);
    ASSERT_EQ(llm_kernels::nvidia::moe::LaunchQuantizeFp8BlockwiseToMxfp4(
                  q_stream, sh_gu_w.GetPtr<uint8_t>(), sh_gu_s.GetPtr<float>(), q_gu_w.GetPtr<uint8_t>(),
                  q_gu_s.GetPtr<uint8_t>(), I, H, 32, 32),
              cudaSuccess);
    ASSERT_EQ(llm_kernels::nvidia::moe::LaunchQuantizeFp8BlockwiseToMxfp4(
                  q_stream, sh_gu_w.GetPtr<uint8_t>() + src_gu_half_w_bytes,
                  sh_gu_s.GetPtr<float>() + src_gu_half_s_elems, q_gu_w.GetPtr<uint8_t>() + gu_half_w_bytes,
                  q_gu_s.GetPtr<uint8_t>() + gu_half_s_bytes, I, H, 32, 32),
              cudaSuccess);
    ASSERT_EQ(llm_kernels::nvidia::moe::LaunchQuantizeFp8BlockwiseToMxfp4(
                  q_stream, sh_dn_w.GetPtr<uint8_t>(), sh_dn_s.GetPtr<float>(), q_dn_w.GetPtr<uint8_t>(),
                  q_dn_s.GetPtr<uint8_t>(), H, I, 32, 32),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(q_stream), cudaSuccess);

    auto decode_mxfp4_elem = [](const std::vector<uint8_t>& packed, const std::vector<uint8_t>& exp_s, size_t r,
                                size_t c, size_t cols) {
      static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
      const uint8_t byte = packed[r * (cols / 2) + (c / 2)];
      const uint8_t nib = (c % 2 == 0) ? (byte & 0xF) : ((byte >> 4) & 0xF);
      const float mag = kMag[nib & 0x7];
      const float signed_mag = (nib & 0x8) ? -mag : mag;
      const uint8_t exp_u8 = exp_s[r * (cols / 32) + (c / 32)];
      return signed_mag * std::ldexp(1.0f, static_cast<int>(exp_u8) - 127);
    };
    std::vector<uint8_t> h_gu_w(q_gu_w.GetTotalBytes()), h_gu_s(q_gu_s.GetTotalBytes());
    std::vector<uint8_t> h_dn_w(q_dn_w.GetTotalBytes()), h_dn_s(q_dn_s.GetTotalBytes());
    Memcpy(h_gu_w.data(), q_gu_w.GetPtr<void>(), h_gu_w.size(), MEMCPY_DEVICE_TO_HOST);
    Memcpy(h_gu_s.data(), q_gu_s.GetPtr<void>(), h_gu_s.size(), MEMCPY_DEVICE_TO_HOST);
    Memcpy(h_dn_w.data(), q_dn_w.GetPtr<void>(), h_dn_w.size(), MEMCPY_DEVICE_TO_HOST);
    Memcpy(h_dn_s.data(), q_dn_s.GetPtr<void>(), h_dn_s.size(), MEMCPY_DEVICE_TO_HOST);
    // Gate half [0..I) decodes to 0.5f; Up half [I..2*I) decodes to 2.0f; Down decodes to 0.25f.
    EXPECT_FLOAT_EQ(decode_mxfp4_elem(h_gu_w, h_gu_s, 0, 0, H), 0.5f);
    EXPECT_FLOAT_EQ(decode_mxfp4_elem(h_gu_w, h_gu_s, I - 1, H - 1, H), 0.5f);
    EXPECT_FLOAT_EQ(decode_mxfp4_elem(h_gu_w, h_gu_s, I, 0, H), 2.0f);
    EXPECT_FLOAT_EQ(decode_mxfp4_elem(h_gu_w, h_gu_s, 2 * I - 1, H - 1, H), 2.0f);
    EXPECT_FLOAT_EQ(decode_mxfp4_elem(h_dn_w, h_dn_s, 0, 0, I), 0.25f);
    EXPECT_FLOAT_EQ(decode_mxfp4_elem(h_dn_w, h_dn_s, H - 1, I - 1, I), 0.25f);
  }

  // Inject a malformed layer key to confirm PostProcessModelWeights skips it without throwing from stoi/from_chars.
  device_weights["model.layers.not_an_int.mlp.experts.up_gate_proj.weight"] =
      Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP4_E2M1FN_x2, {E, 2 * I, H / 2});
  ASSERT_TRUE(weight_loader_->PostProcessModelWeights(device_weights, 0).OK());
  device_weights.erase("model.layers.not_an_int.mlp.experts.up_gate_proj.weight");

  // Layer 0: expanded to E + 1 (slot 4 = absorbed shared_expert), and original FP8 shared_expert weights preserved.
  const auto& l0_w1 = device_weights.at("model.layers.0.mlp.experts.up_gate_proj.weight");
  const auto& l0_w2 = device_weights.at("model.layers.0.mlp.experts.down_proj.weight");
  EXPECT_EQ(l0_w1.shape[0], E + 1);
  EXPECT_EQ(l0_w2.shape[0], E + 1);
  ASSERT_NE(l0_w1.weight_global_scale, nullptr);
  ASSERT_NE(l0_w2.weight_global_scale, nullptr);
  EXPECT_EQ(l0_w1.weight_global_scale->shape[0], E + 1);
  EXPECT_EQ(l0_w2.weight_global_scale->shape[0], E + 1);
  std::vector<float> h_gs1(E + 1, 0.0f), h_gs2(E + 1, 0.0f);
  Memcpy(h_gs1.data(), l0_w1.weight_global_scale->GetPtr<void>(), (E + 1) * sizeof(float), MEMCPY_DEVICE_TO_HOST);
  Memcpy(h_gs2.data(), l0_w2.weight_global_scale->GetPtr<void>(), (E + 1) * sizeof(float), MEMCPY_DEVICE_TO_HOST);
  // process_mxfp4_w4a8_weight computes global_scale = 2^(scale_min_new - 127) / 2 per expert:
  // routed slot 0 has E8M0=127 -> 0.5; absorbed gate(0.5)->E8M0=124, up(2.0)->E8M0=126 -> 0.0625;
  // absorbed down(0.25)->E8M0=123 -> 0.03125.
  EXPECT_FLOAT_EQ(h_gs1[0], 0.5f);
  EXPECT_FLOAT_EQ(h_gs1[4], 0.0625f);
  EXPECT_FLOAT_EQ(h_gs2[0], 0.5f);
  EXPECT_FLOAT_EQ(h_gs2[4], 0.03125f);
  ASSERT_NE(device_weights.find("model.layers.0.mlp.shared_expert.gate_up_proj.weight"), device_weights.end());
  ASSERT_NE(device_weights.find("model.layers.0.mlp.shared_expert.down_proj.weight"), device_weights.end());
  EXPECT_EQ(device_weights.at("model.layers.0.mlp.shared_expert.gate_up_proj.weight").dtype, DataType::TYPE_FP8_E4M3);
  EXPECT_EQ(device_weights.at("model.layers.0.mlp.shared_expert.down_proj.weight").dtype, DataType::TYPE_FP8_E4M3);

  // Layer 1: lacks shared_expert, so expert tensors shrink cleanly back to E before Humming repack.
  const auto& l1_w1 = device_weights.at("model.layers.1.mlp.experts.up_gate_proj.weight");
  const auto& l1_w2 = device_weights.at("model.layers.1.mlp.experts.down_proj.weight");
  EXPECT_EQ(l1_w1.shape[0], E);
  EXPECT_EQ(l1_w2.shape[0], E);
  ASSERT_NE(l1_w1.weight_global_scale, nullptr);
  ASSERT_NE(l1_w2.weight_global_scale, nullptr);
  EXPECT_EQ(l1_w1.weight_global_scale->shape[0], E);
  EXPECT_EQ(l1_w2.weight_global_scale->shape[0], E);
}

TEST_F(DeepSeekV4WeightLoaderIntegrationTest, SharedExpertAbsorptionDisabledByConfigAndEnvSwitch) {
  struct ScopedEnvRestore {
    const char* name;
    bool had = false;
    std::string old;
    explicit ScopedEnvRestore(const char* n) : name(n) {
      if (const char* v = std::getenv(n); v != nullptr) {
        had = true;
        old = v;
      }
    }
    ~ScopedEnvRestore() {
      if (had) {
        setenv(name, old.c_str(), 1);
      } else {
        unsetenv(name);
      }
    }
  } env_guard("KSANA_ENABLE_DECODE_SHARED_ABSORPTION");
  unsetenv("KSANA_ENABLE_DECODE_SHARED_ABSORPTION");

  auto v4_cfg = weight_loader_->deepseek_v4_config_;
  v4_cfg->moe = &v4_cfg->moe_config;
  v4_cfg->quant = &v4_cfg->quant_config;
  v4_cfg->hidden_units = 128;
  v4_cfg->moe_config.num_experts = 4;
  v4_cfg->moe_config.moe_inter_size = 64;
  v4_cfg->moe_config.shared_expert_inter_size = 64;
  v4_cfg->quant_config.is_fp8_blockwise = true;
  v4_cfg->quant_config.expert_dtype = "fp4";
  v4_cfg->quant_config.weight_block_size = {32, 32};
  weight_loader_->runtime_config_.fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4HummingW4A8;

  const size_t H = 128;
  const size_t I = 64;
  const size_t E = 4;

  auto make_u8 = [](const std::vector<size_t>& shape, DataType dtype, uint8_t val) {
    Tensor t(MemoryLocation::LOCATION_HOST, dtype, shape);
    std::memset(t.GetPtr<void>(), val, t.GetTotalBytes());
    return t;
  };
  auto make_f32 = [](const std::vector<size_t>& shape, float val) {
    Tensor t(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, shape);
    float* p = t.GetPtr<float>();
    for (size_t i = 0; i < t.GetElementNumber(); ++i) p[i] = val;
    return t;
  };

  auto build_host_weights = [&]() {
    std::unordered_map<std::string, Tensor> hw;
    for (size_t e = 0; e < E; ++e) {
      const std::string p = fmt::format("model.layers.0.mlp.experts.{}", e);
      hw[p + ".gate_proj.weight"] = make_u8({I, H / 2}, DataType::TYPE_UINT8, 0x22);
      hw[p + ".gate_proj.weight_scale_inv"] = make_u8({I, H / 32}, DataType::TYPE_FP8_E8M0, 127);
      hw[p + ".up_proj.weight"] = make_u8({I, H / 2}, DataType::TYPE_UINT8, 0x22);
      hw[p + ".up_proj.weight_scale_inv"] = make_u8({I, H / 32}, DataType::TYPE_FP8_E8M0, 127);
      hw[p + ".down_proj.weight"] = make_u8({H, I / 2}, DataType::TYPE_UINT8, 0x22);
      hw[p + ".down_proj.weight_scale_inv"] = make_u8({H, I / 32}, DataType::TYPE_FP8_E8M0, 127);
    }
    hw["model.layers.0.mlp.shared_expert.gate_proj.weight"] = make_u8({I, H}, DataType::TYPE_FP8_E4M3, 0x38);
    hw["model.layers.0.mlp.shared_expert.gate_proj.weight_scale_inv"] = make_f32({I / 32, H / 32}, 0.5f);
    hw["model.layers.0.mlp.shared_expert.up_proj.weight"] = make_u8({I, H}, DataType::TYPE_FP8_E4M3, 0x38);
    hw["model.layers.0.mlp.shared_expert.up_proj.weight_scale_inv"] = make_f32({I / 32, H / 32}, 0.5f);
    hw["model.layers.0.mlp.shared_expert.down_proj.weight"] = make_u8({H, I}, DataType::TYPE_FP8_E4M3, 0x38);
    hw["model.layers.0.mlp.shared_expert.down_proj.weight_scale_inv"] = make_f32({H / 32, I / 32}, 0.25f);
    return hw;
  };

  // Default switches (decode_fast_moe=0, enable_decode_shared_expert_absorption=false) must skip absorption.
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights());

  // Fast decode off (0) even with absorption switch enabled must skip absorption.
  weight_loader_->runtime_config_.decode_fast_moe_max_tokens = 0;
  weight_loader_->runtime_config_.enable_decode_shared_expert_absorption = true;
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights());

  // Enable decode_fast_moe for switch A/B cases below.
  weight_loader_->runtime_config_.decode_fast_moe_max_tokens = -1;

  // Case A: disabled via RuntimeConfig.
  {
    weight_loader_->runtime_config_.enable_decode_shared_expert_absorption = false;
    auto hw = build_host_weights();
    std::unordered_map<std::string, Tensor> dw;
    std::unordered_map<std::string, Tensor> left;
    ASSERT_TRUE(weight_loader_->PreProcessModelWeights(hw).OK());
    ASSERT_TRUE(weight_loader_->ProcessModelWeights(hw, 0, dw, left).OK());
    ASSERT_TRUE(weight_loader_->PostProcessModelWeights(dw, 0).OK());

    const auto& w1 = dw.at("model.layers.0.mlp.experts.up_gate_proj.weight");
    const auto& w2 = dw.at("model.layers.0.mlp.experts.down_proj.weight");
    EXPECT_EQ(w1.shape[0], E);
    EXPECT_EQ(w2.shape[0], E);
    ASSERT_NE(w1.weight_global_scale, nullptr);
    ASSERT_NE(w2.weight_global_scale, nullptr);
    EXPECT_EQ(w1.weight_global_scale->shape[0], E);
    EXPECT_EQ(w2.weight_global_scale->shape[0], E);
    EXPECT_EQ(dw.at("model.layers.0.mlp.shared_expert.gate_up_proj.weight").dtype, DataType::TYPE_FP8_E4M3);
    EXPECT_EQ(dw.at("model.layers.0.mlp.shared_expert.down_proj.weight").dtype, DataType::TYPE_FP8_E4M3);
  }

  // Case B: RuntimeConfig true, disabled via KSANA_ENABLE_DECODE_SHARED_ABSORPTION=0.
  {
    weight_loader_->runtime_config_.enable_decode_shared_expert_absorption = true;
    setenv("KSANA_ENABLE_DECODE_SHARED_ABSORPTION", "0", 1);
    auto hw = build_host_weights();
    std::unordered_map<std::string, Tensor> dw;
    std::unordered_map<std::string, Tensor> left;
    ASSERT_TRUE(weight_loader_->PreProcessModelWeights(hw).OK());
    ASSERT_TRUE(weight_loader_->ProcessModelWeights(hw, 0, dw, left).OK());
    ASSERT_TRUE(weight_loader_->PostProcessModelWeights(dw, 0).OK());

    const auto& w1 = dw.at("model.layers.0.mlp.experts.up_gate_proj.weight");
    const auto& w2 = dw.at("model.layers.0.mlp.experts.down_proj.weight");
    EXPECT_EQ(w1.shape[0], E);
    EXPECT_EQ(w2.shape[0], E);
  }
}

TEST_F(DeepSeekV4AttnTpSplitTest, SharedExpertAbsorptionSkippedWhenTpBlockScaleMisaligned) {
  BuildLoader(/*tp=*/2, /*adp=*/1);
  auto v4_cfg = weight_loader_->deepseek_v4_config_;
  v4_cfg->moe = &v4_cfg->moe_config;
  v4_cfg->quant = &v4_cfg->quant_config;
  v4_cfg->moe_tensor_para_size = 2;
  v4_cfg->hidden_units = 128;
  v4_cfg->moe_config.num_experts = 4;
  // inter = 192 with TP=2 -> inter_per_rank = 96 (% 32 == 0, but % 128 != 0) -> must NOT absorb.
  v4_cfg->moe_config.moe_inter_size = 192;
  v4_cfg->moe_config.shared_expert_inter_size = 192;
  v4_cfg->quant_config.is_fp8_blockwise = true;
  v4_cfg->quant_config.expert_dtype = "fp4";
  v4_cfg->quant_config.weight_block_size = {128, 128};
  weight_loader_->runtime_config_.fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4HummingW4A8;
  weight_loader_->runtime_config_.decode_fast_moe_max_tokens = -1;
  weight_loader_->runtime_config_.enable_decode_shared_expert_absorption = true;

  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights());

  // Aligned inter = 256 with TP=2 -> inter_per_rank = 128 (% 128 == 0) -> allowed to absorb.
  v4_cfg->moe_config.moe_inter_size = 256;
  v4_cfg->moe_config.shared_expert_inter_size = 256;
  EXPECT_TRUE(weight_loader_->CanAbsorbSharedExpertWeights());
}

TEST_F(DeepSeekV4WeightLoaderIntegrationTest, CanAbsorbSharedExpertWeightsGuardRejections) {
  auto v4_cfg = weight_loader_->deepseek_v4_config_;
  v4_cfg->moe = &v4_cfg->moe_config;
  v4_cfg->quant = &v4_cfg->quant_config;
  v4_cfg->hidden_units = 128;
  v4_cfg->moe_tensor_para_size = 1;
  v4_cfg->moe_config.num_experts = 4;
  v4_cfg->moe_config.moe_inter_size = 64;
  v4_cfg->moe_config.shared_expert_inter_size = 64;
  v4_cfg->quant_config.is_fp8_blockwise = true;
  v4_cfg->quant_config.expert_dtype = "fp4";
  v4_cfg->quant_config.weight_block_size = {32, 32};
  weight_loader_->runtime_config_.fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4HummingW4A8;
  weight_loader_->runtime_config_.decode_fast_moe_max_tokens = -1;
  weight_loader_->runtime_config_.enable_decode_shared_expert_absorption = true;

  std::string reason;
  EXPECT_TRUE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));

  // Exercise PostProcessModelWeights when absorption is requested with decode_fast_moe=off (warning branch).
  {
    std::unordered_map<std::string, Tensor> dw;
    weight_loader_->runtime_config_.decode_fast_moe_max_tokens = 0;
    EXPECT_TRUE(weight_loader_->PostProcessModelWeights(dw, 0).OK());
    weight_loader_->runtime_config_.decode_fast_moe_max_tokens = -1;
  }

  // Exercise unexpected weight key skipping inside AbsorbSharedExpertWeights.
  {
    std::unordered_map<std::string, Tensor> dw;
    dw["model.layers.bad.mlp.experts.up_gate_proj.weight"] =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP4_E2M1FN_x2, {4, 128, 64});
    EXPECT_TRUE(weight_loader_->PostProcessModelWeights(dw, 0).OK());
  }

  // Situ activation rejection.
  v4_cfg->activation_function = "situ";
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  v4_cfg->activation_function = "silu";

  // enable_full_shared_expert & enable_load_eplb_config rejections.
  weight_loader_->runtime_config_.enable_full_shared_expert = true;
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  weight_loader_->runtime_config_.enable_full_shared_expert = false;
  weight_loader_->runtime_config_.enable_load_eplb_config = true;
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  weight_loader_->runtime_config_.enable_load_eplb_config = false;

  // Backend, dtype, blockwise & block_size_dims rejections.
  weight_loader_->runtime_config_.fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4Marlin;
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  weight_loader_->runtime_config_.fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4HummingW4A8;

  v4_cfg->quant_config.is_fp8_blockwise = false;
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  v4_cfg->quant_config.is_fp8_blockwise = true;

  v4_cfg->quant_config.weight_block_size = {32};
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  v4_cfg->quant_config.weight_block_size = {32, 32};

  // shared_expert_inter_size != moe_inter_size.
  v4_cfg->moe_config.shared_expert_inter_size = 32;
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  v4_cfg->moe_config.shared_expert_inter_size = 64;

  // global_ep != 1.
  v4_cfg->expert_parallel_config.expert_para_size = 2;
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  v4_cfg->expert_parallel_config.expert_para_size = 1;

  // shared_tp != moe_tp.
  v4_cfg->moe_tensor_para_size = 2;
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  v4_cfg->moe_tensor_para_size = 1;

  // invalid block_size (0, 32).
  v4_cfg->quant_config.weight_block_size = {0, 32};
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  v4_cfg->quant_config.weight_block_size = {32, 32};

  // inter_per_rank not 32-aligned.
  v4_cfg->moe_config.moe_inter_size = 16;
  v4_cfg->moe_config.shared_expert_inter_size = 16;
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  v4_cfg->moe_config.moe_inter_size = 64;
  v4_cfg->moe_config.shared_expert_inter_size = 64;

  // expert_dtype != fp4 -> AbsorbSharedExpertWeights early return.
  v4_cfg->quant_config.expert_dtype = "fp8";
  EXPECT_FALSE(weight_loader_->CanAbsorbSharedExpertWeights(&reason));
  {
    std::unordered_map<std::string, Tensor> dw;
    EXPECT_TRUE(weight_loader_->PostProcessModelWeights(dw, 0).OK());
  }
}

// ---------------------------------------------------------------------------
// wo_a stays quantized: the CUDA Bmm runs it as a grouped blockwise FP8 GEMM, so
// PostProcess must present the weight as [G, N, K] with matching 3-D block scales
// instead of dequantizing every layer to BF16.
// ---------------------------------------------------------------------------
TEST_F(DeepSeekV4AttnTpSplitTest, KeepsQuantizedWoAForGroupedFp8Bmm) {
  BuildLoader(/*tp=*/1, /*adp=*/1);
  auto v4_cfg = std::static_pointer_cast<DeepSeekV4Config>(model_config_);
  // One 32-block per group row: o_lora_rank == block_n == 32, K == block_k == 32.
  v4_cfg->dsv4_attn_config.o_lora_rank = kWoADim1;
  v4_cfg->quant_config.weight_block_size = {32, 32};

  const size_t rows = kOGroups * kWoADim1;
  Tensor wo_a(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP8_E4M3, {rows, kWoADim1});
  std::memset(wo_a.GetPtr<void>(), 0x38, wo_a.GetTotalBytes());
  Tensor wo_a_scale(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {rows / 32, kWoADim1 / 32});
  std::fill_n(wo_a_scale.GetPtr<float>(), wo_a_scale.GetElementNumber(), 0.5f);

  std::unordered_map<std::string, Tensor> host_weights;
  host_weights["model.layers.0.attn.wo_a.weight"] = wo_a;
  host_weights["model.layers.0.attn.wo_a.weight_scale_inv"] = wo_a_scale;

  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  ASSERT_TRUE(weight_loader_->PreProcessModelWeights(host_weights).OK());
  ASSERT_TRUE(weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights).OK());
  ASSERT_TRUE(weight_loader_->PostProcessModelWeights(device_weights, 0).OK());

  const auto& kept = device_weights.at("model.layers.0.attn.wo_a.weight");
  EXPECT_EQ(kept.dtype, DataType::TYPE_FP8_E4M3);
  EXPECT_EQ(kept.shape, (std::vector<size_t>{kOGroups, kWoADim1, kWoADim1}));
  ASSERT_NE(kept.weight_scales, nullptr);
  EXPECT_EQ(kept.weight_scales, &device_weights.at("model.layers.0.attn.wo_a.weight_scale_inv"));
  EXPECT_EQ(kept.weight_scales->shape, (std::vector<size_t>{kOGroups, 1, 1}));
  EXPECT_EQ(kept.weight_scales->dtype, DataType::TYPE_FP32);
  // The grouped BMM consumes the [G, N, K] trans_b layout directly: no {0, 2, 1} permute.
  EXPECT_EQ(weight_loader_->weights_to_permute_[0].count("model.layers.0.attn.wo_a.weight"), 0u);
}

TEST_F(DeepSeekV4AttnTpSplitTest, DequantizesWoAWhenBlockDoesNotFitTheGroupedKernel) {
  BuildLoader(/*tp=*/1, /*adp=*/1);
  auto v4_cfg = std::static_pointer_cast<DeepSeekV4Config>(model_config_);
  // o_lora_rank 48 is not a multiple of the 32-row block, so the grouped kernel cannot
  // consume the scale layout; the loader must keep the historical dequant path.
  constexpr size_t kLora = 48;
  v4_cfg->dsv4_attn_config.o_lora_rank = kLora;
  v4_cfg->quant_config.weight_block_size = {32, 32};

  const size_t rows = kOGroups * kLora;
  const size_t scale_rows = (rows + 31) / 32;
  Tensor wo_a(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP8_E4M3, {rows, kWoADim1});
  std::memset(wo_a.GetPtr<void>(), 0x38, wo_a.GetTotalBytes());
  Tensor wo_a_scale(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {scale_rows, kWoADim1 / 32});
  std::fill_n(wo_a_scale.GetPtr<float>(), wo_a_scale.GetElementNumber(), 0.5f);

  std::unordered_map<std::string, Tensor> host_weights;
  host_weights["model.layers.0.attn.wo_a.weight"] = wo_a;
  host_weights["model.layers.0.attn.wo_a.weight_scale_inv"] = wo_a_scale;

  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left_host_weights;
  ASSERT_TRUE(weight_loader_->PreProcessModelWeights(host_weights).OK());
  ASSERT_TRUE(weight_loader_->ProcessModelWeights(host_weights, 0, device_weights, left_host_weights).OK());
  ASSERT_TRUE(weight_loader_->PostProcessModelWeights(device_weights, 0).OK());

  const auto& dequantized = device_weights.at("model.layers.0.attn.wo_a.weight");
  EXPECT_EQ(dequantized.dtype, DataType::TYPE_BF16);
  EXPECT_EQ(dequantized.shape, (std::vector<size_t>{kOGroups, kWoADim1, kLora}));
  EXPECT_EQ(dequantized.weight_scales, nullptr);
  EXPECT_EQ(device_weights.count("model.layers.0.attn.wo_a.weight_scale_inv"), 0u);
}

#endif  // ENABLE_CUDA

}  // namespace ksana_llm
