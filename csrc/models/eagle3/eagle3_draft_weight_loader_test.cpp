/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_draft_weight_loader.h"
#include "models/eagle3/eagle3_draft_config.h"

#include <pybind11/embed.h>
#include <unistd.h>

#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/global_context.h"
#include "device/common_device.h"
#include "device/nvidia/nccl_utils.h"
#include "test.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

namespace py = pybind11;

class Eagle3DraftWeightLoaderTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    SetDevice(0);
    py::module_::import("sys").attr("path").attr("insert")(0, EAGLE3_TEST_TORCH_SITE_PACKAGES);
    const auto* test_info = testing::UnitTest::GetInstance()->current_test_info();
    draft_dir_ = std::filesystem::temp_directory_path() /
                 ("ksana_eagle3_weight_" + std::to_string(getpid()) + "_" + test_info->name());
    std::filesystem::remove_all(draft_dir_);
    std::filesystem::create_directories(draft_dir_);

    env_ = Singleton<Environment>::GetInstance();
    PipelineConfig pipeline_config;
    pipeline_config.world_size = 1;
    pipeline_config.node_rank = 0;
    env_->SetPipelineConfig(pipeline_config);

    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, env_);
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());

    model_config_ = std::make_shared<BaseModelConfig>();
    model_config_->model_dir = draft_dir_.string();
    model_config_->weight_data_type = TYPE_FP32;

    eagle3_config_.draft_model_path = draft_dir_.string();
    eagle3_config_.draft_layer_idx = 7;
    eagle3_config_.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
    eagle3_config_.hidden_size = kHiddenSize;
    eagle3_config_.intermediate_size = kIntermediateSize;
    eagle3_config_.head_num = kHeadNum;
    eagle3_config_.kv_head_num = kKvHeadNum;
    eagle3_config_.size_per_head = kHeadDim;
    eagle3_config_.vocab_size = kVocabSize;
  }

  void TearDown() override {
    device_weights_.clear();
    DeviceSynchronize();
    context_.reset();
    std::filesystem::remove_all(draft_dir_);
  }

  py::object Full(const std::vector<py::ssize_t>& shape, float value) {
    py::module_ torch = py::module_::import("torch");
    py::tuple py_shape(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
      py_shape[i] = shape[i];
    }
    return torch.attr("full")(py_shape, value, py::arg("dtype") = torch.attr("float32"));
  }

  void SaveCheckpoint(bool include_unknown = true) {
    py::gil_scoped_acquire acquire;
    py::dict state;
    state["midlayer.self_attn.q_proj.weight"] = Full({kHiddenSize, 2 * kHiddenSize}, 1.0f);
    state["midlayer.self_attn.k_proj.weight"] = Full({kKvHeadNum * kHeadDim, 2 * kHiddenSize}, 2.0f);
    state["midlayer.self_attn.v_proj.weight"] = Full({kKvHeadNum * kHeadDim, 2 * kHiddenSize}, 3.0f);
    state["midlayer.self_attn.o_proj.weight"] = Full({kHiddenSize, kHiddenSize}, 4.0f);
    state["midlayer.input_layernorm.weight"] = Full({kHiddenSize}, 5.0f);
    state["midlayer.hidden_norm.weight"] = Full({kHiddenSize}, 6.0f);
    state["midlayer.post_attention_layernorm.weight"] = Full({kHiddenSize}, 7.0f);
    state["midlayer.mlp.gate_proj.weight"] = Full({kIntermediateSize, kHiddenSize}, 8.0f);
    state["midlayer.mlp.up_proj.weight"] = Full({kIntermediateSize, kHiddenSize}, 9.0f);
    state["midlayer.mlp.down_proj.weight"] = Full({kHiddenSize, kIntermediateSize}, 10.0f);
    state["fc.weight"] = Full({kHiddenSize, 3 * kHiddenSize}, 11.0f);
    state["norm.weight"] = Full({kHiddenSize}, 12.0f);
    state["lm_head.weight"] = Full({kVocabSize, kHiddenSize}, 13.0f);
    state["embed_tokens.weight"] = Full({kVocabSize, kHiddenSize}, 14.0f);
    if (include_unknown) {
      state["unused.weight"] = Full({1}, 15.0f);
      state["midlayer.unused.weight"] = Full({1}, 16.0f);
    }
    py::module_::import("torch").attr("save")(state, (draft_dir_ / "pytorch_model.bin").string());
  }

  void SaveRemapCheckpoint(const std::string& remap_name) {
    py::gil_scoped_acquire acquire;
    py::dict state;
    state[py::str(remap_name)] = Full({kVocabSize}, 1.0f);
    py::module_::import("torch").attr("save")(state, (draft_dir_ / "pytorch_model.bin").string());
  }

  float ReadFloat(const Tensor& tensor, size_t row, size_t column) {
    float value = 0.0f;
    const size_t offset = row * tensor.shape[1] + column;
    Memcpy(&value, tensor.GetPtr<float>() + offset, sizeof(value), MEMCPY_DEVICE_TO_HOST);
    return value;
  }

  std::unique_ptr<Eagle3DraftWeightLoader> MakeLoader(DataType dtype = TYPE_FP32) {
    return std::make_unique<Eagle3DraftWeightLoader>(eagle3_config_, ModelFormat::PYTORCH_BIN, dtype, model_config_,
                                                     env_, context_);
  }

  static constexpr size_t kHiddenSize = 8;
  static constexpr size_t kIntermediateSize = 16;
  static constexpr size_t kHeadNum = 2;
  static constexpr size_t kKvHeadNum = 1;
  static constexpr size_t kHeadDim = 4;
  static constexpr size_t kVocabSize = 16;

  std::filesystem::path draft_dir_;
  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<BaseModelConfig> model_config_;
  Eagle3DraftConfig eagle3_config_;
  std::unordered_map<std::string, Tensor> device_weights_;
};

TEST_F(Eagle3DraftWeightLoaderTest, LoadsSyntheticCheckpointAndPublishesRuntimeLayout) {
  SaveCheckpoint();
  auto loader = MakeLoader();

  ASSERT_TRUE(loader->Load(device_weights_, /*dev_rank=*/0).OK());
  ASSERT_EQ(device_weights_.size(), 10u);
  const std::string prefix = "eagle3.model.layers.0.";
  const std::string qkv_name = prefix + "self_attn.query_key_value.weight";
  const std::string gate_up_name = prefix + "mlp.gate_up_proj.weight";

  ASSERT_EQ(device_weights_.at(qkv_name).shape, (std::vector<size_t>{2 * kHiddenSize, 2 * kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "self_attn.o_proj.weight").shape,
            (std::vector<size_t>{kHiddenSize, kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "input_layernorm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "hidden_norm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "post_attention_layernorm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "mlp.down_proj.weight").shape,
            (std::vector<size_t>{kIntermediateSize, kHiddenSize}));
  ASSERT_EQ(device_weights_.at(gate_up_name).shape, (std::vector<size_t>{kHiddenSize, 2 * kIntermediateSize}));
  EXPECT_EQ(device_weights_.at("eagle3.fc.weight").shape, (std::vector<size_t>{3 * kHiddenSize, kHiddenSize}));
  EXPECT_EQ(device_weights_.at("eagle3.norm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_EQ(device_weights_.at("eagle3.lm_head.weight").shape, (std::vector<size_t>{kHiddenSize, kVocabSize}));

  const Tensor& qkv = device_weights_.at(qkv_name);
  EXPECT_FLOAT_EQ(ReadFloat(qkv, 0, 0), 1.0f);
  EXPECT_FLOAT_EQ(ReadFloat(qkv, 0, kHiddenSize), 2.0f);
  EXPECT_FLOAT_EQ(ReadFloat(qkv, 0, kHiddenSize + kKvHeadNum * kHeadDim), 3.0f);
  const Tensor& gate_up = device_weights_.at(gate_up_name);
  EXPECT_FLOAT_EQ(ReadFloat(gate_up, 0, 0), 8.0f);
  EXPECT_FLOAT_EQ(ReadFloat(gate_up, 0, kIntermediateSize), 9.0f);

  EXPECT_EQ(device_weights_.count(prefix + "mlp.gate_proj.weight"), 0u);
  EXPECT_EQ(device_weights_.count(prefix + "mlp.up_proj.weight"), 0u);
  EXPECT_EQ(device_weights_.count("embed_tokens.weight"), 0u);
  EXPECT_EQ(device_weights_.count("unused.weight"), 0u);
  EXPECT_EQ(device_weights_.count(prefix + "unused.weight"), 0u);
}

TEST_F(Eagle3DraftWeightLoaderTest, PreservesTargetWeightsInSharedMap) {
  SaveCheckpoint(/*include_unknown=*/false);
  const std::vector<std::string> target_names = {"model.layers.0.self_attn.query_key_value.weight",
                                                 "model.layers.0.self_attn.o_proj.weight",
                                                 "model.layers.0.input_layernorm.weight",
                                                 "model.layers.0.hidden_norm.weight",
                                                 "model.layers.0.post_attention_layernorm.weight",
                                                 "model.layers.0.mlp.gate_proj.weight",
                                                 "model.layers.0.mlp.up_proj.weight",
                                                 "model.layers.0.mlp.gate_up_proj.weight",
                                                 "model.layers.0.mlp.down_proj.weight",
                                                 "model.embed_tokens.weight",
                                                 "model.norm.weight",
                                                 "lm_head.weight"};
  Tensor target_weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, 1});
  const float sentinel = 42.0f;
  Memcpy(target_weight.GetPtr<void>(), &sentinel, sizeof(sentinel), MEMCPY_HOST_TO_DEVICE);
  for (const auto& name : target_names) {
    device_weights_.emplace(name, target_weight);
  }

  auto loader = MakeLoader();
  ASSERT_TRUE(loader->Load(device_weights_, /*dev_rank=*/0).OK());
  EXPECT_EQ(device_weights_.size(), target_names.size() + 10u);
  for (const auto& name : target_names) {
    ASSERT_EQ(device_weights_.count(name), 1u) << name;
    const Tensor& weight = device_weights_.at(name);
    EXPECT_EQ(weight.GetPtr<void>(), target_weight.GetPtr<void>()) << name;
    EXPECT_EQ(weight.shape, target_weight.shape) << name;
    EXPECT_FLOAT_EQ(ReadFloat(weight, 0, 0), sentinel) << name;
  }
}

TEST_F(Eagle3DraftWeightLoaderTest, CastsAllPublishedWeightsToRequestedType) {
  SaveCheckpoint(/*include_unknown=*/false);
  auto loader = MakeLoader(TYPE_BF16);

  ASSERT_TRUE(loader->Load(device_weights_, /*dev_rank=*/0).OK());
  ASSERT_EQ(device_weights_.size(), 10u);
  for (const auto& [name, tensor] : device_weights_) {
    EXPECT_EQ(tensor.dtype, TYPE_BF16) << name;
  }
}

TEST_F(Eagle3DraftWeightLoaderTest, RejectsVocabularyRemappingTensors) {
  for (const char* remap_name : {"d2t", "t2d"}) {
    SaveRemapCheckpoint(remap_name);
    auto loader = MakeLoader();
    device_weights_.clear();
    EXPECT_THROW(loader->Load(device_weights_, /*dev_rank=*/0), std::runtime_error) << remap_name;
  }
}

}  // namespace
}  // namespace ksana_llm
