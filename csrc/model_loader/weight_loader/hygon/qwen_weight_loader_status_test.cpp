/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/environment.h"
#include "device/device_context.h"
#include "model_loader/file_loader/model_file_loader.h"
#include "model_loader/weight_loader/model_weight_loader.h"
#include "model_loader/weight_loader/model_weight_loader_factory.h"
#include "models/qwen/qwen_config.h"
#include "test.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

class HygonQwenWeightLoaderStatusTest : public testing::Test {
 protected:
  void SetUp() override {
    std::string pattern = (std::filesystem::temp_directory_path() / "ksana_qwen_preprocess_XXXXXX").string();
    std::vector<char> writable_pattern(pattern.begin(), pattern.end());
    writable_pattern.push_back('\0');
    const char* directory = mkdtemp(writable_pattern.data());
    ASSERT_NE(directory, nullptr);
    directory_ = directory;
    model_file_ = directory_ / "model.safetensors";
    const std::string header = "{}      ";
    const uint64_t header_size = header.size();
    {
      std::ofstream file(model_file_, std::ios::binary);
      file.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
      file.write(header.data(), header.size());
      ASSERT_TRUE(file.good());
    }
    {
      std::ofstream mapping(directory_ / "qwen_weight_map.json");
      mapping << "{}";
      ASSERT_TRUE(mapping.good());
    }

    env_ = Singleton<Environment>::GetInstance();
    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, env_);
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    config_ = std::make_shared<QwenConfig>();
    config_->model_arch = ModelArchitecture::ARCH_QWEN;
    config_->type = "qwen2";
    config_->model_dir = directory_.string();
    config_->model_format = ModelFormat::PYTORCH_SAFETENSOR;
    config_->quant = &config_->quant_config;
    PipelineConfig pipeline;
    pipeline.lower_layer_idx = 0;
    pipeline.upper_layer_idx = 0;
    env_->SetPipelineConfig(pipeline);
  }

  void TearDown() override {
    std::error_code error;
    if (!directory_.empty()) std::filesystem::remove_all(directory_, error);
  }

  std::filesystem::path directory_;
  std::filesystem::path model_file_;
  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<QwenConfig> config_;
};

TEST_F(HygonQwenWeightLoaderStatusTest, OptionalRegistrationSucceedsAndActualFp8ProcessingRejects) {
  for (auto method : {QUANT_FP8_E4M3, QUANT_BLOCK_FP8_E4M3}) {
    config_->quant_config.method = method;
    std::shared_ptr<BaseModelWeightLoader> loader;
    ASSERT_TRUE(
        ModelWeightLoaderFactory::CreateModelWeightLoader(ModelArchitecture::ARCH_QWEN, config_, env_, context_, loader)
            .OK());
    ASSERT_NE(loader, nullptr);
    ASSERT_TRUE(loader->PreProcessModelWeights({}).OK());
    std::unordered_map<std::string, Tensor> weights;
    const Status status = loader->PostProcessModelWeights(weights, 0);
    EXPECT_EQ(status.GetCode(), RET_MODEL_QUANT_FAILED);
    EXPECT_EQ(status.GetMessage(), "FP8 E4M3 quantization requires CUDA support");
    EXPECT_TRUE(weights.empty());
  }
}

TEST_F(HygonQwenWeightLoaderStatusTest, LoadWeightPropagatesLowerFp8ProcessingFailure) {
  // Verify the minimal fixture passes the real file format path. The error
  // below must come from the real FP8 method, after optional registration.
  FileLoader file(model_file_.string());
  std::vector<std::string> names;
  ASSERT_TRUE(file.LoadWeightNames(ModelFormat::PYTORCH_SAFETENSOR, names).OK());
  ASSERT_TRUE(names.empty());
  std::unordered_map<std::string, Tensor> host_weights;
  ASSERT_TRUE(file.LoadModelWeights(ModelFormat::PYTORCH_SAFETENSOR, names, host_weights).OK());
  ASSERT_TRUE(host_weights.empty());

  for (auto method : {QUANT_FP8_E4M3, QUANT_BLOCK_FP8_E4M3}) {
    config_->quant_config.method = method;
    std::shared_ptr<BaseModelConfig> model_config = config_;
    auto weights = std::make_shared<ModelWeight>();
    ModelWeightLoader loader(env_, context_);
    const Status status = loader.LoadWeight(model_config, weights);
    EXPECT_EQ(status.GetCode(), RET_MODEL_QUANT_FAILED);
    EXPECT_EQ(status.GetMessage(), "FP8 E4M3 quantization requires CUDA support");
    EXPECT_TRUE(weights->GetWeightNames().empty());
  }
}

}  // namespace
}  // namespace ksana_llm
