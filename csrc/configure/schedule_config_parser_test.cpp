/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/schedule_config_parser.h"

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "configure/yaml_reader.h"
#include "gtest/gtest.h"

namespace ksana_llm {

class ScheduleConfigParserTest : public ::testing::Test {
 protected:
  void SetUp() override { parser_ = std::make_shared<ScheduleConfigParser>(); }

  void TearDown() override {
    parser_->Reset();
    // Clean up temporary files
    CleanupTempFiles();
  }

  // Helper function to create a temporary YAML configuration file
  std::string CreateTempYamlConfig(bool enable_prefix_caching = false, size_t split_fuse_token_num = 0,
                                   bool use_flashinfer_for_decode = false) {
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    std::string filename = "schedule_config_test_" + std::to_string(test_file_counter_++) + ".yaml";
    std::filesystem::path temp_file_path = temp_dir / filename;
    temp_files_.push_back(temp_file_path.string());

    // Create model directory
    std::filesystem::path model_dir = temp_dir / ("test_model_dir_" + std::to_string(test_file_counter_));
    temp_dirs_.push_back(model_dir.string());

    if (std::filesystem::exists(model_dir)) {
      std::filesystem::remove_all(model_dir);
    }
    std::filesystem::create_directory(model_dir);

    std::ofstream file(temp_file_path);
    if (!file.is_open()) {
      return "";
    }

    // Write YAML configuration
    file << "setting:\n";
    file << "  global:\n";
    file << "    tensor_para_size: 1\n";
    file << "    pipeline_para_size: 1\n";
    file << "  batch_scheduler:\n";
    file << "    max_waiting_queue_len: 100\n";
    file << "    max_token_len: 4096\n";
    file << "    max_step_tokens: 4096\n";
    file << "    max_batch_size: 32\n";
    file << "    enable_auto_prefix_cache: " << (enable_prefix_caching ? "true" : "false") << "\n";
    file << "    split_fuse_token_num: " << split_fuse_token_num << "\n";
    file << "  block_manager:\n";
    file << "    block_token_num: 16\n";
    file << "    reserved_device_memory_ratio: 0.01\n";
    file << "  attn_backend:\n";
    file << "    use_flashinfer_for_decode: " << (use_flashinfer_for_decode ? "true" : "false") << "\n";
    file << "model_spec:\n";
    file << "  base_model:\n";
    file << "    model_dir: \"" << model_dir.string() << "\"\n";

    file.close();
    return temp_file_path.string();
  }

  // Helper function to load ModelConfig from config.json
  ModelConfig LoadModelConfig(const std::string& model_dir, bool is_visual = false) {
    ModelConfig model_config;

    // Directly set is_visual flag instead of parsing full config
    // This avoids dependencies on model loading infrastructure
    model_config.is_visual = is_visual;

    return model_config;
  }

  void CleanupTempFiles() {
    for (const auto& file : temp_files_) {
      try {
        if (std::filesystem::exists(file)) {
          std::filesystem::remove(file);
        }
      } catch (const std::exception& e) {
        std::cerr << "Failed to remove temp file: " << file << ", error: " << e.what() << std::endl;
      }
    }

    for (const auto& dir : temp_dirs_) {
      try {
        if (std::filesystem::exists(dir)) {
          std::filesystem::remove_all(dir);
        }
      } catch (const std::exception& e) {
        std::cerr << "Failed to remove temp dir: " << dir << ", error: " << e.what() << std::endl;
      }
    }

    temp_files_.clear();
    temp_dirs_.clear();
  }

  std::shared_ptr<ScheduleConfigParser> parser_;
  std::vector<std::string> temp_files_;
  std::vector<std::string> temp_dirs_;
  static int test_file_counter_;
};

int ScheduleConfigParserTest::test_file_counter_ = 0;

// Test: Visual Model automatically disables both PrefixCaching and SplitFuse
TEST_F(ScheduleConfigParserTest, VisualModelDisablesPrefixCachingAndSplitFuse) {
  // Create YAML config with both features enabled
  std::string yaml_path = CreateTempYamlConfig(true, 256);
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  // Create visual model config - just set the flag directly
  ModelConfig model_config = LoadModelConfig(model_dir, true);
  EXPECT_TRUE(model_config.is_visual);

  // Parse schedule config
  Status status = parser_->ParseScheduleConfig(yaml_reader, model_config);
  EXPECT_TRUE(status.OK()) << status.GetMessage();

  // Verify both features are disabled for visual model
  CacheManagerConfig cache_config;
  parser_->GetCacheManagerConfig(cache_config);
  EXPECT_FALSE(cache_config.enable_prefix_caching) << "PrefixCaching should be disabled (false) for Visual Model";

  BatchSchedulerConfig batch_config;
  parser_->GetBatchSchedulerConfig(batch_config);
  EXPECT_EQ(batch_config.split_fuse_token_num, 0) << "SplitFuse should be disabled (0) for Visual Model";
}

// Test: UpdateMembers allows k/v scales equal to 1.0 when FlashInfer is enabled.
TEST_F(ScheduleConfigParserTest, UpdateMembersAllowsKvScalesEqualToOneWhenFlashInferEnabled) {
  std::string yaml_path = CreateTempYamlConfig(false, 0, true);
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  ModelConfig model_config = LoadModelConfig(model_dir, false);
  model_config.weight_data_type = TYPE_FP16;
  model_config.k_scales = {1.0f, 1.0f};
  model_config.v_scales = {1.0f, 1.0f};

  Status status = parser_->ParseScheduleConfig(yaml_reader, model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_NO_THROW(parser_->UpdateMembers(model_dir, model_config));

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_TRUE(runtime_config.attn_backend_config.use_flashinfer_for_decode);
  EXPECT_EQ(runtime_config.attn_backend_config.kv_cache_dtype, model_config.weight_data_type);
}

// Test: UpdateMembers rejects k/v scales not equal to 1.0 when FlashInfer is enabled.
TEST_F(ScheduleConfigParserTest, UpdateMembersRejectsKvScalesNotEqualToOneWhenFlashInferEnabled) {
  std::string yaml_path = CreateTempYamlConfig(false, 0, true);
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  ModelConfig model_config = LoadModelConfig(model_dir, false);
  model_config.weight_data_type = TYPE_FP16;
  model_config.k_scales = {1.0f, 0.5f};
  model_config.v_scales = {1.0f, 1.0f};

  Status status = parser_->ParseScheduleConfig(yaml_reader, model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_ANY_THROW(parser_->UpdateMembers(model_dir, model_config));
}

// Test: UpdateMembers allows k/v scales not equal to 1.0 when FlashInfer is disabled.
TEST_F(ScheduleConfigParserTest, UpdateMembersAllowsKvScalesNotEqualToOneWhenFlashInferDisabled) {
  std::string yaml_path = CreateTempYamlConfig(false, 0, false);
  ASSERT_FALSE(yaml_path.empty()) << "Failed to create temporary YAML file";

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  std::string model_dir =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "model_spec.base_model.model_dir", "");
  ASSERT_FALSE(model_dir.empty());

  ModelConfig model_config = LoadModelConfig(model_dir, false);
  model_config.weight_data_type = TYPE_FP16;
  model_config.k_scales = {1.0f, 0.5f};
  model_config.v_scales = {1.0f, 1.0f};

  Status status = parser_->ParseScheduleConfig(yaml_reader, model_config);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  EXPECT_NO_THROW(parser_->UpdateMembers(model_dir, model_config));

  RuntimeConfig runtime_config;
  ASSERT_TRUE(parser_->GetRuntimeConfig(runtime_config).OK());
  EXPECT_FALSE(runtime_config.attn_backend_config.use_flashinfer_for_decode);
  EXPECT_EQ(runtime_config.attn_backend_config.kv_cache_dtype, model_config.weight_data_type);
}

}  // namespace ksana_llm