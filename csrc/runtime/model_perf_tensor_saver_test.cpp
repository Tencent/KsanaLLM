/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/model_perf_tensor_saver.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "gtest/gtest.h"

namespace ksana_llm {
namespace {

std::filesystem::path TestDir(const char* name) {
  const auto dir = std::filesystem::temp_directory_path() / (std::string("ksana_model_perf_") + name);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  return dir;
}

Tensor MakeTensor() {
  Tensor tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {2, 3});
  float* data = tensor.GetPtr<float>();
  for (size_t i = 0; i < 6; ++i) data[i] = static_cast<float>(i + 1);
  return tensor;
}

}  // namespace

TEST(ModelPerfTensorSaverTest, WritesOneTxtFilePerTensor) {
  const auto dir = TestDir("txt");
  ModelPerfTensorSaveContext context;
  context.enabled = true;
  context.batch_id = "batch0";
  context.round = 2;
  context.output_dir = dir.string();
  context.txt_elemt_size = 1;
  ModelPerfTensorSaver saver(context);
  saver.Save(MakeTensor(), "layer0", "hidden");

  const auto path = dir / "rank0" / "batch0_2_layer0_hidden.txt";
  std::ifstream file(path);
  ASSERT_TRUE(file.is_open());
  std::stringstream content;
  content << file.rdbuf();
  EXPECT_NE(content.str().find("shape=<2,3>"), std::string::npos);
  EXPECT_NE(content.str().find("dtype=float32"), std::string::npos);
  EXPECT_NE(content.str().find("top_left"), std::string::npos);
  EXPECT_NE(content.str().find("1"), std::string::npos);
}

TEST(ModelPerfTensorSaverTest, WritesStandardSafeTensorsHeader) {
  const auto dir = TestDir("safetensors");
  ModelPerfTensorSaveContext context;
  context.enabled = true;
  context.batch_id = "batch0";
  context.round = 1;
  context.output_dir = dir.string();
  context.format = "safetensors";
  context.rank = 1;
  ModelPerfTensorSaver saver(context);
  saver.Save(MakeTensor(), "layer0", "hidden");

  const auto path = dir / "rank1" / "batch0_1_layer0_hidden.safetensors";
  std::ifstream file(path, std::ios::binary);
  ASSERT_TRUE(file.is_open());
  uint64_t header_size = 0;
  file.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));
  ASSERT_GT(header_size, 0u);
  std::string header(header_size, '\0');
  file.read(header.data(), static_cast<std::streamsize>(header.size()));
  EXPECT_NE(header.find("\"dtype\":\"F32\""), std::string::npos);
  EXPECT_NE(header.find("\"tp_rank\":\"1\""), std::string::npos);
  EXPECT_NE(header.find("\"shape\":[2,3]"), std::string::npos);
  EXPECT_NE(header.find("\"data_offsets\":[0,24]"), std::string::npos);
}

}  // namespace ksana_llm
