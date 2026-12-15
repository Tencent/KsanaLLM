/* Copyright 2026 Tencent Inc.  All rights reserved.

RequestCheck: canonical serialization and the KLLM_REQUEST_CHECK_FILE dump.
==============================================================================*/
#include "utils/request_check.h"

#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "utils/request.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace {

// RequestCheck reads the variable once, on the first Record(); set it before any test runs.
const std::string& CheckPath() {
  static const std::string path =
      (std::filesystem::temp_directory_path() / ("request_check_test_" + std::to_string(getpid()) + ".jsonl"))
          .string();
  return path;
}

const bool kEnvSet = [] {
  std::filesystem::remove(CheckPath());
  setenv(kRequestCheckFileEnv, CheckPath().c_str(), 1);
  return true;
}();

std::shared_ptr<KsanaPythonInput> MakeInput() {
  auto input = std::make_shared<KsanaPythonInput>();
  input->input_tokens = {11, 22, 33};
  input->sampling_config.topk = 5;
  input->sampling_config.temperature = 0.5f;
  input->sampling_config.max_new_tokens = 16;
  input->sampling_config.stop_strings = {"</s>"};
  input->sampling_config.json_schema = "{\"type\":\"object\"}";
  input->sampling_config.enable_thinking = false;
  return input;
}

std::vector<nlohmann::json> ReadRecords() {
  std::vector<nlohmann::json> records;
  std::ifstream input(CheckPath());
  std::string line;
  while (std::getline(input, line)) {
    if (!line.empty()) records.push_back(nlohmann::json::parse(line));
  }
  return records;
}

TEST(RequestCheckTest, SerializeDefaultsToPythonSourceWithoutContext) {
  ASSERT_TRUE(kEnvSet);
  auto input = MakeInput();
  Request request(input, nullptr);
  const auto record = nlohmann::json::parse(RequestCheck::Serialize(request));
  EXPECT_EQ(record["source"].get<std::string>(), "python");
  EXPECT_EQ(record["check_id"].get<std::string>(), "");
  EXPECT_EQ(record["input_tokens_len"].get<int>(), 3);
  EXPECT_EQ(record["request"]["input_tokens"].get<std::vector<int>>(), (std::vector<int>{11, 22, 33}));
  EXPECT_TRUE(record["req_ctx"].empty());
  const auto& sampling = record["request"]["sampling_config"];
  EXPECT_EQ(sampling["topk"].get<int>(), 5);
  EXPECT_FLOAT_EQ(sampling["temperature"].get<float>(), 0.5f);
  EXPECT_EQ(sampling["max_new_tokens"].get<int>(), 16);
  EXPECT_EQ(sampling["stop_strings"].get<std::vector<std::string>>(), (std::vector<std::string>{"</s>"}));
  EXPECT_EQ(sampling["json_schema"].get<std::string>(), "{\"type\":\"object\"}");
  EXPECT_FALSE(sampling["enable_thinking"].get<bool>());
  EXPECT_TRUE(record["request"].contains("structured_generator_config"));
  EXPECT_TRUE(record["request"].contains("input_refit_embedding"));
  EXPECT_TRUE(record["request"].contains("request_target"));
}

TEST(RequestCheckTest, SerializeReadsSourceAndCheckIdFromContext) {
  auto input = MakeInput();
  auto ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  (*ctx)[kRequestSourceKey] = "grpc";
  (*ctx)[kRequestCheckIdKey] = "case-1";
  (*ctx)["traceparent"] = "00-abc";
  Request request(input, ctx);
  const auto record = nlohmann::json::parse(RequestCheck::Serialize(request));
  EXPECT_EQ(record["source"].get<std::string>(), "grpc");
  EXPECT_EQ(record["check_id"].get<std::string>(), "case-1");
  EXPECT_EQ(record["req_ctx"]["traceparent"].get<std::string>(), "00-abc");
}

TEST(RequestCheckTest, FingerprintTracksTokenContent) {
  auto first = MakeInput();
  auto second = MakeInput();
  auto third = MakeInput();
  third->input_tokens = {11, 22, 34};
  const auto fp = [](const std::shared_ptr<KsanaPythonInput>& input) {
    Request request(input, nullptr);
    return nlohmann::json::parse(RequestCheck::Serialize(request))["input_tokens_fnv1a"].get<std::string>();
  };
  EXPECT_EQ(fp(first), fp(second));
  EXPECT_NE(fp(first), fp(third));
  EXPECT_EQ(fp(first).size(), 16u);
}

TEST(RequestCheckTest, FingerprintUsesStandardFnv1aOffsetBasis) {
  // FNV-1a 64 of zero bytes is the offset basis itself.
  auto input = std::make_shared<KsanaPythonInput>();
  Request request(input, nullptr);
  const auto record = nlohmann::json::parse(RequestCheck::Serialize(request));
  EXPECT_EQ(record["input_tokens_fnv1a"].get<std::string>(), "cbf29ce484222325");
}

TEST(RequestCheckTest, RecordRejectsPublicFilesAndAppendsPrivateRecords) {
  const auto& path = CheckPath();
  std::ofstream(path) << "unchanged\n";
  std::filesystem::permissions(path, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write |
                                         std::filesystem::perms::group_read);

  auto input = MakeInput();
  auto ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  (*ctx)[kRequestCheckIdKey] = "record-1";
  Request first(input, ctx);
  Request second(input, nullptr);
  RequestCheck::Record(first);
  {
    std::ifstream public_file(path);
    std::string line;
    ASSERT_TRUE(std::getline(public_file, line));
    EXPECT_EQ(line, "unchanged");
    EXPECT_FALSE(std::getline(public_file, line));
  }
  ASSERT_TRUE(std::filesystem::remove(path));

  RequestCheck::Record(first);
  RequestCheck::Record(second);
  auto invalid_input = MakeInput();
  invalid_input->sampling_config.stop_strings = {std::string(1, '\xff')};
  auto invalid_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  (*invalid_ctx)[kRequestSourceKey] = "grpc";
  (*invalid_ctx)[kRequestCheckIdKey] = "invalid-utf8";
  Request invalid(invalid_input, invalid_ctx);
  RequestCheck::Record(invalid);
  const auto records = ReadRecords();
  ASSERT_EQ(records.size(), 3u);
  EXPECT_EQ(records[0]["check_id"].get<std::string>(), "record-1");
  EXPECT_EQ(records[1]["check_id"].get<std::string>(), "");
  EXPECT_TRUE(records[2].contains("error"));
  EXPECT_EQ(records[2]["check_id"], "invalid-utf8");
  EXPECT_EQ(records[2]["source"], "grpc");
  struct stat info {};
  ASSERT_EQ(stat(path.c_str(), &info), 0);
  EXPECT_EQ(info.st_mode & 0777, 0600u);
}

TEST(RequestCheckTest, SerializeCoversRefitEmbeddingAndTargets) {
  auto input = MakeInput();
  input->input_refit_embedding.pos = {1};
  input->input_refit_embedding.embeddings = {{0.5f, 1.5f}};
  std::vector<float> host_values = {1.0f, 2.0f, 3.0f};
  input->input_refit_embedding.embedding_tensors.emplace_back(MemoryLocation::LOCATION_HOST, TYPE_FP32,
                                                              std::vector<size_t>{3}, host_values.data());
  input->input_refit_embedding.additional_tensors.emplace_back(MemoryLocation::LOCATION_HOST, TYPE_FP32,
                                                               std::vector<size_t>{0}, nullptr);
  TargetDescribe logits;
  logits.token_id = {7};
  logits.slice_pos = {{0, 1}};
  logits.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  input->request_target["logits"] = logits;
  input->request_target["hidden"] = TargetDescribe();
  Request request(input, nullptr);
  const auto record = nlohmann::json::parse(RequestCheck::Serialize(request));
  const auto& refit = record["request"]["input_refit_embedding"];
  EXPECT_EQ(refit["pos"].get<std::vector<int>>(), (std::vector<int>{1}));
  ASSERT_EQ(refit["embeddings"].size(), 1u);
  EXPECT_EQ(refit["embeddings"][0]["size"].get<size_t>(), 2u);
  EXPECT_EQ(refit["embeddings"][0]["fnv1a"].get<std::string>().size(), 16u);
  ASSERT_EQ(refit["embedding_tensors"].size(), 1u);
  EXPECT_TRUE(refit["embedding_tensors"][0].contains("fnv1a"));
  ASSERT_EQ(refit["additional_tensors"].size(), 1u);
  EXPECT_FALSE(refit["additional_tensors"][0].contains("fnv1a"));  // empty tensor: no content hash
  EXPECT_EQ(refit["python_objects"].get<size_t>(), 0u);
  const auto& targets = record["request"]["request_target"];
  ASSERT_EQ(targets.size(), 2u);
  EXPECT_EQ(targets["logits"]["token_id"].get<std::vector<int>>(), (std::vector<int>{7}));
  EXPECT_EQ(targets["logits"]["token_reduce_mode"].get<int>(), static_cast<int>(TokenReduceMode::GATHER_TOKEN_ID));
  EXPECT_TRUE(targets.contains("hidden"));
}

}  // namespace
}  // namespace ksana_llm
