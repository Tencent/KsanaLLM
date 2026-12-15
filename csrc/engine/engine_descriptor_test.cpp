/* Copyright 2026 Tencent Inc.  All rights reserved.

EngineDescriptor (static contract + provider) and EngineRpcEndpointHost.
==============================================================================*/
#include "engine/engine_descriptor.h"

#include <unistd.h>

#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <memory>
#include <set>
#include <string>

#include "configure/environment.h"
#include "engine/engine_rpc_endpoint_host.h"
#include "gtest/gtest.h"
#include "models/base/base_model_config.h"

namespace ksana_llm {
namespace {

namespace fs = std::filesystem;

class TempDir {
 public:
  TempDir() {
    static int counter = 0;
    path_ = fs::temp_directory_path() /
            ("engine_descriptor_test_" + std::to_string(getpid()) + "_" + std::to_string(counter++));
    fs::create_directories(path_);
  }
  ~TempDir() {
    std::error_code error;
    fs::remove_all(path_, error);
  }
  const fs::path& path() const { return path_; }
  void Write(const std::string& name, const std::string& content) const { std::ofstream(path_ / name) << content; }

 private:
  fs::path path_;
};

TEST(EngineDescriptorTest, AllocateInstanceEpochIsNonZeroPositiveAndFresh) {
  std::set<uint64_t> epochs;
  for (int i = 0; i < 16; ++i) {
    const uint64_t epoch = AllocateInstanceEpoch();
    EXPECT_NE(epoch, 0u);
    EXPECT_LT(epoch, 1ULL << 62);
    epochs.insert(epoch);
  }
  EXPECT_GT(epochs.size(), 1u);
}

TEST(EngineDescriptorTest, ProviderRendersStaticAndDynamicFields) {
  EngineDescriptorProvider provider({{"model_id", "m"}}, 7);
  EXPECT_EQ(provider.InstanceEpoch(), 7u);
  EXPECT_EQ(provider.StaticDescriptor()["model_id"].get<std::string>(), "m");
  EXPECT_EQ(provider.ServingState(), "ready");

  auto json = provider.RenderJson();
  EXPECT_EQ(json["instance_epoch"].get<uint64_t>(), 7u);
  EXPECT_EQ(json["serving_state"].get<std::string>(), "ready");
  EXPECT_FALSE(json.contains("request_plane"));

  ASSERT_TRUE(provider.SetRequestPlane("{\"grpc_port\":50051}").OK());
  ASSERT_TRUE(provider.SetServingState("draining").OK());
  json = nlohmann::json::parse(provider.Render());
  EXPECT_EQ(json["request_plane"]["grpc_port"].get<int>(), 50051);
  EXPECT_EQ(json["serving_state"].get<std::string>(), "draining");
  EXPECT_EQ(provider.ServingState(), "draining");
  EXPECT_EQ(provider.SetServingState("drain").GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(provider.ServingState(), "draining");
  ASSERT_TRUE(provider.SetRequestPlane("null").OK());
  EXPECT_FALSE(provider.RenderJson().contains("request_plane"));
}

TEST(EngineDescriptorTest, ProviderRejectsNonObjectRequestPlane) {
  EngineDescriptorProvider provider(nlohmann::json::object(), 1);
  EXPECT_EQ(provider.SetRequestPlane("[1, 2]").GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(provider.SetRequestPlane("not json").GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_FALSE(provider.RenderJson().contains("request_plane"));
}

TEST(EngineDescriptorTest, ReadCleanUpTokenizationSpaces) {
  TempDir dir;
  EXPECT_TRUE(ReadCleanUpTokenizationSpaces(dir.path().string()));  // no tokenizer_config.json
  dir.Write("tokenizer_config.json", "{\"clean_up_tokenization_spaces\": false}");
  EXPECT_FALSE(ReadCleanUpTokenizationSpaces(dir.path().string()));
  dir.Write("tokenizer_config.json", "{\"clean_up_tokenization_spaces\": \"no\"}");
  EXPECT_TRUE(ReadCleanUpTokenizationSpaces(dir.path().string()));
  dir.Write("tokenizer_config.json", "{broken");
  EXPECT_TRUE(ReadCleanUpTokenizationSpaces(dir.path().string()));
}

TEST(EngineDescriptorTest, TokenizerFingerprintCoversFilesAndFlags) {
  TempDir dir;
  std::string fingerprint;
  EXPECT_EQ(ComputeTokenizerFingerprint(dir.path().string(), true, true, &fingerprint).GetCode(),
            RET_INVALID_ARGUMENT);

  dir.Write("tokenizer.json", "{\"model\": {}}");
  std::string base;
  ASSERT_TRUE(ComputeTokenizerFingerprint(dir.path().string(), true, true, &base).OK());
  EXPECT_EQ(base.rfind("sha256:", 0), 0u);
  EXPECT_EQ(base.size(), 7u + 64u);

  std::string again;
  ASSERT_TRUE(ComputeTokenizerFingerprint(dir.path().string(), true, true, &again).OK());
  EXPECT_EQ(base, again);

  std::string other;
  ASSERT_TRUE(ComputeTokenizerFingerprint(dir.path().string(), false, true, &other).OK());
  EXPECT_NE(base, other);
  ASSERT_TRUE(ComputeTokenizerFingerprint(dir.path().string(), true, false, &other).OK());
  EXPECT_NE(base, other);

  dir.Write("special_tokens_map.json", "{}");
  ASSERT_TRUE(ComputeTokenizerFingerprint(dir.path().string(), true, true, &other).OK());
  EXPECT_NE(base, other);
}

class BuildEngineDescriptorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    model_ = std::make_shared<BaseModelConfig>();
    model_->path = "/models/MyModel/";
    model_->tokenizer_path = tokenizer_.path().string();
    model_->head_num = 8;
    model_->num_key_value_heads = 2;
    model_->size_per_head = 64;
    model_->hidden_units = 512;
    model_->num_layer = 4;
    tokenizer_.Write("tokenizer.json", "{}");

    BatchSchedulerConfig scheduler;
    scheduler.max_token_len = 4096;
    env_.SetBatchSchedulerConfig(scheduler);
    RuntimeConfig runtime;
    runtime.attn_backend_config.block_token_num = 64;
    runtime.parallel_basic_config.attn_data_parallel_size = 2;
    runtime.parallel_basic_config.tensor_parallel_size = 8;
    env_.SetRuntimeConfig(runtime);
  }

  Environment env_;
  std::shared_ptr<BaseModelConfig> model_;
  TempDir tokenizer_;
};

TEST_F(BuildEngineDescriptorTest, RequiresBaseModelConfig) {
  nlohmann::json descriptor;
  EXPECT_EQ(BuildEngineDescriptor(env_, nullptr, EngineDescriptorOptions(), &descriptor).GetCode(),
            RET_INVALID_ARGUMENT);
}

TEST_F(BuildEngineDescriptorTest, BuildsTheRouterContract) {
  env_.SetBaseModelConfig(model_);
  nlohmann::json descriptor;
  ASSERT_TRUE(BuildEngineDescriptor(env_, nullptr, EngineDescriptorOptions(), &descriptor).OK());
  EXPECT_EQ(descriptor["schema"].get<int>(), 1);
  EXPECT_EQ(descriptor["model_id"].get<std::string>(), "MyModel");
  EXPECT_EQ(descriptor["block_token_num"].get<size_t>(), 64u);
  EXPECT_EQ(descriptor["kv_state_match_unit_tokens"].get<size_t>(), 64u);
  EXPECT_EQ(descriptor["max_token_len"].get<size_t>(), 4096u);
  EXPECT_EQ(descriptor["data_parallel_size"].get<size_t>(), 2u);
  EXPECT_EQ(descriptor["tokenizer_dir"].get<std::string>(), tokenizer_.path().string());
  EXPECT_EQ(descriptor["tokenizer_fingerprint"].get<std::string>().rfind("sha256:", 0), 0u);
  EXPECT_TRUE(descriptor["tokenizer_skip_special_tokens"].get<bool>());
  EXPECT_TRUE(descriptor["tokenizer_clean_up_tokenization_spaces"].get<bool>());
  EXPECT_TRUE(descriptor["swa"].is_null());
  EXPECT_EQ(descriptor["logical_kv"]["num_attention_heads"].get<int>(), 8);
  EXPECT_FALSE(descriptor["logical_kv"].contains("cache_types"));
  EXPECT_EQ(descriptor["scheduler"]["attention_dp_size"].get<size_t>(), 2u);
  EXPECT_EQ(descriptor["registration_attrs"]["execution.tp_size"].get<std::string>(), "8");
  EXPECT_TRUE(descriptor["supported_apis"].is_array());
}

TEST_F(BuildEngineDescriptorTest, OverridesAndSlidingWindowContract) {
  Dsv4AttnConfig dsv4;
  dsv4.sliding_window = 128;
  model_->dsv4_attn = &dsv4;
  env_.SetBaseModelConfig(model_);
  TempDir other_tokenizer;
  EngineDescriptorOptions options;
  options.model_id_override = "served-name";
  options.tokenizer_dir_override = other_tokenizer.path().string();
  options.tokenizer_skip_special_tokens = false;
  nlohmann::json descriptor;
  // Missing tokenizer.json only blanks the (informational) fingerprint.
  ASSERT_TRUE(BuildEngineDescriptor(env_, nullptr, options, &descriptor).OK());
  model_->dsv4_attn = nullptr;
  EXPECT_EQ(descriptor["model_id"].get<std::string>(), "served-name");
  EXPECT_EQ(descriptor["tokenizer_dir"].get<std::string>(), other_tokenizer.path().string());
  EXPECT_EQ(descriptor["tokenizer_fingerprint"].get<std::string>(), "");
  EXPECT_FALSE(descriptor["tokenizer_skip_special_tokens"].get<bool>());
  ASSERT_TRUE(descriptor["swa"].is_object());
  EXPECT_EQ(descriptor["swa"]["window_tokens"].get<uint32_t>(), 128u);
  EXPECT_FALSE(descriptor["swa"]["shared_swa_events"].get<bool>());
}

TEST_F(BuildEngineDescriptorTest, PublishesExecutionDtypes) {
  model_->weight_data_type = TYPE_BF16;
  env_.SetBaseModelConfig(model_);
  RuntimeConfig runtime;
  ASSERT_TRUE(env_.GetRuntimeConfig(runtime).OK());
  runtime.inter_data_type = TYPE_FP16;
  env_.SetRuntimeConfig(runtime);
  nlohmann::json descriptor;
  ASSERT_TRUE(BuildEngineDescriptor(env_, nullptr, EngineDescriptorOptions(), &descriptor).OK());
  const auto& attrs = descriptor["registration_attrs"];
  EXPECT_TRUE(attrs.contains("execution.weight_dtype"));
  EXPECT_TRUE(attrs.contains("execution.activation_dtype"));
  EXPECT_TRUE(attrs.contains("execution.quantization"));
}

TEST_F(BuildEngineDescriptorTest, UnreadableTokenizerFileBlanksTheFingerprint) {
  // tokenizer_config.json as a directory: present but unreadable as a file.
  std::filesystem::create_directories(tokenizer_.path() / "special_tokens_map.json");
  std::string fingerprint;
  EXPECT_TRUE(ComputeTokenizerFingerprint(tokenizer_.path().string(), true, true, &fingerprint).OK());
  env_.SetBaseModelConfig(model_);
  nlohmann::json descriptor;
  ASSERT_TRUE(BuildEngineDescriptor(env_, nullptr, EngineDescriptorOptions(), &descriptor).OK());
  EXPECT_EQ(descriptor["tokenizer_fingerprint"].get<std::string>(), fingerprint);
}

TEST_F(BuildEngineDescriptorTest, RejectsInvalidSchedulerContract) {
  env_.SetBaseModelConfig(model_);
  RuntimeConfig runtime;
  ASSERT_TRUE(env_.GetRuntimeConfig(runtime).OK());
  runtime.attn_backend_config.block_token_num = 0;
  env_.SetRuntimeConfig(runtime);
  nlohmann::json descriptor;
  EXPECT_EQ(BuildEngineDescriptor(env_, nullptr, EngineDescriptorOptions(), &descriptor).GetCode(),
            RET_INVALID_ARGUMENT);

  runtime.attn_backend_config.block_token_num = 64;
  runtime.parallel_basic_config.attn_data_parallel_size = 70000;
  env_.SetRuntimeConfig(runtime);
  EXPECT_EQ(BuildEngineDescriptor(env_, nullptr, EngineDescriptorOptions(), &descriptor).GetCode(),
            RET_INVALID_ARGUMENT);
}

TEST(EngineRpcEndpointHostTest, FallsBackWithoutDescriptor) {
  EngineRpcEndpointHost empty_source(nullptr);
  EXPECT_EQ(empty_source.InstanceEpoch(), 0u);

  EngineRpcEndpointHost host([]() { return std::shared_ptr<EngineDescriptorProvider>(); });
  EXPECT_EQ(host.InstanceEpoch(), 0u);
  EXPECT_EQ(host.DescriptorJson(), "{}");
  EXPECT_EQ(host.ServingState(), "draining");
  EXPECT_EQ(host.SetRequestPlane("{}").GetCode(), RET_SERVICE_TERMINATED);
  host.SetServingState("ready");  // no-op
}

TEST(EngineRpcEndpointHostTest, DelegatesToDescriptor) {
  auto provider = std::make_shared<EngineDescriptorProvider>(nlohmann::json{{"model_id", "m"}}, 42);
  EngineRpcEndpointHost host([provider]() { return provider; });
  EXPECT_EQ(host.InstanceEpoch(), 42u);
  ASSERT_TRUE(host.SetRequestPlane("{\"grpc_port\":1}").OK());
  host.SetServingState("draining");
  EXPECT_EQ(host.ServingState(), "draining");
  const auto json = nlohmann::json::parse(host.DescriptorJson());
  EXPECT_EQ(json["model_id"].get<std::string>(), "m");
  EXPECT_EQ(json["request_plane"]["grpc_port"].get<int>(), 1);
  EXPECT_EQ(json["instance_epoch"].get<uint64_t>(), 42u);
}

}  // namespace
}  // namespace ksana_llm
