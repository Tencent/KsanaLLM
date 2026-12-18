/* Copyright 2026 Tencent Inc.  All rights reserved.

ParseGrpcEndpointConfig: setting.grpc_endpoint yaml plus the
KLLM_GRPC_ENDPOINT_PORT / KLLM_GRPC_ENDPOINT_HOST overrides.
==============================================================================*/
#include <stdlib.h>
#include <unistd.h>

#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <string>

#include "configure/environment.h"
#include "configure/yaml_reader.h"
#include "gtest/gtest.h"

namespace ksana_llm {
namespace {

class GrpcEndpointConfigTest : public ::testing::Test {
 protected:
  void SetUp() override {
    unsetenv("KLLM_GRPC_ENDPOINT_PORT");
    unsetenv("KLLM_GRPC_ENDPOINT_HOST");
  }
  void TearDown() override {
    unsetenv("KLLM_GRPC_ENDPOINT_PORT");
    unsetenv("KLLM_GRPC_ENDPOINT_HOST");
    if (!path_.empty()) std::filesystem::remove(path_);
  }

  // Parses `yaml` (the body under `setting:`) into `config`.
  Status Parse(const std::string& yaml, GrpcEndpointConfig* config) {
    path_ = (std::filesystem::temp_directory_path() /
             ("grpc_endpoint_config_test_" + std::to_string(getpid()) + ".yaml"))
                .string();
    std::ofstream(path_) << "setting:\n" << yaml;
    YamlReader reader;
    const Status loaded = reader.LoadFile(path_);
    if (!loaded.OK()) return loaded;
    return ParseGrpcEndpointConfig(reader, *config);
  }

  std::string path_;
};

TEST_F(GrpcEndpointConfigTest, DefaultsWhenSectionIsAbsent) {
  GrpcEndpointConfig config;
  ASSERT_TRUE(Parse("  log:\n    level: INFO\n", &config).OK());
  const GrpcEndpointConfig defaults;
  EXPECT_FALSE(config.enable);
  EXPECT_EQ(config.host, "127.0.0.1");
  EXPECT_EQ(config.port, defaults.port);
  EXPECT_EQ(config.max_open_requests, defaults.max_open_requests);
  EXPECT_EQ(config.max_message_bytes, defaults.max_message_bytes);
  EXPECT_EQ(config.output_threads, defaults.output_threads);
  EXPECT_EQ(config.shutdown_grace_ms, defaults.shutdown_grace_ms);
  EXPECT_TRUE(config.tokenizer_skip_special_tokens);
}

TEST_F(GrpcEndpointConfigTest, ReadsEveryYamlField) {
  GrpcEndpointConfig config;
  ASSERT_TRUE(Parse("  grpc_endpoint:\n"
                    "    enable: true\n"
                    "    host: 127.0.0.1\n"
                    "    port: 50051\n"
                    "    max_open_requests: 16\n"
                    "    max_message_bytes: 4096\n"
                    "    model_id: DeepSeek-V4.1\n"
                    "    tokenizer_dir: /models/tok\n"
                    "    tokenizer_skip_special_tokens: false\n"
                    "    output_threads: 0\n"
                    "    shutdown_grace_ms: 10\n",
                    &config)
                  .OK());
  EXPECT_TRUE(config.enable);
  EXPECT_EQ(config.host, "127.0.0.1");
  EXPECT_EQ(config.port, 50051u);
  EXPECT_EQ(config.max_open_requests, 16u);
  EXPECT_EQ(config.max_message_bytes, 4096u);
  EXPECT_EQ(config.model_id, "DeepSeek-V4.1");
  EXPECT_EQ(config.tokenizer_dir, "/models/tok");
  EXPECT_FALSE(config.tokenizer_skip_special_tokens);
  // 0 output threads is clamped to 1.
  EXPECT_EQ(config.output_threads, 1u);
  EXPECT_EQ(config.shutdown_grace_ms, 10u);
}

TEST_F(GrpcEndpointConfigTest, PortEnvironmentEnablesAndHostOverrides) {
  setenv("KLLM_GRPC_ENDPOINT_PORT", "50152", 1);
  setenv("KLLM_GRPC_ENDPOINT_HOST", "10.0.0.1", 1);
  GrpcEndpointConfig config;
  ASSERT_TRUE(Parse("  grpc_endpoint:\n    enable: false\n    port: 1\n", &config).OK());
  EXPECT_TRUE(config.enable);
  EXPECT_EQ(config.port, 50152u);
  EXPECT_EQ(config.host, "10.0.0.1");
}

TEST_F(GrpcEndpointConfigTest, HostEnvironmentAloneDoesNotEnable) {
  setenv("KLLM_GRPC_ENDPOINT_HOST", "10.0.0.1", 1);
  GrpcEndpointConfig config;
  ASSERT_TRUE(Parse("  log:\n    level: INFO\n", &config).OK());
  EXPECT_FALSE(config.enable);
  EXPECT_EQ(config.host, "10.0.0.1");
}

TEST_F(GrpcEndpointConfigTest, ZeroPortEnablesEphemeralBinding) {
  GrpcEndpointConfig config;
  ASSERT_TRUE(Parse("  grpc_endpoint:\n    enable: true\n    port: 0\n", &config).OK());
  EXPECT_TRUE(config.enable);
  EXPECT_EQ(config.port, 0u);
  setenv("KLLM_GRPC_ENDPOINT_PORT", "0", 1);
  ASSERT_TRUE(Parse("  grpc_endpoint:\n    enable: false\n    port: 1234\n", &config).OK());
  EXPECT_TRUE(config.enable);
  EXPECT_EQ(config.port, 0u);
}

TEST_F(GrpcEndpointConfigTest, InvalidYamlLimitReportsEnvironmentActivation) {
  setenv("KLLM_GRPC_ENDPOINT_PORT", "0", 1);
  GrpcEndpointConfig config;
  const Status status = Parse("  grpc_endpoint:\n    enable: false\n    max_open_requests: 0\n", &config);
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_NE(status.GetMessage().find("max_open_requests"), std::string::npos);
  EXPECT_NE(status.GetMessage().find("enabled by KLLM_GRPC_ENDPOINT_PORT"), std::string::npos);
}

TEST_F(GrpcEndpointConfigTest, RejectsInvalidPortEnvironment) {
  for (const char* bad : {"abc", "12x", "70000", "99999999999999999999999"}) {
    setenv("KLLM_GRPC_ENDPOINT_PORT", bad, 1);
    GrpcEndpointConfig config;
    const Status status = Parse("  log:\n    level: INFO\n", &config);
    EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT) << bad;
    EXPECT_NE(status.GetMessage().find("KLLM_GRPC_ENDPOINT_PORT"), std::string::npos) << bad;
  }
}

TEST_F(GrpcEndpointConfigTest, ValidatesEnabledLimits) {
  struct Case {
    const char* yaml;
    const char* message;
  };
  const Case cases[] = {
      {"    enable: true\n    port: 70000\n", "port"},
      {"    enable: true\n    max_open_requests: 0\n", "max_open_requests"},
      {"    enable: true\n    max_message_bytes: 100\n", "max_message_bytes"},
      {"    enable: true\n    max_message_bytes: 4294967296\n", "max_message_bytes"},
      {"    enable: true\n    output_threads: 65\n", "output_threads"},
  };
  for (const Case& item : cases) {
    GrpcEndpointConfig config;
    const Status status = Parse(std::string("  grpc_endpoint:\n") + item.yaml, &config);
    EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT) << item.yaml;
    EXPECT_NE(status.GetMessage().find(item.message), std::string::npos) << status.GetMessage();
  }
}

TEST_F(GrpcEndpointConfigTest, LimitsAreNotCheckedWhenDisabled) {
  GrpcEndpointConfig config;
  EXPECT_TRUE(Parse("  grpc_endpoint:\n    enable: false\n    max_open_requests: 0\n", &config).OK());
  EXPECT_FALSE(config.enable);
}

}  // namespace
}  // namespace ksana_llm
