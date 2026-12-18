/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/env_setup.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "loguru.hpp"

namespace ksana_llm {

namespace {
// Read an env var, returning std::nullopt-like sentinel for "unset".
std::string GetEnvOr(const char *name, const std::string &fallback) {
  const char *val = std::getenv(name);
  return val != nullptr ? std::string(val) : fallback;
}

bool EnvIsSet(const char *name) { return std::getenv(name) != nullptr; }

// Create a temporary YAML file with the given content and return its path.
// Pattern follows environment_test.cpp's create_model_config_yaml lambda.
std::string WriteTempYaml(const std::string &content) {
  std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
  std::filesystem::path temp_file = temp_dir / "ksana_env_setup_test.yaml";
  std::ofstream file(temp_file);
  if (!file.is_open()) {
    return "";
  }
  file << content;
  file.close();
  return temp_file.string();
}
}  // namespace

// ---------------------------------------------------------------------------
// Fixture: snapshot & restore every env var the tests may touch.
// ---------------------------------------------------------------------------
class EnvSetupTest : public ::testing::Test {
 protected:
  // Union of all env vars any test below may set/unset.
  // ⚠️ When you add a new env var to a test, add its name here too.
  const std::vector<const char *> kEnvNames = {
      // Kunlun platform generic defaults.
      "XMLIR_ENABLE_FAST_FC", "XPUAPI_SDNN_BF16_ROUND_MODE", "BKCL_TREE_THRESHOLD", "XINFER_QUANT_SDNN",
      "XINFER_SIGMOID_GROUP_TOPK_UNSTABLE", "XPU_FLASH_ATTENTION_DECODER_USE_BALANCE",
      "XPU_FLASH_ATTENTION_DECODER_DYNAMIC_PARTITION",
      // cuda_graph conditional injection (Kunlun).
      "XMLIR_FORCE_USE_XPU_GRAPH", "XMLIR_DIST_SINGLETON_STREAM", "DIST_MULTI_STREAM", "XPU_USE_DEFAULT_CTX",
      // Kunlun unconditional platform defaults.
      "CUDART_DUMMY_REGISTER", "BKCL_INFERENCE",
      // Kunlun model-specific communication defaults.
      "XCCL_MESH_ALGO",
      // Test-specific vars used by InjectEnvVars direct-call tests.
      "TEST_VAR_A", "TEST_VAR_B", "TEST_VAR_C", "TEST_VAR_D", "TEST_YAML_ONLY"};

  void SetUp() override {
    saved_.clear();
    for (const char *name : kEnvNames) {
      const char *val = std::getenv(name);
      saved_.emplace_back(name, val != nullptr ? std::optional<std::string>(val) : std::nullopt);
      unsetenv(name);
    }
  }

  void TearDown() override {
    for (const auto &[name, val] : saved_) {
      if (val.has_value()) {
        setenv(name.c_str(), val->c_str(), 1);
      } else {
        unsetenv(name.c_str());
      }
    }
  }

  std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};

// ===========================================================================
// Part 1: InjectEnvVars direct-call tests.
//
// These bypass SetupRuntimeEnv to test the core pipeline with controlled
// inputs (custom EnvVar tables, custom YAML). Works on ALL platforms because
// InjectEnvVars is platform-agnostic.
// ===========================================================================

// --- Pass B: default var injected when shell unset ---
TEST_F(EnvSetupTest, InjectDefaultVarWhenShellUnset) {
  YamlReader yaml_reader;  // empty root node → no YAML overrides
  RuntimeConfig rc;
  BaseModelConfig mc;
  mc.type = "test_model";

  std::vector<EnvVar> defaults = {
      {"TEST_VAR_A", "default_a", "", "test var A"},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", defaults, {});

  EXPECT_EQ(GetEnvOr("TEST_VAR_A", ""), "default_a");
}

// --- Pass B: shell export wins over default ---
TEST_F(EnvSetupTest, InjectDefaultVarShellWinsOverDefault) {
  setenv("TEST_VAR_A", "shell_a", 1);
  YamlReader yaml_reader;
  RuntimeConfig rc;
  BaseModelConfig mc;
  mc.type = "test_model";

  std::vector<EnvVar> defaults = {
      {"TEST_VAR_A", "default_a", "", "test var A"},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", defaults, {});

  EXPECT_EQ(GetEnvOr("TEST_VAR_A", ""), "shell_a");
}

// --- Pass B: YAML override wins over default when shell unset ---
TEST_F(EnvSetupTest, InjectYamlOverrideWinsOverDefault) {
  std::string yaml_path = WriteTempYaml(
      "setting:\n"
      "  environment_variable_config:\n"
      "    test:\n"
      "      TEST_VAR_A: yaml_a\n");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  RuntimeConfig rc;
  BaseModelConfig mc;
  mc.type = "test_model";

  std::vector<EnvVar> defaults = {
      {"TEST_VAR_A", "default_a", "", "test var A"},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", defaults, {});

  EXPECT_EQ(GetEnvOr("TEST_VAR_A", ""), "yaml_a");
}

// --- Pass B: shell export wins over YAML override ---
TEST_F(EnvSetupTest, InjectShellWinsOverYamlOverride) {
  setenv("TEST_VAR_A", "shell_a", 1);
  std::string yaml_path = WriteTempYaml(
      "setting:\n"
      "  environment_variable_config:\n"
      "    test:\n"
      "      TEST_VAR_A: yaml_a\n");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  RuntimeConfig rc;
  BaseModelConfig mc;
  mc.type = "test_model";

  std::vector<EnvVar> defaults = {
      {"TEST_VAR_A", "default_a", "", "test var A"},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", defaults, {});

  EXPECT_EQ(GetEnvOr("TEST_VAR_A", ""), "shell_a");
}

// --- Pass A: YAML-only var (not in defaults) injected ---
TEST_F(EnvSetupTest, InjectYamlOnlyVar) {
  std::string yaml_path = WriteTempYaml(
      "setting:\n"
      "  environment_variable_config:\n"
      "    test:\n"
      "      TEST_YAML_ONLY: yaml_val\n");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  RuntimeConfig rc;
  BaseModelConfig mc;
  mc.type = "test_model";

  // Empty defaults — only YAML overrides should be injected.
  InjectEnvVars(rc, mc, yaml_reader, "test", {}, {});

  EXPECT_EQ(GetEnvOr("TEST_YAML_ONLY", ""), "yaml_val");
}

// --- Pass A: shell export wins over YAML-only var ---
TEST_F(EnvSetupTest, InjectYamlOnlyVarShellWins) {
  setenv("TEST_YAML_ONLY", "shell_val", 1);
  std::string yaml_path = WriteTempYaml(
      "setting:\n"
      "  environment_variable_config:\n"
      "    test:\n"
      "      TEST_YAML_ONLY: yaml_val\n");
  ASSERT_FALSE(yaml_path.empty());

  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  RuntimeConfig rc;
  BaseModelConfig mc;
  mc.type = "test_model";

  InjectEnvVars(rc, mc, yaml_reader, "test", {}, {});

  EXPECT_EQ(GetEnvOr("TEST_YAML_ONLY", ""), "shell_val");
}

// --- model_specific: vars injected when model type matches ---
TEST_F(EnvSetupTest, InjectModelSpecificVars) {
  YamlReader yaml_reader;
  RuntimeConfig rc;
  BaseModelConfig mc;
  mc.type = "my_model";

  std::unordered_map<std::string, std::vector<EnvVar>> model_specific = {
      {"my_model", {{"TEST_VAR_B", "model_b", "", "model-specific var"}}},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", {}, model_specific);

  EXPECT_EQ(GetEnvOr("TEST_VAR_B", ""), "model_b");
}

// --- model_specific: vars NOT injected when model type does not match ---
TEST_F(EnvSetupTest, InjectSkipsModelSpecificForUnknownModel) {
  YamlReader yaml_reader;
  RuntimeConfig rc;
  BaseModelConfig mc;
  mc.type = "other_model";

  std::unordered_map<std::string, std::vector<EnvVar>> model_specific = {
      {"my_model", {{"TEST_VAR_B", "model_b", "", "model-specific var"}}},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", {}, model_specific);

  EXPECT_FALSE(EnvIsSet("TEST_VAR_B"));
}

// --- condition gate: var injected when condition is met ---
TEST_F(EnvSetupTest, InjectConditionGatedVarWhenEnabled) {
  YamlReader yaml_reader;
  RuntimeConfig rc;
  rc.enable_cuda_graph = true;
  BaseModelConfig mc;
  mc.type = "test_model";

  std::vector<EnvVar> defaults = {
      {"TEST_VAR_C", "default_c", "enable_cuda_graph", "conditional var"},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", defaults, {});

  EXPECT_EQ(GetEnvOr("TEST_VAR_C", ""), "default_c");
}

// --- condition gate: var NOT injected when condition is not met ---
TEST_F(EnvSetupTest, InjectSkipsConditionGatedVarWhenDisabled) {
  YamlReader yaml_reader;
  RuntimeConfig rc;
  rc.enable_cuda_graph = false;
  BaseModelConfig mc;
  mc.type = "test_model";

  std::vector<EnvVar> defaults = {
      {"TEST_VAR_C", "default_c", "enable_cuda_graph", "conditional var"},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", defaults, {});

  EXPECT_FALSE(EnvIsSet("TEST_VAR_C"));
}

// --- condition gate: shell residual value preserved when condition is off ---
// (overwrite=0 means we don't touch it, but it also won't be "injected")
TEST_F(EnvSetupTest, InjectConditionGatedShellResidualPreserved) {
  setenv("TEST_VAR_C", "shell_residual", 1);
  YamlReader yaml_reader;
  RuntimeConfig rc;
  rc.enable_cuda_graph = false;
  BaseModelConfig mc;
  mc.type = "test_model";

  std::vector<EnvVar> defaults = {
      {"TEST_VAR_C", "default_c", "enable_cuda_graph", "conditional var"},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", defaults, {});

  // Shell value survives (overwrite=0, and we didn't call setenv at all).
  EXPECT_EQ(GetEnvOr("TEST_VAR_C", ""), "shell_residual");
}

// --- unknown condition: fail-closed (NOT injected) ---
TEST_F(EnvSetupTest, InjectUnknownConditionFailsClosed) {
  YamlReader yaml_reader;
  RuntimeConfig rc;
  rc.enable_cuda_graph = true;  // even with this on, unknown condition fails closed
  BaseModelConfig mc;
  mc.type = "test_model";

  std::vector<EnvVar> defaults = {
      {"TEST_VAR_D", "default_d", "nonexistent_condition", "var with bad condition"},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", defaults, {});

  // Unknown condition → NOT injected (fail-closed).
  EXPECT_FALSE(EnvIsSet("TEST_VAR_D"));
}

// --- empty condition: unconditional injection ---
TEST_F(EnvSetupTest, InjectEmptyConditionIsUnconditional) {
  YamlReader yaml_reader;
  RuntimeConfig rc;
  rc.enable_cuda_graph = false;  // even with cuda_graph off, empty condition injects
  BaseModelConfig mc;
  mc.type = "test_model";

  std::vector<EnvVar> defaults = {
      {"TEST_VAR_D", "default_d", "", "unconditional var"},
  };
  InjectEnvVars(rc, mc, yaml_reader, "test", defaults, {});

  EXPECT_EQ(GetEnvOr("TEST_VAR_D", ""), "default_d");
}

// --- no defaults, no YAML: nothing injected, no crash ---
TEST_F(EnvSetupTest, InjectEmptyEverythingIsNoOp) {
  YamlReader yaml_reader;
  RuntimeConfig rc;
  BaseModelConfig mc;
  mc.type = "test_model";

  InjectEnvVars(rc, mc, yaml_reader, "test", {}, {});

  EXPECT_FALSE(EnvIsSet("TEST_VAR_A"));
  EXPECT_FALSE(EnvIsSet("TEST_YAML_ONLY"));
}

// ===========================================================================
// Part 2: SetupRuntimeEnv tests (platform-specific entry point).
//
// These test the full platform entry point. On Kunlun, the default tables
// (kPlatformGenericEnvs + kModelSpecificEnvs) are exercised. On other
// platforms, SetupRuntimeEnv is a no-op.
//
// Note: SetupRuntimeEnv requires a YamlReader, but the Kunlun implementation
// passes it through to InjectEnvVars which calls parse_yaml_env_overrides.
// An empty YamlReader (no LoadFile) yields an empty root node → empty
// overrides, so we can test the default-injection paths without a YAML file.
// ===========================================================================

#if defined(ENABLE_KUNLUN)

TEST_F(EnvSetupTest, KunlunMeshDefaultIsLimitedToDeepseekV41Tp4) {
  struct Case {
    const char *model_type;
    size_t tp;
    const char *expected;
  };
  const std::vector<Case> cases = {
      {"deepseek_v41", 4, "1"},      {"deepseek_v41", 2, "<unset>"}, {"deepseek_v41", 8, "<unset>"},
      {"deepseek_v4", 4, "<unset>"}, {"kimi_k2", 4, "<unset>"},
  };
  YamlReader yaml_reader;
  for (const auto &test_case : cases) {
    SCOPED_TRACE(std::string(test_case.model_type) + " TP" + std::to_string(test_case.tp));
    unsetenv("XCCL_MESH_ALGO");
    RuntimeConfig runtime_config;
    runtime_config.parallel_basic_config.tensor_parallel_size = test_case.tp;
    BaseModelConfig model_config;
    model_config.type = test_case.model_type;

    SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

    EXPECT_EQ(GetEnvOr("XCCL_MESH_ALGO", "<unset>"), test_case.expected);
  }
}

TEST_F(EnvSetupTest, KunlunDeepseekV41Tp4MeshRespectsShellOverride) {
  setenv("XCCL_MESH_ALGO", "0", 1);
  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  runtime_config.parallel_basic_config.tensor_parallel_size = 4;
  BaseModelConfig model_config;
  model_config.type = "deepseek_v41";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_EQ(GetEnvOr("XCCL_MESH_ALGO", ""), "0");
}

TEST_F(EnvSetupTest, KunlunDeepseekV41Tp4MeshRespectsYamlAndShellPriority) {
  const std::string yaml_path = WriteTempYaml(
      "setting:\n"
      "  environment_variable_config:\n"
      "    kunlun:\n"
      "      XCCL_MESH_ALGO: '0'\n");
  ASSERT_FALSE(yaml_path.empty());
  YamlReader yaml_reader;
  ASSERT_TRUE(yaml_reader.LoadFile(yaml_path).OK());
  RuntimeConfig runtime_config;
  runtime_config.parallel_basic_config.tensor_parallel_size = 4;
  BaseModelConfig model_config;
  model_config.type = "deepseek_v41";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);
  EXPECT_EQ(GetEnvOr("XCCL_MESH_ALGO", ""), "0");

  setenv("XCCL_MESH_ALGO", "1", 1);
  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);
  EXPECT_EQ(GetEnvOr("XCCL_MESH_ALGO", ""), "1");
}

// On Kunlun, SetupRuntimeEnv injects model-specific defaults for kimi_k25.
TEST_F(EnvSetupTest, KunlunInjectsKimiK25DefaultsWhenUnset) {
  YamlReader yaml_reader;
  RuntimeConfig runtime_config;  // enable_cuda_graph defaults to false.
  BaseModelConfig model_config;
  model_config.type = "kimi_k25";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_EQ(GetEnvOr("XMLIR_ENABLE_FAST_FC", ""), "true");
  EXPECT_EQ(GetEnvOr("XPUAPI_SDNN_BF16_ROUND_MODE", ""), "3");
  EXPECT_EQ(GetEnvOr("BKCL_TREE_THRESHOLD", ""), "1048576");
  EXPECT_EQ(GetEnvOr("XINFER_QUANT_SDNN", ""), "1");
  EXPECT_EQ(GetEnvOr("XINFER_SIGMOID_GROUP_TOPK_UNSTABLE", ""), "1");
  EXPECT_EQ(GetEnvOr("XPU_FLASH_ATTENTION_DECODER_USE_BALANCE", ""), "1");
  EXPECT_EQ(GetEnvOr("XPU_FLASH_ATTENTION_DECODER_DYNAMIC_PARTITION", ""), "1");
}

// kimi_k2 uses the same env vars as kimi_k25.
TEST_F(EnvSetupTest, KunlunInjectsKimiK2DefaultsWhenUnset) {
  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  BaseModelConfig model_config;
  model_config.type = "kimi_k2";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_EQ(GetEnvOr("XMLIR_ENABLE_FAST_FC", ""), "true");
  EXPECT_EQ(GetEnvOr("XPUAPI_SDNN_BF16_ROUND_MODE", ""), "3");
  EXPECT_EQ(GetEnvOr("BKCL_TREE_THRESHOLD", ""), "1048576");
  EXPECT_EQ(GetEnvOr("XINFER_QUANT_SDNN", ""), "1");
  EXPECT_EQ(GetEnvOr("XINFER_SIGMOID_GROUP_TOPK_UNSTABLE", ""), "1");
  EXPECT_EQ(GetEnvOr("XPU_FLASH_ATTENTION_DECODER_USE_BALANCE", ""), "1");
  EXPECT_EQ(GetEnvOr("XPU_FLASH_ATTENTION_DECODER_DYNAMIC_PARTITION", ""), "1");
}

// deepseek_v3 shares the DeepSeek-V3 architecture tuning list with kimi_k2/
// kimi_k25 (unsloth-normalized Kimi-K2.6 exports carry text_config.model_type
// == "deepseek_v3").
TEST_F(EnvSetupTest, KunlunInjectsDeepseekV3DefaultsWhenUnset) {
  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  BaseModelConfig model_config;
  model_config.type = "deepseek_v3";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_EQ(GetEnvOr("XMLIR_ENABLE_FAST_FC", ""), "true");
  EXPECT_EQ(GetEnvOr("XPUAPI_SDNN_BF16_ROUND_MODE", ""), "3");
  EXPECT_EQ(GetEnvOr("BKCL_TREE_THRESHOLD", ""), "1048576");
  EXPECT_EQ(GetEnvOr("XINFER_QUANT_SDNN", ""), "1");
  EXPECT_EQ(GetEnvOr("XINFER_SIGMOID_GROUP_TOPK_UNSTABLE", ""), "1");
  EXPECT_EQ(GetEnvOr("XPU_FLASH_ATTENTION_DECODER_USE_BALANCE", ""), "1");
  EXPECT_EQ(GetEnvOr("XPU_FLASH_ATTENTION_DECODER_DYNAMIC_PARTITION", ""), "1");
}

// Models outside the DeepSeek-V3 architecture on Kunlun only get
// platform-generic (cuda_graph) vars, not the architecture-specific tuning
// variables.
TEST_F(EnvSetupTest, KunlunSkipsKimiVarsForNonKimiModel) {
  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  BaseModelConfig model_config;
  model_config.type = "qwen3_moe";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_FALSE(EnvIsSet("XMLIR_ENABLE_FAST_FC"));
  EXPECT_FALSE(EnvIsSet("XPUAPI_SDNN_BF16_ROUND_MODE"));
  EXPECT_FALSE(EnvIsSet("BKCL_TREE_THRESHOLD"));
  EXPECT_FALSE(EnvIsSet("XINFER_QUANT_SDNN"));
}

// overwrite=0 semantics: a preset (user) value must survive.
TEST_F(EnvSetupTest, KunlunDoesNotOverridePresetKimiDefaults) {
  setenv("XMLIR_ENABLE_FAST_FC", "false", 1);
  setenv("BKCL_TREE_THRESHOLD", "42", 1);

  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  BaseModelConfig model_config;
  model_config.type = "kimi_k2";
  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_EQ(GetEnvOr("XMLIR_ENABLE_FAST_FC", ""), "false");
  EXPECT_EQ(GetEnvOr("BKCL_TREE_THRESHOLD", ""), "42");
  // Untouched ones still get their defaults.
  EXPECT_EQ(GetEnvOr("XPUAPI_SDNN_BF16_ROUND_MODE", ""), "3");
}

// cuda_graph env vars are only injected when enable_cuda_graph is true.
TEST_F(EnvSetupTest, KunlunSkipsCudaGraphEnvWhenDisabled) {
  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  runtime_config.enable_cuda_graph = false;
  BaseModelConfig model_config;
  model_config.type = "kimi_k25";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_FALSE(EnvIsSet("XMLIR_FORCE_USE_XPU_GRAPH"));
  EXPECT_FALSE(EnvIsSet("XMLIR_DIST_SINGLETON_STREAM"));
  EXPECT_FALSE(EnvIsSet("DIST_MULTI_STREAM"));
  EXPECT_FALSE(EnvIsSet("XPU_USE_DEFAULT_CTX"));
}

TEST_F(EnvSetupTest, KunlunInjectsCudaGraphEnvWhenEnabled) {
  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  runtime_config.enable_cuda_graph = true;
  BaseModelConfig model_config;
  model_config.type = "kimi_k2";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_EQ(GetEnvOr("XMLIR_FORCE_USE_XPU_GRAPH", ""), "1");
  EXPECT_EQ(GetEnvOr("XMLIR_DIST_SINGLETON_STREAM", ""), "true");
  EXPECT_EQ(GetEnvOr("DIST_MULTI_STREAM", ""), "true");
  EXPECT_EQ(GetEnvOr("XPU_USE_DEFAULT_CTX", ""), "1");
}

// A preset conflicting XPU-Graph value is respected (overwrite=0), and the
// function must not crash while warning about the mismatch.
TEST_F(EnvSetupTest, KunlunRespectsPresetCudaGraphOverride) {
  setenv("XMLIR_FORCE_USE_XPU_GRAPH", "0", 1);

  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  runtime_config.enable_cuda_graph = true;
  BaseModelConfig model_config;
  model_config.type = "kimi_k2";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_EQ(GetEnvOr("XMLIR_FORCE_USE_XPU_GRAPH", ""), "0");
  // The other three still get injected defaults.
  EXPECT_EQ(GetEnvOr("XMLIR_DIST_SINGLETON_STREAM", ""), "true");
}

// cuda_graph off but shell has residual value: value preserved (not overwritten),
// and the function must not crash.
TEST_F(EnvSetupTest, KunlunCudaGraphOffShellResidualPreserved) {
  setenv("XMLIR_FORCE_USE_XPU_GRAPH", "1", 1);

  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  runtime_config.enable_cuda_graph = false;
  BaseModelConfig model_config;
  model_config.type = "kimi_k2";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  // Shell residual survives — we didn't call setenv (condition gate skipped).
  EXPECT_EQ(GetEnvOr("XMLIR_FORCE_USE_XPU_GRAPH", ""), "1");
  // Other cuda_graph vars also not injected.
  EXPECT_FALSE(EnvIsSet("XMLIR_DIST_SINGLETON_STREAM"));
}

// CUDART_DUMMY_REGISTER must be injected UNCONDITIONALLY — it is gated on the
// CUDA-12 compat Runtime-API 801, not on cuda_graph, so it must appear even when
// the graph switch is off.
TEST_F(EnvSetupTest, KunlunInjectsCudartDummyRegisterUnconditionally) {
  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  runtime_config.enable_cuda_graph = false;  // must NOT gate this var
  BaseModelConfig model_config;
  model_config.type = "kimi_k2";

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_EQ(GetEnvOr("CUDART_DUMMY_REGISTER", ""), "1");
}

// SetupDefaultRuntimeEnv() is the no-config entry point used by test harnesses
// that touch device memory without parsing a schedule config. It must inject the
// unconditional platform defaults (CUDART_DUMMY_REGISTER) and nothing gated.
TEST_F(EnvSetupTest, KunlunSetupDefaultRuntimeEnvInjectsCudartDummyRegister) {
  SetupDefaultRuntimeEnv();

  EXPECT_EQ(GetEnvOr("CUDART_DUMMY_REGISTER", ""), "1");
  // Conditional cuda_graph vars must NOT be injected (default enable_cuda_graph=false).
  EXPECT_FALSE(EnvIsSet("XMLIR_FORCE_USE_XPU_GRAPH"));
  // Model-specific vars must NOT be injected (default empty model type).
  EXPECT_FALSE(EnvIsSet("XMLIR_ENABLE_FAST_FC"));
}

#else  // NVIDIA / Ascend / ZiXiao: SetupRuntimeEnv is a no-op placeholder.

// On non-Kunlun platforms the function must be callable, must not crash, and
// must not inject any of the Kunlun-specific env vars.
TEST_F(EnvSetupTest, NonKunlunSetupIsNoOp) {
  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  BaseModelConfig model_config;

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_FALSE(EnvIsSet("XMLIR_ENABLE_FAST_FC"));
  EXPECT_FALSE(EnvIsSet("XPUAPI_SDNN_BF16_ROUND_MODE"));
  EXPECT_FALSE(EnvIsSet("BKCL_TREE_THRESHOLD"));
  EXPECT_FALSE(EnvIsSet("XMLIR_FORCE_USE_XPU_GRAPH"));
}

// Even with cuda_graph enabled, non-Kunlun platforms inject nothing.
TEST_F(EnvSetupTest, NonKunlunSetupIsNoOpWithCudaGraph) {
  YamlReader yaml_reader;
  RuntimeConfig runtime_config;
  runtime_config.enable_cuda_graph = true;
  BaseModelConfig model_config;

  SetupRuntimeEnv(runtime_config, model_config, yaml_reader);

  EXPECT_FALSE(EnvIsSet("XMLIR_FORCE_USE_XPU_GRAPH"));
  EXPECT_FALSE(EnvIsSet("DIST_MULTI_STREAM"));
}

#endif  // ENABLE_KUNLUN

}  // namespace ksana_llm
