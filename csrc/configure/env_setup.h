/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "configure/yaml_reader.h"

namespace ksana_llm {

// A single environment variable to inject.
struct EnvVar {
  std::string name;
  std::string default_value;

  // Condition gate: if non-empty, the variable is only injected when the
  // corresponding runtime_config flag is true. The string must be the name of
  // a registered condition (see CONDITION_CHECKERS table in env_setup_helper.cpp).
  // Empty string means unconditional injection (platform-level default).
  std::string condition;

  // Human-readable description for logging/debugging.
  std::string description;
};

// Public injection logic (shared by all platforms).
//
// Implements the full pipeline:
//   Step 1: Parse YAML overrides from the platform's section.
//   Step 2: Merge platform generic + model-specific into effective_envs.
//   Step 3: Inject (shell export > YAML > platform defaults, overwrite=0).
//   Step 4: Log recommended/yaml/actual for each var, warn on mismatch.
//           Also warns on condition-gated vars that have shell residual
//           values when the condition is not met (e.g. cuda_graph vars
//           when enable_cuda_graph=false).
//
// Each platform's env_setup.cpp calls this with its own section_name and
// default tables from its env_var_table.h. Platforms without defaults pass
// empty tables — only YAML overrides are injected.
//
// The helper functions (check_setenv / log_env / should_inject /
// parse_yaml_env_overrides) are implementation details of env_setup_helper.cpp
// and are intentionally NOT declared here — they have no external callers.
void InjectEnvVars(const RuntimeConfig &runtime_config, const BaseModelConfig &model_config,
                   const YamlReader &yaml_reader, const std::string &section_name,
                   const std::vector<EnvVar> &platform_generic = {},
                   const std::unordered_map<std::string, std::vector<EnvVar>> &model_specific = {});

// Overload taking the model type string directly instead of a BaseModelConfig.
// Only the type is ever used for model-specific lookup, so entry points that
// have no parsed model config (e.g. test harnesses injecting platform defaults)
// can call this without linking the model_base library.
void InjectEnvVars(const RuntimeConfig &runtime_config, const std::string &model_type,
                   const YamlReader &yaml_reader, const std::string &section_name,
                   const std::vector<EnvVar> &platform_generic = {},
                   const std::unordered_map<std::string, std::vector<EnvVar>> &model_specific = {});

// Runtime environment setup (env vars injection).
//
// Each platform's env_setup.cpp provides its own implementation of this
// function. CMake selects which implementation to link based on the
// WITH_CUDA / WITH_KUNLUN / WITH_ACL / WITH_TOPS option.
//
// The full YamlReader is passed so each platform can extract its own section
// without the caller hardcoding platform-specific paths.
//
// Priority: shell export > YAML environment_variable_config > platform defaults.
// setenv uses overwrite=0 so shell-exported values always win.
void SetupRuntimeEnv(const RuntimeConfig &runtime_config, const BaseModelConfig &model_config,
                     const YamlReader &yaml_reader);

// Injects ONLY the platform's UNCONDITIONAL defaults, for entry points that
// touch the device but never parse a schedule config.
void SetupDefaultRuntimeEnv();

}  // namespace ksana_llm
