/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/env_setup.h"

#include "configure/schedule_config_parser.h"
#include "configure/yaml_reader.h"

namespace ksana_llm {

// ---- ZiXiao platform env var definitions (defaults) ----
// No platform defaults — only YAML environment_variable_config.zixiao overrides.
static const std::vector<EnvVar> kPlatformGenericEnvs;
static const std::unordered_map<std::string, std::vector<EnvVar>> kModelSpecificEnvs;

void SetupRuntimeEnv(const RuntimeConfig &runtime_config, const BaseModelConfig &model_config,
                     const YamlReader &yaml_reader) {
  InjectEnvVars(runtime_config, model_config, yaml_reader, "zixiao", kPlatformGenericEnvs, kModelSpecificEnvs);
}

// No unconditional platform defaults on ZiXiao → nothing to inject without a config.
void SetupDefaultRuntimeEnv() {}

}  // namespace ksana_llm
