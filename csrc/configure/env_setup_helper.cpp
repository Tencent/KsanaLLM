/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/env_setup.h"

#include <cerrno>
#include <cstdlib>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "fmt/core.h"
#include "utils/logger.h"

namespace ksana_llm {

// ----------------------------------------------------------------------------
// Internal helpers (cpp-local). Declared `inline` so that:
//   * They have internal linkage semantics (no exported symbol).
//   * Multiple translation units including this header via env_setup.h do not
//     trigger ODR violations — even though the declarations are gone from
//     env_setup.h, keeping `inline` is defensive against future refactors
//     that might move these back to a header.
// These helpers have no external callers and are intentionally not declared
// in env_setup.h.
// ----------------------------------------------------------------------------

// setenv with overwrite=0 (user-set values take priority) and return-value check.
inline void check_setenv(const char *name, const char *val) {
  if (setenv(name, val, 0) != 0) {
    KLLM_LOG_WARNING << fmt::format("[Env Setup] setenv({}={}) failed (errno={}), variable may not be set", name, val,
                                    errno);
  }
}

// Read actual env value for logging (reflects user overrides).
// Returns "<unset>" if the variable is not set.
inline std::string log_env(const char *name) {
  const char *val = std::getenv(name);
  return val ? val : "<unset>";
}

// Condition name -> checker callable. To add a new switch (e.g. enable_async),
// append one entry here: {"enable_async", [](const RuntimeConfig &rc) { return rc.enable_async; }}.
// Keeping the table co-located with should_inject() ensures that adding a new
// gate does not require touching the EnvVar struct or the dispatch logic —
// only the table grows.
//
// Macro-driven registration keeps the boilerplate minimal and uniform:
//   CONDITION_CHECKER("enable_cuda_graph", rc.enable_cuda_graph)
// expands to the std::pair below.
#define CONDITION_CHECKER(name, expr) {name, [](const RuntimeConfig &rc) { return static_cast<bool>(expr); }}

inline const std::unordered_map<std::string, std::function<bool(const RuntimeConfig &)>> &condition_checkers() {
  static const std::unordered_map<std::string, std::function<bool(const RuntimeConfig &)>> kCheckers = {
      CONDITION_CHECKER("enable_cuda_graph", rc.enable_cuda_graph),
  };
  return kCheckers;
}

#undef CONDITION_CHECKER

// Evaluate condition gate against runtime_config.
// Returns true if the env var should be injected.
inline bool should_inject(const EnvVar &var, const RuntimeConfig &runtime_config) {
  if (var.condition.empty()) return true;
  const auto &checkers = condition_checkers();
  auto it = checkers.find(var.condition);
  if (it == checkers.end()) {
    // Fail-closed: unknown condition treated as NOT injected, so that a typo
    // in condition string cannot silently bypass a gate. Also ERROR (not WARN)
    // because the EnvVar table is a compile-time constant — a typo indicates a
    // code bug, not a runtime misconfiguration.
    KLLM_LOG_ERROR << fmt::format(
        "[Env Setup] Unknown condition '{}' for env var {}; treating as NOT injected. "
        "Fix the condition string in the EnvVar table or register it in condition_checkers().",
        var.condition, var.name);
    return false;
  }
  return it->second(runtime_config);
}

// Parse a YAML section into a name->value map.
// section_name is the platform key under environment_variable_config
// (e.g. "kunlun", "nvidia", "ascend", "zixiao").
// Returns an empty map if the section is absent or not a map.
inline std::unordered_map<std::string, std::string> parse_yaml_env_overrides(const YamlReader &yaml_reader,
                                                                             const std::string &section_name) {
  std::unordered_map<std::string, std::string> overrides;
  std::string domain = "setting.environment_variable_config." + section_name;
  // GetMap is a non-const accessor (it only reads the passed root node, not the
  // reader's own state), so operate on a local mutable copy to keep this helper's
  // const YamlReader& contract.
  YamlReader reader = yaml_reader;
  YAML::Node node = reader.GetMap(reader.GetRootNode(), domain);
  if (node && node.IsMap()) {
    for (auto it = node.begin(); it != node.end(); ++it) {
      overrides[it->first.as<std::string>()] = it->second.as<std::string>();
    }
  }
  return overrides;
}

// ----------------------------------------------------------------------------

void InjectEnvVars(const RuntimeConfig &runtime_config, const std::string &model_type,
                   const YamlReader &yaml_reader, const std::string &section_name,
                   const std::vector<EnvVar> &platform_generic,
                   const std::unordered_map<std::string, std::vector<EnvVar>> &model_specific) {
  // Step 1: Parse YAML overrides from this platform's section.
  auto yaml_overrides = parse_yaml_env_overrides(yaml_reader, section_name);

  // Step 2: Merge platform generic + model-specific into effective_envs.
  std::vector<EnvVar> effective_envs = platform_generic;
  auto model_specific_it = model_specific.find(model_type);
  if (model_specific_it != model_specific.end()) {
    effective_envs.insert(effective_envs.end(), model_specific_it->second.begin(), model_specific_it->second.end());
  }

  // Build a set of names covered by platform defaults.
  std::unordered_set<std::string> default_names;
  for (const auto &var : effective_envs) {
    default_names.insert(var.name);
  }

  // Step 3: Inject env vars with priority: shell export > YAML > platform default.
  //   Pass A: YAML-only vars (not in defaults).
  //   Pass B: default vars, applying YAML override if present.
  //   Both use overwrite=0 so shell exports always win.

  // Pass A: YAML-only vars.
  for (const auto &[name, value] : yaml_overrides) {
    if (default_names.count(name)) continue;  // handled in Pass B
    check_setenv(name.c_str(), value.c_str());
  }

  // Pass B: default vars with YAML override.
  for (const auto &var : effective_envs) {
    if (!should_inject(var, runtime_config)) continue;
    auto yaml_it = yaml_overrides.find(var.name);
    const char *value_to_set = var.default_value.c_str();
    if (yaml_it != yaml_overrides.end()) {
      value_to_set = yaml_it->second.c_str();
    }
    check_setenv(var.name.c_str(), value_to_set);
  }

  // Step 4: Log with full transparency.

  // 4a: Log default vars — injected and condition-gated-skipped.
  for (const auto &var : effective_envs) {
    if (should_inject(var, runtime_config)) {
      // Injected: log recommended / yaml / actual, warn on mismatch.
      const std::string &recommended = var.default_value;
      auto yaml_it = yaml_overrides.find(var.name);
      std::string yaml_val = (yaml_it != yaml_overrides.end()) ? yaml_it->second : "<not configured>";
      std::string actual = log_env(var.name.c_str());

      bool has_yaml = (yaml_it != yaml_overrides.end());
      bool shell_overrode = false;
      if (has_yaml && actual != yaml_val && actual != "<unset>") {
        shell_overrode = true;
      }
      if (!has_yaml && actual != recommended && actual != "<unset>") {
        shell_overrode = true;
      }

      if (shell_overrode) {
        KLLM_LOG_WARNING << fmt::format(
            "[Env Setup] {} mismatch: recommended=\"{}\", yaml=\"{}\", actual=\"{}\". "
            "Shell export overrode the configured value — this may cause performance regression.",
            var.name, recommended, yaml_val, actual);
      } else {
        KLLM_LOG_INFO << fmt::format("[Env Setup] {} recommended=\"{}\", yaml=\"{}\", actual=\"{}\"", var.name,
                                     recommended, yaml_val, actual);
      }
    } else {
      // Skipped: condition gate not met. Per requirement 3.3 this must always
      // warn — users need to know that a platform-generic var was NOT injected
      // because its switch (e.g. enable_cuda_graph) is off.
      //
      // Two sub-cases:
      //   (a) Shell has a residual value — that value will NOT take effect,
      //       warn with extra emphasis.
      //   (b) Shell does not have the value — warn that the var was skipped.
      const char *shell_val = std::getenv(var.name.c_str());
      if (shell_val != nullptr) {
        KLLM_LOG_WARNING << fmt::format(
            "[Env Setup] {} NOT injected: switch '{}' is off (shell residual value=\"{}\" "
            "will NOT take effect; runtime will use its own default). "
            "To enable this var, turn on switch '{}' or export it manually.",
            var.name, var.condition, shell_val, var.condition);
      } else {
        KLLM_LOG_WARNING << fmt::format(
            "[Env Setup] {} NOT injected: switch '{}' is off "
            "(no default value applied). If your workload needs this var, "
            "either enable switch '{}' or export it manually.",
            var.name, var.condition, var.condition);
      }
    }
  }

  // 4b: Log YAML-only vars (no platform default to compare against).
  for (const auto &[name, value] : yaml_overrides) {
    if (default_names.count(name)) continue;  // already logged in 4a
    std::string actual = log_env(name.c_str());
    if (actual != value && actual != "<unset>") {
      KLLM_LOG_WARNING << fmt::format(
          "[Env Setup] {} mismatch: recommended=<no default>, yaml=\"{}\", actual=\"{}\". "
          "Shell export overrode the YAML value — this may cause performance regression.",
          name, value, actual);
    } else {
      KLLM_LOG_INFO << fmt::format("[Env Setup] {} recommended=<no default>, yaml=\"{}\", actual=\"{}\"", name, value,
                                   actual);
    }
  }

  // Summary line.
  size_t yaml_only_count = 0;
  for (const auto &[name, _] : yaml_overrides) {
    if (!default_names.count(name)) ++yaml_only_count;
  }
  size_t yaml_override_count = 0;
  for (const auto &var : effective_envs) {
    if (yaml_overrides.count(var.name)) ++yaml_override_count;
  }
  size_t injected_defaults = 0;
  for (const auto &var : effective_envs) {
    if (should_inject(var, runtime_config)) ++injected_defaults;
  }
  KLLM_LOG_INFO << fmt::format(
      "[Env Setup] platform={}, model_type={}, {} env vars processed "
      "(defaults={}, yaml-only={}, yaml-overrides={})",
      section_name, model_type, injected_defaults + yaml_only_count, injected_defaults, yaml_only_count,
      yaml_override_count);
}

// Thin forwarder: existing callers pass a parsed BaseModelConfig; only its
// .type is needed. Kept separate so entry points without a model config can use
// the string overload above without pulling in the model_base library (where
// BaseModelConfig's out-of-line dtor/vtable live).
void InjectEnvVars(const RuntimeConfig &runtime_config, const BaseModelConfig &model_config,
                   const YamlReader &yaml_reader, const std::string &section_name,
                   const std::vector<EnvVar> &platform_generic,
                   const std::unordered_map<std::string, std::vector<EnvVar>> &model_specific) {
  InjectEnvVars(runtime_config, model_config.type, yaml_reader, section_name, platform_generic, model_specific);
}

}  // namespace ksana_llm
