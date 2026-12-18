/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

#include <string>

#include "configure/schedule_config_parser.h"
#include "utils/logger.h"

namespace ksana_llm {

#if defined(ENABLE_CUDA) && (defined(HAS_SM120) || defined(HAS_SM120A))
inline constexpr bool kHasSm120Fp4Moe = true;
#else
inline constexpr bool kHasSm120Fp4Moe = false;
#endif

struct Fp4MoeBackendSelection {
  FP4_MOE_BACKEND_TYPE backend;
  const char* name;
  const char* source;
  bool legacy_alias = false;
};

// Called during config parsing, before weight preparation and layer/workspace initialization.
// The architecture and build capability are explicit inputs so the whole policy can be tested.
inline Fp4MoeBackendSelection ResolveFp4MoeBackend(const char* value, int sm, bool has_sm120 = kHasSm120Fp4Moe) {
  if (value == nullptr) {
    if (sm == 120 && has_sm120) {
      return {FP4HummingFusedW4A4, "humming_fused_w4a4", "architecture_default"};
    }
    return {FP4HummingW4A8, "humming_w4a8", "default"};
  }
  const std::string name(value);
  if (name == "marlin") return {FP4Marlin, "marlin", "explicit"};
  if (name == "humming_w4a16") return {FP4HummingW4A16, "humming_w4a16", "explicit"};
  if (name == "humming_w4a8") return {FP4HummingW4A8, "humming_w4a8", "explicit"};
  if (name == "triton") return {FP4Triton, "triton", "explicit"};
  if (name == "humming_fused_w4a4" || name == "humming_group_w4a4" || name == "humming_w4a4") {
    KLLM_CHECK_WITH_INFO(has_sm120 && sm == 120, fmt::format("FP4_MOE_BACKEND '{}' requires an SM120 build and device; "
                                                             "build_support={}, actual SM={}",
                                                             name, has_sm120, sm));
    if (name == "humming_fused_w4a4") return {FP4HummingFusedW4A4, "humming_fused_w4a4", "explicit"};
    return {FP4HummingW4A4, "humming_group_w4a4", "explicit", name == "humming_w4a4"};
  }
  if (has_sm120) {
    KLLM_THROW("Unknown FP4_MOE_BACKEND '" + name +
               "'. Supported: marlin, humming_w4a16, humming_w4a8, humming_group_w4a4, humming_fused_w4a4, "
               "triton. humming_w4a4 is a compatibility alias for humming_group_w4a4.");
  }
  // Preserve the existing fallback in builds without the SM120 implementations.
  return {FP4Triton, "triton", "legacy_fallback"};
}

}  // namespace ksana_llm
