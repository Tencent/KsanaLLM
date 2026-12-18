/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>

namespace llm_kernels {
namespace nvidia {

// Shared base directory for all JIT kernel caches (pure resolution, no side effects).
// Priority: $KLLM_JIT_KERNEL_PATH > $HOME/.cache/KsanaLLM > <tmpdir>/.cache/KsanaLLM.
// Each engine appends its own subdirectory, e.g. humming_kernel_files.
// Engine-specific full-path overrides are checked by the engines themselves.
inline std::string GetJitKernelCacheBaseDir() {
  const char* base_env = std::getenv("KLLM_JIT_KERNEL_PATH");
  if (base_env != nullptr && *base_env != '\0') {
    return std::string(base_env);
  }

  std::filesystem::path base_dir;
  const char* home_dir = std::getenv("HOME");
  if (home_dir != nullptr && *home_dir != '\0') {
    base_dir = std::filesystem::path(home_dir) / ".cache" / "KsanaLLM";
  } else {
    base_dir = std::filesystem::temp_directory_path() / ".cache" / "KsanaLLM";
  }
  return base_dir.string();
}

}  // namespace nvidia
}  // namespace llm_kernels
