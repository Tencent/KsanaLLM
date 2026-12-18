/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdlib>
#include <string>

namespace ksana_llm {

// Restores an environment variable to its value at construction, so a test's setenv() does not leak onwards.
class ScopedEnv {
 public:
  explicit ScopedEnv(const char* name)
      : name_(name), present_(std::getenv(name) != nullptr), value_(present_ ? std::getenv(name) : "") {}
  ~ScopedEnv() {
    if (present_) {
      setenv(name_, value_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  const char* name_;
  bool present_;
  std::string value_;
};

}  // namespace ksana_llm
