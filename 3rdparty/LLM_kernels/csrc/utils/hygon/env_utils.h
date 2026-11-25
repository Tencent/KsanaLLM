/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <mutex>
#include <string>
#include <unordered_set>

namespace llm_kernels {
namespace hygon {

// Readers do not change the process environment. Callers cache settings at
// initialization or first use so capture and replay use the same configuration.
inline void WarnInvalidEnv(const char* name, const char* value, const std::string& fallback) {
  static std::mutex mutex;
  static std::unordered_set<std::string> warned;
  std::lock_guard<std::mutex> lock(mutex);
  if (warned.insert(name).second) {
    std::fprintf(stderr, "[KSANA][DCU] invalid %s=%s; using %s\n", name, value, fallback.c_str());
  }
}

inline std::string LowerEnvValue(const char* value) {
  std::string result(value);
  for (char& c : result) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return result;
}

inline bool ReadBoolFromEnv(const char* name, bool default_value = false) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return default_value;
  const std::string value = LowerEnvValue(raw);
  if (value == "1" || value == "true") return true;
  if (value == "0" || value == "false") return false;
  WarnInvalidEnv(name, raw, default_value ? "true" : "false");
  return default_value;
}

inline int ReadIntFromEnv(const char* name, int default_value, int min_value, int max_value) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return default_value;
  const char* digit = raw;
  if (*digit == '+' || *digit == '-') ++digit;
  bool digits_only = *digit != '\0';
  for (; *digit != '\0'; ++digit) digits_only = digits_only && *digit >= '0' && *digit <= '9';
  errno = 0;
  char* end = nullptr;
  const auto value = std::strtol(raw, &end, 10);
  if (!digits_only || errno == ERANGE || end == raw || *end != '\0' || value < min_value || value > max_value) {
    WarnInvalidEnv(name, raw, std::to_string(default_value));
    return default_value;
  }
  return static_cast<int>(value);
}

inline std::string ReadEnumFromEnv(const char* name, const char* default_value,
                                   std::initializer_list<const char*> allowed_values) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return default_value;
  const std::string value = LowerEnvValue(raw);
  for (const char* allowed : allowed_values) {
    if (value == allowed) return value;
  }
  WarnInvalidEnv(name, raw, default_value);
  return default_value;
}

}  // namespace hygon
}  // namespace llm_kernels
