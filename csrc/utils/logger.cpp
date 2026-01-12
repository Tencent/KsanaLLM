/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "logger.h"

namespace ksana_llm {

std::vector<std::string> g_detail_levels;

static const char* s_log_filename = nullptr;

void SetLogFile(const std::string& postfix) {
  const char* default_log_file = "log/ksana_llm.log";
  const char* env_log_file = std::getenv("KLLM_LOG_FILE");

  // Convert xxx.log to xxx<postfix>.log
  std::string base_filename = env_log_file ? env_log_file : default_log_file;
  auto pos = base_filename.find_last_of(".");
  std::string log_filename;
  if (pos != std::string::npos) {
    log_filename = base_filename.substr(0, pos) + postfix + base_filename.substr(pos);
  } else {
    log_filename = base_filename + postfix;
  }
  static std::string storage = log_filename;
  s_log_filename = storage.c_str();
}

std::string GetLogFile() { return s_log_filename ? s_log_filename : "log/ksana_llm.log"; }

void details_log_handler(void* user_data, const loguru::Message& message) {
  const std::string output_file = GetLogFile();

  for (const auto& log_level : g_detail_levels) {
    if (message.message && std::string_view(message.message).find(log_level) != std::string_view::npos) {
      std::ofstream out(output_file, std::ios::app);  // Open file in append mode
      if (out.is_open()) {
        out << message.preamble << message.message << std::endl;
        out.close();
      } else {
        std::cerr << "Error opening file for writing: " << output_file << std::endl;
      }
    }
  }
}

IntervalLogger::IntervalLogger(uint64_t interval_ms) : interval_ms_(interval_ms), last_time_ms_(GetCurrentTimeInMs()) {}

bool IntervalLogger::ShouldLog() {
  const uint64_t current_time_ms = GetCurrentTimeInMs();
  if (current_time_ms - last_time_ms_ < interval_ms_) {
    return false;
  }
  last_time_ms_ = current_time_ms;
  return true;
}

}  // namespace ksana_llm
