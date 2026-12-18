/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <exception>
#include <string>
#include <utility>

#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {
namespace model_runner_detail {

// This converts synchronous C++ exceptions, not asynchronous device errors.
template <typename Work>
Status ExecuteWithStatus(const char* operation, Work&& work) {
  try {
    return std::forward<Work>(work)();
  } catch (const std::exception& error) {
    return Status(RET_RUNTIME_FAILED, std::string(operation) + ": " + error.what());
  }
}

template <typename Work>
Status ExecuteWithFailurePolicy(const char* operation, const char* failure_context, bool allow_request_failure,
                                 Work&& work) {
  Status status = ExecuteWithStatus(operation, std::forward<Work>(work));
  if (!status.OK() && !allow_request_failure) {
    // Keep the fatal boundary outside the catch; no caller may consume an incomplete operation.
    KLLM_LOG_FATAL << failure_context << " failed without coordinated request recovery: " << status.ToString();
  }
  return status;
}

}  // namespace model_runner_detail
}  // namespace ksana_llm
