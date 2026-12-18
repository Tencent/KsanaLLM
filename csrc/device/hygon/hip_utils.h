/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <hip/hip_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {

inline const char* GetErrorString(hipError_t error) { return hipGetErrorString(error); }

template <typename T>
void CheckHIPError(T result, const char* func, const char* file, const int line) {
  if (result) {
    KLLM_LOG_ERROR << fmt::format("HIP runtime error: {} {}:{}@{}", GetErrorString(result), file, line, func);
    abort();
  }
}

#define HIP_CHECK(val) CheckHIPError((val), #val, __FILE__, __LINE__)

#define HIP_CHECK_LAST_ERROR(...)                            \
  do {                                                       \
    (__VA_ARGS__);                                           \
    hipError_t result = hipGetLastError();                   \
    CheckHIPError(result, #__VA_ARGS__, __FILE__, __LINE__); \
  } while (0)

}  // namespace ksana_llm
