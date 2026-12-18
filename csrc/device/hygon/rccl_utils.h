/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include "device/device_types.h"

#include "fmt/core.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

// RCCL uses the same NCCL API, so we reuse the NCCL_CHECK macros.
#define NCCL_CHECK(cmd)                                                                                        \
  do {                                                                                                         \
    ncclResult_t r = cmd;                                                                                      \
    if (r != ncclSuccess) {                                                                                    \
      KLLM_LOG_ERROR << fmt::format("RCCL runtime error:{} {}:{}", ncclGetErrorString(r), __FILE__, __LINE__); \
      exit(RetCode::RET_INVALID_ARGUMENT);                                                                     \
    }                                                                                                          \
  } while (0)

#define NCCL_CHECK_CALL(cmd, call)                                                                           \
  do {                                                                                                       \
    ncclResult_t r = cmd;                                                                                    \
    if (r != ncclSuccess) {                                                                                  \
      KLLM_LOG_ERROR << fmt::format("RCCL {} runtime error:{} {}:{}", call, ncclGetErrorString(r), __FILE__, \
                                    __LINE__);                                                               \
      exit(RetCode::RET_INVALID_ARGUMENT);                                                                   \
    }                                                                                                        \
  } while (0)

struct NCCLParam {
  int rank{0};
  int world_size{1};

  ncclUniqueId nccl_uid;
  ncclComm_t nccl_comm{nullptr};

  NCCLParam() : rank(0), world_size(1), nccl_comm(nullptr) {}
  NCCLParam(int rank, int world_size) : rank(rank), world_size(world_size) {}
  NCCLParam(NCCLParam const& param)
      : rank(param.rank), world_size(param.world_size), nccl_uid(param.nccl_uid), nccl_comm(param.nccl_comm) {}
  std::string toString() {
    return fmt::format("NCCLParam: rank={}, world_size={}, nccl_comm={}", rank, world_size,
                       reinterpret_cast<uintptr_t>(nccl_comm));
  }
};

template <typename T>
ncclDataType_t CastToNCCLDataType() {
  ncclDataType_t nccl_data_type;
  if (std::is_same<T, float>::value) {
    nccl_data_type = ncclFloat;
  } else if (std::is_same<T, float16>::value) {
    nccl_data_type = ncclHalf;
  } else if (std::is_same<T, bfloat16>::value) {
    nccl_data_type = ncclBfloat16;
  } else if (std::is_same<T, int>::value) {
    nccl_data_type = ncclInt;
  } else if (std::is_same<T, char>::value) {
    nccl_data_type = ncclChar;
  } else if (std::is_same<T, bool>::value) {
    nccl_data_type = ncclInt8;
  } else {
    KLLM_LOG_ERROR << "Not supported type for casting to NCCL data type";
    exit(RetCode::RET_INVALID_ARGUMENT);
  }
  return nccl_data_type;
}

ncclResult_t DestroyNCCLParam(NCCLParam& param);

ncclUniqueId GenerateNCCLUniqueID();

// Convert data type to nccl data type.
Status GetNcclDataType(DataType dtype, ncclDataType_t& nccl_dtype);

// Convert data type to nccl data type.
inline ncclDataType_t GetNcclDataType(DataType dtype) {
  ncclDataType_t nccl_dtype;
  Status status = GetNcclDataType(dtype, nccl_dtype);
  if (!status.OK()) {
    KLLM_LOG_ERROR << "Not supported type for casting to NCCL data type. msg" << status.GetMessage();
    exit(RetCode::RET_INVALID_ARGUMENT);
  }
  return nccl_dtype;
}

}  // namespace ksana_llm
