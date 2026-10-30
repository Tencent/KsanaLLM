/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>
#include <nccl.h>
#include <nvml.h>

#include "device/device_types.h"

#include "fmt/core.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

#define NCCL_CHECK(cmd)                                                                                        \
  do {                                                                                                         \
    ncclResult_t r = cmd;                                                                                      \
    if (r != ncclSuccess) {                                                                                    \
      KLLM_LOG_ERROR << fmt::format("NCCL runtime error:{} {}:{}", ncclGetErrorString(r), __FILE__, __LINE__); \
      exit(RetCode::RET_INVALID_ARGUMENT);                                                                     \
    }                                                                                                          \
  } while (0)

#define NCCL_CHECK_CALL(cmd, call)                                                                           \
  do {                                                                                                       \
    ncclResult_t r = cmd;                                                                                    \
    if (r != ncclSuccess) {                                                                                  \
      KLLM_LOG_ERROR << fmt::format("NCCL {} runtime error:{} {}:{}", call, ncclGetErrorString(r), __FILE__, \
                                    __LINE__);                                                               \
      exit(RetCode::RET_INVALID_ARGUMENT);                                                                   \
    }                                                                                                        \
  } while (0)

#define NVML_CHECK(cmd)                                                                                     \
  do {                                                                                                      \
    nvmlReturn_t r = cmd;                                                                                   \
    if (r != NVML_SUCCESS) {                                                                                \
      KLLM_LOG_ERROR << fmt::format("NVML runtime error:{} {}:{}", nvmlErrorString(r), __FILE__, __LINE__); \
      exit(RetCode::RET_INVALID_ARGUMENT);                                                                  \
    }                                                                                                       \
  } while (0)

// A sub-communicator derived from the node communicator via ncclCommSplit.
// comm == nullptr (world_size == 1) means the corresponding parallelism is disabled.
struct NCCLSubComm {
  int rank{0};
  int world_size{1};
  ncclComm_t comm{nullptr};
};

struct NCCLParam {
  int rank{0};
  int world_size{1};

  ncclUniqueId nccl_uid;
  ncclComm_t nccl_comm{nullptr};

  // CP: ranks across ATTN_TP groups that share one sequence (prefill token sharding).
  // DCP: ranks inside one ATTN_TP group that share KV storage (decode KV interleaving).
  // Both stay identity-sized (world_size 1, comm nullptr) while CP is disabled.
  NCCLSubComm cp_comm;
  NCCLSubComm dcp_comm;

  // ATTN_TP: the complement of cp_comm -- ranks that share the same cp_rank (hold the same local
  // zigzag token subset under CP) but different ATTN_TP position (different head/o_proj/kv_b_proj
  // shard). This is the group attention-weight collectives (o_proj's ReduceSum, kv_b_proj's implicit
  // head sharding) must run over under CP; the node-wide nccl_comm spans multiple cp_ranks' different
  // tokens and would silently mix them. Identity-sized (world_size 1, comm nullptr) while CP is
  // disabled, same as cp_comm/dcp_comm.
  NCCLSubComm attn_tp_comm;

  NCCLParam() : rank(0), world_size(1), nccl_comm(nullptr) {}
  NCCLParam(int rank, int world_size) : rank(rank), world_size(world_size) {}
  NCCLParam(NCCLParam const& param)
      : rank(param.rank),
        world_size(param.world_size),
        nccl_uid(param.nccl_uid),
        nccl_comm(param.nccl_comm),
        cp_comm(param.cp_comm),
        dcp_comm(param.dcp_comm),
        attn_tp_comm(param.attn_tp_comm) {}
  std::string toString() {
    return fmt::format("NCCLParam: rank={}, world_size=%{}, nccl_comm={}", rank, world_size,
                       reinterpret_cast<uintptr_t>(nccl_comm));
  }
};

template <typename T>
ncclDataType_t CastToNCCLDataType() {
  ncclDataType_t nccl_data_type;
  if (std::is_same<T, float>::value) {
    nccl_data_type = ncclFloat;
  } else if (std::is_same<T, half>::value) {
    nccl_data_type = ncclHalf;
  } else if (std::is_same<T, __nv_bfloat16>::value) {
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
