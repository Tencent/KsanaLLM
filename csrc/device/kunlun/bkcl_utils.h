/* Copyright 2026 Tencent Inc.  All rights reserved.

   BKCL (Baidu Kunlun Communication Library) error checking utilities.
   Mirrors device/nvidia/nccl_utils.h and device/ascend/hccl_utils.h.
==============================================================================*/
#pragma once

#include <bkcl.h>  // ${XMLIR_DIR}/xccl/include/bkcl.h

#include <cstring>
#include <string>

#include "device/device_types.h"
#include "fmt/core.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {

// BKCL error code → human-readable string.
// 来源：${XMLIR_DIR}/xccl/include/bkcl.h 里 BKCLResult_t 的 5 个枚举值。
inline const char* GetBKCLErrorString(BKCLResult_t code) {
  switch (code) {
    case BKCL_SUCCESS:
      return "BKCL_SUCCESS";
    case BKCL_RUNTIME_ERROR:
      return "BKCL_RUNTIME_ERROR (kunlun runtime returned unexpected code)";
    case BKCL_SYSTEM_ERROR:
      return "BKCL_SYSTEM_ERROR (no enough memory / no NIC)";
    case BKCL_INTERNAL_ERROR:
      return "BKCL_INTERNAL_ERROR";
    case BKCL_INVALID_ARGUMENT:
      return "BKCL_INVALID_ARGUMENT";
    default:
      return "BKCL_UNKNOWN_ERROR";
  }
}

inline void CheckBKCLError(BKCLResult_t result, const char* call, const char* file, const int line) {
  if (result != BKCL_SUCCESS) {
    KLLM_LOG_ERROR << fmt::format("BKCL error {}: {} at {}:{}", GetBKCLErrorString(result), call, file, line);
    abort();
    exit(RetCode::RET_INVALID_ARGUMENT);
  }
}

#define BKCL_CHECK(val) ::ksana_llm::CheckBKCLError((val), #val, __FILE__, __LINE__)

// ---------------------------------------------------------------------------
// BKCLParam: mirrors NCCLParam in device/nvidia/nccl_utils.h
// ---------------------------------------------------------------------------

// A sub-communicator covering one CP/ATTN_TP color group. Unlike NCCLSubComm (derived from the
// node communicator via ncclCommSplit), BKCL has no comm-split primitive -- <bkcl.h> exposes no
// split/color/key API -- so each sub-group is its own independent BKCLContext_t, bootstrapped from a
// dedicated bkcl_init_rank() call with a uid that is unique to that one color group (see
// KunlunDeviceContextExtension::InitBkclParam). comm == nullptr (world_size == 1) means the
// corresponding parallelism is disabled, same convention as NCCLSubComm.
struct BKCLSubComm {
  int rank{0};
  int world_size{1};
  BKCLContext_t comm{nullptr};

  // Declaring the copy ctor below suppresses the implicit default ctor, so restate it.
  BKCLSubComm() = default;
  // comm is a bare handle owned by exactly one BKCLSubComm (destroyed via DestroyBKCLParam, which
  // nulls it out afterwards). A copy would create a second owner of the same handle and thus a
  // double bkcl_destroy_context -- so copying is banned at the type level. NCCLSubComm (CUDA) can't
  // do the same yet because ConfigureContext stores NCCLParam in a vector (real copy sites).
  BKCLSubComm(const BKCLSubComm&) = delete;
  BKCLSubComm& operator=(const BKCLSubComm&) = delete;
};

struct BKCLParam {
  int rank{0};
  int world_size{1};
  BKCLUniqueId bkcl_uid;
  BKCLContext_t bkcl_comm{nullptr};

  // CP: ranks across ATTN_TP groups that share one sequence (prefill token sharding).
  // ATTN_TP: the complement of cp_comm -- ranks that share the same cp_rank but different ATTN_TP
  // position. See NCCLParam (device/nvidia/nccl_utils.h) for the full rationale; the topology is
  // identical, only the communicator-construction mechanism differs.
  // Both stay identity-sized (world_size 1, comm nullptr) while CP is disabled.
  BKCLSubComm cp_comm;
  BKCLSubComm attn_tp_comm;

  BKCLParam() : rank(0), world_size(1), bkcl_comm(nullptr) { memset(&bkcl_uid, 0, sizeof(bkcl_uid)); }
  BKCLParam(int rank, int world_size) : rank(rank), world_size(world_size), bkcl_comm(nullptr) {
    memset(&bkcl_uid, 0, sizeof(bkcl_uid));
  }

  // Same rationale as BKCLSubComm: bkcl_comm and the sub-comms are single-owner handles;
  // copying would duplicate ownership and lead to double bkcl_destroy_context. Unlike CUDA's
  // NCCLParam (kept copyable for the vector<NCCLParam> in ConfigureContext), BKCLParam is only ever
  // held by value inside KunlunDeviceContextExtension and handed out by reference/pointer.
  BKCLParam(const BKCLParam&) = delete;
  BKCLParam& operator=(const BKCLParam&) = delete;

  std::string toString() {
    return fmt::format("BKCLParam: rank={}, world_size={}, bkcl_comm={}", rank, world_size,
                       reinterpret_cast<uintptr_t>(bkcl_comm));
  }
};

inline BKCLResult_t DestroyBKCLParam(BKCLParam& param) {
  BKCLResult_t status = BKCL_SUCCESS;
  // Report the first failure but keep tearing down the rest, mirroring DestroyNCCLParam's
  // best-effort cleanup -- a leaked sub-comm shouldn't stop the global comm (or the other
  // sub-comms) from being destroyed during process shutdown.
  auto destroy_one = [&status](BKCLContext_t& comm) {
    if (comm != nullptr) {
      BKCLResult_t r = bkcl_destroy_context(comm);
      if (status == BKCL_SUCCESS) status = r;
      comm = nullptr;
    }
  };
  destroy_one(param.cp_comm.comm);
  destroy_one(param.attn_tp_comm.comm);
  destroy_one(param.bkcl_comm);
  return status;
}

inline BKCLUniqueId GenerateBKCLUniqueID() {
  BKCLUniqueId uid;
  BKCL_CHECK(bkcl_get_unique_id(&uid));
  return uid;
}

inline BKCLDataType GetBkclDataType(DataType dtype) {
  switch (dtype) {
    case DataType::TYPE_FP32:
      return BKCL_FLOAT;
    case DataType::TYPE_FP16:
      return BKCL_FLOAT16;
    case DataType::TYPE_BF16:
      return BKCL_BFLOAT16;
    case DataType::TYPE_FP64:
      return BKCL_FLOAT64;
    case DataType::TYPE_INT32:
      return BKCL_INT32;
    case DataType::TYPE_INT64:
      return BKCL_INT64;
    case DataType::TYPE_UINT8:
      return BKCL_UINT8;
    default:
      KLLM_LOG_ERROR << "Unsupported DataType for BKCL: " << static_cast<int>(dtype);
      return BKCL_FLOAT16;
  }
}

}  // namespace ksana_llm
