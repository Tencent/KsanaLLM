/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <execinfo.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/nvidia/ipc_socket.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {

static const char* GetErrorString(CUresult error) {
  const char* err_str;
  cuGetErrorString(error, &err_str);
  return err_str;
}

static const char* GetErrorString(cublasStatus_t error) {
  switch (error) {
    case CUBLAS_STATUS_SUCCESS:
      return "CUBLAS_STATUS_SUCCESS";

    case CUBLAS_STATUS_NOT_INITIALIZED:
      return "CUBLAS_STATUS_NOT_INITIALIZED";

    case CUBLAS_STATUS_ALLOC_FAILED:
      return "CUBLAS_STATUS_ALLOC_FAILED";

    case CUBLAS_STATUS_INVALID_VALUE:
      return "CUBLAS_STATUS_INVALID_VALUE";

    case CUBLAS_STATUS_ARCH_MISMATCH:
      return "CUBLAS_STATUS_ARCH_MISMATCH";

    case CUBLAS_STATUS_MAPPING_ERROR:
      return "CUBLAS_STATUS_MAPPING_ERROR";

    case CUBLAS_STATUS_EXECUTION_FAILED:
      return "CUBLAS_STATUS_EXECUTION_FAILED";

    case CUBLAS_STATUS_INTERNAL_ERROR:
      return "CUBLAS_STATUS_INTERNAL_ERROR";

    case CUBLAS_STATUS_NOT_SUPPORTED:
      return "CUBLAS_STATUS_NOT_SUPPORTED";

    case CUBLAS_STATUS_LICENSE_ERROR:
      return "CUBLAS_STATUS_LICENSE_ERROR";
  }
  return "UNKNOWN";
}

static const char* GetErrorString(cudaError_t error) { return cudaGetErrorString(error); }

template <typename T>
void CheckCUDAError(T result, const char* func, const char* file, const int line) {
  if (result) {
    KLLM_LOG_ERROR << fmt::format("CUDA runtime error: {} {}:{}@{}", GetErrorString(result), file, line, func);
    // Dump the host call stack before aborting: the DCP concurrency crashes this is chasing
    // (illegal memory access / invalid argument, both surfaced through this shared error path)
    // only report the generic file:line of this check, not the actual call site that issued the
    // failing CUDA op -- backtrace_symbols_fd avoids malloc so it stays safe even if the crash
    // already corrupted host-side state.
    void* frames[64];
    const int frame_count = backtrace(frames, 64);
    backtrace_symbols_fd(frames, frame_count, STDERR_FILENO);
    abort();
    exit(RetCode::RET_INVALID_ARGUMENT);
  }
}

#define CUDA_CHECK(val) CheckCUDAError((val), #val, __FILE__, __LINE__)

#define CUDA_CHECK_LAST_ERROR(...)                            \
  do {                                                        \
    (__VA_ARGS__);                                            \
    cudaError_t result = cudaGetLastError();                  \
    CheckCUDAError(result, #__VA_ARGS__, __FILE__, __LINE__); \
  } while (0)

#define CUDA_CHECK_RETURN(status) \
  if (status != CUDA_SUCCESS) {   \
    return status;                \
  }

#define CU_CHECK(cmd)                                                                                 \
  do {                                                                                                \
    CUresult r = cmd;                                                                                 \
    if (r != CUDA_SUCCESS) {                                                                          \
      const char* error_string;                                                                       \
      cuGetErrorString(r, &error_string);                                                             \
      KLLM_LOG_ERROR << fmt::format("Failed: Cuda error:{} {}:{}", error_string, __FILE__, __LINE__); \
      exit(RetCode::RET_INVALID_ARGUMENT);                                                            \
    }                                                                                                 \
  } while (0)

// Minimum SM version for triton fused_moe pre-compiled kernels.
static constexpr int kMinSmVersionForVllmMoe = 90;

// Returns the SM version (major*10 + minor) of the current CUDA device.
// Returns 0 on failure (no GPU, driver not initialized, etc.).
inline int GetCurrentDeviceSmVersion() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return 0;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return 0;
  return prop.major * 10 + prop.minor;
}

// Adapted from
// https://github.com/NVIDIA/nvbench/blob/main/nvbench/detail/l2flush.cuh
// Used to flush the L2 cache for more precise measurements
struct L2Flush {
  __forceinline__ L2Flush() {
    int dev_id{};
    CUDA_CHECK(cudaGetDevice(&dev_id));
    CUDA_CHECK(cudaDeviceGetAttribute(&l2_size_, cudaDevAttrL2CacheSize, dev_id));
    if (l2_size_ > 0) {
      void* buffer = l2_buffer_;
      CUDA_CHECK(cudaMalloc(&buffer, static_cast<std::size_t>(l2_size_)));
      l2_buffer_ = reinterpret_cast<int*>(buffer);
    }
  }

  __forceinline__ ~L2Flush() {
    if (l2_buffer_) {
      CUDA_CHECK(cudaFree(l2_buffer_));
    }
  }

  __forceinline__ void Flush(cudaStream_t stream) {
    if (l2_size_ > 0) {
      CUDA_CHECK(cudaMemsetAsync(l2_buffer_, 0, static_cast<std::size_t>(l2_size_), stream));
    }
  }

 private:
  int l2_size_{};
  int* l2_buffer_{};
};

template <typename Func>
float MeasureCudaExecutionTime(Func&& func, cudaStream_t stream, int warmups = 10, int iterations = 100,
                               bool flush_l2 = true) {
  L2Flush l2_flush;

  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin));
  CUDA_CHECK(cudaEventCreate(&end));

  for (int i = 0; i < warmups; ++i) {
    func();
  }

  CUDA_CHECK(cudaEventRecord(begin, stream));
  for (int i = 0; i < iterations; ++i) {
    if (flush_l2) {
      l2_flush.Flush(stream);
    }
    func();
  }
  CUDA_CHECK(cudaEventRecord(end, stream));
  CUDA_CHECK(cudaEventSynchronize(end));

  float cost_time;
  CUDA_CHECK(cudaEventElapsedTime(&cost_time, begin, end));

  CUDA_CHECK(cudaEventDestroy(begin));
  CUDA_CHECK(cudaEventDestroy(end));

  return cost_time / iterations;
}

// Per-iteration timing: record events around each iteration, take min.
// More stable than mean when iter count is low — a single anomalous
// iteration no longer skews the result. Optional L2 cache flush between
// iterations for cache-cold measurements.
template <typename Func>
float MeasureCudaMinExecutionTime(Func&& func, cudaStream_t stream, int warmups = 10, int iterations = 100,
                                  bool flush_l2 = true) {
  L2Flush l2_flush;

  for (int i = 0; i < warmups; ++i) {
    func();
  }

  std::vector<cudaEvent_t> timing_events(iterations + 1);
  for (auto& e : timing_events) {
    CUDA_CHECK(cudaEventCreate(&e));
  }
  CUDA_CHECK(cudaEventRecord(timing_events[0], stream));
  for (int i = 0; i < iterations; ++i) {
    if (flush_l2) {
      l2_flush.Flush(stream);
    }
    func();
    CUDA_CHECK(cudaEventRecord(timing_events[i + 1], stream));
  }
  CUDA_CHECK(cudaEventSynchronize(timing_events[iterations]));

  float latency_ms = std::numeric_limits<float>::max();
  for (int i = 0; i < iterations; ++i) {
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, timing_events[i], timing_events[i + 1]));
    latency_ms = std::min(latency_ms, ms);
  }
  for (auto& e : timing_events) {
    CUDA_CHECK(cudaEventDestroy(e));
  }

  return latency_ms;
}

#ifdef ENABLE_MULTICAST
// File descriptor for local IPC or fabric handle for remote access
union IpcMemHandle {
  uint64_t fd;
  CUmemFabricHandle fh;
};

struct NvlsHandle {
  // Unicast/Multicast object meta
  size_t size = 0;
  size_t granularity = 0;
  size_t mc_granularity = 0;
  size_t signal_pad_offset = 0;
  CUmemAllocationHandleType mem_handle_type;
  CUmemAccessDesc access_desc;
  CUmulticastObjectProp mcprop;
  // Unicast/Multicast device pointers
  uintptr_t uc_ptr = 0;
  uintptr_t mc_ptr = 0;
  CUdeviceptr uc_va;
  CUdeviceptr mc_va;
  std::vector<CUdeviceptr> peer_uc_vas;
  // Unicast/Multicast device allocation handles
  std::vector<CUmemGenericAllocationHandle> peer_uc_handles;
  CUmemGenericAllocationHandle uc_handle;
  CUmemGenericAllocationHandle mc_handle;
};

// Manages multicast memory for efficient inter-GPU communication
// with per-rank unicast pointers and a shared multicast pointer
class NvlsMcastMemory {
 public:
  static NvlsMcastMemory* GetInstance();

  void Initialize(const size_t device_count);

  // Get private members
  std::shared_ptr<NcclIpcSocket>& GetNcclIpcSocket();
  NvlsHandle* GetNvlsHandle();
  std::vector<IpcMemHandle>& GetIpcHandles();
  uint32_t volatile& GetAbortFlag();
  // Get the raw array of signal pad pointers to all ranks (including self)
  // Used for synchronization across devices
  void** GetSignalPadsDev();

  // Allocate multicast memory required for multimem NVLinkSharp instructions
  void AllocMcastMemory(const size_t size);

  // Initialize the multicast memory used in multimem allreduce after allocation is finished
  void InitMcastMemory();

  // Free the multicast memory used in multimem allreduce
  void FreeMcastMemory();

 private:
  NvlsMcastMemory() = default;

  // Return CU_MEM_HANDLE_TYPE_FABRIC if GPU Fabric is available for fast inter-node memory sharing,
  // otherwise CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
  CUmemAllocationHandleType GetMemHandleType(const int device_id);

  // Used to share fd of ipc_handle across processes
  std::shared_ptr<NcclIpcSocket> nccl_ipc_socket_;
  // Abort flag for IPC socket — must outlive nccl_ipc_socket_
  uint32_t volatile abort_flag_{0};

  // Used to store unicast/multicast info for multimem based communication
  NvlsHandle* nvls_handle_{nullptr};
  std::vector<IpcMemHandle> ipc_handles_;
  void** signal_pads_dev_{nullptr};

  static constexpr size_t kSignalPadSize = 2048;
};
#endif

}  // namespace ksana_llm
