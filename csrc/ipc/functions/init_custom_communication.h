/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#ifdef ENABLE_CUDA
#  include <cuda_runtime.h>
#elif defined(ENABLE_DCU)
#  include <hip/hip_runtime.h>
#endif

#include <array>
#include <memory>
#include <vector>

#include "configure/context.h"
#include "configure/environment.h"
#include "ipc/core/ipc_func_types.h"
#include "ipc/core/ipc_func_utils.h"
#include "utils/waiter.h"

namespace ksana_llm {

#ifdef ENABLE_CUDA
using CustomIpcMemHandle = cudaIpcMemHandle_t;
#elif defined(ENABLE_DCU)
using CustomIpcMemHandle = hipIpcMemHandle_t;
#endif

// [0]: custom_all_reduce_signal
// [1]: custom_all_reduce_input
// [2]: trt_all_reduce_buffer0
// [3]: trt_all_reduce_buffer1
// [4]: trt_all_reduce_buffer2
// [5]: trt_all_reduce_flag
// [6]: trt_all_reduce_workspace
inline constexpr size_t kCustomIpcHandleCount = 7;

class InitCustomCommunicationRequest : public IpcRequest {
 public:
  virtual ~InitCustomCommunicationRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  std::array<std::vector<CustomIpcMemHandle>, kCustomIpcHandleCount> ipc_handles{};
#endif
#ifdef ENABLE_CUDA
  std::vector<size_t> signal_buffer_bytes;
#endif
};

class InitCustomCommunicationResponse : public IpcResponse {
 public:
  virtual ~InitCustomCommunicationResponse() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  std::array<CustomIpcMemHandle, kCustomIpcHandleCount> ipc_handles{};
#endif
#ifdef ENABLE_CUDA
  size_t signal_buffer_bytes{0};
#endif
};

class InitCustomCommunicationCallable : public IpcCallable {
 public:
  virtual ~InitCustomCommunicationCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetContext(std::shared_ptr<Context> context);

 private:
  std::shared_ptr<Context> context_;
};

class InitCustomCommunicationCallback : public IpcCallback, public IpcWaiter {
 public:
  virtual ~InitCustomCommunicationCallback() {}
  virtual Status Call(const IpcResponse* response, IpcContext* context) override;

#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  void SetCustomCommunicationIpcHandles(std::vector<CustomIpcMemHandle>* ipc_handles);
#endif
#ifdef ENABLE_CUDA
  void SetCustomCommunicationSignalSizes(std::vector<size_t>* signal_sizes) { signal_sizes_ = signal_sizes; }
#endif

 private:
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  std::vector<CustomIpcMemHandle>* ipc_handles_;
#endif
#ifdef ENABLE_CUDA
  std::vector<size_t>* signal_sizes_{nullptr};
#endif
};

}  // namespace ksana_llm
