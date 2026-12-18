/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/init_custom_communication.h"

#include <cstring>
#include <memory>
#include <vector>

#include "ipc/core/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
// Check whether the IPC handle is valid
static bool VerifyIpcHandle(const CustomIpcMemHandle& ipc_handle) {
  static CustomIpcMemHandle none{};
  return std::memcmp(&ipc_handle, &none, sizeof(CustomIpcMemHandle)) != 0;
}
#endif

Status InitCustomCommunicationRequest::Serialize(void* ptr, size_t* bytes) const {
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  SerializeInit(*bytes);
  for (size_t i = 0; i < kCustomIpcHandleCount; i++) {
    SerializeVector<CustomIpcMemHandle>(ipc_handles[i], ptr, *bytes);
  }
#  ifdef ENABLE_CUDA
  SerializeVector<size_t>(signal_buffer_bytes, ptr, *bytes);
#  endif
#endif

  return Status();
}

Status InitCustomCommunicationRequest::Deserialize(const void* ptr) {
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  size_t offset = 0;
  for (size_t i = 0; i < kCustomIpcHandleCount; i++) {
    DeserializeVector<CustomIpcMemHandle>(ipc_handles[i], ptr, offset);
  }
#  ifdef ENABLE_CUDA
  DeserializeVector<size_t>(signal_buffer_bytes, ptr, offset);
#  endif
#endif

  return Status();
}

Status InitCustomCommunicationResponse::Serialize(void* ptr, size_t* bytes) const {
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  SerializeInit(*bytes);
  for (size_t i = 0; i < kCustomIpcHandleCount; i++) {
    SerializePod<CustomIpcMemHandle>(ipc_handles[i], ptr, *bytes);
  }
#  ifdef ENABLE_CUDA
  SerializePod<size_t>(signal_buffer_bytes, ptr, *bytes);
#  endif
#endif

  return Status();
}

Status InitCustomCommunicationResponse::Deserialize(const void* ptr) {
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  size_t offset = 0;
  for (size_t i = 0; i < kCustomIpcHandleCount; i++) {
    ipc_handles[i] = DeserializePod<CustomIpcMemHandle>(ptr, offset);
  }
#  ifdef ENABLE_CUDA
  signal_buffer_bytes = DeserializePod<size_t>(ptr, offset);
#  endif
#endif

  return Status();
}

void InitCustomCommunicationCallable::SetContext(std::shared_ptr<Context> context) { context_ = context; }

Status InitCustomCommunicationCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  if (!context_->device->ext->IsP2PAccessSupported()) {
    return Status();
  }

#ifdef ENABLE_CUDA
  const InitCustomCommunicationRequest* real_req = reinterpret_cast<const InitCustomCommunicationRequest*>(request);
  InitCustomCommunicationResponse* real_rsp = reinterpret_cast<InitCustomCommunicationResponse*>(response);
  const int node_device_num = context_->global->GetTensorParallelSize();
  if (real_req->ipc_handles.front().empty()) {
    // Pull IPC handles from each executor via the response
    const int rank = context_->device->GetDeviceId();
    real_rsp->signal_buffer_bytes = context_->device->ext->GetCustomAllReduceSignalSizes()[rank];
    std::array<void*, kCustomIpcHandleCount> pointers{
        context_->device->ext->GetCustomAllReduceSignals()[rank],
        context_->device->ext->GetCustomAllReduceInputs()[rank],
        context_->device->ext->GetTrtAllReduceBuffers()[rank],
        context_->device->ext->GetTrtAllReduceBuffers()[node_device_num + rank],
        context_->device->ext->GetTrtAllReduceBuffers()[2 * node_device_num + rank],
        context_->device->ext->GetTrtAllReduceFlags()[rank],
        context_->device->ext->GetTrtAllReduceWorkspaces()[rank]};
    if (context_->device->ext->IsMulticastSupported()) {
      // When using multicast, the reduce input does not need to be exported
      pointers[1] = nullptr;
    }
    KLLM_CHECK(pointers.size() == kCustomIpcHandleCount);
    for (size_t i = 0; i < kCustomIpcHandleCount; i++) {
      if (pointers[i] != nullptr) {
        CUDA_CHECK(cudaIpcGetMemHandle(&real_rsp->ipc_handles[i], pointers[i]));
      }
    }
  } else {
    // Push IPC handles to each executor via the request
    KLLM_CHECK(real_req->signal_buffer_bytes.size() == static_cast<size_t>(node_device_num));
    auto& signal_sizes = context_->device->ext->GetCustomAllReduceSignalSizes();
    KLLM_CHECK(signal_sizes[context_->device->GetDeviceId()] ==
               real_req->signal_buffer_bytes[context_->device->GetDeviceId()]);
    for (const size_t bytes : real_req->signal_buffer_bytes) {
      KLLM_CHECK_WITH_INFO(bytes == signal_sizes[context_->device->GetDeviceId()],
                           "Custom AllReduce Signal capacities differ across ranks");
    }
    signal_sizes = real_req->signal_buffer_bytes;
    for (int rank = 0; rank < node_device_num; rank++) {
      if (rank != context_->device->GetDeviceId()) {
        std::array<void**, kCustomIpcHandleCount> pointers{
            context_->device->ext->GetCustomAllReduceSignals() + rank,
            context_->device->ext->GetCustomAllReduceInputs() + rank,
            context_->device->ext->GetTrtAllReduceBuffers().data() + rank,
            context_->device->ext->GetTrtAllReduceBuffers().data() + node_device_num + rank,
            context_->device->ext->GetTrtAllReduceBuffers().data() + 2 * node_device_num + rank,
            context_->device->ext->GetTrtAllReduceFlags().data() + rank,
            context_->device->ext->GetTrtAllReduceWorkspaces().data() + rank};
        KLLM_CHECK(pointers.size() == kCustomIpcHandleCount);
        for (size_t i = 0; i < kCustomIpcHandleCount; i++) {
          if (VerifyIpcHandle(real_req->ipc_handles[i][rank])) {
            CUDA_CHECK(
                cudaIpcOpenMemHandle(pointers[i], real_req->ipc_handles[i][rank], cudaIpcMemLazyEnablePeerAccess));
            if (i == 1) {
              context_->device->ext->GetCustomAllReduceInputsBackup()[rank] = *pointers[i];
            }
          }
        }
      }
    }
    for (size_t i = 0; i < kCustomIpcHandleCount; i++) {
      real_rsp->ipc_handles[i] = cudaIpcMemHandle_t{};
    }
  }
#endif
#ifdef ENABLE_DCU
  const InitCustomCommunicationRequest* real_req = reinterpret_cast<const InitCustomCommunicationRequest*>(request);
  InitCustomCommunicationResponse* real_rsp = reinterpret_cast<InitCustomCommunicationResponse*>(response);
  const int node_device_num = context_->global->GetTensorParallelSize();
  const int rank = context_->device->GetDeviceId();
  if (real_req->ipc_handles.front().empty()) {
    std::array<void*, kCustomIpcHandleCount> pointers{};
    pointers[0] = context_->device->ext->GetCustomAllReduceSignals()[rank];
    pointers[1] = context_->device->ext->GetCustomAllReduceInputs()[rank];
    for (size_t i = 0; i < kCustomIpcHandleCount; ++i) {
      if (pointers[i] != nullptr) {
        HIP_CHECK(hipIpcGetMemHandle(&real_rsp->ipc_handles[i], pointers[i]));
      }
    }
  } else {
    for (size_t buffer = 0; buffer < 2; ++buffer) {
      if (real_req->ipc_handles[buffer].size() != static_cast<size_t>(node_device_num))
        return Status(RET_INVALID_ARGUMENT, "Custom communication IPC handle count does not match TP size.");
    }
    for (int peer = 0; peer < node_device_num; ++peer) {
      context_->device->ext->GetCustomAllReduceSignalIpcHandles()[peer] = real_req->ipc_handles[0][peer];
      context_->device->ext->GetCustomAllReduceInputIpcHandles()[peer] = real_req->ipc_handles[1][peer];
    }
    for (auto& handle : real_rsp->ipc_handles) handle = CustomIpcMemHandle{};
  }
#endif
  return Status();
}

#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
void InitCustomCommunicationCallback::SetCustomCommunicationIpcHandles(std::vector<CustomIpcMemHandle>* ipc_handles) {
  ipc_handles_ = ipc_handles;
}
#endif

Status InitCustomCommunicationCallback::Call(const IpcResponse* response, IpcContext* context) {
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  const InitCustomCommunicationResponse* real_rsp = reinterpret_cast<const InitCustomCommunicationResponse*>(response);
#  ifdef ENABLE_CUDA
  if (signal_sizes_ != nullptr) {
    (*signal_sizes_)[context->to_rank] = real_rsp->signal_buffer_bytes;
  }
#  endif
  for (size_t i = 0; i < kCustomIpcHandleCount; i++) {
    if (VerifyIpcHandle(real_rsp->ipc_handles[i])) {
      // Set ipc handle based on response
      ipc_handles_[i][context->to_rank] = real_rsp->ipc_handles[i];
    }
  }
#endif
  Notify();
  return Status();
}

}  // namespace ksana_llm
