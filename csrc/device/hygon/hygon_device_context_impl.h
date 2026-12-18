/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "device/device_context_impl.h"

#include "device/hygon/hip_utils.h"
#include "device/hygon/hipblas_utils.h"
#include "device/hygon/rccl_utils.h"

namespace ksana_llm {

// The class used for DCU extension.
template <int T>
class HygonDeviceContextExtension {
 public:
  explicit HygonDeviceContextExtension(DeviceContextT<T>* base_ptr) { base_ptr_ = base_ptr; }

  ncclUniqueId& GetNCCLUniqueID() { return nccl_uid_; }

  NCCLParam& GetNCCLParam() {
    while (!init_done_.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    return nccl_param_;
  }

  hipblasHandle_t& GetHipblasHandle() { return hipblas_handle_; }

  hipblasLtHandle_t& GetHipblasLtHandle() { return hipblaslt_handle_; }

  const bool IsP2PAccessSupported() const { return is_p2p_supported_; }

  void** GetCustomAllReduceSignals() { return reduce_signals_.data(); }
  void** GetCustomAllReduceInputs() { return reduce_inputs_.data(); }
  hipIpcMemHandle_t* GetCustomAllReduceSignalIpcHandles() { return reduce_signal_ipc_handles_.data(); }
  hipIpcMemHandle_t* GetCustomAllReduceInputIpcHandles() { return reduce_input_ipc_handles_.data(); }

  // NVIDIA-only feature abstractions — DCU returns false / empty so upper-layer
  // code can call these uniformly without #ifdef ENABLE_CUDA guards. When DCU
  // grows its own multicast / fused-allreduce support, swap these.
  const bool IsMulticastSupported() const { return false; }
  std::vector<void*>& GetTrtAllReduceBuffers() {
    static std::vector<void*> empty_buffers;
    return empty_buffers;
  }

  uint32_t GetComputeCapacity() { return gfx_version_; }

  // Initialize and destroy extension.
  void Initialize();
  void Destroy();

  // Initialize the node communicator. Match the existing CUDA topology inputs;
  // unsupported CP sub-communicators fail before submitting RCCL work.
  void InitNcclParam(ncclUniqueId nccl_uid, int attn_tp_size = 1, int cp_size = 1);

 private:
  // init hipblas handle
  void InitHipblasHandle();

  // return true if GPUs support P2P access
  bool CheckGpuP2PAccess();

 private:
  DeviceContextT<T>* base_ptr_ = nullptr;

  // nccl/rccl comms
  ncclUniqueId nccl_uid_;
  NCCLParam nccl_param_;

  // hipblas handles
  hipblasHandle_t hipblas_handle_;
  hipblasLtHandle_t hipblaslt_handle_;

  uint32_t gfx_version_{0};

  std::atomic_bool nccl_init_started_{false};
  std::atomic_bool init_done_{false};

  bool is_p2p_supported_{false};

  // AITER custom-allreduce uses one fixed IPC-visible metadata/input buffer per
  // rank. The engine exchanges the raw handles after model construction; AITER
  // attaches peers before graph capture or on the first eligible eager collective.
  std::vector<void*> reduce_signals_;
  std::vector<void*> reduce_inputs_;
  std::vector<hipIpcMemHandle_t> reduce_signal_ipc_handles_;
  std::vector<hipIpcMemHandle_t> reduce_input_ipc_handles_;
};

template <>
struct DeviceExtensionTypeTraits<DEVICE_TYPE_HYGON> {
  typedef HygonDeviceContextExtension<DEVICE_TYPE_HYGON> value_type;
};

// Initialize extension.
template <>
void DeviceContextT<DEVICE_TYPE_HYGON>::InitializeExtension();

// Destroy extension.
template <>
void DeviceContextT<DEVICE_TYPE_HYGON>::DestroyExtension();

}  // namespace ksana_llm
