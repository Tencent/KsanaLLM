/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "device/hygon/hygon_device_context_impl.h"

namespace ksana_llm {

template <int T>
void HygonDeviceContextExtension<T>::InitHipblasHandle() {
  KLLM_LOG_DEBUG << "Init DCU hipblas/hipblasLt on worker " << base_ptr_->device_id_;
  HIP_CHECK(hipblasCreate(&hipblas_handle_));
  HIP_CHECK(hipblasLtCreate(&hipblaslt_handle_));

  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, base_ptr_->device_id_));

  // Parse GFX version from gcnArchName (e.g., "gfx938")
  std::string arch_name(prop.gcnArchName);
  KLLM_LOG_INFO << "DCU architecture: " << arch_name;

  // Extract numeric part from gfx name
  if (arch_name.substr(0, 3) == "gfx") {
    gfx_version_ = std::stoi(arch_name.substr(3));
  }

  // TODO(dxk): Determine FP8 GEMM support for DCU
  base_ptr_->is_gemm_fp8_supported_ = false;

  // Binding compute stream to hipblas
  HIP_CHECK(hipblasSetStream(hipblas_handle_, base_ptr_->primary_compute_stream_->Get()));
}

template <int T>
void HygonDeviceContextExtension<T>::InitNcclParam(ncclUniqueId nccl_uid, int /*attn_tp_size*/, int cp_size) {
  if (cp_size > 1) {
    KLLM_THROW("Hygon CP communicator initialization is not implemented.");
  }
  KLLM_LOG_DEBUG << "Init DCU RCCL param.";
  nccl_init_started_.store(true, std::memory_order_relaxed);
  nccl_uid_ = nccl_uid;

  // Init rccl (NCCL-compatible API)
  const int node_device_num = base_ptr_->node_device_num_;
  if (node_device_num > 1) {
    int device_rank = base_ptr_->device_id_;
    KLLM_LOG_DEBUG << "Invoke ncclCommInitRank (RCCL), node_device_num:" << node_device_num
                   << ", device_rank:" << device_rank;
    NCCL_CHECK(ncclCommInitRank(&(nccl_param_.nccl_comm), node_device_num, nccl_uid_, device_rank));
  }

  init_done_.store(true, std::memory_order_release);
  KLLM_LOG_DEBUG << "Init DCU RCCL param done.";
}

template <int T>
bool HygonDeviceContextExtension<T>::CheckGpuP2PAccess() {
  int src_id = base_ptr_->device_id_;
  for (int dst_id = 0; dst_id < base_ptr_->node_device_num_; ++dst_id) {
    if (src_id == dst_id) {
      continue;
    }

    const auto can_access = [](int from, int to) {
      int supported = 0;
      HIP_CHECK(hipDeviceCanAccessPeer(&supported, from, to));
      return supported != 0;
    };
    if (!can_access(src_id, dst_id) || !can_access(dst_id, src_id)) {
      return false;
    }
  }
  return true;
}

template <int T>
void HygonDeviceContextExtension<T>::Initialize() {
  int device_count;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count <= 0) {
    KLLM_THROW("There are no DCU devices detected on your machine.");
  }
  HIP_CHECK(hipDriverGetVersion(&base_ptr_->driver_version_));

  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, base_ptr_->device_id_));
  std::string arch_name(prop.gcnArchName);
  if (arch_name.substr(0, 3) == "gfx") {
    gfx_version_ = std::stoi(arch_name.substr(3));
  }
  KLLM_LOG_INFO << fmt::format("DCU architecture: {}, gfx_version: {}", arch_name, gfx_version_);

  KLLM_LOG_DEBUG << "Init DCU related handler on worker " << base_ptr_->device_id_;
  const size_t node_device_num = base_ptr_->node_device_num_;
  reduce_signals_.resize(node_device_num, nullptr);
  reduce_inputs_.resize(node_device_num, nullptr);
  reduce_signal_ipc_handles_.resize(node_device_num);
  reduce_input_ipc_handles_.resize(node_device_num);
  InitHipblasHandle();
  is_p2p_supported_ = CheckGpuP2PAccess();
  KLLM_LOG_INFO << fmt::format("is_p2p_supported: {}", is_p2p_supported_);
}

template <int T>
void HygonDeviceContextExtension<T>::Destroy() {
  // Contexts used without distributed initialization have no RCCL work to wait for.
  const bool nccl_init_started = nccl_init_started_.load(std::memory_order_relaxed);
  if (nccl_init_started) {
    GetNCCLParam();
  }

  HIP_CHECK(hipblasDestroy(hipblas_handle_));
  HIP_CHECK(hipblasLtDestroy(hipblaslt_handle_));
  if (nccl_init_started) {
    NCCL_CHECK(DestroyNCCLParam(nccl_param_));
  }
}

template <>
void DeviceContextT<DEVICE_TYPE_HYGON>::InitializeExtension() {
  ext = new HygonDeviceContextExtension<DEVICE_TYPE_HYGON>(this);
  ext->Initialize();
}

template <>
void DeviceContextT<DEVICE_TYPE_HYGON>::DestroyExtension() {
  ext->Destroy();
  delete ext;
}

// Explicit instantiation.
template void HygonDeviceContextExtension<DEVICE_TYPE_HYGON>::InitNcclParam(ncclUniqueId, int, int);

}  // namespace ksana_llm
