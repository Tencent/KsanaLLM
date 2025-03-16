/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include "csrc/kernels/nvidia/deepgemm_aot_wrapper/deepgemm_aot_wrapper.h"

#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <ostream>

#include "csrc/utils/nvidia/cuda_utils.h"

using namespace llm_kernels::utils;

namespace llm_kernels {
namespace nvidia {
DeepGEMMAOTWrapper::DeepGEMMAOTWrapper(const DeepGEMMOpConfig& op_config) : op_config_(op_config) {
  if (op_config_.dynamic_lib_path.empty()) {
    std::cerr << "DeepGEMMAOTWrapper: dynamic_lib_path is empty" << std::endl;
    return;
  }

  handle_ = dlopen(op_config_.dynamic_lib_path.c_str(), RTLD_LAZY);
  if (!handle_) {
    std::cerr << "DeepGEMMAOTWrapper: Failed to load dynamic library: " << op_config_.dynamic_lib_path
              << ", error: " << dlerror() << std::endl;
    return;
  }

  std::cout << "DeepGEMMAOTWrapper: Successfully loaded dynamic library: " << op_config_.dynamic_lib_path << std::endl;
}

DeepGEMMAOTWrapper::~DeepGEMMAOTWrapper() {
  if (handle_) {
    dlclose(handle_);
    handle_ = nullptr;
  }
}

cudaError_t DeepGEMMAOTWrapper::Forward(void* raw_lhs, void* raw_lhs_scales, void* raw_rhs, void* raw_rhs_scales,
                                        void* raw_out, int m, void* raw_stream, int num_sms, int smem_size) {
  if (!handle_) {
    std::cerr << "DeepGEMMAOTWrapper::Forward: Dynamic library not loaded" << std::endl;
    return cudaErrorInvalidDeviceFunction;
  }

  // Get the launch function pointer
  typedef void (*LaunchFunc)(void*, void*, void*, void*, void*, int, void*, int, int, int&);
  LaunchFunc launch_func = reinterpret_cast<LaunchFunc>(dlsym(handle_, "launch"));

  if (!launch_func) {
    std::cerr << "DeepGEMMAOTWrapper::Forward: Failed to get launch function: " << dlerror() << std::endl;
    return cudaErrorInvalidDeviceFunction;
  }

  // Call the launch function
  int return_code = 0;
  launch_func(raw_lhs, raw_lhs_scales, raw_rhs, raw_rhs_scales, raw_out, m, raw_stream, num_sms, smem_size,
              return_code);

  if (return_code != 0) {
    std::cerr << "DeepGEMMAOTWrapper::Forward: launch function returned error code: " << return_code << std::endl;
    return cudaErrorUnknown;
  }

  return cudaSuccess;
}

}  // namespace nvidia
}  // namespace llm_kernels