/* Copyright 2026 Tencent Inc. All rights reserved. */
#include "kernels/hygon/hygon_triton_wrapper.h"

#include <utility>

#include <cstdlib>
#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>

#include "utils/logger.h"

namespace fs = std::filesystem;

namespace ksana_llm {
namespace {

constexpr int kSupportedAbiVersion = 1;

std::string HipError(const std::string& operation, hipError_t status) {
  return operation + " failed: " + hipGetErrorString(status);
}

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr) *error = message;
  return false;
}

}  // namespace

HygonTritonWrapper& HygonTritonWrapper::Instance() {
  // Intentionally process-lifetime: unloading HIP modules during static
  // destruction can happen after the HIP runtime has already shut down.
  static HygonTritonWrapper* wrapper = new HygonTritonWrapper();
  return *wrapper;
}

HygonTritonWrapper::HygonTritonWrapper() {
  const char* env_path = std::getenv("KSANA_TRITON_KERNEL_PATH");
  if (env_path != nullptr && env_path[0] != '\0') {
    kernels_dir_ = (fs::path(env_path) / "triton_kernel_files").string();
  } else {
#ifndef TRITON_KERNEL_PATH
#  error "TRITON_KERNEL_PATH must be provided by CMake"
#endif
    kernels_dir_ = TRITON_KERNEL_PATH;
  }
}

bool HygonTritonWrapper::LoadKernel(const std::string& job_name, const std::string& artifact_stem,
                                    const std::string& expected_symbol, const std::string& expected_arch, int device,
                                    std::shared_ptr<HygonTritonKernel>* kernel, std::string* error) {
  if (kernel == nullptr) return Fail(error, "Hygon Triton kernel output is null");
  const fs::path base = fs::path(kernels_dir_) / job_name / artifact_stem;
  const fs::path metadata_path = base.string() + ".json";
  const fs::path hsaco_path = base.string() + ".hsaco";
  const std::string cache_key = std::to_string(device) + ":" + hsaco_path.string();

  std::lock_guard<std::mutex> lock(mutex_);
  auto found = kernels_.find(cache_key);
  if (found != kernels_.end()) {
    *kernel = found->second;
    return true;
  }
  if (!fs::is_regular_file(metadata_path) || !fs::is_regular_file(hsaco_path)) {
    return Fail(error, "Missing pre-generated Hygon Triton artifact: " + base.string() + ".{json,hsaco}");
  }

  nlohmann::json metadata;
  try {
    std::ifstream input(metadata_path);
    input >> metadata;
  } catch (const std::exception& e) {
    return Fail(error, "Failed to parse Hygon Triton metadata " + metadata_path.string() + ": " + e.what());
  }
  const int abi_version = metadata.value("abi_version", -1);
  const std::string arch = metadata.value("arch", "");
  const std::string symbol = metadata.value("symbol", "");
  const int num_warps = metadata.value("num_warps", 0);
  const int warp_size = metadata.value("warp_size", 0);
  const int scratch_args = metadata.value("implicit_scratch_args", -1);
  const int shared_memory = metadata.value("shared_memory", -1);
  if (abi_version != kSupportedAbiVersion) {
    return Fail(error, "Unsupported Hygon Triton ABI version " + std::to_string(abi_version));
  }
  if (arch != expected_arch) {
    return Fail(error, "Hygon Triton architecture mismatch: artifact=" + arch + ", expected=" + expected_arch);
  }
  if (symbol != expected_symbol) {
    return Fail(error, "Hygon Triton symbol mismatch: artifact=" + symbol + ", expected=" + expected_symbol);
  }
  if (scratch_args != 2 || num_warps <= 0 || warp_size != 64 || shared_memory < 0) {
    return Fail(error, "Invalid Hygon Triton launch metadata in " + metadata_path.string());
  }

  int previous_device = 0;
  hipError_t status = hipGetDevice(&previous_device);
  if (status != hipSuccess) return Fail(error, HipError("hipGetDevice", status));
  status = hipSetDevice(device);
  if (status != hipSuccess) return Fail(error, HipError("hipSetDevice", status));

  hipDeviceProp_t properties{};
  status = hipGetDeviceProperties(&properties, device);
  if (status != hipSuccess) {
    (void)hipSetDevice(previous_device);
    return Fail(error, HipError("hipGetDeviceProperties", status));
  }
  const std::string device_arch = properties.gcnArchName;
  if (device_arch.rfind(expected_arch, 0) != 0) {
    (void)hipSetDevice(previous_device);
    return Fail(error,
                "Hygon Triton device architecture mismatch: device=" + device_arch + ", artifact=" + expected_arch);
  }

  hipModule_t module = nullptr;
  status = hipModuleLoad(&module, hsaco_path.c_str());
  if (status != hipSuccess) {
    (void)hipSetDevice(previous_device);
    return Fail(error, HipError("hipModuleLoad(" + hsaco_path.string() + ")", status));
  }
  hipFunction_t function = nullptr;
  status = hipModuleGetFunction(&function, module, symbol.c_str());
  if (status != hipSuccess) {
    (void)hipModuleUnload(module);
    (void)hipSetDevice(previous_device);
    return Fail(error, HipError("hipModuleGetFunction(" + symbol + ")", status));
  }
  (void)hipSetDevice(previous_device);

  auto loaded = std::make_shared<HygonTritonKernel>();
  loaded->module = module;
  loaded->function = function;
  loaded->shared_memory = shared_memory;
  loaded->block_x = num_warps * warp_size;
  kernels_.emplace(cache_key, loaded);
  *kernel = std::move(loaded);
  KLLM_LOG_INFO << "Loaded Hygon Triton kernel " << symbol << " from " << hsaco_path;
  return true;
}

bool HygonTritonWrapper::LaunchKernel(const std::shared_ptr<HygonTritonKernel>& kernel, unsigned int grid_x,
                                      unsigned int grid_y, unsigned int grid_z, hipStream_t stream, void** args,
                                      std::string* error) const {
  if (kernel == nullptr || kernel->function == nullptr) {
    return Fail(error, "Hygon Triton kernel is not loaded");
  }
  const hipError_t status =
      hipModuleLaunchKernel(kernel->function, grid_x, grid_y, grid_z, kernel->block_x, kernel->block_y, kernel->block_z,
                            kernel->shared_memory, stream, args, nullptr);
  if (status != hipSuccess) return Fail(error, HipError("hipModuleLaunchKernel", status));
  return true;
}

}  // namespace ksana_llm
