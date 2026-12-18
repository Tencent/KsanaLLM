/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

#include <hip/hip_runtime.h>

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ksana_llm {

struct HygonTritonKernel {
  hipModule_t module = nullptr;
  hipFunction_t function = nullptr;
  int shared_memory = 0;
  int block_x = 0;
  int block_y = 1;
  int block_z = 1;
};

// Loads pre-generated Triton HSACO files through the HIP driver API. Kernels
// are process-lifetime cached per device and artifact so model construction
// performs the only module load needed before graph capture.
class HygonTritonWrapper {
 public:
  static HygonTritonWrapper& Instance();

  bool LoadKernel(const std::string& job_name, const std::string& artifact_stem, const std::string& expected_symbol,
                  const std::string& expected_arch, int device, std::shared_ptr<HygonTritonKernel>* kernel,
                  std::string* error);

  bool LaunchKernel(const std::shared_ptr<HygonTritonKernel>& kernel, unsigned int grid_x, unsigned int grid_y,
                    unsigned int grid_z, hipStream_t stream, void** args, std::string* error) const;

 private:
  HygonTritonWrapper();

  std::string kernels_dir_;
  std::mutex mutex_;
  std::unordered_map<std::string, std::shared_ptr<HygonTritonKernel>> kernels_;
};

}  // namespace ksana_llm
