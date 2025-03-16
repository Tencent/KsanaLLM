/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#pragma once

#include "csrc/kernels/nvidia/gemm_wrapper/gemm_algo_map.h"

namespace llm_kernels {
namespace nvidia {

class DeepGEMMAOTWrapper {
 private:
  void* handle_ = nullptr;  // handle of dynamic library path
  DeepGEMMOpConfig op_config_;

 public:
  DeepGEMMAOTWrapper(const DeepGEMMOpConfig& op_config);
  ~DeepGEMMAOTWrapper();
  cudaError_t Forward(void* raw_lhs, void* raw_lhs_scales, void* raw_rhs, void* raw_rhs_scales, void* raw_out, int m,
                      void* raw_stream, int num_sms, int smem_size);
};

}  // namespace nvidia
}  // namespace llm_kernels