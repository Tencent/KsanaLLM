/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/nvidia/vision_kernel_wrapper.h"

#include <stdexcept>

#include "csrc/kernels/nvidia/gemm_wrapper/gemm_wrapper.h"
#include "csrc/kernels/nvidia/vision/vision.h"
#include "csrc/utils/nvidia/cuda_utils.h"

using llm_kernels::utils::CheckNvidiaCUDAError;

namespace ksana_llm {

void InvokeVisionRmsNormBF16FP32Weight(const void* input, const float* weight, void* output, int32_t rows, int32_t dim,
                                       cudaStream_t stream) {
  if (dim != 1024 || rows < 0) {
    throw std::runtime_error("Vision RMSNorm 要求非负 rows 和 dim=1024");
  }
  if (rows > 0) {
    llm_kernels::nvidia::InvokeVisionRmsNormBF16FP32Weight(input, weight, output, rows, stream);
  }
}

void InvokeVisionSwiGLU(const void* input, void* output, int32_t rows, int32_t hidden, cudaStream_t stream) {
  if (hidden <= 0 || hidden % 8 || rows < 0) {
    throw std::runtime_error("Vision SwiGLU 要求非负 rows 和 hidden 为 8 的正倍数");
  }
  if (rows > 0) {
    llm_kernels::nvidia::InvokeVisionSwiGLU(input, output, rows, hidden, stream);
  }
}

void InvokeVisionQkvRope(const void* input, const float* cos, const float* sin, void* output, int32_t rows,
                         cudaStream_t stream) {
  if (rows < 0) {
    throw std::runtime_error("Vision RoPE 要求 rows 非负");
  }
  if (rows > 0) {
    llm_kernels::nvidia::InvokeVisionQkvRope(input, cos, sin, output, rows, stream);
  }
}

void InvokeVisionQkvRopeHeads(const void* input, const float* cos, const float* sin, void* output, int32_t rows,
                              int32_t heads, cudaStream_t stream) {
  if (rows < 0 || heads <= 0) {
    throw std::runtime_error("Vision RoPE 要求 rows 非负且 heads 为正");
  }
  if (rows > 0) {
    llm_kernels::nvidia::InvokeVisionQkvRopeHeads(input, cos, sin, output, rows, heads, stream);
  }
}

void InvokeVisionRowLinearBF16FP32(const void* input, const void* weight, void* output, int32_t rows, int32_t input_dim,
                                   int32_t output_dim, cublasHandle_t handle) {
  if (rows < 0 || input_dim <= 0 || output_dim <= 0) {
    throw std::runtime_error("Vision linear 要求 rows 非负且输入输出维度为正");
  }
  if (rows == 0) {
    return;
  }
  if (!input || !weight || !output || !handle) {
    throw std::runtime_error("Vision linear 要求非空缓冲区和借用的 BLAS handle");
  }
  const float alpha = 1.f, beta = 0.f;
  // 行主序 X @ W.T 对应列主序 W.T @ X；借用 PyTorch 的 handle 保留当前 stream。
  CHECK_NVIDIA_CUDA_ERROR(llm_kernels::nvidia::InvokeCublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, output_dim, rows, input_dim, &alpha, weight, CUDA_R_16BF, input_dim, input,
      CUDA_R_16BF, input_dim, &beta, output, CUDA_R_32F, output_dim, CUDA_R_32F, CUBLAS_GEMM_DEFAULT));
}

void InvokeVisionPixels(const uint8_t* input, const int64_t* descriptors, int64_t batch, int64_t max_elements,
                        int64_t input_elements, void* output, int64_t output_elements, cudaStream_t stream) {
  llm_kernels::nvidia::InvokeVisionPixels(input, descriptors, batch, max_elements, input_elements, output,
                                          output_elements, stream);
}

}  // namespace ksana_llm
