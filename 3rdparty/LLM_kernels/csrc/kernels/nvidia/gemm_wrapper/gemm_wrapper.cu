/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 * Copyright (c) 2022-2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * Copyright (c) 2017 - 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "csrc/kernels/nvidia/gemm_wrapper/gemm_wrapper.h"

#include <cuda_bf16.h>
#include <cstdint>
#include <iostream>
#include <ostream>

#include <cub/cub.cuh>

#include "cutlass/numeric_conversion.h"

#include "csrc/kernels/nvidia/asymmetric_gemm/cutlass_type_conversion.h"
#include "csrc/kernels/nvidia/common/vec_dtypes.cuh"
#include "csrc/kernels/nvidia/gemm_wrapper/gemm_algo_map.h"
#include "csrc/utils/nvidia/cuda_utils.h"

using namespace llm_kernels::utils;

namespace llm_kernels {
namespace nvidia {

cublasStatus_t InvokeCublasGemmEx(cublasHandle_t cublas_handle, cublasOperation_t transa, cublasOperation_t transb,
                                  const int32_t m, const int32_t n, const int32_t k, const void* alpha,
                                  const void* a_ptr, cudaDataType_t a_type, int32_t lda, const void* b_ptr,
                                  cudaDataType_t b_type, int32_t ldb, const void* beta, void* c_ptr,
                                  cudaDataType_t c_type, int32_t ldc, cudaDataType_t compute_type,
                                  cublasGemmAlgo_t algo) {
  return cublasGemmEx(cublas_handle, transa, transb, m, n, k, alpha, a_ptr, a_type, lda, b_ptr, b_type, ldb, beta,
                      c_ptr, c_type, ldc, compute_type, algo);
}

cublasStatus_t InvokeCublasGemm(cublasHandle_t cublas_handle, cublasLtHandle_t cublaslt_handle,
                                cublasOperation_t transa, cublasOperation_t transb, const int32_t m, const int32_t n,
                                const int32_t k, const void* a_ptr, const int32_t lda, cudaDataType_t a_type,
                                const void* b_ptr, const int32_t ldb, cudaDataType_t b_type, void* c_ptr,
                                const int32_t ldc, cudaDataType_t c_type, cudaDataType_t compute_type,
                                cudaStream_t& stream, void* workspace_ptr, size_t workspace_size) {
  cublasLtMatmulAlgo_t* cublaslt_algo = nullptr;
  return InvokeCublasGemm(cublas_handle, cublaslt_handle, transa, transb, m, n, k, a_ptr, lda, a_type, b_ptr, ldb,
                          b_type, c_ptr, ldc, c_type, /*batch_size */ 1, /*f_alpha*/ 1.0f, /*f_beta*/ 0.0f,
                          compute_type, stream, workspace_ptr, workspace_size, cublaslt_algo);
}

cublasStatus_t InvokeCublasGemm(cublasHandle_t cublas_handle, cublasLtHandle_t cublaslt_handle,
                                cublasOperation_t transa, cublasOperation_t transb, const int32_t m, const int32_t n,
                                const int32_t k, const void* a_ptr, const int32_t lda, cudaDataType_t a_type,
                                const void* b_ptr, const int32_t ldb, cudaDataType_t b_type, void* c_ptr,
                                const int32_t ldc, cudaDataType_t c_type, cudaDataType_t compute_type,
                                cudaStream_t& stream, void* workspace_ptr, size_t workspace_size,
                                cublasLtMatmulAlgo_t* cublaslt_algo) {
  return InvokeCublasGemm(cublas_handle, cublaslt_handle, transa, transb, m, n, k, a_ptr, lda, a_type, b_ptr, ldb,
                          b_type, c_ptr, ldc, c_type, /*batch_size */ 1, /*f_alpha*/ 1.0f, /*f_beta*/ 0.0f,
                          compute_type, stream, workspace_ptr, workspace_size, cublaslt_algo);
}

cublasStatus_t InvokeCublasGemm(cublasHandle_t cublas_handle, cublasLtHandle_t cublaslt_handle,
                                cublasOperation_t transa, cublasOperation_t transb, const int32_t m, const int32_t n,
                                const int32_t k, const void* a_ptr, const int32_t lda, cudaDataType_t a_type,
                                const void* b_ptr, const int32_t ldb, cudaDataType_t b_type, void* c_ptr,
                                const int32_t ldc, cudaDataType_t c_type, cudaDataType_t compute_type,
                                const int32_t batch_count, cudaStream_t& stream, void* workspace_ptr,
                                size_t workspace_size, cublasLtMatmulAlgo_t* cublaslt_algo) {
  return InvokeCublasGemm(cublas_handle, cublaslt_handle, transa, transb, m, n, k, a_ptr, lda, a_type, b_ptr, ldb,
                          b_type, c_ptr, ldc, c_type, batch_count, /*f_alpha*/ 1.0f, /*f_beta*/ 0.0f, compute_type,
                          stream, workspace_ptr, workspace_size, cublaslt_algo);
}

cublasStatus_t InvokeCublasGemm(cublasHandle_t cublas_handle, cublasLtHandle_t cublaslt_handle,
                                cublasOperation_t transa, cublasOperation_t transb, const int32_t m, const int32_t n,
                                const int32_t k, const void* a_ptr, const int32_t lda, cudaDataType_t a_type,
                                const void* b_ptr, const int32_t ldb, cudaDataType_t b_type, void* c_ptr,
                                const int32_t ldc, cudaDataType_t c_type, const int32_t batch_count, float f_alpha,
                                float f_beta, cudaDataType_t compute_type, cudaStream_t& stream, void* workspace_ptr,
                                size_t workspace_size, cublasLtMatmulAlgo_t* cublaslt_algo, const void* a_scale,
                                const void* b_scale, int64_t batch_offset_a, int64_t batch_offset_b,
                                int64_t batch_offset_c) {
  // NOTE(karlluo): half no static cast in regular c_ptr++
  half h_alpha = (half)(f_alpha);
  half h_beta = (half)(f_beta);

  // TODO(karlluo): will invoke accuraccy problem
  int32_t is_fp16_compute_type = compute_type == CUDA_R_16F ? 1 : 0;
  // fp32 use cublas as default
  // fp16 use cublasLt as default
  const void* alpha = is_fp16_compute_type ? reinterpret_cast<void*>(&h_alpha) : reinterpret_cast<void*>(&f_alpha);
  const void* beta = is_fp16_compute_type ? reinterpret_cast<void*>(&h_beta) : reinterpret_cast<void*>(&f_beta);

  // prepare description
  cublasLtMatmulDesc_t operation_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cudaDataType_t scale_type = CUDA_R_32F;
  cublasComputeType_t inner_compute_type;

  if (is_fp16_compute_type) {
    // TODO(karlluo): support CUBLAS_COMPUTE_32F_FAST_TF32
    inner_compute_type = CUBLAS_COMPUTE_16F;
  } else {
    inner_compute_type = CUBLAS_COMPUTE_32F;
  }

  // Create descriptors for the original matrices
  RETURN_NVIDIA_CUBLAS_ERROR(
      cublasLtMatrixLayoutCreate(&a_desc, a_type, transa == CUBLAS_OP_N ? m : k, transa == CUBLAS_OP_N ? k : m, lda));
  RETURN_NVIDIA_CUBLAS_ERROR(
      cublasLtMatrixLayoutCreate(&b_desc, b_type, transb == CUBLAS_OP_N ? k : n, transb == CUBLAS_OP_N ? n : k, ldb));
  RETURN_NVIDIA_CUBLAS_ERROR(cublasLtMatrixLayoutCreate(&c_desc, c_type, m, n, ldc));

  if (batch_count > 1) {
    // Batch is the first dim by default
    if (batch_offset_a == 0) {
      batch_offset_a = m * k;
    }
    if (batch_offset_b == 0) {
      batch_offset_b = k * n;
    }
    if (batch_offset_c == 0) {
      batch_offset_c = m * n;
    }

    cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count));
    cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count));
    cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count));

    cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &batch_offset_a,
                                     sizeof(batch_offset_a));
    cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &batch_offset_b,
                                     sizeof(batch_offset_b));
    cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &batch_offset_c,
                                     sizeof(batch_offset_c));
  }

  RETURN_NVIDIA_CUBLAS_ERROR(cublasLtMatmulDescCreate(&operation_desc, inner_compute_type, scale_type));
  RETURN_NVIDIA_CUBLAS_ERROR(
      cublasLtMatmulDescSetAttribute(operation_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(cublasOperation_t)));
  RETURN_NVIDIA_CUBLAS_ERROR(
      cublasLtMatmulDescSetAttribute(operation_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(cublasOperation_t)));
  if (a_scale != nullptr) {
    RETURN_NVIDIA_CUBLAS_ERROR(cublasLtMatmulDescSetAttribute(operation_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                              &a_scale, sizeof(a_scale)));
  }
  if (b_scale != nullptr) {
    RETURN_NVIDIA_CUBLAS_ERROR(cublasLtMatmulDescSetAttribute(operation_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                              &b_scale, sizeof(b_scale)));
  }
  workspace_size = (workspace_ptr == nullptr ? 0ul : workspace_size);
  bool is_use_cublaslt_algo = (cublaslt_algo != nullptr) && (workspace_size > 0);

  RETURN_NVIDIA_CUBLAS_ERROR(
      cublasLtMatmul(cublaslt_handle, operation_desc, alpha, a_ptr, a_desc, b_ptr, b_desc, beta, c_ptr, c_desc, c_ptr,
                     c_desc, is_use_cublaslt_algo ? cublaslt_algo : nullptr, workspace_ptr, workspace_size, stream));

  RETURN_NVIDIA_CUBLAS_ERROR(cublasLtMatmulDescDestroy(operation_desc));
  RETURN_NVIDIA_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(c_desc));
  RETURN_NVIDIA_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(b_desc));
  RETURN_NVIDIA_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(a_desc));
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t InvokeCublasStridedBatchedGemm(cublasHandle_t cublas_handle, cublasLtHandle_t cublaslt_handle,
                                              cublasOperation_t transa, cublasOperation_t transb, const int32_t m,
                                              const int32_t n, const int32_t k, const void* a_ptr, const int32_t lda,
                                              const int64_t strideA, cudaDataType_t a_type, const void* b_ptr,
                                              const int32_t ldb, const int64_t strideB, cudaDataType_t b_type,
                                              void* c_ptr, const int32_t ldc, const int64_t strideC,
                                              cudaDataType_t c_type, const int32_t batch_count,
                                              cudaDataType_t compute_type, const float f_alpha, const float f_beta) {
  half h_alpha = (half)f_alpha;
  half h_beta = (half)f_beta;

  int32_t is_fp16_compute_type = compute_type == CUDA_R_16F ? true : false;
  const void* alpha =
      is_fp16_compute_type ? reinterpret_cast<void*>(&h_alpha) : reinterpret_cast<const void*>(&f_alpha);
  const void* beta = is_fp16_compute_type ? reinterpret_cast<void*>(&h_beta) : reinterpret_cast<const void*>(&f_beta);

  return cublasGemmStridedBatchedEx(cublas_handle, transa, transb, m, n, k, alpha, a_ptr, a_type, lda, strideA, b_ptr,
                                    b_type, ldb, strideB, beta, c_ptr, c_type, ldc, strideC, batch_count, compute_type,
                                    CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t InvokeCublasBatchedGemm(cublasHandle_t cublas_handle, cublasLtHandle_t cublaslt_handle,
                                       cublasOperation_t transa, cublasOperation_t transb, const int32_t m,
                                       const int32_t n, const int32_t k, const void* const* a_ptr, const int32_t lda,
                                       cudaDataType_t a_dtype, const void* const* b_ptr, const int32_t ldb,
                                       cudaDataType_t b_dtype, void* const* c_ptr, const int32_t ldc,
                                       cudaDataType_t c_dtype, cudaDataType_t compute_type, const int32_t batch_count) {
  float f_alpha = static_cast<float>(1.0f);
  float f_beta = static_cast<float>(0.0f);

  half h_alpha = (half)1.0f;
  half h_beta = (half)0.0f;

  int32_t is_fp16_compute_type = compute_type == CUDA_R_16F ? true : false;
  const void* alpha = is_fp16_compute_type ? reinterpret_cast<void*>(&h_alpha) : reinterpret_cast<void*>(&f_alpha);
  const void* beta = is_fp16_compute_type ? reinterpret_cast<void*>(&h_beta) : reinterpret_cast<void*>(&f_beta);

  return cublasGemmBatchedEx(cublas_handle, transa, transb, m, n, k, alpha, a_ptr, a_dtype, lda, b_ptr, b_dtype, ldb,
                             beta, c_ptr, c_dtype, ldc, batch_count, compute_type, CUBLAS_GEMM_DEFAULT);
}

template <typename INPUT_DTYPE, typename OUTPUT_DTYPE, int32_t TILE_M, int32_t TILE_N, int32_t BLOCK_SIZE>
__global__ void CustomSmallMGemmWithFP32ComputeType(INPUT_DTYPE const* __restrict__ act,
                                                    INPUT_DTYPE const* __restrict__ weight, float alpha,
                                                    OUTPUT_DTYPE* __restrict__ output, int32_t m, int32_t n,
                                                    int32_t k) {
  using VecType = int4;
  static constexpr int32_t k_step = static_cast<int32_t>(128 / (8 * sizeof(INPUT_DTYPE)));
  static constexpr int32_t k_tile = k_step * BLOCK_SIZE;
  auto tile_m_idx = static_cast<int32_t>(blockIdx.x * TILE_M);
  auto tile_n_idx = static_cast<int32_t>(blockIdx.y * TILE_N);
  auto tid = static_cast<int32_t>(threadIdx.x);
  float tile_a[k_step], tile_w[TILE_N * k_step];
  float acc[TILE_M * TILE_N];

  static_assert(k_step % 4 == 0);
  using CVT_INPUT_DTYPE = typename llm_kernels::nvidia::CutlassToTllmTypeAdapter<INPUT_DTYPE>::type;
  // convert input data_type to float with for elemts once
  using Converter = cutlass::NumericArrayConverter<float, CVT_INPUT_DTYPE, 4>;
  using CVT_SRC_DTYPE = typename Converter::source_type;
  using CVT_RES_DTYPE = typename Converter::result_type;
  static constexpr int32_t k_cvt_count = static_cast<int32_t>(sizeof(VecType) / sizeof(CVT_SRC_DTYPE));

#pragma unroll
  for (int32_t i = 0; i < TILE_M * TILE_N; ++i) {
    acc[i] = 0;
  }
  act += tile_m_idx * k;
  weight += tile_n_idx * k;
  output += tile_m_idx * n + tile_n_idx;

  for (int32_t k_idx = tid * k_step; k_idx < k; k_idx += k_tile) {
    for (int32_t i = 0; i < TILE_N; ++i) {
      auto tile_w_quantized = reinterpret_cast<VecType const*>(weight + i * k + k_idx)[0];
#pragma unroll
      for (int32_t cvt_idx = 0; cvt_idx < k_cvt_count; ++cvt_idx) {
        reinterpret_cast<CVT_RES_DTYPE*>(tile_w)[i * k_cvt_count + cvt_idx] =
            Converter::convert(reinterpret_cast<CVT_SRC_DTYPE*>(&tile_w_quantized)[cvt_idx]);
      }
    }
#pragma unroll
    for (int32_t i = 0; i < TILE_M; ++i) {
      auto tile_a_quantized = reinterpret_cast<VecType const*>(act + i * k + k_idx)[0];
#pragma unroll
      for (int32_t cvt_idx = 0; cvt_idx < k_cvt_count; ++cvt_idx) {
        reinterpret_cast<CVT_RES_DTYPE*>(tile_a)[cvt_idx] =
            Converter::convert(reinterpret_cast<CVT_SRC_DTYPE*>(&tile_a_quantized)[cvt_idx]);
      }
#pragma unroll
      for (int32_t j = 0; j < TILE_N; ++j) {
#pragma unroll
        for (int32_t l = 0; l < k_step; ++l) {
          acc[i * TILE_N + j] = fma(tile_a[l], tile_w[j * k_step + l], acc[i * TILE_N + j]);
        }
      }
    }
  }

  typedef cub::WarpReduce<float> WarpReduce;

  static constexpr int32_t WARP_SIZE = 32;
  static constexpr int32_t WARP_NUM = BLOCK_SIZE / WARP_SIZE;
  int32_t warp_id = tid / WARP_SIZE, lane_id = tid % WARP_SIZE;
  __shared__ float shmem[TILE_M * TILE_N * WARP_NUM];
  __shared__ typename WarpReduce::TempStorage tmp_storage[WARP_NUM];
#pragma unroll
  for (int32_t mi = 0; mi < TILE_M; ++mi) {
#pragma unroll
    for (int32_t ni = 0; ni < TILE_N; ++ni) {
      float val = WarpReduce(tmp_storage[warp_id]).Sum(acc[mi * TILE_N + ni]);
      if (lane_id == 0) {
        shmem[mi * TILE_N + ni + warp_id * TILE_M * TILE_N] = val;
      }
    }
  }
  __syncthreads();
  for (int32_t ii = tid; ii < TILE_M * TILE_N; ii += BLOCK_SIZE) {
    int32_t mid = ii / TILE_N, nid = ii % TILE_N;
    float val = 0;
#pragma unroll
    for (int32_t jj = 0; jj < WARP_NUM; ++jj) {
      val += shmem[jj * TILE_M * TILE_N + ii];
    }
    output[mid * n + nid] = static_cast<OUTPUT_DTYPE>(val * alpha);
  }
}

template <typename INPUT_DTYPE, typename OUTPUT_DTYPE, int32_t TILE_M, int32_t TILE_N, int32_t BLOCK_SIZE>
void CustomGemmWithFP32ComputeTypeKernel(const int32_t m, const int32_t n, const int32_t k, void const* A,
                                         void const* B, void* C, const float alpha, cudaStream_t stream) {
  dim3 block(BLOCK_SIZE);
  dim3 grid(m / TILE_M, n / TILE_N);
  CustomSmallMGemmWithFP32ComputeType<INPUT_DTYPE, OUTPUT_DTYPE, TILE_M, TILE_N, BLOCK_SIZE>
      <<<grid, block, 0, stream>>>(reinterpret_cast<INPUT_DTYPE const*>(A), reinterpret_cast<INPUT_DTYPE const*>(B),
                                   alpha, reinterpret_cast<OUTPUT_DTYPE*>(C), m, n, k);
}

template <typename INPUT_DTYPE, typename OUTPUT_DTYPE, int TILE_M, int TILE_N, int BLOCK_SIZE>
bool CustomSmallMGemmWithFP32ComputeTypeCaller(const int32_t m, const int32_t n, const int32_t k, void const* A,
                                               void const* B, void* C, const float alpha, cudaStream_t stream) {
  constexpr int TILE_M_MAX = 16;
  if (m == TILE_M) {
    CustomGemmWithFP32ComputeTypeKernel<INPUT_DTYPE, OUTPUT_DTYPE, TILE_M, TILE_N, BLOCK_SIZE>(m, n, k, A, B, C, alpha,
                                                                                               stream);
    return true;
  }
  if constexpr (TILE_M < TILE_M_MAX) {
    return CustomSmallMGemmWithFP32ComputeTypeCaller<INPUT_DTYPE, OUTPUT_DTYPE, TILE_M + 1, TILE_N, BLOCK_SIZE>(
        m, n, k, A, B, C, alpha, stream);
  }
  return false;
}

template <typename INPUT_DTYPE, typename OUTPUT_DTYPE>
bool CustomSmallMGemmWithFP32ComputeTypeLauncher(const int32_t m, const int32_t n, const int32_t k, void const* A,
                                                 void const* B, void* C, const float alpha, cudaStream_t stream) {
  return CustomSmallMGemmWithFP32ComputeTypeCaller<INPUT_DTYPE, OUTPUT_DTYPE, 1, 2, 128>(m, n, k, A, B, C, alpha,
                                                                                         stream);
}

cudaError_t InvokeCustomSmallMGemmWithFP32ComputeType(cudaStream_t stream, cublasOperation_t transa,
                                                      cublasOperation_t transb, const int32_t m, const int32_t n,
                                                      const int32_t k, void const* A, const int32_t lda,
                                                      cudaDataType_t a_dtype, void const* B, const int32_t ldb,
                                                      cudaDataType_t b_dtype, void* C, const int32_t ldc,
                                                      cudaDataType_t c_dtype, const float alpha) {
  bool is_launch_success = false;
  if (a_dtype == CUDA_R_16F) {
    if (k % 8 != 0) {
      std::cerr << "Cutom gemm not support k % 8 != 0" << std::endl;
      return cudaErrorNotSupported;
    }
    if (c_dtype == CUDA_R_16F) {
      is_launch_success = CustomSmallMGemmWithFP32ComputeTypeLauncher<half, half>(m, n, k, A, B, C, alpha, stream);
    } else if (c_dtype == CUDA_R_32F) {
      is_launch_success = CustomSmallMGemmWithFP32ComputeTypeLauncher<half, float>(m, n, k, A, B, C, alpha, stream);
    } else {
      std::cerr << "Not support output type: " << c_dtype << std::endl;
      return cudaErrorNotSupported;
    }
  } else if (a_dtype == CUDA_R_16BF) {
    if (k % 8 != 0) {
      std::cerr << "Cutom gemm not support k % 8 != 0" << std::endl;
      return cudaErrorNotSupported;
    }
    if (c_dtype == CUDA_R_16BF) {
      is_launch_success =
          CustomSmallMGemmWithFP32ComputeTypeLauncher<__nv_bfloat16, __nv_bfloat16>(m, n, k, A, B, C, alpha, stream);
    } else if (c_dtype == CUDA_R_32F) {
      is_launch_success =
          CustomSmallMGemmWithFP32ComputeTypeLauncher<__nv_bfloat16, float>(m, n, k, A, B, C, alpha, stream);
    } else {
      std::cerr << "Not support output type: " << c_dtype << std::endl;
      return cudaErrorNotSupported;
    }
  } else if (a_dtype == CUDA_R_32F) {
    if (k % 8 != 0) {
      std::cerr << "Cutom gemm not support k % 8 != 0" << std::endl;
      return cudaErrorNotSupported;
    }
    if (c_dtype == CUDA_R_32F) {
      is_launch_success = CustomSmallMGemmWithFP32ComputeTypeLauncher<float, float>(m, n, k, A, B, C, alpha, stream);
    } else {
      std::cerr << "Not support output type: " << c_dtype << std::endl;
      return cudaErrorNotSupported;
    }
  } else {
    std::cerr << "Not support input type: " << a_dtype << std::endl;
    return cudaErrorNotSupported;
  }

  if (is_launch_success) {
    return cudaSuccess;
  } else {
    return cudaErrorLaunchFailure;
  }
}

template <typename INPUT_DTYPE, typename OUTPUT_DTYPE, int32_t TILE_M, int32_t TILE_N, int32_t BLOCK_SIZE>
__global__ void CustomSmallMGemm(INPUT_DTYPE const* __restrict__ act, INPUT_DTYPE const* __restrict__ weight,
                                 float alpha, OUTPUT_DTYPE* __restrict__ output, int32_t m, int32_t n, int32_t k) {
  // TODO(karlluo): async copy and pingpong buffer
  using VecType = int4;
  static constexpr int32_t k_step = static_cast<int32_t>(128 / (8 * sizeof(INPUT_DTYPE)));
  static constexpr int32_t k_tile = k_step * BLOCK_SIZE;
  auto tile_m_idx = static_cast<int32_t>(blockIdx.x * TILE_M);
  auto tile_n_idx = static_cast<int32_t>(blockIdx.y * TILE_N);
  auto tid = static_cast<int32_t>(threadIdx.x);
  float acc[TILE_M * TILE_N];

  static_assert(k_step % 4 == 0);

  vec_t<INPUT_DTYPE, k_step> act_vec;
  vec_t<INPUT_DTYPE, k_step> weight_vec;

#pragma unroll
  for (int32_t i = 0; i < TILE_M * TILE_N; ++i) {
    acc[i] = 0;
  }
  act += tile_m_idx * k;
  weight += tile_n_idx * k;
  output += tile_m_idx * n + tile_n_idx;

  for (int32_t k_idx = tid * k_step; k_idx < k; k_idx += k_tile) {
#pragma unroll
    for (int32_t i = 0; i < TILE_M; ++i) {
      act_vec.load(act + i * k + k_idx);
#pragma unroll
      for (int32_t j = 0; j < TILE_N; ++j) {
        weight_vec.load(weight + j * k + k_idx);
#pragma unroll
        for (int32_t l = 0; l < k_step; ++l) {
          acc[i * TILE_N + j] = fma(act_vec[l], weight_vec[l], acc[i * TILE_N + j]);
        }
      }
    }
  }

  typedef cub::WarpReduce<float> WarpReduce;

  static constexpr int32_t WARP_SIZE = 32;
  static constexpr int32_t WARP_NUM = BLOCK_SIZE / WARP_SIZE;
  int32_t warp_id = tid / WARP_SIZE, lane_id = tid % WARP_SIZE;
  __shared__ OUTPUT_DTYPE shmem[TILE_M * TILE_N * WARP_NUM];
  __shared__ typename WarpReduce::TempStorage tmp_storage[WARP_NUM];
#pragma unroll
  for (int32_t mi = 0; mi < TILE_M; ++mi) {
#pragma unroll
    for (int32_t ni = 0; ni < TILE_N; ++ni) {
      float val = WarpReduce(tmp_storage[warp_id]).Sum(acc[mi * TILE_N + ni]);
      if (lane_id == 0) {
        shmem[mi * TILE_N + ni + warp_id * TILE_M * TILE_N] = val;
      }
    }
  }
  __syncthreads();
  for (int32_t ii = tid; ii < TILE_M * TILE_N; ii += BLOCK_SIZE) {
    int32_t mid = ii / TILE_N, nid = ii % TILE_N;
    float val = 0;
#pragma unroll
    for (int32_t jj = 0; jj < WARP_NUM; ++jj) {
      val += static_cast<float>(shmem[jj * TILE_M * TILE_N + ii]);
    }
    output[mid * n + nid] = static_cast<OUTPUT_DTYPE>(val * alpha);
  }
}

template <typename INPUT_DTYPE, typename OUTPUT_DTYPE, int32_t TILE_M, int32_t TILE_N, int32_t BLOCK_SIZE>
void CustomSmallMGemmKernel(const int32_t m, const int32_t n, const int32_t k, void const* A, void const* B, void* C,
                            const float alpha, cudaStream_t stream) {
  dim3 block(BLOCK_SIZE);
  dim3 grid(m / TILE_M, n / TILE_N);
  CustomSmallMGemm<INPUT_DTYPE, OUTPUT_DTYPE, TILE_M, TILE_N, BLOCK_SIZE>
      <<<grid, block, 0, stream>>>(reinterpret_cast<INPUT_DTYPE const*>(A), reinterpret_cast<INPUT_DTYPE const*>(B),
                                   alpha, reinterpret_cast<OUTPUT_DTYPE*>(C), m, n, k);
}

template <typename INPUT_DTYPE, typename OUTPUT_DTYPE, int TILE_M, int TILE_N, int BLOCK_SIZE>
bool CustomSmallMGemmCaller(const int32_t m, const int32_t n, const int32_t k, void const* A, void const* B, void* C,
                            const float alpha, cudaStream_t stream) {
  constexpr int TILE_M_MAX = 16;
  if (m == TILE_M) {
    CustomSmallMGemmKernel<INPUT_DTYPE, OUTPUT_DTYPE, TILE_M, TILE_N, BLOCK_SIZE>(m, n, k, A, B, C, alpha, stream);
    return true;
  }
  if constexpr (TILE_M < TILE_M_MAX) {
    return CustomSmallMGemmCaller<INPUT_DTYPE, OUTPUT_DTYPE, TILE_M + 1, TILE_N, BLOCK_SIZE>(m, n, k, A, B, C, alpha,
                                                                                             stream);
  }
  return false;
}

template <typename INPUT_DTYPE, typename OUTPUT_DTYPE>
bool CustomSmallMGemmLauncher(const int32_t m, const int32_t n, const int32_t k, void const* A, void const* B, void* C,
                              const float alpha, cudaStream_t stream) {
  return CustomSmallMGemmCaller<INPUT_DTYPE, OUTPUT_DTYPE, 1, 2, 128>(m, n, k, A, B, C, alpha, stream);
}

cudaError_t InvokeCustomSmallMGemm(cudaStream_t stream, cublasOperation_t transa, cublasOperation_t transb,
                                   const int32_t m, const int32_t n, const int32_t k, void const* A, const int32_t lda,
                                   cudaDataType_t a_dtype, void const* B, const int32_t ldb, cudaDataType_t b_dtype,
                                   void* C, const int32_t ldc, cudaDataType_t c_dtype, const float alpha) {
  bool is_launch_success = false;
  if (a_dtype == CUDA_R_16F) {
    if (k % 8 != 0) {
      std::cerr << "Cutom gemm not support k % 8 != 0" << std::endl;
      return cudaErrorNotSupported;
    }
    if (c_dtype == CUDA_R_16F) {
      is_launch_success = CustomSmallMGemmLauncher<half, half>(m, n, k, A, B, C, alpha, stream);
    } else if (c_dtype == CUDA_R_32F) {
      is_launch_success = CustomSmallMGemmLauncher<half, float>(m, n, k, A, B, C, alpha, stream);
    } else {
      std::cerr << "Not support output type: " << c_dtype << std::endl;
      return cudaErrorNotSupported;
    }
  } else if (a_dtype == CUDA_R_16BF) {
    if (k % 8 != 0) {
      std::cerr << "Cutom gemm not support k % 8 != 0" << std::endl;
      return cudaErrorNotSupported;
    }
    if (c_dtype == CUDA_R_16BF) {
      is_launch_success = CustomSmallMGemmLauncher<__nv_bfloat16, __nv_bfloat16>(m, n, k, A, B, C, alpha, stream);
    } else if (c_dtype == CUDA_R_32F) {
      is_launch_success = CustomSmallMGemmLauncher<__nv_bfloat16, float>(m, n, k, A, B, C, alpha, stream);
    } else {
      std::cerr << "Not support output type: " << c_dtype << std::endl;
      return cudaErrorNotSupported;
    }
  } else if (a_dtype == CUDA_R_32F) {
    if (k % 8 != 0) {
      std::cerr << "Cutom gemm not support k % 8 != 0" << std::endl;
      return cudaErrorNotSupported;
    }
    if (c_dtype == CUDA_R_32F) {
      is_launch_success = CustomSmallMGemmLauncher<float, float>(m, n, k, A, B, C, alpha, stream);
    } else {
      std::cerr << "Not support output type: " << c_dtype << std::endl;
      return cudaErrorNotSupported;
    }
  } else {
    std::cerr << "Not support input type: " << a_dtype << std::endl;
    return cudaErrorNotSupported;
  }

  if (is_launch_success) {
    return cudaSuccess;
  } else {
    return cudaErrorLaunchFailure;
  }
}

cudaError_t InvokeCustomGemm(cudaStream_t stream, cublasOperation_t transa, cublasOperation_t transb, const int32_t m,
                             const int32_t n, const int32_t k, void const* A, const int32_t lda, cudaDataType_t a_dtype,
                             void const* B, const int32_t ldb, cudaDataType_t b_dtype, void* C, const int32_t ldc,
                             cudaDataType_t c_dtype, cudaDataType_t compute_type, const float alpha) {
  if (transa != CUBLAS_OP_N || transb != CUBLAS_OP_T) {
    std::cerr << "Not support A != NoneTrans or B != Trans" << std::endl;
    return cudaErrorNotSupported;
  } else if (n % 2 != 0 || a_dtype != b_dtype) {
    std::cerr << "Not support n % 2 != 0 || a_dtype != b_dtype" << std::endl;
    return cudaErrorNotSupported;
  }

  if (compute_type == CUDA_R_32F) {
    return InvokeCustomSmallMGemmWithFP32ComputeType(stream, transa, transb, m, n, k, A, lda, a_dtype, B, ldb, b_dtype,
                                                     C, ldc, c_dtype, alpha);
  } else if (compute_type == c_dtype) {
    return InvokeCustomSmallMGemm(stream, transa, transb, m, n, k, A, lda, a_dtype, B, ldb, b_dtype, C, ldc, c_dtype,
                                  alpha);
  } else {
    std::cerr << "Not support compute type: " << compute_type << std::endl;
    return cudaErrorNotSupported;
  }
}

namespace {

template <int kTileN, int kBlockK, int kStages, int kSplitK>
__global__ __launch_bounds__(256) void SmallNMmaBf16GemmKernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, float* __restrict__ partials,
    int* __restrict__ semaphores, __nv_bfloat16* __restrict__ C, int M, int N, int K, int lda, int ldb, int ldc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int kTileM = 16;
  constexpr int kWarps = 8;
  constexpr int kWarpN = kTileN / kWarps;  // 8 when kTileN=64
  static_assert(kTileN == 64 && kWarpN == 8);

  const int tile_x = blockIdx.x;
  const int split_id = blockIdx.y;
  const int tile_m = blockIdx.z;
  const int m_base = tile_m * kTileM;
  const int n_base = tile_x * kTileN;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const __nv_bfloat16* Ab = A + m_base * lda;
  const __nv_bfloat16* Bb = B + n_base;
  const int m_rem = min(kTileM, M - m_base);

  const int k_chunks = K / kBlockK;
  const int chunks_per_split = (k_chunks + kSplitK - 1) / kSplitK;
  const int c_start = split_id * chunks_per_split;
  const int c_end = min(k_chunks, c_start + chunks_per_split);

  __shared__ __nv_bfloat16 smemA[kStages][kTileM][kBlockK];
  __shared__ __nv_bfloat16 smemB[kStages][kBlockK][kTileN];
  __shared__ int smem_is_last;

  auto load_tile = [&](int stage, int k_off) {
    constexpr int kLoadsA = kTileM * (kBlockK / 8);  // 16 * 8 = 128
    if (tid < kLoadsA) {
      int m = tid / (kBlockK / 8);
      int kk = (tid % (kBlockK / 8)) * 8;
      int kk_swz = kk ^ ((m & 7) << 3);
      uint32_t dst = __cvta_generic_to_shared(&smemA[stage][m][kk_swz]);
      const void* src = Ab + m * lda + k_off + kk;
      if (m < m_rem) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
      } else {
        *reinterpret_cast<uint4*>(&smemA[stage][m][kk_swz]) = make_uint4(0, 0, 0, 0);
      }
    }
    constexpr int kLoadsB = kBlockK * (kTileN / 8);  // 64 * 8 = 512
#  pragma unroll
    for (int i = tid; i < kLoadsB; i += 256) {
      int kk = i / (kTileN / 8);
      int nn = (i % (kTileN / 8)) * 8;
      int nn_swz = nn ^ ((kk & 7) << 3);
      uint32_t dst = __cvta_generic_to_shared(&smemB[stage][kk][nn_swz]);
      const void* src = Bb + (k_off + kk) * ldb + nn;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float acc[4] = {};
  const int total_c = max(0, c_end - c_start);
  const int preload = min(kStages - 1, total_c);
  for (int s = 0; s < preload; ++s) {
    load_tile(s, (c_start + s) * kBlockK);
  }
  for (int idx = 0; idx < total_c; ++idx) {
    const int stage = idx % kStages;
    if (idx + preload < total_c) {
      load_tile((idx + preload) % kStages, (c_start + idx + preload) * kBlockK);
      asm volatile("cp.async.wait_group %0;\n" :: "n"(kStages - 2));
    } else {
      const int rem = total_c - 1 - idx;
      if (rem == 0) {
        asm volatile("cp.async.wait_group 0;\n");
      } else if (rem == 1) {
        asm volatile("cp.async.wait_group 1;\n");
      } else {
        asm volatile("cp.async.wait_group 2;\n");
      }
    }
    __syncthreads();

#  pragma unroll
    for (int ks = 0; ks < kBlockK / 16; ++ks) {
      const int k_base = ks * 16;
      uint32_t ra0, ra1, ra2, ra3;
      {
        int m_row = (lane & 15);
        int k_col = k_base + ((lane >> 4) * 8);
        int k_swz = k_col ^ ((m_row & 7) << 3);
        uint32_t addr = __cvta_generic_to_shared(&smemA[stage][m_row][k_swz]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(ra0), "=r"(ra1), "=r"(ra2), "=r"(ra3)
                     : "r"(addr));
      }
      uint32_t rb0, rb1;
      {
        int n_col = warp_id * kWarpN;
        int k_row = k_base + (lane & 15);
        int n_swz = n_col ^ ((k_row & 7) << 3);
        uint32_t addr = __cvta_generic_to_shared(&smemB[stage][k_row][n_swz]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(rb0), "=r"(rb1)
                     : "r"(addr));
      }
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
          : "r"(ra0), "r"(ra1), "r"(ra2), "r"(ra3), "r"(rb0), "r"(rb1));
    }
    __syncthreads();
  }

  const int group = lane >> 2;
  const int tid4 = lane & 3;
  if constexpr (kSplitK == 1) {
    __nv_bfloat16* Cb = C + m_base * ldc + n_base + warp_id * kWarpN;
    int r0 = group;
    int r1 = r0 + 8;
    int c0 = tid4 * 2;
    if (r0 < m_rem) {
      *reinterpret_cast<__nv_bfloat162*>(Cb + r0 * ldc + c0) = __float22bfloat162_rn(make_float2(acc[0], acc[1]));
    }
    if (r1 < m_rem) {
      *reinterpret_cast<__nv_bfloat162*>(Cb + r1 * ldc + c0) = __float22bfloat162_rn(make_float2(acc[2], acc[3]));
    }
    return;
  }

  const int n_tiles = gridDim.x;
  const int sem_idx = tile_m * n_tiles + tile_x;
  const size_t tile_split_stride = static_cast<size_t>(kTileM) * kTileN;
  float* tile_base = partials + static_cast<size_t>(sem_idx * kSplitK) * tile_split_stride;
  float* my_part = tile_base + static_cast<size_t>(split_id) * tile_split_stride + warp_id * kWarpN;
  {
    int r0 = group;
    int r1 = r0 + 8;
    int c0 = tid4 * 2;
    if (r0 < m_rem) {
      *reinterpret_cast<float2*>(my_part + r0 * kTileN + c0) = make_float2(acc[0], acc[1]);
    }
    if (r1 < m_rem) {
      *reinterpret_cast<float2*>(my_part + r1 * kTileN + c0) = make_float2(acc[2], acc[3]);
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    int prev = atomicAdd(&semaphores[sem_idx], 1);
    smem_is_last = (prev == kSplitK - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!smem_is_last) {
    return;
  }

  const int row_threads = kTileN / 2;  // 32
  for (int idx = tid; idx < m_rem * row_threads; idx += 256) {
    int r = idx / row_threads;
    int c = (idx % row_threads) * 2;
    float2 sum = make_float2(0.f, 0.f);
#  pragma unroll
    for (int s = 0; s < kSplitK; ++s) {
      float2 v = *reinterpret_cast<const float2*>(
          tile_base + static_cast<size_t>(s) * tile_split_stride + r * kTileN + c);
      sum.x += v.x;
      sum.y += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(C + (m_base + r) * ldc + n_base + c) = __float22bfloat162_rn(sum);
  }
  if (tid == 0) {
    semaphores[sem_idx] = 0;
  }
#endif
}

}  // namespace

bool InvokeSmallNMmaBf16Gemm(cudaStream_t stream, int32_t m, int32_t n, int32_t k, const void* a_ptr,
                             const void* b_ptr, void* c_ptr, void* workspace_ptr, size_t workspace_size,
                             int* semaphores_ptr) {
  if (GetSMVersion() < 80) {
    return false;
  }
  if (m < 1 || m > 32 || n < 64 || n > 512 || k < 2048 || (n % 64 != 0) || (k % 64 != 0)) {
    return false;
  }
  if (a_ptr == nullptr || b_ptr == nullptr || c_ptr == nullptr || workspace_ptr == nullptr ||
      semaphores_ptr == nullptr) {
    return false;
  }
  if ((reinterpret_cast<uintptr_t>(a_ptr) & 15) != 0 || (reinterpret_cast<uintptr_t>(b_ptr) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(c_ptr) & 3) != 0 || (reinterpret_cast<uintptr_t>(workspace_ptr) & 7) != 0) {
    return false;
  }

  const int m_tiles = (m + 15) / 16;
  const int n_tiles = n / 64;
  constexpr int kMaxSemTiles = 64;
  if (m_tiles * n_tiles > kMaxSemTiles) {
    return false;
  }

  // split_k=16 keeps 4-wave split-K occupancy up to m=24; split_k=13 caps reduction pressure for m=25..32.
  const int split_k = (m <= 24) ? 16 : 13;
  const size_t needed_bytes = static_cast<size_t>(m_tiles) * n_tiles * split_k * 16 * 64 * sizeof(float);
  if (workspace_size < needed_bytes) {
    return false;
  }

  const auto* a_bf16 = reinterpret_cast<const __nv_bfloat16*>(a_ptr);
  const auto* b_bf16 = reinterpret_cast<const __nv_bfloat16*>(b_ptr);
  auto* c_bf16 = reinterpret_cast<__nv_bfloat16*>(c_ptr);
  auto* partials = reinterpret_cast<float*>(workspace_ptr);
  const dim3 grid(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(split_k),
                  static_cast<unsigned int>(m_tiles));
  if (split_k == 16) {
    SmallNMmaBf16GemmKernel<64, 64, 3, 16>
        <<<grid, 256, 0, stream>>>(a_bf16, b_bf16, partials, semaphores_ptr, c_bf16, m, n, k, k, n, n);
  } else {
    SmallNMmaBf16GemmKernel<64, 64, 3, 13>
        <<<grid, 256, 0, stream>>>(a_bf16, b_bf16, partials, semaphores_ptr, c_bf16, m, n, k, k, n, n);
  }
  return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace nvidia
}  // namespace llm_kernels
