/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * ==============================================================================*/
#include "csrc/utils/nvidia/cuda_bf16_wrapper.h"

#include "csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm.h"
#include "csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm_dispatch.h"
#include "csrc/utils/nvidia/cuda_utils.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace llm_kernels {
namespace nvidia {

namespace {

int CachedSmVersion() {
  static const int sm = llm_kernels::utils::GetSMVersion();
  return sm;
}

[[noreturn]] void ThrowUnsupportedType() {
  throw std::runtime_error("BlockwiseGemmKernel does not support float");
}

[[noreturn]] void ThrowUnsupportedSm(int sm) {
  throw std::runtime_error("BlockwiseGemmKernel requires SM90 or SM120, got SM" + std::to_string(sm));
}

}  // namespace

template <typename T>
void BlockwiseGemmKernel(void* a, float* a_scales, void* b, float* b_scales, void* out, int m, int k, int n,
                         cudaStream_t& stream, void* cutlass_buffer, size_t cutlass_buffer_size) {
  if constexpr (std::is_same<T, float>::value) {
    ThrowUnsupportedType();
  } else {
    const int sm = CachedSmVersion();
    if (sm >= 120) {
      if constexpr (std::is_same<T, half>::value) {
        ksana_llm::DispatchBlockwiseGemmSm120Fp8Half(a, a_scales, b, b_scales, out, cutlass_buffer, cutlass_buffer_size,
                                                     m, k, n, stream);
      } else {
        ksana_llm::DispatchBlockwiseGemmSm120Fp8Bf16(a, a_scales, b, b_scales, out, cutlass_buffer, cutlass_buffer_size,
                                                     m, k, n, stream);
      }
    } else if (sm >= 90) {
      if constexpr (std::is_same<T, half>::value) {
        ksana_llm::DispatchBlockwiseGemmSm90Fp8Half(a, a_scales, b, b_scales, out, cutlass_buffer, cutlass_buffer_size,
                                                    m, k, n, stream);
      } else {
        ksana_llm::DispatchBlockwiseGemmSm90Fp8Bf16(a, a_scales, b, b_scales, out, cutlass_buffer, cutlass_buffer_size,
                                                    m, k, n, stream);
      }
    } else {
      ThrowUnsupportedSm(sm);
    }
  }
}
#define BLOCKWISE_GEMM_KERNEL(T)                                                                                    \
  template void BlockwiseGemmKernel<T>(void* a, float* a_scales, void* b, float* b_scales, void* out, int m, int k, \
                                       int n, cudaStream_t& stream, void* cutlass_buffer, size_t cutlass_buffer_size)
BLOCKWISE_GEMM_KERNEL(float);
BLOCKWISE_GEMM_KERNEL(half);
BLOCKWISE_GEMM_KERNEL(__nv_bfloat16);
#undef BLOCKWISE_GEMM_KERNEL

template <typename T>
size_t GetBlockwiseGemmWorkspaceSize(int m, int k, int n) {
  if constexpr (std::is_same<T, float>::value) {
    ThrowUnsupportedType();
  } else {
    const int sm = CachedSmVersion();
    if (sm >= 120) {
      if constexpr (std::is_same<T, half>::value) {
        return ksana_llm::GetBlockwiseGemmSm120Fp8HalfWorkspace(m, k, n);
      } else {
        return ksana_llm::GetBlockwiseGemmSm120Fp8Bf16Workspace(m, k, n);
      }
    } else if (sm >= 90) {
      if constexpr (std::is_same<T, half>::value) {
        return ksana_llm::GetBlockwiseGemmSm90Fp8HalfWorkspace(m, k, n);
      } else {
        return ksana_llm::GetBlockwiseGemmSm90Fp8Bf16Workspace(m, k, n);
      }
    } else {
      ThrowUnsupportedSm(sm);
    }
  }
  return 0;
}
#define GET_BLOCKWISE_GEMM_KERNEL_WORKSPACE(T) template size_t GetBlockwiseGemmWorkspaceSize<T>(int m, int k, int n)
GET_BLOCKWISE_GEMM_KERNEL_WORKSPACE(float);
GET_BLOCKWISE_GEMM_KERNEL_WORKSPACE(half);
GET_BLOCKWISE_GEMM_KERNEL_WORKSPACE(__nv_bfloat16);
#undef GET_BLOCKWISE_GEMM_KERNEL_WORKSPACE

}  // namespace nvidia
}  // namespace llm_kernels
