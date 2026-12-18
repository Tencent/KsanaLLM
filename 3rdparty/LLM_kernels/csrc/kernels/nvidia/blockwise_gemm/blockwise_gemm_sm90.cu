/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * ==============================================================================*/
#include "csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm.cuh"
#include "csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm_dispatch.h"

namespace ksana_llm {

void DispatchBlockwiseGemmSm90Fp8Half(void* a, float* a_scales, void* b, float* b_scales, void* out, void* workspace,
                                      size_t workspace_size, int m, int k, int n, cudaStream_t& stream) {
  DispatchCutlassGemmBlockwiseSm90Fp8<cutlass::half_t>(a, a_scales, b, b_scales, out, workspace, workspace_size, m, k, n,
                                                       stream);
}

void DispatchBlockwiseGemmSm90Fp8Bf16(void* a, float* a_scales, void* b, float* b_scales, void* out, void* workspace,
                                     size_t workspace_size, int m, int k, int n, cudaStream_t& stream) {
  DispatchCutlassGemmBlockwiseSm90Fp8<cutlass::bfloat16_t>(a, a_scales, b, b_scales, out, workspace, workspace_size, m,
                                                           k, n, stream);
}

size_t GetBlockwiseGemmSm90Fp8HalfWorkspace(int m, int k, int n) {
  return GetCutlassGemmBlockwiseSm90Fp8Workspace<cutlass::half_t>(m, k, n);
}

size_t GetBlockwiseGemmSm90Fp8Bf16Workspace(int m, int k, int n) {
  return GetCutlassGemmBlockwiseSm90Fp8Workspace<cutlass::bfloat16_t>(m, k, n);
}

}  // namespace ksana_llm
