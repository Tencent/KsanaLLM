/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * ==============================================================================*/
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace ksana_llm {

void DispatchBlockwiseGemmSm90Fp8Half(void* a, float* a_scales, void* b, float* b_scales, void* out, void* workspace,
                                      size_t workspace_size, int m, int k, int n, cudaStream_t& stream);
void DispatchBlockwiseGemmSm90Fp8Bf16(void* a, float* a_scales, void* b, float* b_scales, void* out, void* workspace,
                                     size_t workspace_size, int m, int k, int n, cudaStream_t& stream);
size_t GetBlockwiseGemmSm90Fp8HalfWorkspace(int m, int k, int n);
size_t GetBlockwiseGemmSm90Fp8Bf16Workspace(int m, int k, int n);

void DispatchBlockwiseGemmSm120Fp8Half(void* a, float* a_scales, void* b, float* b_scales, void* out, void* workspace,
                                       size_t workspace_size, int m, int k, int n, cudaStream_t& stream);
void DispatchBlockwiseGemmSm120Fp8Bf16(void* a, float* a_scales, void* b, float* b_scales, void* out, void* workspace,
                                      size_t workspace_size, int m, int k, int n, cudaStream_t& stream);
size_t GetBlockwiseGemmSm120Fp8HalfWorkspace(int m, int k, int n);
size_t GetBlockwiseGemmSm120Fp8Bf16Workspace(int m, int k, int n);

}  // namespace ksana_llm
