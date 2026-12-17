/*
 * Adapted from
 * https://github.com/sgl-project/sglang/blob/d62a635/python/sglang/kernels/jit/csrc/gemm/tiny_gemm/simt.cuh
 * https://github.com/sgl-project/sglang/blob/d62a635/python/sglang/kernels/jit/csrc/gemm/tiny_gemm/mma.cuh
 *
 * Copyright 2023-2024 SGLang Team
 * Copyright (c) 2026, Tencent Inc.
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
 */

#pragma once

#include <cuda_runtime.h>

namespace llm_kernels::nvidia {

// Measured H20 thresholds for the supported BF16 projections.
inline int GetTinyBf16GemmMaxM(int n, int k) {
  if (k == 5120) {
    if (n == 384) return 64;  // Backbone router; a second wave loses above 64.
    if (n == 128) return 96;  // Draft router.
    if (n == 32) return 448;  // FP32 indexer weights; MMA schedule changes above 448.
  }
  return n == 128 && k == 512 ? 128 : 0;  // Indexer K; gains shrink above 128.
}

// Initialize occupancy caches before CUDA Graph capture. No device allocation.
cudaError_t InitTinyBf16Gemm(int n, int k);

// X[M,K] BF16, W[N,K] BF16, row-major output BF16 or FP32. No workspace.
// Unsupported shapes/alignment return cudaErrorNotSupported before launch.
cudaError_t InvokeTinyBf16Gemm(cudaStream_t stream, int m, int n, int k, const void* x, const void* weight,
                               void* output, bool fp32_output);

}  // namespace llm_kernels::nvidia
