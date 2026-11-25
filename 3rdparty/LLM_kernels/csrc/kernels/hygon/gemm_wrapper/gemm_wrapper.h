/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <cstddef>

namespace llm_kernels {
namespace hygon {

enum class DenseGemmBackend {
  kHipBlasLt,
  // hipBLAS is the portable front-end; on the DCU/AMD platform this dispatches
  // to rocBLAS and therefore honors ROCBLAS_TENSILE_LIBPATH.
  kRocBlas,
};

// Process-lifetime backend selection. The default is rocBLAS.
//   KSANA_DCU_GEMM_BACKEND=hipblaslt|rocblas
DenseGemmBackend GetDenseGemmBackend();
const char* DenseGemmBackendName(DenseGemmBackend backend);

// hipBLASLt GEMM wrapper with a process-wide algorithm cache and optional
// first-use autotuning. No FP8 yet. Supports float / __half / hip_bfloat16
// with compute type 32F.
//
// The cache keys on (handle, m, n, k, dtype, workspace_size). On a cache hit the
// MatmulDesc + MatrixLayouts + selected algo are reused, skipping the per-call
// hipblasLtMatmulAlgoGetHeuristic. Cache entries live for the process lifetime.
// Set KSANA_DCU_DISABLE_BLASLT_CACHE=1 to fall back to the per-call create/destroy
// path for A/B comparison.
//
// Runtime selection controls:
//   KSANA_DCU_ENABLE_BLASLT_AUTOTUNE=1  benchmark candidates on the first use
//   KSANA_DCU_GEMM_TUNE_CANDIDATES     candidates requested from hipBLASLt (16, range 1-64)
//   KSANA_DCU_GEMM_TUNE_WARMUP         untimed launches per candidate (1, range 0-20)
//   KSANA_DCU_GEMM_TUNE_ITERS          timed launches per candidate (3, range 1-100)
//   KSANA_DCU_GEMM_WORKSPACE_MB        reusable workspace in MiB (256, range 0-1024)
// Successful autotuning logs the selected candidate and latency.
//
// Autotuning is deliberately skipped during HIP stream capture because event
// timing and synchronization are not capture-safe. For Graph execution, use at
// least one eager graph warmup step so the tuned entry exists before capture.
//
// For fp16/bf16 with M ∈ {1, 2, 4, 8}, N%8==0 and K >= 2*N, the wrapper routes to an
// in-house skinny-GEMM kernel (see skinny_gemm.h) before hipBLASLt — the
// heuristic-selected algos are not optimized for the GEMV-shaped decode hot
// path. Set env KSANA_DCU_DISABLE_SKINNY_GEMM=1 to force hipBLASLt instead.
//
// Performs: C (m x n) = A (m x k) * B (k x n)
//   - A row-major [m, k]
//   - B row-major [k, n]
//   - C row-major [m, n]
// hipBLASLt is column-major underneath, so we compute C^T = B^T * A^T which equals the above.
template <typename T>
hipblasStatus_t InvokeHipBlasLtGemm(hipblasLtHandle_t handle, int m, int n, int k, const void* A, const void* B,
                                    void* C, hipStream_t stream, void* workspace, size_t workspace_size);

// rocBLAS Dense GEMM path, called through the hipBLAS front-end supplied by
// DTK. It performs the same row-major operation and uses FP32 accumulation for
// float/fp16/bf16. No caller-provided workspace is required.
template <typename T>
hipblasStatus_t InvokeRocBlasGemm(hipblasHandle_t handle, int m, int n, int k, const void* A, const void* B, void* C,
                                  hipStream_t stream);

// Configured reusable workspace size for the regular MatMulLayer. Kept here so
// the layer and standalone benchmark use the same bounded environment parsing.
size_t GetHipBlasLtGemmWorkspaceSize();

}  // namespace hygon
}  // namespace llm_kernels
