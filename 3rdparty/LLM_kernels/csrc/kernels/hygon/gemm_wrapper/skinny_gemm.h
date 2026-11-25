/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

namespace llm_kernels {
namespace hygon {

// Skinny-GEMM kernel for the small-M decode hot path (M ∈ {1, 2, 4, 8}).
// Computes C[M, N] = A[M, K] x B[K, N] in row-major, identical to the
// hipBLASLt wrapper. Eligible only when:
//   - T is __half or hip_bfloat16
//   - M in {1, 2, 4, 8}
//   - N % 8 == 0 (one 128-bit vec per thread on fp16/bf16)
//   - K >= 2 * N (K-heavy shapes are where the split-K wave kernel beats
//     hipBLASLt; for K-modest shapes hipBLASLt's tile cache wins)
//   - A, B, C 16-byte aligned (KsanaLLM device allocations are aligned)
// Returns true if the kernel was launched; false otherwise (caller falls back
// to the cached hipBLASLt path).
template <typename T>
bool TryInvokeSkinnyGemm(int m, int n, int k, const T* A, const T* B, T* C, hipStream_t stream);

// One-time env probe: KSANA_DCU_DISABLE_SKINNY_GEMM=1 disables the skinny path so
// callers can A/B against hipBLASLt without a rebuild.
bool SkinnyGemmEnabled();

}  // namespace hygon
}  // namespace llm_kernels
