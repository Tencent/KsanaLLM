/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */
#pragma once

#include <cuda_runtime.h>

namespace llm_kernels {
namespace nvidia {
namespace qwen4_exp {

// Broadcast multiply by (1 + w[col]) along the row dimension.
//   x    : [rows, cols] contiguous, dtype T (fp16 / bf16)
//   w    : [cols]        contiguous, dtype T
//   out  : [rows, cols]  contiguous, dtype T (may alias x for in-place)
//
// Semantics: out[r, c] = x[r, c] * (1 + w[c])
//
// This is the "(1 + w)" tail of sglang's `GroupedGemmaRMSNorm`
// (python/sglang/srt/layers/hyperconnection.py) when `hc_per_branch_norm=False`
// and `group_size` divides `hidden_size`; KsanaLLM `InvokeRMSNorm` produces
// `x * s_variance` with the plain-`w` multiply, so applying this helper on the
// result recovers the Gemma-style `(1 + w)` scale.
template <typename T>
void mul_by_one_plus_w(const T* x, const T* w, T* out, int rows, int cols, cudaStream_t stream);

}  // namespace qwen4_exp
}  // namespace nvidia
}  // namespace llm_kernels
