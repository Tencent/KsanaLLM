/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

Status PrepareHipblasLtW8A8GemmPlan(hipblasLtHandle_t handle, int m, int n, int k, int rank);
Status InvokeHipblasLtW8A8Gemm(hipblasLtHandle_t handle, const Tensor& input, const Tensor& weight,
                               const Tensor& input_scale, Tensor& output, void* c_buffer, int rank, hipStream_t stream);
Status InvokeAiterPerTokenW8A8Quantize(const void* input, float* scales, int8_t* output, int rows, int cols,
                                       hipStream_t stream, int rank);
// Bound every admitted token count and sorting block size, not only the tuning bucket at max_tokens.
size_t GetQwenW8A8MoeWorkspaceSize(size_t max_tokens, size_t intermediate = 512, bool fuse_shared = false);
Status InvokeQwenW8A8Moe(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                         Tensor* output, Tensor* workspace, int rank, hipStream_t stream);
Status InvokeQwenW8A8MoeFusedShared(const Tensor* hidden_states, const Tensor* gating_output,
                                    const Tensor* shared_expert_gate, const Tensor* w1, const Tensor* w2,
                                    Tensor* output, Tensor* workspace, int rank, hipStream_t stream);

}  // namespace ksana_llm
