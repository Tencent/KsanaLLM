/*
 * Adapted from
 * https://github.com/sgl-project/sglang/blob/36497_qwen3.8_next_flash/python/sglang/kernels/jit/csrc/elementwise/hc_combine.cuh
 *
 * Copyright 2023-2026 SGLang Team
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

namespace llm_kernels {
namespace nvidia {
namespace qwen4_exp {

/**
 * \brief Fused HyperConnection (Gated Residual) combine — port of sglang
 *        `HcCombineKernel::run` (single-CTA-per-row variant).
 *
 * Math (fp32 gate accumulation, fp16/bf16 storage):
 *   a[m, c] = 2 * sigmoid(dot(N[m, :], W[c, :]) / kHcCount)
 *   output[m, c*H + i] = residual[m, c*H + i] + a[m, c] * block_output[m, i]
 *
 * Shapes:
 *   block_output    : [M, H]           dtype=T
 *   residual        : [M, HC * H]      dtype=T
 *   normed_residual : [M, HC * H]      dtype=T
 *   inject_weight   : [HC, HC * H]     dtype=T
 *   output          : [M, HC * H]      dtype=T
 *
 * Constraints (checked in wrapper):
 *   sizeof(T)==2 (fp16 / bf16)
 *   hidden_size % 8 == 0
 *   (hc_count * hidden_size) % 2048 == 0
 *   hc_count > 0
 *
 * Launch: grid = M (one CTA per token row); block = 256 threads.
 */
template <typename T>
void hc_combine(const T* block_output,      //
                const T* residual,          //
                const T* normed_residual,   //
                const T* inject_weight,     //
                T* output,                  //
                int num_tokens,             //
                int hc_count,               //
                int hidden_size,            //
                cudaStream_t stream);

}  // namespace qwen4_exp
}  // namespace nvidia
}  // namespace llm_kernels
