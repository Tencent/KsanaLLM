/*
 * Copyright 2025 Tencent Inc.  All rights reserved.
 * Copyright 2025 vLLM Team
 * Copyright (c) 2019-2023, NVIDIA CORPORATION.  All rights reserved.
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
 *
 * Adapted from
 * [vLLM Project] https://github.com/vllm-project/vllm/blob/09e56f92620908d3cf1c3020336460f0db8beead/csrc/moe/moe_ops.h
 */

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace llm_kernels {
namespace nvidia {

template <typename T>
void InvokeMoeAlignBlockSizeGlobalMem(T* topk_ids, int32_t* sorted_token_ids, int32_t* experts_ids,
                                      int32_t* total_tokens_post_pad, const int32_t num_thread,
                                      const int32_t num_experts, const int32_t block_size, const size_t numel,
                                      int32_t* tokens_cnts, int32_t* cumsum, const cudaStream_t& stream);

template <typename T, typename TOKEN_CNTS_T>
void InvokeMoeAlignBlockSize(T* topk_ids, int32_t* sorted_token_ids, int32_t* experts_ids,
                             int32_t* total_tokens_post_pad, const int32_t num_thread, const int32_t shared_mem,
                             const int32_t num_experts, const int32_t block_size, const size_t numel,
                             const cudaStream_t& stream);

template <typename T>
void InvokeSglMoeAlignBlockSize(T* topk_ids, int32_t* sorted_token_ids, int32_t* expert_ids,
                                int32_t* total_tokens_post_pad, int32_t num_experts, int32_t block_size, size_t numel,
                                int32_t* cumsum, const cudaStream_t& stream);

template <typename T>
void InvokeDynamicPerTokenScaledFP8Quant(const T* input, const float* scale, const void* scale_ub, void* output,
                                         const int hidden_size, const int num_tokens, const cudaStream_t& stream);

template <typename T>
void InvokeDynamicScaledFP8Quant(const T* input, float* scale, void* output, const int num_tokens, const int num_elems,
                                 const cudaStream_t& stream);

template <typename T>
void InvokeDynamicScaledFP8Quant(const T* input, float* scale, void* output, const int num_tokens, const int num_elems,
                                 const cudaStream_t& stream);

template <typename T>
void InvokeMoeSum(void* input,   // [num_tokens, topk, hidden_size]
                  void* output,  // [num_tokens, hidden_size]
                  int num_tokens, int hidden_size, int topk, const cudaStream_t& stream);

template <typename T>
void InvokeSiluAndMul(const T* input, T* output, size_t elements_num, size_t inter_size, const cudaStream_t& stream);

template <typename T>
void InvokeWeightDequant(const uint8_t* x, const float* s, T* output, int M, int N, int block_size,
                         const cudaStream_t& stream);

}  // namespace nvidia
}  // namespace llm_kernels
