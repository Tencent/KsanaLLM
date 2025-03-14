/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#pragma once

#include "csrc/utils/nvidia/cuda_bf16_wrapper.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdlib.h>

#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels {
namespace nvidia {

/**
 * @brief Extracts the hidden states of the last token for each sample in a batch
 *
 * This function efficiently extracts the hidden states of the last token for each sample in a batch
 * from the input tensor containing all token hidden states. It uses shared memory and vectorized
 * memory operations to optimize performance. The function selects the appropriate kernel based on
 * the size of hidden_units_num to maximize efficiency.
 *
 * @tparam T Data type (float, half, or __nv_bfloat16)
 * @param[in] input Pointer to the input tensor containing all token hidden states
 *                  Shape: [total_tokens, hidden_units_num]
 * @param[in] logits_idx Array of indices pointing to the last token of each sample in the batch
 *                       Shape: [batch_size]
 * @param[in] batch_size Number of samples in the batch
 * @param[in] hidden_units_num Dimension of the hidden state vectors
 * @param[out] output Pointer to the output tensor where the extracted hidden states will be stored
 *                    Shape: [batch_size, hidden_units_num]
 * @param[in] stream CUDA stream to execute the kernel on
 */
template <typename T>
void AssembleLastToken(const T* input, const size_t* logits_idx, const int32_t batch_size,
                       const int32_t hidden_units_num, T* output, cudaStream_t& stream);

}  // namespace nvidia
}  // namespace llm_kernels
