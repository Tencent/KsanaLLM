/*
 * Copyright 2025 Tencent Inc.  All rights reserved.
 */

#pragma once

#include "csrc/utils/nvidia/cuda_bf16_wrapper.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdlib.h>

#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels {
namespace nvidia {

////// for example :
// input prompt_token_ids={{1,2},{3,4,5,6},{7,8,9}}
// input tensor shape =[2+4+3, 4096]
// input accepted_tokens_num={1,2,2}
// prompt 1 tensor shape [2, 4096]:
//  [[emb1],
//   [emb2]]
// prompt 2 tensor shape [4, 4096]:
//  [[emb3],
//   [emb4],
//   [emb5],
//   [emb6]]
// prompt 3 tensor shape [3, 4096]:
//  [[emb7],
//   [emb8],
//   [emb9]]
// of [embX] is values like [0.1, 0.2, ..., 409.6]
////// then the input params are:
// batch size is 3
// prompt_token_offset is {0, 2, 6}
// accepted_tokens_offset is {0, 1, 3}
////// then the output tensor shape [1+2+2, 4096], and values should be:
// prompt 1 tensor shape [1, 4096]:
//  [[emb1]]
// prompt 2 tensor shape [2, 4096]:
//  [[emb3],
//   [emb4]]
// prompt 3 tensor shape [2, 4096]:
//  [[emb7],
//   [emb8]]
template <typename T>
void AssembleAcceptedHiddens(const T* input, const int32_t* accepted_tokens_num, const size_t* prompt_token_offset,
                             const size_t* accepted_tokens_offset, const int32_t batch_size,
                             const int32_t hidden_units_num, T* output, cudaStream_t& stream);

}  // namespace nvidia
}  // namespace llm_kernels
