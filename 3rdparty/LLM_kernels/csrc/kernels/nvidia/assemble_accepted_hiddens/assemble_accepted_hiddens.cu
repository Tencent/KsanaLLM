/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include "csrc/kernels/nvidia/assemble_accepted_hiddens/assemble_accepted_hiddens.h"

using namespace llm_kernels::utils;

namespace llm_kernels {
namespace nvidia {

template <typename T>
__global__ void AssembleAcceptedHiddensKernel(const T* input, const int32_t* accepted_tokens_num,
                                              const size_t* prompt_token_offset, const size_t* accepted_tokens_offset,
                                              const int32_t hidden_units_num, T* output) {
  // grid: (min(batch_size, 65536));
  // block: (min(hidden_units, 512));
  const int batch_id = blockIdx.x;
  const T* input_token_hiddens_offset = input + (prompt_token_offset[batch_id] * hidden_units_num);
  T* output_token_hiddens_offset = output + (accepted_tokens_offset[batch_id] * hidden_units_num);

  for (uint32_t token_id = 0; token_id < accepted_tokens_num[batch_id]; ++token_id) {
    for (uint32_t emb_id = threadIdx.x; emb_id < hidden_units_num; emb_id += blockDim.x) {
      size_t copy_id = token_id * hidden_units_num + emb_id;
      output_token_hiddens_offset[copy_id] = input_token_hiddens_offset[copy_id];
    }
  }
}

template <typename T>
void AssembleAcceptedHiddens(const T* input, const int32_t* accepted_tokens_num, const size_t* prompt_token_offset,
                             const size_t* accepted_tokens_offset, const int32_t batch_size,
                             const int32_t hidden_units_num, T* output, cudaStream_t& stream) {
  // each block handle one sample among batch's accepted token hidden units
  dim3 grid(min(static_cast<int32_t>(batch_size), DEFAULT_CUDA_GPU_DEVICE_MAX_BLOCKS_NUM));
  dim3 block(min(hidden_units_num, DEFAULT_CUDA_BLOCK_THREADS_NUM));

  AssembleAcceptedHiddensKernel<T><<<grid, block, 0, stream>>>(input, accepted_tokens_num, prompt_token_offset,
                                                               accepted_tokens_offset, hidden_units_num, output);
}

#define INSTANTIATE_ASSEMBLE_ACCEPTED_HIDDENS(T)                                                                 \
  template void AssembleAcceptedHiddens(const T* input, const int32_t* accepted_tokens_num,                      \
                                        const size_t* prompt_token_offset, const size_t* accepted_tokens_offset, \
                                        const int32_t batch_size, const int32_t hidden_units_num, T* output,     \
                                        cudaStream_t& stream);

INSTANTIATE_ASSEMBLE_ACCEPTED_HIDDENS(float);
INSTANTIATE_ASSEMBLE_ACCEPTED_HIDDENS(half);
#ifdef ENABLE_BF16
INSTANTIATE_ASSEMBLE_ACCEPTED_HIDDENS(__nv_bfloat16);
#endif

#undef INSTANTIATE_ASSEMBLE_ACCEPTED_HIDDENS

}  // namespace nvidia
}  // namespace llm_kernels
