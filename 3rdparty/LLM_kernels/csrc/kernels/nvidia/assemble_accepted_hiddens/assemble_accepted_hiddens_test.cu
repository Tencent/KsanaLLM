/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include <gtest/gtest.h>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

#include "csrc/kernels/nvidia/assemble_accepted_hiddens/assemble_accepted_hiddens.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

template <typename T>
__global__ void InitInputKernel(T* input_ptr, const size_t total_input_tokens_num, const size_t hidden_units) {
  constexpr float scale_factor = 1000000.0f;
  for (size_t glb_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
       glb_thread_idx < (total_input_tokens_num * hidden_units); glb_thread_idx += blockDim.x) {
    input_ptr[glb_thread_idx] = (T)((glb_thread_idx + 1) / scale_factor);
  }
}

void PrepareRefOutput(const void* input_half_host, const std::vector<size_t>& prompt_token_offset_host,
                      const std::vector<size_t>& accepted_tokens_offset_host,
                      const std::vector<int32_t>& accepted_tokens_num_host, const size_t hidden_units,
                      void* ref_output_host) {
  int batch_size = prompt_token_offset_host.size();
  for (int batch_id = 0; batch_id < batch_size; ++batch_id) {
    size_t input_offset = prompt_token_offset_host[batch_id];
    size_t output_offset = accepted_tokens_offset_host[batch_id];
    for (int token_id = 0; token_id < accepted_tokens_num_host[batch_id]; ++token_id) {
      memcpy(ref_output_host + (output_offset + token_id) * hidden_units * sizeof(half),
             input_half_host + (input_offset + token_id) * hidden_units * sizeof(half), sizeof(half) * hidden_units);
    }
  }
}

class LlamaNvidiaAssembleAcceptedHiddensTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override { NvidiaTestSuitBase::SetUp(); }

  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::stream;

 protected:
  const size_t hidden_units = 4096ul;
  const size_t batch_size = 3ul;
  const std::vector<std::vector<int32_t>> input_prompt_token_ids = {{1, 2}, {1024, 3, 0, 2}, {3, 6, 5}};
  const std::vector<int32_t> accepted_tokens_num_host = {1, 2, 2};

  template <typename T>
  void PrepareInputs(BufferMeta& input_meta, size_t total_input_tokens_num) {
    constexpr size_t block_size = 512ul;
    dim3 grid(total_input_tokens_num);
    dim3 block(block_size);

    InitInputKernel<T><<<grid, block>>>((T*)input_meta.data_ptr, total_input_tokens_num, hidden_units);
  }
};

TEST_F(LlamaNvidiaAssembleAcceptedHiddensTestSuit, HalfCommonTest) {
  // input batch size is 3
  // prompt 1 tensor shape [2, 4096]
  //  [[emb1], [emb2]]
  // prompt 2 tensor shape [4, 4096]
  //  [[emb3], [emb4], [emb5], [emb6]]
  // prompt 3 tensor shape [3, 4096]
  //  [[emb7], [emb8], [emb9]]
  size_t total_input_tokens_num = 0;
  size_t total_output_tokens_num = 0;
  for (size_t i = 0; i < batch_size; ++i) {
    total_input_tokens_num += input_prompt_token_ids.at(i).size();
    total_output_tokens_num += accepted_tokens_num_host.at(i);
  }
  BufferMeta input_meta = CreateBuffer<half>(MemoryType::MEMORY_GPU, {total_input_tokens_num, hidden_units});
  BufferMeta output_meta = CreateBuffer<half>(MemoryType::MEMORY_GPU, {total_output_tokens_num, hidden_units});

  BufferMeta prompt_token_offset = CreateBuffer<size_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});
  BufferMeta accepted_tokens_offset = CreateBuffer<size_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});
  BufferMeta accepted_tokens_num = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});

  std::vector<size_t> prompt_token_offset_host(batch_size, 0ul);
  std::vector<size_t> accepted_tokens_offset_host(batch_size, 0ul);
  for (size_t prompt_id = 1; prompt_id < batch_size; ++prompt_id) {
    prompt_token_offset_host[prompt_id] += input_prompt_token_ids.at(prompt_id - 1).size();
    accepted_tokens_offset_host[prompt_id] += accepted_tokens_num_host.at(prompt_id - 1);
  }
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(reinterpret_cast<size_t*>(prompt_token_offset.data_ptr),
                                     prompt_token_offset_host.data(), sizeof(size_t) * prompt_token_offset_host.size(),
                                     cudaMemcpyHostToDevice));
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(reinterpret_cast<size_t*>(accepted_tokens_offset.data_ptr),
                                     accepted_tokens_offset_host.data(),
                                     sizeof(size_t) * accepted_tokens_offset_host.size(), cudaMemcpyHostToDevice));
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(reinterpret_cast<int32_t*>(accepted_tokens_num.data_ptr),
                                     accepted_tokens_num_host.data(),
                                     sizeof(int32_t) * accepted_tokens_num_host.size(), cudaMemcpyHostToDevice));

  PrepareInputs<half>(input_meta, total_input_tokens_num);
  CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());

  AssembleAcceptedHiddens(reinterpret_cast<const half*>(input_meta.data_ptr),
                          reinterpret_cast<const int32_t*>(accepted_tokens_num.data_ptr),
                          reinterpret_cast<const size_t*>(prompt_token_offset.data_ptr),
                          reinterpret_cast<const size_t*>(accepted_tokens_offset.data_ptr), batch_size, hidden_units,
                          reinterpret_cast<half*>(output_meta.data_ptr), stream);
  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

  void* input_half_host;
  void* output_half_host;
  CHECK_NVIDIA_CUDA_ERROR(cudaMallocHost(&input_half_host, sizeof(half) * total_input_tokens_num * hidden_units));
  CHECK_NVIDIA_CUDA_ERROR(cudaMallocHost(&output_half_host, sizeof(half) * total_output_tokens_num * hidden_units));
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(reinterpret_cast<half*>(input_half_host),
                                     reinterpret_cast<half*>(input_meta.data_ptr),
                                     sizeof(half) * total_input_tokens_num * hidden_units, cudaMemcpyDeviceToHost));
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(reinterpret_cast<half*>(output_half_host),
                                     reinterpret_cast<half*>(output_meta.data_ptr),
                                     sizeof(half) * total_output_tokens_num * hidden_units, cudaMemcpyDeviceToHost));
  CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());

  std::vector<half> ref_output_host_vector(total_output_tokens_num * hidden_units);
  void* ref_output_host = ref_output_host_vector.data();
  PrepareRefOutput(input_half_host, prompt_token_offset_host, accepted_tokens_offset_host, accepted_tokens_num_host,
                   hidden_units, ref_output_host);
  for (size_t idx = 0; idx < total_output_tokens_num * hidden_units; ++idx) {
    float output_f_value = (float)(reinterpret_cast<half*>(output_half_host)[idx]);
    float ref_output_f_value = (float)(reinterpret_cast<half*>(ref_output_host)[idx]);
    EXPECT_TRUE((output_f_value - ref_output_f_value) < 1e-4)
        << "Fail in idx: " << idx << " output value: " << output_f_value << ", ref_value: " << ref_output_f_value;
  }
  CHECK_NVIDIA_CUDA_ERROR(cudaFreeHost(input_half_host));
  CHECK_NVIDIA_CUDA_ERROR(cudaFreeHost(output_half_host));
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
