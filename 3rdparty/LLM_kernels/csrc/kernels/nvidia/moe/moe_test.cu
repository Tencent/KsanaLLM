/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include <random>
#include <sstream>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "moe.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

namespace llm_kernels {
namespace nvidia {
namespace test {
class LlamaNvidiaMoeTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override { NvidiaTestSuitBase::SetUp(); }

  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::stream;
};

TEST_F(LlamaNvidiaMoeTestSuit, SumOutDim1KernelTest) {
  const int num_tokens = 32 * 1024;
  const int topk = 8;
  const int hidden_size = 4096;

  size_t total_elements = static_cast<size_t>(num_tokens) * topk * hidden_size;
  size_t output_elements = static_cast<size_t>(num_tokens) * hidden_size;
  std::vector<float> input(total_elements);
  std::vector<float> expected_output(output_elements);
  std::vector<float> output(output_elements);
  for (size_t i = 0; i < total_elements; ++i) {
    input[i] = i;
    size_t num_token_i = i / topk / hidden_size;
    size_t hidden_size_i = i % hidden_size;
    expected_output[num_token_i * hidden_size + hidden_size_i] += i;
  }

  void* d_input;
  void* d_output;
  cudaMalloc(&d_input, total_elements * sizeof(float));
  cudaMalloc(&d_output, output_elements * sizeof(float));
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_input, reinterpret_cast<void*>(input.data()), total_elements * sizeof(float),
                                     cudaMemcpyHostToDevice));

  for (int i = 0; i < 10; ++i) InvokeMoeSum<float>(d_input, d_output, num_tokens, hidden_size, 8, stream);

  cudaEvent_t start, stop;
  CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
  CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));

  /*
  for (int k = 1; k <= 80; k++) {
    if (k > 16 && k % 8 != 0) continue;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start, stream));

    for (int i = 0; i < 1000; ++i) {
      InvokeMoeSum<float>(d_input, d_output, num_tokens, hidden_size, k, stream);
    }

    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop, stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
    float milliseconds = 0;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "Kernel execution 1 times(TopK = " << k << "): " << (milliseconds / 1000) << " ms" << std::endl;
  }
  */

  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(output.data(), d_output, output_elements * sizeof(float), cudaMemcpyDeviceToHost));

  for (size_t i = 0; i < output_elements; ++i) {
    EXPECT_NEAR(output[i], expected_output[i], 1e-5);
  }

  cudaFree(d_input);
  cudaFree(d_output);
  CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
  CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(stop));
}

TEST_F(LlamaNvidiaMoeTestSuit, SiluKernelTest) {
  size_t inter_size = 1024;
  size_t num_elements = 512 * 512 * inter_size * 2;

  std::vector<float> input(num_elements);
  std::vector<float> output(num_elements / 2);
  for (size_t i = 0; i < num_elements; ++i) {
    input[i] = i;
  }

  void* d_input;
  void* d_output;
  cudaMalloc(&d_input, num_elements * sizeof(float));
  cudaMalloc(&d_output, num_elements / 2 * sizeof(float));
  CHECK_NVIDIA_CUDA_ERROR(
      cudaMemcpy(d_input, reinterpret_cast<void*>(input.data()), num_elements * sizeof(float), cudaMemcpyHostToDevice));

  for (int i = 0; i < 10; ++i) {
    InvokeSiluAndMul<float>(reinterpret_cast<const float*>(d_input), reinterpret_cast<float*>(d_output), num_elements,
                            inter_size, stream);
  }

  cudaEvent_t start, stop;
  CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
  CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));

  CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start, stream));

  for (int i = 0; i < 1000; ++i) {
    InvokeSiluAndMul<float>(reinterpret_cast<const float*>(d_input), reinterpret_cast<float*>(d_output), num_elements,
                            inter_size, stream);
  }

  CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop, stream));
  CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
  float milliseconds = 0;
  CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&milliseconds, start, stop));
  std::cout << "Kernel execution 1 times " << (milliseconds / 1000) << " ms" << std::endl;

  cudaFree(d_input);
  cudaFree(d_output);
  CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
  CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(stop));
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
