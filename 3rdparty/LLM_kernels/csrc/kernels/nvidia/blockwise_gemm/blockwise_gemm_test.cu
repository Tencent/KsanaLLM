/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "blockwise_gemm.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

// #include "ksana_llm/kernels/nvidia/triton_wrapper.h"
#include <cuda_fp8.h>

namespace llm_kernels {
namespace nvidia {
namespace test {

class BlockwiseGemmTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override { NvidiaTestSuitBase::SetUp(); }

  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::stream;
};

__global__ void convert_to_fp8_kernel(const half* input, __nv_fp8_e4m3* output, size_t num_elements) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = __nv_fp8_e4m3(input[idx]);
  }
}

void convert_to_fp8(const half* input, __nv_fp8_e4m3* output, size_t num_elements) {
  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;
  convert_to_fp8_kernel<<<num_blocks, threads_per_block>>>(input, output, num_elements);
}

template <typename T>
void print_cast(std::vector<char>& data) {
  T* data_ptr = reinterpret_cast<T*>(data.data());
  for (int i = 0; i < 32; i++) {
    std::cout << "idx " << i << " = " << std::fixed << std::setprecision(6) << static_cast<float>(data_ptr[i])
              << std::endl;
  }
}

template <typename T>
std::vector<char> read_tensor_data(const std::string& data_file, size_t num_elements) {
  std::ifstream file(data_file, std::ios::binary);
  std::vector<char> data(num_elements * sizeof(T));
  file.read(data.data(), num_elements * sizeof(T));
  std::cout << "=====================" << data_file << "=================" << std::endl;
  print_cast<T>(data);
  return data;
}

void* copy_to_gpu(const std::vector<char>& data) {
  void* d_data;
  cudaMalloc(&d_data, data.size());
  cudaMemcpy(d_data, data.data(), data.size(), cudaMemcpyHostToDevice);
  return d_data;
}

void* to_fp8(const std::vector<char>& data) {
  void* d_data;
  cudaMalloc(&d_data, data.size() / 2);
  void* tmp_data = copy_to_gpu(data);
  convert_to_fp8(reinterpret_cast<const half*>(tmp_data), static_cast<__nv_fp8_e4m3*>(d_data), data.size() / 2);
  cudaFree(tmp_data);
  return d_data;
}

TEST_F(BlockwiseGemmTestSuit, BlockwiseKernelTest) {
  std::vector<char> a = read_tensor_data<half>("/local_data/zezhao/work/data/A.bin", 2048 * 18432);
  std::vector<char> a_scale = read_tensor_data<float>("/local_data/zezhao/work/data/ScaleA.bin", 2048 * 144);
  std::vector<char> b = read_tensor_data<half>("/local_data/zezhao/work/data/B.bin", 18432 * 7168);
  std::vector<char> b_scale = read_tensor_data<float>("/local_data/zezhao/work/data/ScaleB.bin", 144 * 56);
  std::vector<char> c = read_tensor_data<half>("/local_data/zezhao/work/data/C.bin", 2048 * 7168);
  std::vector<char> out(2048 * 7168 * 2);

  void* d_a = to_fp8(a);
  void* d_a_scale = copy_to_gpu(a_scale);
  void* d_b = to_fp8(b);
  void* d_b_scale = copy_to_gpu(b_scale);
  void* d_out = copy_to_gpu(out);

  cudaStream_t stream;
  cudaStreamCreate(&stream);
  BlockwiseGemmKernel<half>(static_cast<void*>(d_a), static_cast<float*>(d_a_scale),
                            static_cast<void*>(d_b), static_cast<float*>(d_b_scale), static_cast<void*>(d_out),
                            2048, 18432, 7168, stream);
  cudaStreamSynchronize(stream);
  // 从 GPU 拷贝结果到 CPU
  cudaMemcpy(out.data(), d_out, out.size(), cudaMemcpyDeviceToHost);

  std::cout << "====================" << std::endl;
  print_cast<half>(out);

  // 释放 GPU 内存
  cudaFree(d_a);
  cudaFree(d_a_scale);
  cudaFree(d_b);
  cudaFree(d_b_scale);
  cudaFree(d_out);
  cudaStreamSynchronize(stream);
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
