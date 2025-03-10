/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include "test.h"

#include "cuda_fp16.h"
#include "cuda_fp8.h"
#include "cuda_runtime.h"

#include "ksana_llm/kernels/nvidia/triton_wrapper.h"
#include "ksana_llm/utils/device_types.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/nvidia/cuda_utils.h"
#include "ksana_llm/utils/singleton.h"
#include "ksana_llm/utils/tensor.h"

#include "csrc/kernels/nvidia/moe/moe.h"


namespace fs = std::filesystem;

namespace ksana_llm {

class TritonWrapperTest : public testing::Test {
 public:
  void SetUp() override {
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  void TearDown() override {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaDeviceSynchronize());
  }

 protected:
  int32_t device{-1};
  cudaStream_t stream;
};

void print_cast_fp8(std::vector<char>& data) {
  __nv_fp8_e4m3* data_ptr = reinterpret_cast<__nv_fp8_e4m3*>(data.data());
  for (int i = 0; i < std::min(128, static_cast<int>(data.size())); i++) {
    std::cout << "idx " << i << " = " << std::fixed << std::setprecision(6)
              << static_cast<float>(__half2float(static_cast<__half>(data_ptr[i]))) << std::endl;
  }
}

template <typename T>
void print_cast(std::vector<char>& data) {
  T* data_ptr = reinterpret_cast<T*>(data.data());
  for (int i = 0; i < std::min(128, static_cast<int>(data.size() / sizeof(T))); i++) {
    std::cout << "idx " << i << " = " << std::fixed << std::setprecision(6) << static_cast<float>(data_ptr[i])
              << std::endl;
  }
}
/*
TEST_F(TritonWrapperTest, CompileTritonCodeAndRun) {
  int cuda_ver;
  CUDA_CHECK(cudaRuntimeGetVersion(&cuda_ver));
  if (cuda_ver <= 11080) {
    std::string err_msg = "Triton is note stable in CUDA Version: " + std::to_string(cuda_ver);
    GTEST_SKIP_(err_msg.c_str());
  }

  int status_code = std::system("python /tmp/triton_wrapper_test.py");
  if (status_code != 0) {
    GTEST_SKIP_("Compile triton code and run test is skipped.");
  }
  uint32_t size = 98432;
  uint32_t block_size = 1024;
  TritonKernel kernel;
  kernel.shm_size = 0;
  kernel.grid_x = (size + block_size - 1) / block_size;
  kernel.grid_y = 1;
  kernel.num_warps = 4;
  kernel.kernel_name = "add_kernel";
  dim3 grid(kernel.grid_x, 1, 1);
  dim3 block(kernel.num_warps * 32, 1, 1);
  float* x_ptr;
  float* y_ptr;
  float* output_ptr;
  std::vector<float> x_vec(size, 0.f);
  std::vector<float> y_vec(size, 0.f);
  std::vector<float> out_vec(size, 0.f);
  CUDA_CHECK(cudaMalloc(&x_ptr, size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&y_ptr, size * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(x_ptr, x_vec.data(), size * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(y_ptr, y_vec.data(), size * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&output_ptr, size * sizeof(float)));
  void* args[4] = {&x_ptr, &y_ptr, &output_ptr, &size};
  if (Singleton<TritonWrapper>::GetInstance()->LoadTritonKernelFromFile("./triton_wrapper_test_kernel.cubin", kernel) !=
      CUDA_SUCCESS) {
    GTEST_SKIP_("Compile triton code and run test is skipped for compile toolchain incompatible.");
  }
  ASSERT_TRUE(Singleton<TritonWrapper>::GetInstance()->InvokeTritonKernel(kernel, grid, block, args, stream, nullptr) ==
              CUDA_SUCCESS);
  CUDA_CHECK(cudaMemcpy(out_vec.data(), output_ptr, size * sizeof(float), cudaMemcpyDeviceToHost));
  for (size_t idx = 0; idx < size; ++idx) {
    EXPECT_EQ(out_vec[idx], x_vec[idx] + y_vec[idx]);
  }
  CUDA_CHECK(cudaFree(x_ptr));
  CUDA_CHECK(cudaFree(y_ptr));
  CUDA_CHECK(cudaFree(output_ptr));
}

TEST_F(TritonWrapperTest, GenerateScaleTest) {
  int m = 66;
  int n = 256;
  size_t num_elements = 66 * 256;
  std::vector<char> data(num_elements * sizeof(half));
  std::vector<char> data2(num_elements * sizeof(char));
  std::vector<char> scales(num_elements / 128 * sizeof(float));

  // 读取输入 + 分配空间
  std::ifstream file("/data1/zezhao/work/data/FP16.bin", std::ios::binary);
  file.read(data.data(), num_elements * sizeof(half));
  print_cast<half>(data);

  void* d_data;
  CUDA_CHECK(cudaMalloc(&d_data, data.size()));
  CUDA_CHECK(cudaMemcpy(d_data, data.data(), data.size(), cudaMemcpyHostToDevice));

  void* d_q;
  CUDA_CHECK(cudaMalloc(&d_q, num_elements * sizeof(char)));

  void* d_s;
  CUDA_CHECK(cudaMalloc(&d_s, num_elements / 128 * sizeof(float)));

  // 调用函数
  Singleton<TritonWrapper>::GetInstance()->InvokeGenerateScale(d_data, d_q, d_s, m, n, false, stream);

  // 拷出结果
  // to_fp32(d_q, data2);
  CUDA_CHECK(cudaMemcpy(data2.data(), d_q, num_elements * sizeof(char), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(scales.data(), d_s, num_elements / 128 * sizeof(float), cudaMemcpyDeviceToHost));

  print_cast_fp8(data2);
  std::cout << "===========================================" << std::endl;
  print_cast<float>(scales);

  CUDA_CHECK(cudaFree(d_data));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_s));
}

TEST_F(TritonWrapperTest, MoeAlignBlockSizeStage1Test) {
  size_t num_elements = 256 * 8;
  std::vector<char> data(num_elements * sizeof(int));
  void* d_data;
  CUDA_CHECK(cudaMalloc(&d_data, data.size()));

  int num_experts = 256;
  std::vector<int> token_cnts(num_experts * (num_experts + 1));
  void* d_token_cnts;
  CUDA_CHECK(cudaMalloc(&d_token_cnts, token_cnts.size() * sizeof(int)));

  int tokens_per_thread = (num_elements + num_experts - 1) / num_experts;

  Singleton<TritonWrapper>::GetInstance()->InvokeMoeAlignBlockSizeStage1(d_data, reinterpret_cast<int*>(d_token_cnts),
                                                                         num_experts, num_elements, tokens_per_thread);
  CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(token_cnts.data()), d_token_cnts, token_cnts.size() * sizeof(int),
                        cudaMemcpyDeviceToHost));
  for (int i = 0; i < token_cnts.size(); i++) {
    if (i > 0 && i % 256 == 0 && token_cnts[i] != 8) std::cout << i << std::endl;
    EXPECT_EQ(token_cnts[i], (i > 0 && i % 256 == 0) ? 8 : 0);
  }
}

TEST_F(TritonWrapperTest, MoeAlignBlockSizeStage2Test) {
  size_t num_elements = 256 * 257;
  std::vector<int> data(num_elements);
  for (int i = 1; i < 257; i++) {
    for (int j = 0; j < 256; j++) {
      data[i * 256 + j] = i * 256 + j;
    }
  }
  void* d_data;
  CUDA_CHECK(cudaMalloc(&d_data, data.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_data, data.data(), data.size() * sizeof(int), cudaMemcpyHostToDevice));

  int num_experts = 256;
  Singleton<TritonWrapper>::GetInstance()->InvokeMoeAlignBlockSizeStage2(reinterpret_cast<int*>(d_data), num_experts);

  CUDA_CHECK(cudaMemcpy(data.data(), d_data, num_elements * sizeof(int), cudaMemcpyDeviceToHost));

  for (int i = 1; i < 257; ++i) {
    for (int j = 0; j < 256; ++j) {
      EXPECT_EQ(data[i * 256 + j], (256 + j + 256 * i + j) * (i) / 2);
    }
  }
}

#if 0
TEST_F(TritonWrapperTest, WeightDequantTest) {
  int m = 18432;
  int n = 7168;
  size_t num_elements = 18432 * 7168;
  std::vector<char> data(num_elements * sizeof(char));
  std::vector<char> scale(num_elements * sizeof(float));
  std::vector<char> output(num_elements * sizeof(half));

  void* d_data;
  std::ifstream file("/data1/zezhao/work/data/B.pt", std::ios::binary);
  file.read(data.data(), num_elements * sizeof(char));
  file.close();
  CUDA_CHECK(cudaMalloc(&d_data, data.size()));
  CUDA_CHECK(cudaMemcpy(d_data, data.data(), data.size(), cudaMemcpyHostToDevice));

  void* d_s;
  std::ifstream file2("/data1/zezhao/work/data/ScaleB.bin", std::ios::binary);
  file2.read(scale.data(), num_elements * sizeof(float) / 128 / 128);
  file2.close();
  CUDA_CHECK(cudaMalloc(&d_s, scale.size()));
  CUDA_CHECK(cudaMemcpy(d_s, scale.data(), scale.size(), cudaMemcpyHostToDevice));

  void* d_output;
  CUDA_CHECK(cudaMalloc(&d_output, output.size()));

  print_cast_fp8(data);
  print_cast<float>(scale);

  llm_kernels::nvidia::InvokeWeightDequant<half>(reinterpret_cast<const uint8_t*>(d_data),
                                                 reinterpret_cast<const float*>(d_s), reinterpret_cast<half*>(d_output),
                                                 m, n, 128);

  // 拷出结果
  CUDA_CHECK(cudaMemcpy(output.data(), d_output, num_elements * sizeof(half), cudaMemcpyDeviceToHost));
  print_cast<half>(output);
}

#endif

TEST_F(TritonWrapperTest, MoeAlignBlockSizeStage3Test) {
  size_t num_experts = 256;
  size_t num_elements = 256 * 257;
  std::vector<int> data(num_elements);
  for (int i = 1; i < 257; i++) {
    for (int j = 0; j < 256; j++) {
      data[i * 256 + j] = i * 256 + j;
    }
  }

  void* d_data;
  CUDA_CHECK(cudaMalloc(&d_data, 1 * sizeof(int)));

  void* d_data1;
  CUDA_CHECK(cudaMalloc(&d_data1, data.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_data1, data.data(), data.size() * sizeof(int), cudaMemcpyHostToDevice));

  void* d_data2;
  CUDA_CHECK(cudaMalloc(&d_data2, 257 * sizeof(int)));
  CUDA_CHECK(cudaMemset(d_data2, 0, 257));

  Singleton<TritonWrapper>::GetInstance()->InvokeMoeAlignBlockSizeStage3(
      reinterpret_cast<int*>(d_data), reinterpret_cast<int*>(d_data1), reinterpret_cast<int*>(d_data2), num_experts,
      64);

  std::vector<int> out(257);
  CUDA_CHECK(cudaMemcpy(out.data(), d_data2, 257 * sizeof(int), cudaMemcpyDeviceToHost));

  int last_cumsum = 0;
  for (int i = 1; i < 257; ++i) {
    int token_cnt = data[256 * 256 + i - 1];
    last_cumsum = last_cumsum + (token_cnt + 63) / 64 * 64;
    EXPECT_EQ(out[i], last_cumsum);
  }
}

TEST_F(TritonWrapperTest, MoeAlignBlockSizeStage4Test) {
  // When nu_experts > 1, should init input to avoid  WW races.
  size_t num_experts = 1;
  size_t block_size = 64;
  size_t m = 2048;
  size_t n = 8;
  size_t num_elements = m * n;
  size_t max_num_tokens_padded = num_elements + num_experts * (block_size - 1);
  size_t max_num_m_blocks = (max_num_tokens_padded + block_size - 1) / block_size;
  size_t tokens_per_thread = (num_elements + num_experts - 1) / num_experts;

  std::vector<int> data(num_elements);
  for (int i = 1; i < num_elements; i++) {
    data[i] = i % 100;
  }

  // topk_ids
  void* d_data;
  CUDA_CHECK(cudaMalloc(&d_data, data.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_data, data.data(), data.size() * sizeof(int), cudaMemcpyHostToDevice));

  // sorted_token_ids
  std::vector<int> data1(max_num_tokens_padded);
  for (int i = 0; i < max_num_tokens_padded; i++) data1[i] = i % 100;

  void* d_data1;
  CUDA_CHECK(cudaMalloc(&d_data1, max_num_tokens_padded * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_data1, data1.data(), data1.size() * sizeof(int), cudaMemcpyHostToDevice));

  // expert_ids
  std::vector<int> data2(max_num_m_blocks);
  for (int i = 0; i < max_num_m_blocks; i++) data2[i] = i % 100;
  void* d_data2;
  CUDA_CHECK(cudaMalloc(&d_data2, max_num_m_blocks * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_data2, data2.data(), data2.size() * sizeof(int), cudaMemcpyHostToDevice));

  // tokens_cnts
  std::vector<int> data3(256 * 257);
  for (int i = 0; i < 257 * 256; i++) data3[i] = i % 100;
  void* d_data3;
  CUDA_CHECK(cudaMalloc(&d_data3, 256 * 257 * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_data3, data3.data(), data3.size() * sizeof(int), cudaMemcpyHostToDevice));

  // cumsum
  std::vector<int> data4(257);
  for (int i = 0; i < 257; i++) data4[i] = i;
  void* d_data4;
  CUDA_CHECK(cudaMalloc(&d_data4, 257 * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_data4, data4.data(), data4.size() * sizeof(int), cudaMemcpyHostToDevice));

  Singleton<TritonWrapper>::GetInstance()->InvokeMoeAlignBlockSizeStage4(
      d_data, reinterpret_cast<int*>(d_data1), reinterpret_cast<int*>(d_data2), reinterpret_cast<int*>(d_data3),
      reinterpret_cast<int*>(d_data4), num_experts, block_size, num_elements, tokens_per_thread);

  // sorted_token_ids
  std::vector<int> out1(max_num_tokens_padded);
  CUDA_CHECK(cudaMemcpy(out1.data(), d_data1, max_num_tokens_padded * sizeof(int), cudaMemcpyDeviceToHost));
  // tokens_cnts
  std::vector<int> out2(257 * 256);
  CUDA_CHECK(cudaMemcpy(out2.data(), d_data3, 256 * 257 * sizeof(int), cudaMemcpyDeviceToHost));

  std::cout << "tokens_per_thread = " << tokens_per_thread << std::endl;

  for (int i = 0; i < 1; i++) {
    int start_idx = data4[i];
    int end_idx = data4[i + 1];

    for (int j = start_idx; j < end_idx; j += block_size) {
      int temp = (j + block_size - 1) / block_size;
      data2[temp] = i;
    }

    start_idx = i * tokens_per_thread;
    int off_t = i * num_experts;
    for (int j = start_idx; j < (start_idx + tokens_per_thread) && j < num_elements; ++j) {
      int expert_id = data[j];
      int token_cnt = data3[off_t + expert_id];
      int rank_post_pad = token_cnt + data4[expert_id];
      data1[rank_post_pad] = j;
      data3[off_t + expert_id] = token_cnt + 1;
    }
  }
  for (int i = 0; i < max_num_tokens_padded; i++) EXPECT_EQ(out1[i], data1[i]);

  for (int i = 0; i < 257 * 256; i++) EXPECT_EQ(out2[i], data3[i]);
}
*/

TEST_F(TritonWrapperTest, FuseMoeKernelFP16Test) {
  int m = 4;
  int k = 7168;
  int n = 4096;
  int num_experts = 256;
  int topk = 8;
  int numel = m * topk;

  std::unordered_map<std::string, int> config = {
      {"block_size_m", 64}, {"block_size_n", 64}, {"block_size_k", 32}, {"group_size_m", 8}};
  if (m <= num_experts) {
    config = {{"block_size_m", 16}, {"block_size_n", 32}, {"block_size_k", 64}, {"group_size_m", 1}};
  }

  int em = numel + num_experts * (config["block_size_m"] - 1);
  int max_num_m_blocks = (em + config["block_size_m"] - 1) / config["block_size_m"];

  bool mul_routed_weight = false;
  bool use_fp8_w8a8 = false;
  bool use_int8_w8a16 = false;

  void* d_a;  // [m, k]
  void* d_b;  // [num_experts, n, k]
  void* d_c;  // [m, topk, n]
  CUDA_CHECK(cudaMalloc(&d_a, (size_t)m * k * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_b, (size_t)num_experts * n * k * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_c, (size_t)m * topk * n * sizeof(half)));

  void* topk_weights;            // [m, topk]
  void* sorted_token_ids;        // [em]
  void* expert_ids;              // [max_num_m_blocks]
  void* num_tokens_post_padded;  // [1]
  CUDA_CHECK(cudaMalloc(&topk_weights, m * topk * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&sorted_token_ids, em * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&expert_ids, max_num_m_blocks * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&num_tokens_post_padded, 1 * sizeof(int32_t)));

  if (m < config["block_size_m"]) {
    em = std::min(em, m * topk * config["block_size_m"]);
  }
  Singleton<TritonWrapper>::GetInstance()->InvokeFusedMoeKernel<__nv_bfloat16>(
      d_a, d_b, d_c, nullptr, nullptr, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded, n, k, em,
      numel, k, 1, n * k, 1, k, n, 1, k / 128, 1, n / 128 * k / 128, 1, k / 128, 0, 0, mul_routed_weight, topk,
      use_fp8_w8a8, use_int8_w8a16, config, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace ksana_llm
