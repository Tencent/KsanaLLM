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
