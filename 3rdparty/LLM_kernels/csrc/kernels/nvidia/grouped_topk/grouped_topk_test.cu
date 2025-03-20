/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#ifdef ENABLE_BFLOAT16
#  include <cuda_bf16.h>
#endif

#include "csrc/kernels/nvidia/grouped_topk/grouped_topk.h"
#include "csrc/utils/nvidia/cuda_utils.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"
#include "tests/references/deepseek_v3_grouped_topk.h"

using namespace llm_kernels::utils;

namespace llm_kernels {
namespace nvidia {
namespace test {

class LlamaNvidiaGroupedTopkTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override { NvidiaTestSuitBase::SetUp(); }

  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::stream;

  // Helper function: Allocate device memory
  void* AllocateDeviceMemory(size_t size) {
    void* ptr = nullptr;
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&ptr, size));
    return ptr;
  }

  // Helper function: Free device memory
  void FreeDeviceMemory(void* ptr) {
    if (ptr) {
      CHECK_NVIDIA_CUDA_ERROR(cudaFree(ptr));
    }
  }

  // Helper function: Copy data from host to device
  template <typename T>
  void CopyToDevice(const std::vector<float>& h_data, void* d_data, int size) {
    std::vector<T> h_typed_data(size);
    for (int i = 0; i < size; ++i) {
      h_typed_data[i] = static_cast<T>(h_data[i]);
    }

    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_data, h_typed_data.data(), size * sizeof(T), cudaMemcpyHostToDevice));
  }

  // Helper function: Copy data from device to host
  void CopyFromDevice(void* d_data, std::vector<float>& h_data, int size) {
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(h_data.data(), d_data, size * sizeof(float), cudaMemcpyDeviceToHost));
  }

  void CopyFromDeviceInt(void* d_data, std::vector<int32_t>& h_data, int size) {
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(h_data.data(), d_data, size * sizeof(int32_t), cudaMemcpyDeviceToHost));
  }

  template <typename T>
  void TestInvokeDeepSeekV3GroupedTopkFunction() {
    // Create input data
    const int tokens_num = 4;
    const int num_experts = 8;
    const int topk = 2;
    const int num_expert_group = 2;
    const int topk_group = 1;

    // Create special gating output where experts in the first group have significantly higher scores than the second
    // group
    std::vector<float> h_gating_output(tokens_num * num_experts, 0.0f);
    for (int i = 0; i < tokens_num; ++i) {
      // First group experts have high scores
      for (int j = 0; j < num_experts / num_expert_group; ++j) {
        h_gating_output[i * num_experts + j] = 1.0f + j;
      }
      // Second group experts have low scores
      for (int j = num_experts / num_expert_group; j < num_experts; ++j) {
        h_gating_output[i * num_experts + j] = -1.0f - j;
      }
    }

    std::vector<float> h_e_bias(num_experts, 0.0f);  // Zero bias for all experts

    // Allocate device memory
    void* d_gating_output = AllocateDeviceMemory(tokens_num * num_experts * sizeof(T));
    void* d_e_bias = AllocateDeviceMemory(num_experts * sizeof(float));
    void* d_topk_weights = AllocateDeviceMemory(tokens_num * topk * sizeof(float));
    void* d_topk_ids = AllocateDeviceMemory(tokens_num * topk * sizeof(int32_t));

    // Copy data to device
    CopyToDevice<T>(h_gating_output, d_gating_output, tokens_num * num_experts);
    CopyToDevice<float>(h_e_bias, d_e_bias, num_experts);

    // Call the function under test
    InvokeDeepSeekV3GroupedTopk<T>(d_gating_output, d_e_bias, d_topk_weights, d_topk_ids, tokens_num, num_experts, topk,
                                   num_expert_group, topk_group, stream);

    // Synchronize stream
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    // Copy results back to host
    std::vector<float> h_topk_weights(tokens_num * topk);
    std::vector<int32_t> h_topk_ids(tokens_num * topk);

    CopyFromDevice(d_topk_weights, h_topk_weights, tokens_num * topk);
    CopyFromDeviceInt(d_topk_ids, h_topk_ids, tokens_num * topk);

    // Verify all selected experts are from the first group
    for (int i = 0; i < tokens_num * topk; ++i) {
      EXPECT_LT(h_topk_ids[i], num_experts / num_expert_group);
    }

    std::vector<int32_t> ref_topk_ids(tokens_num * topk);
    std::vector<float> ref_topk_weights(tokens_num * topk);
    RunDeepSeekV3GroupedTopkRef<T>(
        reinterpret_cast<void*>(h_gating_output.data()), reinterpret_cast<void*>(h_e_bias.data()),
        reinterpret_cast<void*>(ref_topk_weights.data()), reinterpret_cast<void*>(ref_topk_ids.data()), tokens_num,
        num_experts, topk, num_expert_group, topk_group);

    for (int b_idx = 0; b_idx < tokens_num; ++b_idx) {
      for (int topk_idx = 0; topk_idx < topk; ++topk_idx) {
        EXPECT_EQ(h_topk_weights[b_idx * topk + topk_idx], ref_topk_weights[b_idx * topk + topk_idx])
            << "Topk weights value error true value: " << ref_topk_weights[b_idx * topk + topk_idx]
            << " vs our value: " << h_topk_weights[b_idx * topk + topk_idx];
      }
    }

    for (int b_idx = 0; b_idx < tokens_num; ++b_idx) {
      for (int topk_idx = 0; topk_idx < topk; ++topk_idx) {
        EXPECT_EQ(h_topk_ids[b_idx * topk + topk_idx], ref_topk_ids[b_idx * topk + topk_idx])
            << "Topk ids value error true value: " << ref_topk_weights[b_idx * topk + topk_idx]
            << " vs our value: " << h_topk_weights[b_idx * topk + topk_idx];
      }
    }

    size_t warmup_times = 10;
    size_t test_times = 50;
    for (size_t run_it = 0; run_it < warmup_times; ++run_it) {
      InvokeDeepSeekV3GroupedTopk<T>(d_gating_output, d_e_bias, d_topk_weights, d_topk_ids, tokens_num, num_experts,
                                     topk, num_expert_group, topk_group, stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    cudaEvent_t start;
    cudaEvent_t stop;
    float time_elapsed_ms = 0;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start));
    for (size_t run_it = 0; run_it < test_times; ++run_it) {
      InvokeDeepSeekV3GroupedTopk<T>(d_gating_output, d_e_bias, d_topk_weights, d_topk_ids, tokens_num, num_experts,
                                     topk, num_expert_group, topk_group, stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&time_elapsed_ms, start, stop));
    std::cout << "InvokeDeepSeekV3GroupedTopk time elapsed: " << time_elapsed_ms / test_times << " ms" << std::endl;

    // Free device memory
    FreeDeviceMemory(d_gating_output);
    FreeDeviceMemory(d_e_bias);
    FreeDeviceMemory(d_topk_weights);
    FreeDeviceMemory(d_topk_ids);
  }
};

TEST_F(LlamaNvidiaGroupedTopkTestSuit, CommonFloatTest) { TestInvokeDeepSeekV3GroupedTopkFunction<float>(); }
TEST_F(LlamaNvidiaGroupedTopkTestSuit, CommonHalfTest) { TestInvokeDeepSeekV3GroupedTopkFunction<half>(); }
#ifdef ENABLE_BFLOAT16
TEST_F(LlamaNvidiaGroupedTopkTestSuit, CommonBFloat16Test) { TestInvokeDeepSeekV3GroupedTopkFunction<__nv_bfloat16>(); }
#endif

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels