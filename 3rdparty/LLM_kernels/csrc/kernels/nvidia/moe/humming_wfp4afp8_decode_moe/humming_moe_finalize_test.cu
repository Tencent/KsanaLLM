/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "humming_wfp4afp8_decode_moe.h"

namespace llm_kernels::nvidia::moe {
namespace {

template <typename T>
__global__ void FillExperts(T* input, float* weights, int32_t* ids, int32_t* pairs, T* output, size_t elements,
                            int tokens, int hidden, int topk, bool mask, bool all_zero) {
  const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t step = gridDim.x * blockDim.x;
  for (size_t i = tid; i < elements; i += step) input[i] = T((static_cast<int>((i * 17 + 13) % 31) - 15) * 0.125f);
  for (size_t i = tid; i < static_cast<size_t>(tokens) * topk; i += step) {
    weights[i] = 0.125f * (i % topk + 1);
    const bool hit = !all_zero && (!mask || i % 5 != 0);
    ids[i] = hit ? static_cast<int>(i % topk) : -1;
    pairs[i] = hit ? static_cast<int>(static_cast<size_t>(tokens) * topk - 1 - i) : -1;
  }
  for (size_t i = tid; i < static_cast<size_t>(tokens) * hidden; i += step) output[i] = T(-77.0f);
}

template <typename T>
__global__ void FillShared(T* shared, size_t elements) {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
#endif
  const auto start = clock64();
  while (clock64() - start < 100000) {
  }
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += gridDim.x * blockDim.x) {
    shared[i] = T((static_cast<int>(i % 7) - 3) * 0.5f);
  }
}

class HummingMoeFinalizeTest : public testing::Test {
 protected:
  void SetUp() override { ASSERT_EQ(cudaStreamCreate(&primary_), cudaSuccess); }
  void TearDown() override {
    cudaDeviceSynchronize();
    for (auto p : allocations_) cudaFree(p);
    cudaStreamDestroy(primary_);
  }
  template <typename T>
  T* Allocate(size_t count) {
    T* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T)), cudaSuccess);
    allocations_.push_back(p);
    return p;
  }
  template <typename T>
  void Run(int tokens, int hidden, int topk, bool indexed, bool mask, bool zero, bool inplace,
           bool unweighted = false) {
    SCOPED_TRACE(testing::Message() << "M=" << tokens << " N=" << hidden << " topk=" << topk << " indexed=" << indexed
                                    << " mask=" << mask << " zero=" << zero << " inplace=" << inplace);
    const size_t slots = static_cast<size_t>(tokens) * topk;
    const size_t count = static_cast<size_t>(tokens) * hidden;
    T* input = Allocate<T>(slots * hidden);
    T* shared = Allocate<T>(count);
    T* output = inplace ? shared : Allocate<T>(count);
    auto weights = Allocate<float>(slots);
    auto ids = Allocate<int32_t>(slots);
    auto pairs = Allocate<int32_t>(slots);
    FillExperts<T><<<16, 128, 0, primary_>>>(input, weights, ids, pairs, output, slots * hidden, tokens, hidden, topk,
                                             mask, zero);
    constexpr auto kernel = FillShared<T>;
    LAUNCH_KERNEL_WITH_PDL(kernel, 8, 128, 0, primary_, shared, count);
    ASSERT_NO_THROW(InvokeHummingMoeFinalize(input, indexed || unweighted ? nullptr : weights, ids,
                                             indexed ? pairs : nullptr, shared, output, tokens, hidden, topk, mask,
                                             primary_));
    ASSERT_EQ(cudaStreamSynchronize(primary_), cudaSuccess);
    std::vector<T> actual(count);
    ASSERT_EQ(cudaMemcpy(actual.data(), output, count * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    size_t errors = 0;
    for (size_t i = 0; i < count; ++i) {
      const size_t tok = i / hidden, col = i % hidden;
      float sum = 0;
      for (int k = 0; k < topk; ++k) {
        const size_t slot = tok * topk + k;
        if (zero || (mask && slot % 5 == 0)) continue;
        const size_t row = indexed ? slots - 1 - slot : slot;
        const float v = (static_cast<int>(((row * hidden + col) * 17 + 13) % 31) - 15) * 0.125f;
        sum = indexed || unweighted ? sum + v : std::fma(v, 0.125f * (k + 1), sum);
      }
      const float res = (static_cast<int>(i % 7) - 3) * 0.5f;
      const T expected = T(sum + res);
      if (static_cast<float>(actual[i]) != static_cast<float>(expected)) ++errors;
    }
    EXPECT_EQ(errors, 0u);
    for (auto p : allocations_) ASSERT_EQ(cudaFree(p), cudaSuccess);
    allocations_.clear();
  }
  cudaStream_t primary_;
  std::vector<void*> allocations_;
};

TEST_F(HummingMoeFinalizeTest, WeightedPrefillAndIndexedDecode) {
  Run<__nv_bfloat16>(1, 128, 3, false, false, false, false);
  Run<__nv_bfloat16>(7, 5120, 6, false, true, false, true);
  Run<__nv_bfloat16>(32, 7168, 3, true, true, false, false);
  Run<__nv_bfloat16>(128, 4096, 6, false, true, true, true);
  Run<__nv_bfloat16>(512, 5120, 6, false, true, false, false);
  Run<__nv_bfloat16>(1025, 5120, 3, false, true, false, true);
  Run<__nv_bfloat16>(4096, 5120, 6, false, false, false, false);
  Run<__nv_bfloat16>(1, 5120, 6, false, false, false, false);
  Run<__nv_bfloat16>(1024, 5120, 6, false, true, false, false);
  Run<__nv_bfloat16>(256, 5120, 3, true, true, false, false);
  Run<__nv_bfloat16>(1, 128, 1, false, false, false, false, true);
  Run<__nv_bfloat16>(17, 5120, 1, false, false, false, false, true);
  Run<__nv_bfloat16>(128, 5120, 1, false, false, false, true, true);
  Run<__nv_bfloat16>(8192, 128, 16, true, true, false, true);
  Run<__half>(7, 5120, 6, false, true, false, true);
  Run<float>(512, 128, 3, false, true, false, false);
}

TEST_F(HummingMoeFinalizeTest, AddsSharedBeforeOutputConversion) {
  constexpr int hidden = 128;
  auto input = Allocate<__nv_bfloat16>(2 * hidden);
  auto shared = Allocate<__nv_bfloat16>(hidden);
  auto output = Allocate<__nv_bfloat16>(hidden);
  auto weights = Allocate<float>(2);
  const std::vector<__nv_bfloat16> h_input(2 * hidden, __nv_bfloat16(1.0f));
  const std::vector<__nv_bfloat16> h_shared(hidden, __nv_bfloat16(-1.0f));
  const float h_weights[] = {1.0f, 1.0f / 256.0f};
  ASSERT_EQ(
      cudaMemcpyAsync(input, h_input.data(), h_input.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, primary_),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(shared, h_shared.data(), h_shared.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
                            primary_),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(weights, h_weights, sizeof(h_weights), cudaMemcpyHostToDevice, primary_), cudaSuccess);
  ASSERT_NO_THROW(
      InvokeHummingMoeFinalize(input, weights, nullptr, nullptr, shared, output, 1, hidden, 2, false, primary_));
  ASSERT_EQ(cudaStreamSynchronize(primary_), cudaSuccess);
  std::vector<__nv_bfloat16> actual(hidden);
  ASSERT_EQ(cudaMemcpy(actual.data(), output, actual.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
            cudaSuccess);
  // Rounding the routed sum before adding shared would incorrectly produce zero.
  for (const auto value : actual) EXPECT_EQ(static_cast<float>(value), 1.0f / 256.0f);
}

TEST_F(HummingMoeFinalizeTest, EmptyAndInvalidInputs) {
  auto input = Allocate<__nv_bfloat16>(3 * 128);
  auto output = Allocate<__nv_bfloat16>(128);
  ASSERT_NO_THROW(InvokeHummingMoeFinalize<__nv_bfloat16>(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0,
                                                          false, primary_));
  EXPECT_THROW(InvokeHummingMoeFinalize<__nv_bfloat16>(input, nullptr, nullptr, nullptr, nullptr, output, 1, 127, 3,
                                                       false, primary_),
               std::invalid_argument);
  EXPECT_THROW(InvokeHummingMoeFinalize<__nv_bfloat16>(input, nullptr, nullptr, nullptr, nullptr, output, 1, 128, 3,
                                                       true, primary_),
               std::invalid_argument);
  EXPECT_THROW(InvokeHummingMoeFinalize<__nv_bfloat16>(input, nullptr, nullptr, nullptr, nullptr, output, 1, 128, 17,
                                                       false, primary_),
               std::invalid_argument);
  auto weights = Allocate<float>(3);
  auto pairs = Allocate<int32_t>(3);
  ASSERT_EQ(cudaMemsetAsync(weights, 0, 3 * sizeof(float), primary_), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(pairs, 0, 3 * sizeof(int32_t), primary_), cudaSuccess);
  EXPECT_THROW(InvokeHummingMoeFinalize<__nv_bfloat16>(input, weights, nullptr, pairs, nullptr, output, 1, 128, 3,
                                                       false, primary_),
               std::invalid_argument);
}
}  // namespace
}  // namespace llm_kernels::nvidia::moe
