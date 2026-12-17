/*
 * Copyright 2026 Tencent Inc. All rights reserved.
 */

#include "tiny_bf16_gemm.h"

#include <cuda_bf16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace llm_kernels::nvidia {

TEST(TinyBf16GemmTest, Thresholds) {
  EXPECT_EQ(GetTinyBf16GemmMaxM(384, 5120), 64);
  EXPECT_EQ(GetTinyBf16GemmMaxM(128, 5120), 96);
  EXPECT_EQ(GetTinyBf16GemmMaxM(32, 5120), 448);
  EXPECT_EQ(GetTinyBf16GemmMaxM(128, 512), 128);
  EXPECT_EQ(GetTinyBf16GemmMaxM(512, 5120), 0);
  EXPECT_EQ(GetTinyBf16GemmMaxM(384, 4096), 0);
}

TEST(TinyBf16GemmTest, PartialTilesFp32AndGraph) {
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, device), cudaSuccess);
  if (prop.major != 9) GTEST_SKIP() << "SM90 cluster GEMM";
  cudaStream_t stream{};
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  for (const auto& shape : {std::pair{384, 5120}, std::pair{128, 5120}, std::pair{32, 5120}, std::pair{128, 512}}) {
    const int n = shape.first, k = shape.second, max_m = GetTinyBf16GemmMaxM(n, k);
    ASSERT_EQ(InitTinyBf16Gemm(n, k), cudaSuccess);
    std::vector<__nv_bfloat16> x(max_m * k), w(n * k);
    for (size_t i = 0; i < x.size(); ++i) x[i] = __float2bfloat16(static_cast<int>(i % 17) * 0.01f - 0.08f);
    for (size_t i = 0; i < w.size(); ++i) w[i] = __float2bfloat16(static_cast<int>(i % 23) * 0.01f - 0.11f);
    __nv_bfloat16 *dx = nullptr, *dw = nullptr;
    void* output = nullptr;
    ASSERT_EQ(cudaMalloc(&dx, x.size() * sizeof(x[0])), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dw, w.size() * sizeof(w[0])), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&output, max_m * n * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dx, x.data(), x.size() * sizeof(x[0]), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dw, w.data(), w.size() * sizeof(w[0]), cudaMemcpyHostToDevice), cudaSuccess);
    for (const bool fp32 : {false, true}) {
      for (const int m : {1, 2, 3, 7, 16, 17, 48, 49, 56, 57, 64, 65, max_m - 1, max_m}) {
        if (m > max_m) continue;
        ASSERT_EQ(InvokeTinyBf16Gemm(stream, m, n, k, dx, dw, output, fp32), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::vector<float> result(m * n);
        if (fp32) {
          ASSERT_EQ(cudaMemcpy(result.data(), output, result.size() * sizeof(float), cudaMemcpyDeviceToHost),
                    cudaSuccess);
        } else {
          std::vector<__nv_bfloat16> bf16(m * n);
          ASSERT_EQ(cudaMemcpy(bf16.data(), output, bf16.size() * sizeof(bf16[0]), cudaMemcpyDeviceToHost),
                    cudaSuccess);
          std::transform(bf16.begin(), bf16.end(), result.begin(), [](__nv_bfloat16 v) { return __bfloat162float(v); });
        }
        double max_error = 0, max_ref = 0;
        for (int row = 0; row < m; ++row) {
          for (int col = 0; col < n; ++col) {
            double ref = 0;
            for (int j = 0; j < k; ++j)
              ref += static_cast<double>(__bfloat162float(x[row * k + j])) * __bfloat162float(w[col * k + j]);
            max_error = std::max(max_error, std::abs(ref - result[row * n + col]));
            max_ref = std::max(max_ref, std::abs(ref));
          }
        }
        EXPECT_LE(max_error, fp32 ? 2e-6 + 2e-5 * max_ref : 0.01 * max_ref) << "m/n/k=" << m << '/' << n << '/' << k;
      }
    }
    EXPECT_EQ(InvokeTinyBf16Gemm(stream, 0, n, k, dx, dw, output, false), cudaErrorNotSupported);
    EXPECT_EQ(InvokeTinyBf16Gemm(stream, max_m + 1, n, k, dx, dw, output, false), cudaErrorNotSupported);
    EXPECT_EQ(InvokeTinyBf16Gemm(stream, 1, n, k, dx + 1, dw, output, false), cudaErrorNotSupported);
    EXPECT_EQ(InvokeTinyBf16Gemm(stream, 1, n, k, dx, nullptr, output, false), cudaErrorNotSupported);
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_EQ(InvokeTinyBf16Gemm(stream, max_m - 1, n, k, dx, dw, output, true), cudaSuccess);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
    for (int i = 0; i < 3; ++i) ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaFree(output);
    cudaFree(dw);
    cudaFree(dx);
  }
  cudaStreamDestroy(stream);
}
}  // namespace llm_kernels::nvidia
