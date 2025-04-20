/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include "test.h"

#include "3rdparty/half/include/half.hpp"
#include "cuda_fp16.h"
#include "cuda_fp8.h"
#include "cuda_runtime.h"

#include "ksana_llm/kernels/nvidia/kernel_wrapper.h"
#include "ksana_llm/utils/device_types.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/nvidia/cuda_utils.h"

#include "ksana_llm/utils/tensor.h"

namespace fs = std::filesystem;

namespace ksana_llm {

class KernelWrapperTest : public testing::Test {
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

float fp8_e4m3fn_to_float(char* in, std::vector<float>& out, int n) {
  for (int i = 0; i < n; i++) {
    const int SIGN_MASK = 0x80;  // 1000 0000
    const int EXP_MASK = 0x78;   // 0111 1000
    const int MANT_MASK = 0x07;  // 0000 0111

    const int EXP_BIAS = 7;
    uint8_t data = (uint8_t)in[i];
    // 提取符号位
    uint8_t sign = (data & SIGN_MASK) >> 7;

    // 提取指数位
    uint8_t exponent = (data & EXP_MASK) >> 3;

    // 提取尾数位
    uint8_t mantissa = data & MANT_MASK;

    float result = 0.0f;

    if (exponent == 0) {
      if (mantissa == 0) {
        // 零
        result = 0.0f;
      } else {
        // 非规范化数（Denormalized Number）
        // 计算公式: (-1)^S * 2^(1 - Bias) * (0 + mantissa / 2^3)
        float mant = static_cast<float>(mantissa) / 8.0f;  // 2^3 = 8
        result = std::ldexp(mant, 1 - EXP_BIAS);
        if (sign) {
          result = -result;
        }
      }
    } else if (exponent == 0x0F && mantissa == 7) {
      // NaN
      result = std::numeric_limits<float>::quiet_NaN();
    } else {
      // 规范化数（Normalized Number）
      // 计算公式: (-1)^S * 2^(E - Bias) * (1 + mantissa / 2^3)
      float mant = 1.0f + static_cast<float>(mantissa) / 8.0f;  // 隐式的 1
      result = std::ldexp(mant, exponent - EXP_BIAS);
      if (sign) {
        result = -result;
      }
    }

    out[i] = result;
  }

  return 0.0;
}

#ifdef ENABLE_FP8_TORCH
TEST_F(KernelWrapperTest, ScaleQuantizeFp8E4m3Test) {
  int m = 256, n = 256;
  size_t num_elements = m * n;
  std::vector<size_t> group_shape = {128, 128};

  std::vector<float> data(num_elements);
  for (int i = 0; i < num_elements; i++) {
    data[i] = i * 1.234;
  }

  void* d_data;
  CUDA_CHECK(cudaMalloc(&d_data, num_elements * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_data, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));

  // output
  void* d_data1;
  CUDA_CHECK(cudaMalloc(&d_data1, data.size() * sizeof(char)));

  // scale, not need?
  void* d_data2;
  CUDA_CHECK(cudaMalloc(&d_data2, data.size() / group_shape[0] / group_shape[1] * sizeof(float)));

  ScaledQuantizeFp8E4m3<float>(reinterpret_cast<float*>(d_data), d_data1, reinterpret_cast<float*>(d_data2),
                               group_shape, m, n, 0);

  std::vector<uint8_t> out(num_elements);
  CUDA_CHECK(cudaMemcpy(out.data(), d_data1, num_elements * sizeof(char), cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> out_float(num_elements);
  fp8_e4m3fn_to_float(reinterpret_cast<char*>(out.data()), out_float, num_elements);

  //  test data.
  int scale_m = group_shape[0];
  int scale_n = group_shape[1];
  std::vector<float> h_scale(data.size() / group_shape[0] / group_shape[1]);
  std::vector<float> h_out(num_elements);

  // compute scale.
  for (int i = 0; i < m / scale_m; i++) {
    for (int j = 0; j < n / scale_n; j++) {
      // compute block-wise-scale
      float max = 0, min = 100000000.0;
      for (int p = i * scale_m; p < m && p < (i + 1) * scale_m; p++) {
        for (int q = j * scale_n; q < n && q < (j + 1) * scale_n; q++) {
          if (fabsf(data[p * n + q]) > max) {
            max = fabsf(data[p * n + q]);
          }
          if (fabsf(data[p * n + q]) < min) {
            min = fabsf(data[p * n + q]);
          }
        }
      }
      h_scale[i * (n / scale_n) + j] = 448.0 / max;

      // quant
      for (int p = i * scale_m; p < m && p < (i + 1) * scale_m; p++) {
        for (int q = j * scale_n; q < n && q < (j + 1) * scale_n; q++) {
          h_out[p * n + q] = data[p * n + q] * h_scale[i * (n / scale_n) + j];
        }
      }
    }  // end j
  }    // end i

  for (int i = 0; i < num_elements; i++) {
    if (fabsf(h_out[i]) > 0) {
      EXPECT_LE(fabsf(fabsf(out_float[i] - h_out[i]) / h_out[i]), 0.3);
    } else {
      EXPECT_LE(fabsf(out_float[i] - h_out[i]), 0.3);
    }
  }
}
#endif

#ifdef ENABLE_CUDA
TEST_F(KernelWrapperTest, MulTest) {
  size_t n = 4;
  std::vector<float> host_a(n, 2);
  std::vector<float> host_b(n, 3);
  std::vector<float> host_c(n, 0);
  float* device_a;
  float* device_b;
  float* device_c;
  CUDA_CHECK(cudaMalloc(&device_a, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_b, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_c, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(device_a, host_a.data(), sizeof(float) * n, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(device_b, host_b.data(), sizeof(float) * n, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  InvokeMul(device_a, device_b, device_c, n, device);
  CUDA_CHECK(cudaMemcpyAsync(host_c.data(), device_c, sizeof(float) * n, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (int i = 0; i < n; ++i) {
    EXPECT_EQ(host_c[i], host_a[i] * host_b[i]);
  }
  CUDA_CHECK(cudaFree(device_a));
  CUDA_CHECK(cudaFree(device_b));
  CUDA_CHECK(cudaFree(device_c));
}

TEST_F(KernelWrapperTest, ReciprocalTest) {
  size_t n = 4;
  std::vector<float> host_in(n, 2);
  std::vector<float> host_out(n, 0);
  float* device_in;
  float* device_out;
  CUDA_CHECK(cudaMalloc(&device_in, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_out, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(device_in, host_in.data(), sizeof(float) * n, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  Reciprocal(device_out, device_in, n, device);
  CUDA_CHECK(cudaMemcpyAsync(host_out.data(), device_out, sizeof(float) * n, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (int i = 0; i < n; ++i) {
    EXPECT_EQ(host_out[i], 1.0f / host_in[i]);
  }
  CUDA_CHECK(cudaFree(device_in));
  CUDA_CHECK(cudaFree(device_out));
}

TEST_F(KernelWrapperTest, MaxTest) {
  size_t n = 4;
  std::vector<float> host_a(n, 2);
  std::vector<float> host_b(n, 3);
  std::vector<float> host_c(n, 0);
  float* device_a;
  float* device_b;
  float* device_c;
  CUDA_CHECK(cudaMalloc(&device_a, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_b, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_c, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(device_a, host_a.data(), sizeof(float) * n, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(device_b, host_b.data(), sizeof(float) * n, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  Max(device_c, device_a, device_b, n, device);
  CUDA_CHECK(cudaMemcpyAsync(host_c.data(), device_c, sizeof(float) * n, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (int i = 0; i < n; ++i) {
    EXPECT_EQ(host_c[i], std::max(host_a[i], host_b[i]));
  }
  CUDA_CHECK(cudaFree(device_a));
  CUDA_CHECK(cudaFree(device_b));
  CUDA_CHECK(cudaFree(device_c));
}

#endif
}  // namespace ksana_llm
