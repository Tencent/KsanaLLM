/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/engram_compute.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <device/device_utils.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "tests/test.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

constexpr int kTokens = 3;
constexpr int kHcMult = 4;
constexpr int kHidden = 256;
constexpr float kEps = 1e-20f;

// Mirror of Engram.forward in the model's inference/model.py:350-365, in fp32.
void ReferenceGate(const std::vector<float>& hidden, const std::vector<float>& kv, const std::vector<float>& q_weight,
                   const std::vector<float>& k_weight, std::vector<float>& out) {
  out = hidden;
  for (int token = 0; token < kTokens; ++token) {
    for (int copy = 0; copy < kHcMult; ++copy) {
      const float* key = &kv[(token * (kHcMult + 1) + copy) * kHidden];
      const float* value = &kv[(token * (kHcMult + 1) + kHcMult) * kHidden];
      const float* h_in = &hidden[(token * kHcMult + copy) * kHidden];
      float* h_out = &out[(token * kHcMult + copy) * kHidden];
      const float* w_q = &q_weight[copy * kHidden];
      const float* w_k = &k_weight[copy * kHidden];

      float sum_h2 = 0.0f, sum_key2 = 0.0f, dot = 0.0f;
      for (int i = 0; i < kHidden; ++i) {
        sum_h2 += h_in[i] * h_in[i];
        sum_key2 += key[i] * key[i];
        dot += h_in[i] * w_q[i] * w_k[i] * key[i];
      }
      const float rstd = (1.0f / std::sqrt(sum_h2 / kHidden + kEps)) * (1.0f / std::sqrt(sum_key2 / kHidden + kEps));
      const float score = dot * rstd / std::sqrt(static_cast<float>(kHidden));
      const float magnitude = std::copysign(std::sqrt(std::max(std::fabs(score), 1e-6f)), score);
      const float gate = 1.0f / (1.0f + std::exp(-magnitude));
      for (int i = 0; i < kHidden; ++i) {
        h_out[i] = h_in[i] + gate * value[i];
      }
    }
  }
}

// fp8 e4m3 -> float per the OCP FP8 spec: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits.
float Fp8E4m3ToFloat(uint8_t byte) {
  const float sign = (byte & 0x80) != 0 ? -1.0f : 1.0f;
  const int exponent = (byte >> 3) & 0x0F;
  const int mantissa = byte & 0x07;
  if (exponent == 0) {
    return sign * std::ldexp(static_cast<float>(mantissa) / 8.0f, -6);
  }
  // Exponent 15 with all mantissa bits set is NaN; the generator below never produces it.
  return sign * std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
}

std::vector<float> RandomVector(size_t size, unsigned seed) {
  std::mt19937 engine(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> values(size);
  for (size_t i = 0; i < size; ++i) {
    values[i] = dist(engine);
  }
  return values;
}

std::vector<__nv_bfloat16> ToBf16(const std::vector<float>& values) {
  std::vector<__nv_bfloat16> out(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    out[i] = __float2bfloat16(values[i]);
  }
  return out;
}

}  // namespace

TEST(EngramComputeTest, DequantMatchesReference) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count <= 0) {
    GTEST_SKIP() << "no CUDA device available";
  }
  SetDevice(0);

  constexpr int64_t kElements = 4096;
  constexpr int kBlock = 32;

  std::mt19937 engine(7);
  std::uniform_int_distribution<int> mantissa_exp(0, 14);  // 15 would mean NaN/Inf
  std::uniform_int_distribution<int> low_bits(0, 7);
  std::uniform_int_distribution<int> scale_bits(120, 135);

  std::vector<uint8_t> data(kElements);
  for (int64_t i = 0; i < kElements; ++i) {
    data[i] = static_cast<uint8_t>((mantissa_exp(engine) << 3) | low_bits(engine));
  }
  std::vector<uint8_t> scale(kElements / kBlock);
  for (size_t i = 0; i < scale.size(); ++i) {
    scale[i] = static_cast<uint8_t>(scale_bits(engine));
  }

  std::vector<float> expected(kElements);
  for (int64_t i = 0; i < kElements; ++i) {
    const float factor = std::ldexp(1.0f, scale[i / kBlock] - 127);
    expected[i] = Fp8E4m3ToFloat(data[i]) * factor;
  }

  void* d_data = nullptr;
  void* d_scale = nullptr;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_data, data.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_scale, scale.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, kElements * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_data, data.data(), data.size(), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_scale, scale.data(), scale.size(), cudaMemcpyHostToDevice), cudaSuccess);

  LaunchEngramDequant(d_data, d_scale, d_out, kElements, kBlock, nullptr);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<__nv_bfloat16> actual(kElements);
  ASSERT_EQ(cudaMemcpy(actual.data(), d_out, actual.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
            cudaSuccess);

  // bf16 keeps about 8 mantissa bits, so compare relative error instead of exact equality.
  float worst_relative = 0.0f;
  for (int64_t i = 0; i < kElements; ++i) {
    const float got = __bfloat162float(actual[i]);
    const float denom = std::max(std::fabs(expected[i]), 1e-3f);
    worst_relative = std::max(worst_relative, std::fabs(got - expected[i]) / denom);
  }
  EXPECT_LT(worst_relative, 0.01f) << "dequant diverged from 2^(scale-127) * fp8";

  cudaFree(d_data);
  cudaFree(d_scale);
  cudaFree(d_out);
}

TEST(EngramComputeTest, GateMatchesReferenceForward) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count <= 0) {
    GTEST_SKIP() << "no CUDA device available";
  }
  SetDevice(0);

  const size_t hidden_size = static_cast<size_t>(kTokens) * kHcMult * kHidden;
  const size_t kv_size = static_cast<size_t>(kTokens) * (kHcMult + 1) * kHidden;
  const size_t gate_size = static_cast<size_t>(kHcMult) * kHidden;

  const std::vector<float> hidden = RandomVector(hidden_size, 1);
  const std::vector<float> kv = RandomVector(kv_size, 2);
  const std::vector<float> q_weight = RandomVector(gate_size, 3);
  const std::vector<float> k_weight = RandomVector(gate_size, 4);

  std::vector<float> expected;
  ReferenceGate(hidden, kv, q_weight, k_weight, expected);

  const auto hidden_dev = ToBf16(hidden);
  const auto kv_dev = ToBf16(kv);
  const auto q_dev = ToBf16(q_weight);
  const auto k_dev = ToBf16(k_weight);

  void* d_hidden = nullptr;
  void* d_kv = nullptr;
  void* d_q = nullptr;
  void* d_k = nullptr;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_hidden, hidden_dev.size() * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_kv, kv_dev.size() * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_q, q_dev.size() * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_k, k_dev.size() * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, hidden_dev.size() * sizeof(__nv_bfloat16)), cudaSuccess);

  ASSERT_EQ(cudaMemcpy(d_hidden, hidden_dev.data(), hidden_dev.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_kv, kv_dev.data(), kv_dev.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_q, q_dev.data(), q_dev.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_k, k_dev.data(), k_dev.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), cudaSuccess);

  LaunchEngramGate(d_hidden, d_kv, d_q, d_k, d_out, kTokens, kHcMult, kHidden, kEps, nullptr);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<__nv_bfloat16> actual(hidden_dev.size());
  ASSERT_EQ(cudaMemcpy(actual.data(), d_out, actual.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
            cudaSuccess);

  // bf16 carries about three decimal digits, so compare with a tolerance rather than exactly.
  float max_error = 0.0f;
  for (size_t i = 0; i < actual.size(); ++i) {
    max_error = std::max(max_error, std::fabs(__bfloat162float(actual[i]) - expected[i]));
  }
  EXPECT_LT(max_error, 0.02) << "gate output diverged from the reference forward";

  cudaFree(d_hidden);
  cudaFree(d_kv);
  cudaFree(d_q);
  cudaFree(d_k);
  cudaFree(d_out);
}

}  // namespace ksana_llm
