/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <new>
#include <random>
#include <vector>

#include "csrc/kernels/nvidia/mhc/mhc_kernel.h"

namespace llm_kernels {
namespace nvidia {
namespace {

class FloatBuffer {
 public:
  explicit FloatBuffer(size_t count, size_t offset = 0) : host(count) {
    if (cudaMalloc(&allocation_, (count + offset) * sizeof(float)) != cudaSuccess) throw std::bad_alloc();
    device = allocation_ + offset;
  }
  ~FloatBuffer() { cudaFree(allocation_); }
  FloatBuffer(const FloatBuffer&) = delete;
  FloatBuffer& operator=(const FloatBuffer&) = delete;
  void Upload() {
    ASSERT_EQ(cudaMemcpy(device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  }
  void Download() {
    ASSERT_EQ(cudaMemcpy(host.data(), device, host.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
  }
  std::vector<float> host;
  float* device = nullptr;

 private:
  float* allocation_ = nullptr;
};

// A double-precision host oracle, independent of the CUDA shuffle layout and
// approximate reciprocal. Matches the serial split reduction and eps placement.
std::array<std::vector<double>, 3> Reference(const FloatBuffer& mul, const FloatBuffer& sqrsum,
                                             const FloatBuffer& scale, const FloatBuffer& base, int tokens, int hidden,
                                             int splits, int repeat, float rms_eps, float pre_eps, float eps,
                                             float post_mult) {
  std::array<std::vector<double>, 3> result = {std::vector<double>(tokens * 4), std::vector<double>(tokens * 4),
                                               std::vector<double>(tokens * 16)};
  for (int t = 0; t < tokens; ++t) {
    // Split accumulation is FP32 in both implementations, so retain its rounding.
    float square = 0;
    std::array<float, 24> z{};
    for (int s = 0; s < splits; ++s) {
      square += sqrsum.host[s * tokens + t];
      for (int q = 0; q < 24; ++q) z[q] += mul.host[(s * tokens + t) * 24 + q];
    }
    const double rms = 1 / std::sqrt(static_cast<double>(square) / (4 * hidden) + rms_eps);
    for (int j = 0; j < 4; ++j) {
      result[0][t * 4 + j] = 1 / (1 + std::exp(-(z[j] * rms * scale.host[0] + base.host[j]))) + pre_eps;
      result[1][t * 4 + j] = 1 / (1 + std::exp(-(z[j + 4] * rms * scale.host[1] + base.host[j + 4]))) * post_mult;
    }
    double c[4][4];
    for (int j = 0; j < 4; ++j) {
      double maximum = -INFINITY, sum = 0;
      for (int k = 0; k < 4; ++k) {
        c[j][k] = z[8 + j * 4 + k] * rms * scale.host[2] + base.host[8 + j * 4 + k];
        maximum = std::max(maximum, c[j][k]);
      }
      for (int k = 0; k < 4; ++k) sum += (c[j][k] = std::exp(c[j][k] - maximum));
      for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / sum + eps;
    }
    for (int i = 0; i < repeat; ++i) {
      if (i > 0) {
        for (int j = 0; j < 4; ++j) {
          double sum = eps;
          for (int k = 0; k < 4; ++k) sum += c[j][k];
          for (int k = 0; k < 4; ++k) c[j][k] /= sum;
        }
      }
      for (int k = 0; k < 4; ++k) {
        double sum = eps;
        for (int j = 0; j < 4; ++j) sum += c[j][k];
        for (int j = 0; j < 4; ++j) c[j][k] /= sum;
      }
    }
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 4; ++k) result[2][t * 16 + j * 4 + k] = c[j][k];
    }
  }
  return result;
}

TEST(MhcReduceSinkhornTest, MatchesReference) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "CUDA device required";
  std::mt19937 generator(20261211);
  std::uniform_real_distribution<float> random(-1, 1);
  for (const int hidden : {4096, 5120, 7168}) {
    for (const int splits : {1, 2, 3, 16, 32, 64}) {
      for (const int tokens : {1, 2, 7, 8, 9, 33, 257, 4097}) {
        for (const int mode : {0, 1, 2, 3, 4}) {
          SCOPED_TRACE(::testing::Message()
                       << "hidden=" << hidden << " splits=" << splits << " tokens=" << tokens << " mode=" << mode);
          const bool sharp = mode == 2 || mode == 4;
          const int repeat = mode == 3 ? 7 : (mode == 4 ? 1 : 20);
          const float rms_eps = mode == 1 ? 1e-20f : 1e-6f;
          const float eps = mode == 3 ? 1e-4f : 1e-6f;
          const float pre_eps = 1e-6f;
          const float post_mult = mode == 3 ? 1.5f : 2.0f;
          const size_t offset = mode == 3 ? 1 : 0;
          FloatBuffer mul(splits * tokens * 24, offset), sqrsum(splits * tokens), scale(3), base(24, offset);
          FloatBuffer pre(tokens * 4), post(tokens * 4), comb(tokens * 16, offset);
          for (auto& x : mul.host) x = mode == 1 ? 0 : random(generator) * (sharp ? 10 : 0.1f);
          for (auto& x : sqrsum.host) x = mode == 1 ? 0 : (1 + random(generator)) * (4 * hidden / float(splits));
          scale.host = {0.1f, 0.2f, 0.3f};
          for (auto& x : base.host) x = random(generator) * (sharp ? 80 : 0.1f);
          mul.Upload();
          sqrsum.Upload();
          scale.Upload();
          base.Upload();
          mhc_reduce_sinkhorn(mul.device, sqrsum.device, scale.device, base.device, pre.device, post.device,
                              comb.device, tokens, hidden, rms_eps, pre_eps, eps, post_mult, repeat, splits, nullptr);
          ASSERT_EQ(cudaGetLastError(), cudaSuccess);
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          pre.Download();
          post.Download();
          comb.Download();
          const auto expected =
              Reference(mul, sqrsum, scale, base, tokens, hidden, splits, repeat, rms_eps, pre_eps, eps, post_mult);
          const std::array<const FloatBuffer*, 3> actual = {&pre, &post, &comb};
          for (int output = 0; output < 3; ++output) {
            for (size_t i = 0; i < expected[output].size(); ++i) {
              ASSERT_TRUE(std::isfinite(actual[output]->host[i]));
              ASSERT_NEAR(actual[output]->host[i], expected[output][i], 1e-5) << "output=" << output << " index=" << i;
            }
          }
        }
      }
    }
  }
}

TEST(MhcReduceSinkhornTest, EmptyBatchDoesNotAccessPointers) {
  mhc_reduce_sinkhorn(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 5120, 1e-6f, 1e-6f, 1e-6f, 2,
                      20, 16, nullptr);
}

}  // namespace
}  // namespace nvidia
}  // namespace llm_kernels
