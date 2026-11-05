/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/mhc_kernel_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "test.h"

namespace ksana_llm {

static constexpr int64_t kHc = 4;
static constexpr int64_t kMixHc = (2 + kHc) * kHc;

static std::vector<float> RandomFloat(std::mt19937& rng, size_t size, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> values(size);
  for (auto& value : values) value = dist(rng);
  return values;
}

template <typename T>
static std::vector<T> FloatToHalf(const std::vector<float>& values) {
  std::vector<T> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    uint16_t encoded;
    if constexpr (std::is_same_v<T, bfloat16>) {
      encoded = kunlun_host::Fp32ToBf16Rounded(values[i]);
    } else {
      encoded = kunlun_host::Fp32ToHalf<float16>(values[i]);
    }
    std::memcpy(&bits[i], &encoded, sizeof(encoded));
  }
  return bits;
}

template <typename T>
static std::vector<float> HalfToFloat(const std::vector<T>& bits) {
  std::vector<float> values(bits.size());
  for (size_t i = 0; i < bits.size(); ++i) values[i] = kunlun_host::HalfToFp32<T>(bits[i]);
  return values;
}

static std::vector<uint16_t> RandomBf16(std::mt19937& rng, size_t size, float scale) {
  return FloatToHalf<bfloat16>(RandomFloat(rng, size, scale));
}

static void ExpectClose(const std::vector<float>& got, const std::vector<float>& want, float atol, const char* name,
                        float rtol = 0.0f) {
  SCOPED_TRACE(name);
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < want.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], atol + rtol * std::fabs(want[i])) << "index " << i;
  }
}

template <typename T>
class MhcBuffer {
 public:
  explicit MhcBuffer(const std::vector<T>& host) : n_(host.size()) {
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&ptr_), n_ * sizeof(T), XPU_MEM_MAIN));
    XPU_CHECK(xpu_memcpy(ptr_, host.data(), n_ * sizeof(T), XPU_HOST_TO_DEVICE));
  }
  explicit MhcBuffer(size_t n) : MhcBuffer(std::vector<T>(n, T{})) {}
  ~MhcBuffer() { xpu_free(ptr_); }
  MhcBuffer(const MhcBuffer&) = delete;
  MhcBuffer& operator=(const MhcBuffer&) = delete;

  T* get() { return ptr_; }

  std::vector<T> Download(XPUStream stream) const {
    XPU_CHECK(xpu_wait(stream));
    std::vector<T> host(n_);
    XPU_CHECK(xpu_memcpy(host.data(), ptr_, n_ * sizeof(T), XPU_DEVICE_TO_HOST));
    return host;
  }

 private:
  T* ptr_ = nullptr;
  size_t n_ = 0;
};

class MhcKernelTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
  }

  static void TearDownTestSuite() {
    XPU_CHECK(xpu_wait(stream_));
    delete ctx_;
    XPU_CHECK(xpu_stream_destroy(stream_));
  }

  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  static XPUStream stream() { return stream_; }
  static xdnn::Context* ctx() { return ctx_; }

 private:
  inline static XPUStream stream_ = nullptr;
  inline static xdnn::Context* ctx_ = nullptr;
};

static float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static void RefMixesGemm(const std::vector<float>& x, const std::vector<float>& fn, int64_t tokens, int64_t hidden_flat,
                         int64_t mix, std::vector<float>& gemm, std::vector<float>& mean_sq) {
  gemm.assign(tokens * mix, 0.0f);
  mean_sq.assign(tokens, 0.0f);
  for (int64_t t = 0; t < tokens; ++t) {
    double sq = 0.0;
    for (int64_t k = 0; k < hidden_flat; ++k) {
      sq += static_cast<double>(x[t * hidden_flat + k]) * x[t * hidden_flat + k];
    }
    mean_sq[t] = static_cast<float>(sq / hidden_flat);
    for (int64_t j = 0; j < mix; ++j) {
      double acc = 0.0;
      for (int64_t k = 0; k < hidden_flat; ++k) {
        acc += static_cast<double>(x[t * hidden_flat + k]) * fn[j * hidden_flat + k];
      }
      gemm[t * mix + j] = static_cast<float>(acc);
    }
  }
}

static void RefHcMixes(const std::vector<float>& gemm, const std::vector<float>& mean_sq,
                       const std::vector<float>& scale, const std::vector<float>& base, int64_t tokens, int iters,
                       float rms_eps, float eps, std::vector<float>& pre, std::vector<float>& post,
                       std::vector<float>& comb) {
  pre.assign(tokens * kHc, 0.0f);
  post.assign(tokens * kHc, 0.0f);
  comb.assign(tokens * kHc * kHc, 0.0f);
  for (int64_t t = 0; t < tokens; ++t) {
    const float rms = 1.0f / std::sqrt(mean_sq[t] + rms_eps);
    std::vector<float> mixes(kMixHc);
    for (int64_t j = 0; j < kMixHc; ++j) mixes[j] = gemm[t * kMixHc + j] * rms;
    for (int64_t j = 0; j < kHc; ++j) {
      pre[t * kHc + j] = Sigmoid(mixes[j] * scale[0] + base[j]) + eps;
      post[t * kHc + j] = Sigmoid(mixes[kHc + j] * scale[1] + base[kHc + j]) * 2.0f;
    }
    float cm[kHc][kHc];
    for (int64_t j = 0; j < kHc; ++j) {
      for (int64_t k = 0; k < kHc; ++k) {
        cm[j][k] = mixes[2 * kHc + j * kHc + k] * scale[2] + base[2 * kHc + j * kHc + k];
      }
    }
    // comb = softmax(-1) + eps, then comb / (colsum + eps), then sinkhorn_iters - 1 more row/col passes.
    for (int64_t j = 0; j < kHc; ++j) {
      float row_max = cm[j][0];
      for (int64_t k = 1; k < kHc; ++k) row_max = std::max(row_max, cm[j][k]);
      float row_sum = 0.0f;
      for (int64_t k = 0; k < kHc; ++k) {
        cm[j][k] = std::exp(cm[j][k] - row_max);
        row_sum += cm[j][k];
      }
      for (int64_t k = 0; k < kHc; ++k) cm[j][k] = cm[j][k] / row_sum + eps;
    }
    for (int64_t k = 0; k < kHc; ++k) {
      float col_sum = 0.0f;
      for (int64_t j = 0; j < kHc; ++j) col_sum += cm[j][k];
      for (int64_t j = 0; j < kHc; ++j) cm[j][k] = cm[j][k] / (col_sum + eps);
    }
    for (int it = 0; it < iters - 1; ++it) {
      for (int64_t j = 0; j < kHc; ++j) {
        float row_sum = 0.0f;
        for (int64_t k = 0; k < kHc; ++k) row_sum += cm[j][k];
        for (int64_t k = 0; k < kHc; ++k) cm[j][k] = cm[j][k] / (row_sum + eps);
      }
      for (int64_t k = 0; k < kHc; ++k) {
        float col_sum = 0.0f;
        for (int64_t j = 0; j < kHc; ++j) col_sum += cm[j][k];
        for (int64_t j = 0; j < kHc; ++j) cm[j][k] = cm[j][k] / (col_sum + eps);
      }
    }
    for (int64_t j = 0; j < kHc; ++j) {
      for (int64_t k = 0; k < kHc; ++k) comb[t * kHc * kHc + j * kHc + k] = cm[j][k];
    }
  }
}

static void RefPreWeightedSum(const std::vector<float>& res, const std::vector<float>& pre, int64_t tokens,
                              int64_t hidden, const std::vector<float>* w, float eps, std::vector<float>& out) {
  out.assign(tokens * hidden, 0.0f);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t h = 0; h < hidden; ++h) {
      float acc = 0.0f;
      for (int64_t i = 0; i < kHc; ++i) acc += pre[t * kHc + i] * res[(t * kHc + i) * hidden + h];
      out[t * hidden + h] = acc;
    }
    if (w != nullptr) {
      // The collapse is rounded to BF16 before RMSNorm.
      for (int64_t h = 0; h < hidden; ++h) {
        out[t * hidden + h] = kunlun_host::HalfToFp32<bfloat16>(kunlun_host::Fp32ToBf16Rounded(out[t * hidden + h]));
      }
      double sq = 0.0;
      for (int64_t h = 0; h < hidden; ++h) sq += static_cast<double>(out[t * hidden + h]) * out[t * hidden + h];
      const float rstd = static_cast<float>(1.0 / std::sqrt(sq / hidden + eps));
      for (int64_t h = 0; h < hidden; ++h) out[t * hidden + h] = out[t * hidden + h] * rstd * (*w)[h];
    }
  }
}

static void RefPostFusion(const std::vector<float>& x, const std::vector<float>& res, const std::vector<float>& post,
                          const std::vector<float>& comb, int64_t tokens, int64_t hidden, std::vector<float>& out) {
  out.assign(tokens * kHc * hidden, 0.0f);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t i = 0; i < kHc; ++i) {
      for (int64_t h = 0; h < hidden; ++h) {
        float acc = post[t * kHc + i] * x[t * hidden + h];
        for (int64_t j = 0; j < kHc; ++j) {
          acc += comb[t * kHc * kHc + j * kHc + i] * res[(t * kHc + j) * hidden + h];
        }
        out[(t * kHc + i) * hidden + h] = acc;
      }
    }
  }
}

static void RefHead(const std::vector<float>& res, const std::vector<float>& gemm_hc, const std::vector<float>& scale,
                    const std::vector<float>& base, int64_t tokens, int64_t hidden, float rms_eps, float eps,
                    std::vector<float>& out) {
  out.assign(tokens * hidden, 0.0f);
  for (int64_t t = 0; t < tokens; ++t) {
    double sq = 0.0;
    for (int64_t k = 0; k < kHc * hidden; ++k) {
      const double v = res[t * kHc * hidden + k];
      sq += v * v;
    }
    const float rms = static_cast<float>(1.0 / std::sqrt(sq / (kHc * hidden) + rms_eps));
    for (int64_t j = 0; j < kHc; ++j) {
      const float pre = Sigmoid(gemm_hc[t * kHc + j] * rms * scale[0] + base[j]) + eps;
      for (int64_t h = 0; h < hidden; ++h) {
        out[t * hidden + h] += pre * res[(t * kHc + j) * hidden + h];
      }
    }
  }
}

TEST_F(MhcKernelTest, MixesGemmAndMeanSquareWithMixedRowMagnitudes) {
  // Production prefill shape. Large BOS residuals must not pollute the reduction
  // of ordinary token rows (the SDK's contiguous-axis reduction can do this).
  constexpr int64_t tokens = 668, hidden_flat = 20480;
  std::mt19937 rng(29);
  auto residual = RandomBf16(rng, tokens * hidden_flat, 3.0f);
  for (int64_t t : {0, 2, 10}) {
    for (int64_t k = 0; k < hidden_flat; ++k) {
      auto& value = residual[t * hidden_flat + k];
      value = kunlun_host::Fp32ToBf16Rounded(kunlun_host::HalfToFp32<bfloat16>(value) * 10000.0f);
    }
  }
  auto x = HalfToFloat<bfloat16>(residual);
  const auto residual_f16 = FloatToHalf<float16>(x);
  const auto x_f16 = HalfToFloat<float16>(residual_f16);
  auto fn = RandomFloat(rng, kMixHc * hidden_flat, 0.001f);
  MhcBuffer<uint16_t> dres(residual);
  MhcBuffer<float16> dres_f16(residual_f16);
  MhcBuffer<float> dfn(fn), dgemm(tokens * kMixHc), dms(tokens);
  for (bool use_bf16 : {true, false}) {
    SCOPED_TRACE(use_bf16 ? "bf16" : "fp16");
    for (int64_t mix_hc : {kHc, kMixHc}) {
      SCOPED_TRACE(mix_hc);
      std::vector<float> want_gemm, want_ms;
      RefMixesGemm(use_bf16 ? x : x_f16, fn, tokens, hidden_flat, mix_hc, want_gemm, want_ms);
      const int ret = use_bf16 ? XpuMhcMixesGemm<bfloat16>(ctx(), dres.get(), dfn.get(), dgemm.get(), dms.get(), tokens,
                                                           hidden_flat, mix_hc)
                               : XpuMhcMixesGemm<float16>(ctx(), dres_f16.get(), dfn.get(), dgemm.get(), dms.get(),
                                                          tokens, hidden_flat, mix_hc);
      ASSERT_EQ(ret, 0);
      auto mean_sq = dms.Download(stream());
      auto gemm = dgemm.Download(stream());
      gemm.resize(want_gemm.size());
      ExpectClose(mean_sq, want_ms, 0.0f, "mean square", 1e-5f);
      ExpectClose(gemm, want_gemm, 0.002f, "gemm", 1e-5f);
    }
  }
}

TEST_F(MhcKernelTest, PreWeightedSumMatchesReference) {
  constexpr int64_t tokens = 5, hidden = 512;
  std::mt19937 rng(13);
  auto residual = RandomBf16(rng, tokens * kHc * hidden, 1.0f);
  auto pre = RandomFloat(rng, tokens * kHc, 0.5f);
  for (auto& value : pre) value = std::fabs(value);
  MhcBuffer<uint16_t> dres(residual), dout(tokens * hidden);
  MhcBuffer<float> dpre(pre);
  ASSERT_EQ(XpuMhcPreWeightedSum<bfloat16>(ctx(), dres.get(), dpre.get(), dout.get(), tokens, hidden, kHc), 0);

  std::vector<float> want;
  RefPreWeightedSum(HalfToFloat<bfloat16>(residual), pre, tokens, hidden, nullptr, 1e-6f, want);
  ExpectClose(HalfToFloat<bfloat16>(dout.Download(stream())), want, 2e-2f, "plain collapse");
}

TEST_F(MhcKernelTest, PreStagesMatchReference) {
  constexpr int64_t tokens = 5, hidden = 512, hidden_flat = kHc * hidden;
  constexpr int iters = 20;
  constexpr float rms_eps = 1e-20f, eps = 1e-6f;
  std::mt19937 rng(23);
  auto residual = RandomBf16(rng, tokens * hidden_flat, 1.0f);
  auto weight = RandomBf16(rng, hidden, 1.0f);
  auto fn = RandomFloat(rng, kMixHc * hidden_flat, 0.05f);
  auto scale = RandomFloat(rng, 3, 1.0f);
  auto base = RandomFloat(rng, kMixHc, 0.5f);
  MhcBuffer<uint16_t> dres(residual), dw(weight), dout(tokens * hidden);
  MhcBuffer<float> dfn(fn), dscale(scale), dbase(base), dgemm(tokens * kMixHc), dms(tokens);
  MhcBuffer<float> dpre(tokens * kHc), dpost(tokens * kHc), dcomb(tokens * kHc * kHc);

  ASSERT_EQ(
      XpuMhcPreShift<bfloat16>(ctx(), dres.get(), dfn.get(), dscale.get(), dbase.get(), dgemm.get(), dms.get(),
                               dpre.get(), dpost.get(), dcomb.get(), tokens, hidden_flat, kHc, iters, rms_eps, eps),
      0);
  const auto gemm = dgemm.Download(stream());
  const auto mean_sq = dms.Download(stream());
  std::vector<float> want_gemm, want_ms, want_pre, want_post, want_comb;
  RefMixesGemm(HalfToFloat<bfloat16>(residual), fn, tokens, hidden_flat, kMixHc, want_gemm, want_ms);
  ExpectClose(gemm, want_gemm, 1e-2f, "gemm");
  ExpectClose(mean_sq, want_ms, 1e-4f, "mean square");
  // Use the device GEMM result to isolate the Sinkhorn epilogue from GEMM rounding.
  RefHcMixes(gemm, mean_sq, scale, base, tokens, iters, rms_eps, eps, want_pre, want_post, want_comb);
  ExpectClose(dpre.Download(stream()), want_pre, 1e-4f, "shifted pre");
  ExpectClose(dpost.Download(stream()), want_post, 1e-4f, "shifted post");
  ExpectClose(dcomb.Download(stream()), want_comb, 1e-4f, "shifted residual mix");

  ASSERT_EQ(XpuMhcPreWithNorm<bfloat16>(ctx(), dres.get(), dfn.get(), dscale.get(), dbase.get(), dw.get(), dgemm.get(),
                                        dms.get(), dpre.get(), dpost.get(), dcomb.get(), dout.get(), tokens,
                                        hidden_flat, kHc, iters, rms_eps, eps),
            0);
  ExpectClose(dpre.Download(stream()), want_pre, 1e-4f, "pre with norm");
  ExpectClose(dpost.Download(stream()), want_post, 1e-4f, "post with norm");
  ExpectClose(dcomb.Download(stream()), want_comb, 1e-4f, "residual mix with norm");
  std::vector<float> want;
  const auto weight_f = HalfToFloat<bfloat16>(weight);
  RefPreWeightedSum(HalfToFloat<bfloat16>(residual), want_pre, tokens, hidden, &weight_f, rms_eps, want);
  ExpectClose(HalfToFloat<bfloat16>(dout.Download(stream())), want, 5e-2f, "collapsed input with RMSNorm");
}

template <typename T>
static void CheckPostFusion(xdnn::Context* ctx, XPUStream stream) {
  SCOPED_TRACE((std::is_same_v<T, bfloat16> ? "bf16" : "fp16"));
  constexpr int64_t tokens = 6, hidden = 512;
  std::mt19937 rng(17);
  auto x = FloatToHalf<T>(RandomFloat(rng, tokens * hidden, 1.0f));
  auto residual = FloatToHalf<T>(RandomFloat(rng, tokens * kHc * hidden, 1.0f));
  auto post = RandomFloat(rng, tokens * kHc, 1.0f);
  auto comb = RandomFloat(rng, tokens * kHc * kHc, 0.5f);
  std::vector<float> want;
  RefPostFusion(HalfToFloat<T>(x), HalfToFloat<T>(residual), post, comb, tokens, hidden, want);
  MhcBuffer<T> dx(x), dres(residual), dout(residual.size());
  MhcBuffer<float> dpost(post), dcomb(comb);
  ASSERT_EQ((XpuMhcPostFusion<T, float>(ctx, dx.get(), dres.get(), dpost.get(), dcomb.get(), dout.get(), tokens, hidden,
                                        kHc)),
            0);
  const auto separate = dout.Download(stream);
  ASSERT_EQ((XpuMhcPostFusion<T, float>(ctx, dx.get(), dres.get(), dpost.get(), dcomb.get(), dres.get(), tokens, hidden,
                                        kHc)),
            0);
  const auto in_place = dres.Download(stream);
  EXPECT_EQ(in_place, separate);
  ExpectClose(HalfToFloat<T>(in_place), want, std::is_same_v<T, bfloat16> ? 5e-2f : 5e-3f, "post fusion");
}

TEST_F(MhcKernelTest, PostFusionMatchesReferenceAndAllowsInPlaceResidual) {
  CheckPostFusion<bfloat16>(ctx(), stream());
  CheckPostFusion<float16>(ctx(), stream());
}

TEST_F(MhcKernelTest, HeadBigFuseMatchesReference) {
  std::mt19937 rng(19);
  const int64_t tokens = 4;
  const int64_t hidden = 512;
  const float rms_eps = 1e-20f;
  const float eps = 1e-6f;
  auto res = RandomBf16(rng, tokens * kHc * hidden, 1.0f);
  auto gemm = RandomFloat(rng, tokens * kHc, 2.0f);
  auto scale = RandomFloat(rng, 1, 1.0f);
  auto base = RandomFloat(rng, kHc, 0.5f);

  MhcBuffer<uint16_t> dres(res), dout(tokens * hidden);
  MhcBuffer<float> dgemm(gemm), dscale(scale), dbase(base);
  ASSERT_EQ(XpuMhcHeadBigFuse<bfloat16>(ctx(), dres.get(), dgemm.get(), dscale.get(), dbase.get(), dout.get(), tokens,
                                        hidden, kHc, rms_eps, eps),
            0);
  std::vector<float> want;
  RefHead(HalfToFloat<bfloat16>(res), gemm, scale, base, tokens, hidden, rms_eps, eps, want);
  ExpectClose(HalfToFloat<bfloat16>(dout.Download(stream())), want, 5e-2f, "head big fuse");
}

TEST_F(MhcKernelTest, FloatActivationStagesThrowNotSupported) {
  EXPECT_THROW(XpuMhcMixesGemm<float>(ctx(), nullptr, nullptr, nullptr, nullptr, 1, kHc * 512, kMixHc),
               std::runtime_error);
  EXPECT_THROW(XpuMhcPreShift<float>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, 1, kHc * 512, kHc, 20, 1e-20f, 1e-6f),
               std::runtime_error);
  EXPECT_THROW(XpuMhcPreWithNorm<float>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr, 1, kHc * 512, kHc, 20, 1e-20f, 1e-6f),
               std::runtime_error);
  EXPECT_THROW(XpuMhcPreWeightedSum<float>(ctx(), nullptr, nullptr, nullptr, 1, 512, kHc, nullptr, 1e-6f),
               std::runtime_error);
  EXPECT_THROW((XpuMhcPostFusion<float, float>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, 1, 512, kHc)),
               std::runtime_error);
  EXPECT_THROW(XpuMhcPostPreWithNorm<float>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1,
                                            5120, 1e-6f),
               std::runtime_error);
  EXPECT_THROW(XpuMhcHeadBigFuse<float>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, 1, 512, kHc, 1e-6f, 1e-6f),
               std::runtime_error);
}

TEST_F(MhcKernelTest, PreStagesWithZeroTokensReturnZero) {
  EXPECT_EQ(XpuMhcPostPreWithNorm<bfloat16>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                            5120, 1e-6f),
            0);
  EXPECT_EQ(XpuMhcPostPreWithNorm<float16>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                           5120, 1e-6f),
            0);
  EXPECT_EQ(XpuMhcMixesGemm<bfloat16>(ctx(), nullptr, nullptr, nullptr, nullptr, 0, kHc * 512, kMixHc), 0);
  EXPECT_EQ(XpuMhcMixesGemm<float16>(ctx(), nullptr, nullptr, nullptr, nullptr, 0, kHc * 512, kMixHc), 0);
  EXPECT_EQ(
      XpuMhcHcMixes(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kHc, 20, 1e-20f, 1e-6f),
      0);
  EXPECT_EQ(XpuMhcPreShift<bfloat16>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, 0, kHc * 512, kHc, 20, 1e-20f, 1e-6f),
            0);
  EXPECT_EQ(XpuMhcPreWithNorm<bfloat16>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr, 0, kHc * 512, kHc, 20, 1e-20f, 1e-6f),
            0);
  EXPECT_EQ(XpuMhcPreShift<float16>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, 0, kHc * 512, kHc, 20, 1e-20f, 1e-6f),
            0);
  EXPECT_EQ(XpuMhcPreWithNorm<float16>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, 0, kHc * 512, kHc, 20, 1e-20f, 1e-6f),
            0);
}

}  // namespace ksana_llm
