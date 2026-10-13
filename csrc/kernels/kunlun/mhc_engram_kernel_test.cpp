/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// XPU numerical tests for the DeepSeek-V4.1 mHC and Engram kernels on Kunlun. Each test runs the Kunlun
// wrapper on device and compares it with a host reference written from the CUDA sources
// (3rdparty/LLM_kernels/csrc/kernels/nvidia/mhc/mhc_kernel.py, layers/engram_compute.h).

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <random>
#include <vector>
#include "test.h"

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/engram_kernel_wrapper.h"
#include "kernels/kunlun/mhc_kernel_wrapper.h"
#include "kernels/kunlun/quant_gemm_wrapper.h"
#include "utils/logger.h"

namespace ksana_llm {

// File-local test helpers: static, not an anonymous namespace (banned by the repo lint standard).
static constexpr int64_t kHc = 4;
static constexpr int64_t kMixHc = (2 + kHc) * kHc;  // 24
static constexpr int64_t kEngramD = 256;

// Round-to-nearest-even f32 -> bf16 bit pattern, matching the hardware cast the kernels rely on.
static uint16_t FloatToBf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7FFF + ((u >> 16) & 1);  // round-to-nearest-even
  return static_cast<uint16_t>(u >> 16);
}

static float Bf16ToFloat(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// RAII device buffer. Host data is copied in on construction; Download copies back after a sync.
template <typename T>
class DevBuf {
 public:
  explicit DevBuf(const std::vector<T>& host) : n_(host.size()) {
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&ptr_), n_ * sizeof(T), XPU_MEM_MAIN));
    XPU_CHECK(xpu_memcpy(ptr_, host.data(), n_ * sizeof(T), XPU_HOST_TO_DEVICE));
  }
  explicit DevBuf(size_t n) : DevBuf(std::vector<T>(n, T{})) {}
  ~DevBuf() { xpu_free(ptr_); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  T* get() { return ptr_; }
  const T* get() const { return ptr_; }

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

// Max absolute and relative error between two vectors, for a tolerance check with a readable failure message.
static float MaxAbsErr(const std::vector<float>& got, const std::vector<float>& want) {
  float worst = 0.0f;
  for (size_t i = 0; i < want.size(); ++i) {
    worst = std::max(worst, std::fabs(got[i] - want[i]));
  }
  return worst;
}

// Compares device output with the host reference, logs the measured max error, and fails when the reference is
// (near) all zero: a kernel that wrote nothing would otherwise pass against a zero reference.
static void ExpectClose(const std::vector<float>& got, const std::vector<float>& want, float tol,
                        const std::string& name) {
  const float worst = MaxAbsErr(got, want);
  float ref_peak = 0.0f;
  for (float v : want) ref_peak = std::max(ref_peak, std::fabs(v));
  KLLM_LOG_INFO << fmt::format("{}: max_abs_err={:.3e} tol={:.1e} ref_peak={:.3e}", name, worst, tol, ref_peak);
  EXPECT_GT(ref_peak, 1e-3f) << name << ": reference is trivially zero";
  EXPECT_LT(worst, tol) << name;
}

static std::vector<float> Bf16VecToFloat(const std::vector<uint16_t>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = Bf16ToFloat(v[i]);
  return out;
}

class MhcEngramKernelTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_current_device(&device_));
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
    XPU_CHECK(xpu_wait(stream_));
  }
  static void TearDownTestSuite() { XPU_CHECK(xpu_wait(stream_)); }

  void SetUp() override { XPU_CHECK(xpu_wait(stream_)); }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  XPUStream stream() const { return stream_; }
  xdnn::Context* ctx() const { return ctx_; }

  static int device_;
  static XPUStream stream_;
  static xdnn::Context* ctx_;
};

int MhcEngramKernelTest::device_ = 0;
XPUStream MhcEngramKernelTest::stream_ = nullptr;
xdnn::Context* MhcEngramKernelTest::ctx_ = nullptr;

// Random bf16 residual [tokens, hidden_flat] with values in [-1, 1).
static std::vector<uint16_t> RandomBf16(std::mt19937& rng, size_t n, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = FloatToBf16(dist(rng));
  return v;
}

static std::vector<float> RandomFloat(std::mt19937& rng, size_t n, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

// --- Host references -------------------------------------------------------------------------------------------

// gemm[t, j] = sum_k x[t, k] * fn[j, k];  mean_sq[t] = mean_k x[t, k]^2.
static void RefMixesGemm(const std::vector<float>& x, const std::vector<float>& fn, int64_t tokens,
                         int64_t hidden_flat, int64_t mix, std::vector<float>& gemm,
                         std::vector<float>& mean_sq) {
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

// TileLang reduce_sinkhorn: rms-rescaled mixes -> pre (sigmoid + eps), post (2 * sigmoid), comb (sinkhorn).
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

// out[t, h] = sum_i pre[t, i] * res[t, i, h], optionally RMS-normalised by w[h].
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
      double sq = 0.0;
      for (int64_t h = 0; h < hidden; ++h) sq += static_cast<double>(out[t * hidden + h]) * out[t * hidden + h];
      const float rstd = static_cast<float>(1.0 / std::sqrt(sq / hidden + eps));
      for (int64_t h = 0; h < hidden; ++h) out[t * hidden + h] = out[t * hidden + h] * rstd * (*w)[h];
    }
  }
}

// out[t, i, h] = post[t, i] * x[t, h] + sum_j comb[t, j, i] * res[t, j, h]
static void RefPostFusion(const std::vector<float>& x, const std::vector<float>& res,
                          const std::vector<float>& post, const std::vector<float>& comb, int64_t tokens,
                          int64_t hidden, std::vector<float>& out) {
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

// Head: rms from the residual itself, pre = sigmoid(mix[j] * scale + base[j]) + eps over the first hc mix columns.
static void RefHead(const std::vector<float>& res, const std::vector<float>& gemm_hc,
                    const std::vector<float>& scale, const std::vector<float>& base, int64_t tokens, int64_t hidden,
                    float rms_eps, float eps, std::vector<float>& out) {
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

// e4m3 byte -> float (normal, subnormal; NaN encodings are never generated by the tests).
static float Fp8E4m3ToFloat(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 0xF;
  const int man = b & 0x7;
  float v;
  if (exp == 0) {
    v = std::ldexp(static_cast<float>(man), -9);
  } else {
    v = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
  }
  return sign ? -v : v;
}

// --- mHC tests ---------------------------------------------------------------------------------------------------

TEST_F(MhcEngramKernelTest, MixesGemmAndMeanSquareMatchReference) {
  std::mt19937 rng(7);
  const int64_t tokens = 7;
  const int64_t hidden_flat = kHc * 512;
  auto x = RandomBf16(rng, tokens * hidden_flat, 1.0f);
  auto fn = RandomFloat(rng, kMixHc * hidden_flat, 0.05f);

  DevBuf<uint16_t> dx(x);
  DevBuf<float> dfn(fn);
  DevBuf<float> dgemm(tokens * kMixHc);
  DevBuf<float> dms(tokens);
  int ret = XpuMhcMixesGemm<bfloat16>(ctx(), dx.get(), dfn.get(), dgemm.get(), dms.get(), tokens, hidden_flat,
                                      kMixHc);
  ASSERT_EQ(ret, 0);

  std::vector<float> x_f = Bf16VecToFloat(x);
  std::vector<float> want_gemm, want_ms;
  RefMixesGemm(x_f, fn, tokens, hidden_flat, kMixHc, want_gemm, want_ms);
  ExpectClose(dgemm.Download(stream()), want_gemm, 1e-2f, "want_gemm");
  ExpectClose(dms.Download(stream()), want_ms, 1e-4f, "want_ms");
}

TEST_F(MhcEngramKernelTest, HcMixesMatchTileLangSinkhorn) {
  std::mt19937 rng(11);
  const int64_t tokens = 9;
  const int iters = 20;
  const float rms_eps = 1e-20f;
  const float eps = 1e-6f;
  auto gemm = RandomFloat(rng, tokens * kMixHc, 2.0f);
  auto ms = RandomFloat(rng, tokens, 1.0f);
  for (auto& v : ms) v = std::fabs(v) + 0.5f;  // positive mean-square
  auto scale = RandomFloat(rng, 3, 1.0f);
  auto base = RandomFloat(rng, kMixHc, 0.5f);

  DevBuf<float> dgemm(gemm), dms(ms), dscale(scale), dbase(base);
  DevBuf<float> dpre(tokens * kHc), dpost(tokens * kHc), dcomb(tokens * kHc * kHc);
  ASSERT_EQ(XpuMhcHcMixes(ctx(), dgemm.get(), dms.get(), dscale.get(), dbase.get(), dpre.get(), dpost.get(),
                          dcomb.get(), tokens, kHc, iters, rms_eps, eps),
            0);

  std::vector<float> want_pre, want_post, want_comb;
  RefHcMixes(gemm, ms, scale, base, tokens, iters, rms_eps, eps, want_pre, want_post, want_comb);
  ExpectClose(dpre.Download(stream()), want_pre, 1e-4f, "pre (sigmoid + pre_eps) mismatch");
  ExpectClose(dpost.Download(stream()), want_post, 1e-4f, "post (2 * sigmoid) mismatch");
  ExpectClose(dcomb.Download(stream()), want_comb, 1e-4f, "comb (sinkhorn) mismatch");
}

TEST_F(MhcEngramKernelTest, PreWeightedSumWithAndWithoutNormMatchReference) {
  std::mt19937 rng(13);
  const int64_t tokens = 5;
  const int64_t hidden = 512;
  auto res = RandomBf16(rng, tokens * kHc * hidden, 1.0f);
  auto pre = RandomFloat(rng, tokens * kHc, 0.5f);
  for (auto& v : pre) v = std::fabs(v);
  auto w = RandomFloat(rng, hidden, 1.0f);
  std::vector<uint16_t> w_bf16(hidden);
  for (int64_t h = 0; h < hidden; ++h) w_bf16[h] = FloatToBf16(w[h]);
  const float eps = 1e-20f;

  std::vector<float> res_f = Bf16VecToFloat(res);
  std::vector<float> w_f = Bf16VecToFloat(w_bf16);

  DevBuf<uint16_t> dres(res), dw(w_bf16);
  DevBuf<float> dpre(pre);
  DevBuf<uint16_t> dout(tokens * hidden);
  int ret2 = XpuMhcPreWeightedSum<bfloat16>(ctx(), dres.get(), dpre.get(), dout.get(), tokens, hidden, kHc);
  ASSERT_EQ(ret2, 0);
  std::vector<float> want;
  RefPreWeightedSum(res_f, pre, tokens, hidden, nullptr, eps, want);
  ExpectClose(Bf16VecToFloat(dout.Download(stream())), want, 2e-2f, "plain collapse");

  DevBuf<uint16_t> dout_n(tokens * hidden);
  int ret3 = XpuMhcPreWeightedSum<bfloat16>(ctx(), dres.get(), dpre.get(), dout_n.get(), tokens, hidden, kHc,
                                           dw.get(), eps);
  ASSERT_EQ(ret3, 0);
  RefPreWeightedSum(res_f, pre, tokens, hidden, &w_f, eps, want);
  ExpectClose(Bf16VecToFloat(dout_n.Download(stream())), want, 5e-2f, "collapse with fused RMSNorm");
}

// fp32 activations have no infer_ops kernel on Kunlun. Each stage must throw instead of silently returning.
TEST_F(MhcEngramKernelTest, FloatActivationStagesThrowNotSupported) {
  EXPECT_THROW(XpuMhcPreShift<float>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, 1, kHc * 512, kHc, 20, 1e-20f, 1e-6f),
               std::runtime_error);
  EXPECT_THROW(XpuMhcPreWithNorm<float>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, 1, kHc * 512, kHc, 20, 1e-20f, 1e-6f),
               std::runtime_error);
  EXPECT_THROW(XpuMhcPreWeightedSum<float>(ctx(), nullptr, nullptr, nullptr, 1, 512, kHc, nullptr, 1e-6f),
               std::runtime_error);
  EXPECT_THROW((XpuMhcPostFusion<float, float>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, 1, 512, kHc)),
               std::runtime_error);
  EXPECT_THROW(XpuMhcHeadBigFuse<float>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, 1, 512, kHc, 1e-6f, 1e-6f),
               std::runtime_error);
}

// num_tokens == 0 returns before any buffer is touched, so null pointers are valid here.
TEST_F(MhcEngramKernelTest, PreStagesWithZeroTokensReturnZero) {
  EXPECT_EQ(XpuMhcPreShift<bfloat16>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, 0, kHc * 512, kHc, 20, 1e-20f, 1e-6f),
            0);
  EXPECT_EQ(XpuMhcPreWithNorm<bfloat16>(ctx(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, 0, kHc * 512, kHc, 20, 1e-20f, 1e-6f),
            0);
}

// The shifted pre stage must feed the GEMM output into the mixes epilogue unchanged. The epilogue is checked against
// the host reference using the device's own gemm/mean-square output, so the 1e-4 tolerance isolates this stage.
TEST_F(MhcEngramKernelTest, PreShiftMatchesHostReference) {
  std::mt19937 rng(23);
  const int64_t tokens = 6;
  const int64_t hidden_flat = kHc * 512;
  const int iters = 20;
  const float rms_eps = 1e-20f;
  const float eps = 1e-6f;
  auto x = RandomBf16(rng, tokens * hidden_flat, 1.0f);
  auto fn = RandomFloat(rng, kMixHc * hidden_flat, 0.05f);
  auto scale = RandomFloat(rng, 3, 1.0f);
  auto base = RandomFloat(rng, kMixHc, 0.5f);

  DevBuf<uint16_t> dx(x);
  DevBuf<float> dfn(fn), dscale(scale), dbase(base);
  DevBuf<float> dgemm(tokens * kMixHc), dms(tokens);
  DevBuf<float> dpre(tokens * kHc), dpost(tokens * kHc), dcomb(tokens * kHc * kHc);
  ASSERT_EQ(XpuMhcPreShift<bfloat16>(ctx(), dx.get(), dfn.get(), dscale.get(), dbase.get(), dgemm.get(), dms.get(),
                                     dpre.get(), dpost.get(), dcomb.get(), tokens, hidden_flat, kHc, iters, rms_eps,
                                     eps),
            0);

  std::vector<float> want_gemm, want_ms;
  RefMixesGemm(Bf16VecToFloat(x), fn, tokens, hidden_flat, kMixHc, want_gemm, want_ms);
  ExpectClose(dgemm.Download(stream()), want_gemm, 1e-2f, "PreShift gemm_out");
  ExpectClose(dms.Download(stream()), want_ms, 1e-4f, "PreShift mean_sq");

  std::vector<float> want_pre, want_post, want_comb;
  RefHcMixes(dgemm.Download(stream()), dms.Download(stream()), scale, base, tokens, iters, rms_eps, eps, want_pre,
             want_post, want_comb);
  ExpectClose(dpre.Download(stream()), want_pre, 1e-4f, "PreShift h_pre");
  ExpectClose(dpost.Download(stream()), want_post, 1e-4f, "PreShift h_post");
  ExpectClose(dcomb.Download(stream()), want_comb, 1e-4f, "PreShift h_res");
}

// The non-shifted pre stage fuses the RMSNorm collapse into the same call. Its collapsed output must equal the staged
// pre-mix followed by the weighted sum, with the norm weight applied.
TEST_F(MhcEngramKernelTest, PreWithNormMatchesHostReference) {
  std::mt19937 rng(29);
  const int64_t tokens = 5;
  const int64_t hidden = 512;
  const int64_t hidden_flat = kHc * hidden;
  const int iters = 20;
  const float rms_eps = 1e-20f;
  const float eps = 1e-6f;
  auto res = RandomBf16(rng, tokens * hidden_flat, 1.0f);
  auto fn = RandomFloat(rng, kMixHc * hidden_flat, 0.05f);
  auto scale = RandomFloat(rng, 3, 1.0f);
  auto base = RandomFloat(rng, kMixHc, 0.5f);
  auto w = RandomFloat(rng, hidden, 1.0f);
  std::vector<uint16_t> w_bf16(hidden);
  for (int64_t h = 0; h < hidden; ++h) w_bf16[h] = FloatToBf16(w[h]);

  DevBuf<uint16_t> dres(res), dw(w_bf16);
  DevBuf<float> dfn(fn), dscale(scale), dbase(base);
  DevBuf<float> dgemm(tokens * kMixHc), dms(tokens);
  DevBuf<float> dpost(tokens * kHc), dcomb(tokens * kHc * kHc);
  DevBuf<uint16_t> dout(tokens * hidden);
  ASSERT_EQ(XpuMhcPreWithNorm<bfloat16>(ctx(), dres.get(), dfn.get(), dscale.get(), dbase.get(), dw.get(),
                                        dgemm.get(), dms.get(), dpost.get(), dcomb.get(), dout.get(), tokens,
                                        hidden_flat, kHc, iters, rms_eps, eps),
            0);

  std::vector<float> want_pre, want_post, want_comb, want;
  RefHcMixes(dgemm.Download(stream()), dms.Download(stream()), scale, base, tokens, iters, rms_eps, eps, want_pre,
             want_post, want_comb);
  ExpectClose(dpost.Download(stream()), want_post, 1e-4f, "PreWithNorm h_post");
  ExpectClose(dcomb.Download(stream()), want_comb, 1e-4f, "PreWithNorm h_res");

  std::vector<float> w_f = Bf16VecToFloat(w_bf16);
  RefPreWeightedSum(Bf16VecToFloat(res), want_pre, tokens, hidden, &w_f, rms_eps, want);
  ExpectClose(Bf16VecToFloat(dout.Download(stream())), want, 5e-2f, "PreWithNorm collapsed input");
}

TEST_F(MhcEngramKernelTest, PostFusionMatchesReferenceAndAllowsInPlaceResidual) {
  std::mt19937 rng(17);
  const int64_t tokens = 6;
  const int64_t hidden = 512;
  auto x = RandomBf16(rng, tokens * hidden, 1.0f);
  auto res = RandomBf16(rng, tokens * kHc * hidden, 1.0f);
  auto post = RandomFloat(rng, tokens * kHc, 1.0f);
  auto comb = RandomFloat(rng, tokens * kHc * kHc, 0.5f);

  std::vector<float> x_f = Bf16VecToFloat(x), res_f = Bf16VecToFloat(res);
  std::vector<float> want;
  RefPostFusion(x_f, res_f, post, comb, tokens, hidden, want);

  DevBuf<uint16_t> dx(x), dres(res), dout(tokens * kHc * hidden);
  DevBuf<float> dpost(post), dcomb(comb);
  int ret4 = XpuMhcPostFusion<bfloat16, float>(ctx(), dx.get(), dres.get(), dpost.get(), dcomb.get(), dout.get(),
                                              tokens, hidden, kHc);
  ASSERT_EQ(ret4, 0);
  ExpectClose(Bf16VecToFloat(dout.Download(stream())), want, 5e-2f, "out-of-place post");

  // The layer calls it with out aliasing the residual stream; the wrapper must read the residual before writing.
  int ret5 = XpuMhcPostFusion<bfloat16, float>(ctx(), dx.get(), dres.get(), dpost.get(), dcomb.get(), dres.get(),
                                              tokens, hidden, kHc);
  ASSERT_EQ(ret5, 0);
  ExpectClose(Bf16VecToFloat(dres.Download(stream())), want, 5e-2f, "in-place post (aliased residual)");
}

TEST_F(MhcEngramKernelTest, HeadBigFuseMatchesReference) {
  std::mt19937 rng(19);
  const int64_t tokens = 4;
  const int64_t hidden = 512;
  const float rms_eps = 1e-20f;
  const float eps = 1e-6f;
  auto res = RandomBf16(rng, tokens * kHc * hidden, 1.0f);
  auto gemm = RandomFloat(rng, tokens * kHc, 2.0f);
  auto scale = RandomFloat(rng, 1, 1.0f);
  auto base = RandomFloat(rng, kHc, 0.5f);

  DevBuf<uint16_t> dres(res), dout(tokens * hidden);
  DevBuf<float> dgemm(gemm), dscale(scale), dbase(base);
  int ret6 = XpuMhcHeadBigFuse<bfloat16>(ctx(), dres.get(), dgemm.get(), dscale.get(), dbase.get(), dout.get(), tokens,
                                        hidden, kHc, rms_eps, eps);
  ASSERT_EQ(ret6, 0);
  std::vector<float> want;
  RefHead(Bf16VecToFloat(res), gemm, scale, base, tokens, hidden, rms_eps, eps, want);
  ExpectClose(Bf16VecToFloat(dout.Download(stream())), want, 5e-2f, "head big fuse");
}

// --- Engram tests --------------------------------------------------------------------------------------------------

TEST_F(MhcEngramKernelTest, EngramDequantFp8UE8M0MatchesReference) {
  std::mt19937 rng(23);
  const int64_t rows = 6;
  const int64_t n = rows * kEngramD;
  std::uniform_int_distribution<int> byte_dist(0, 0xFF);
  std::vector<uint8_t> w(n), s(rows * (kEngramD / 32));
  for (auto& b : w) {
    uint8_t v = static_cast<uint8_t>(byte_dist(rng));
    // Avoid the e4m3 NaN encodings (0x7F / 0xFF).
    if ((v & 0x7F) == 0x7F) v = 0x00;
    b = v;
  }
  std::uniform_int_distribution<int> scale_dist(120, 130);  // UE8M0 exponents around 1.0
  for (auto& b : s) b = static_cast<uint8_t>(scale_dist(rng));

  DevBuf<uint8_t> dw(w), ds(s);
  DevBuf<uint16_t> dout(n);
  KunlunEngramDequant(dw.get(), ds.get(), dout.get(), n, 32, ctx());
  std::vector<float> want(n);
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t d = 0; d < kEngramD; ++d) {
      const float scale = std::ldexp(1.0f, static_cast<int>(s[r * (kEngramD / 32) + d / 32]) - 127);
      want[r * kEngramD + d] = Bf16ToFloat(FloatToBf16(Fp8E4m3ToFloat(w[r * kEngramD + d]) * scale));
    }
  }
  ExpectClose(Bf16VecToFloat(dout.Download(stream())), want, 1e-6f, "engram fp8 dequant");
}

// The geometry guards are the line between a rejected input and a silently truncated result, so each is exercised
// on its own rather than only through the happy path above.

TEST_F(MhcEngramKernelTest, EngramDequantRejectsWrongBlockSize) {
  std::vector<uint8_t> w(kEngramD), s(kEngramD / 32);
  DevBuf<uint8_t> dw(w), ds(s);
  DevBuf<uint16_t> dout(kEngramD);
  EXPECT_THROW(KunlunEngramDequant(dw.get(), ds.get(), dout.get(), kEngramD, 16, ctx()), std::runtime_error);
}

// element_num is the total value count, and the kernel infers rows as element_num / 256. A count that is not a
// multiple of 256 cannot describe whole rows; taking it would leave the remainder unprocessed without failing.
TEST_F(MhcEngramKernelTest, EngramDequantRejectsNonMultipleOfHeadDim) {
  std::vector<uint8_t> w(100), s(4);
  DevBuf<uint8_t> dw(w), ds(s);
  DevBuf<uint16_t> dout(100);
  EXPECT_THROW(KunlunEngramDequant(dw.get(), ds.get(), dout.get(), 100, 32, ctx()), std::runtime_error);
}

// The infer_ops gate has no image-token mask, so it refuses the combination outright instead of gating image
// tokens the way the CUDA kernel does. The refusal precedes the token_num early return, which is why token_num 0
// is enough to reach it.
TEST_F(MhcEngramKernelTest, EngramGateRejectsImageTokenMasking) {
  std::vector<int32_t> ids(kHc, 0);
  DevBuf<int32_t> dids(ids);
  EXPECT_THROW(KunlunEngramGate(nullptr, nullptr, nullptr, nullptr, nullptr, /*token_num=*/0, static_cast<int>(kHc),
                                static_cast<int>(kEngramD), 1e-20f, ctx(), dids.get(), /*image_token_id=*/3),
               std::runtime_error);
}

TEST_F(MhcEngramKernelTest, EngramCastF16ToBf16IsExact) {
  std::mt19937 rng(29);
  const int64_t n = 4 * kEngramD;
  auto src_f = RandomFloat(rng, n, 4.0f);
  // fp16 bit patterns from float (half precision, round-to-nearest).
  std::vector<uint16_t> src(n);
  for (int64_t i = 0; i < n; ++i) {
    float f = src_f[i];
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFF) - 127 + 15;
    uint32_t man = (u >> 13) & 0x3FF;
    uint16_t h;
    if (exp <= 0) {
      h = static_cast<uint16_t>(sign);
    } else if (exp >= 31) {
      h = static_cast<uint16_t>(sign | 0x7C00u);
    } else {
      h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | man);
    }
    src[i] = h;
  }
  DevBuf<uint16_t> dsrc(src), dout(n);
  KunlunEngramCastF16ToBf16(dsrc.get(), dout.get(), n, ctx());
  std::vector<uint16_t> got = dout.Download(stream());
  // Each fp16 value is exactly representable in fp32, and bf16 keeps 8 mantissa bits, so compare after
  // rounding the fp16 value (decoded in float) to bf16.
  for (int64_t i = 0; i < n; ++i) {
    const uint16_t h = src[i];
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t man = h & 0x3FF;
    float f;
    if (exp == 0) {
      f = std::ldexp(static_cast<float>(man), -24);
    } else {
      f = std::ldexp(1.0f + static_cast<float>(man) / 1024.0f, static_cast<int>(exp) - 15);
    }
    if (sign) f = -f;
    EXPECT_EQ(got[i], FloatToBf16(f)) << "index " << i;
  }
}

TEST_F(MhcEngramKernelTest, EngramGateMatchesReference) {
  std::mt19937 rng(31);
  const int64_t tokens = 5;
  const int64_t hidden = kEngramD;  // gate geometry: hidden_dim == head_dim == 256
  const float eps = 1e-20f;
  const float clamp = 1e-6f;
  auto residual = RandomBf16(rng, tokens * kHc * hidden, 1.0f);
  auto kv = RandomBf16(rng, tokens * (kHc + 1) * hidden, 1.0f);
  auto qw = RandomBf16(rng, kHc * hidden, 1.0f);
  auto kw = RandomBf16(rng, kHc * hidden, 1.0f);

  DevBuf<uint16_t> dres(residual), dkv(kv), dqw(qw), dkw(kw), dout(tokens * kHc * hidden);
  KunlunEngramGate(dres.get(), dkv.get(), dqw.get(), dkw.get(), dout.get(), static_cast<int>(tokens),
                   static_cast<int>(kHc), static_cast<int>(hidden), eps, ctx(), nullptr, -1);

  // Reference: per (token, copy): rstd = rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps);
  // g = sum(h * qw * key * kw) * rstd / sqrt(D); gate = sigmoid(sign(g) * sqrt(max(|g|, clamp))); out = h + gate * v.
  std::vector<float> r = Bf16VecToFloat(residual), k = Bf16VecToFloat(kv), q = Bf16VecToFloat(qw),
                     kk = Bf16VecToFloat(kw);
  std::vector<float> want(tokens * kHc * hidden);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t c = 0; c < kHc; ++c) {
      const float* h = &r[(t * kHc + c) * hidden];
      const float* key = &k[t * (kHc + 1) * hidden + c * hidden];
      const float* value = &k[t * (kHc + 1) * hidden + kHc * hidden];
      double sh = 0.0, sk = 0.0;
      for (int64_t d = 0; d < hidden; ++d) {
        sh += static_cast<double>(h[d]) * h[d];
        sk += static_cast<double>(key[d]) * key[d];
      }
      const float rstd = static_cast<float>(1.0 / std::sqrt(sh / hidden + eps) / std::sqrt(sk / hidden + eps));
      double dot = 0.0;
      for (int64_t d = 0; d < hidden; ++d) {
        dot += static_cast<double>(h[d]) * q[c * hidden + d] * key[d] * kk[c * hidden + d];
      }
      const float g = static_cast<float>(dot) * rstd / std::sqrt(static_cast<float>(hidden));
      const float mag = std::sqrt(std::max(std::fabs(g), clamp));
      const float gate = Sigmoid(g >= 0 ? mag : -mag);
      for (int64_t d = 0; d < hidden; ++d) {
        want[(t * kHc + c) * hidden + d] = h[d] + gate * value[d];
      }
    }
  }
  ExpectClose(Bf16VecToFloat(dout.Download(stream())), want, 5e-2f, "engram gate");
}

// --- wkv INT8 per-row path (Engram wkv / main-model I8 linears) ---------------------------------------------------

// The checkpoint's wkv is INT8 [n, k] with an F32 per-row scale [n, 1], dequantized as w_fp = w_int8 * scale.
// This checks XpuInt8ScaledMM computes x @ (w_int8 * scale)^T with that convention, so a scale stored as
// max_abs (x127) or as the reciprocal would show up as a large error against the float product.
TEST_F(MhcEngramKernelTest, Int8PerRowLinearMatchesFloatReference) {
  std::mt19937 rng(37);
  const int64_t m = 4;
  // Non-square so a [N, K] / [K, N] mix-up cannot pass: KunlunInt8MatMulLayer reads n = weight.shape[0] and
  // k = input.shape[1], and engram.wkv is stored [n, k] (the V4 loader never permutes it, unlike fc_use_transb
  // paths and unlike ProcessW8Weight's Permute2D).
  const int64_t n = 96;
  const int64_t k = 256;
  auto x = RandomBf16(rng, m * k, 1.0f);
  auto wf = RandomFloat(rng, n * k, 0.1f);

  // Per-row symmetric quantization: scale = max|row| / 127.
  std::vector<int8_t> w_int8(n * k);
  std::vector<float> scale_w(n);
  for (int64_t r = 0; r < n; ++r) {
    float amax = 0.0f;
    for (int64_t c = 0; c < k; ++c) amax = std::max(amax, std::fabs(wf[r * k + c]));
    scale_w[r] = amax / 127.0f;
    for (int64_t c = 0; c < k; ++c) {
      w_int8[r * k + c] = static_cast<int8_t>(std::lround(wf[r * k + c] / scale_w[r]));
    }
  }

  // CPU reference mirroring the kernel's internal path: quantize the activation per-token (absmax / 127), then
  // INT8 GEMM against the INT8 weight and dequantize both sides. The caller must NOT pre-quantize: XpuInt8ScaledMM
  // runs infer_ops::quant2d itself, so `dx` below holds the raw bf16 activation.
  std::vector<float> x_f = Bf16VecToFloat(x);
  std::vector<float> want(m * n, 0.0f);
  for (int64_t i = 0; i < m; ++i) {
    float x_amax = 0.0f;
    for (int64_t c = 0; c < k; ++c) x_amax = std::max(x_amax, std::fabs(x_f[i * k + c]));
    const float x_scale = x_amax / 127.0f;
    std::vector<int32_t> x_int8(k);
    for (int64_t c = 0; c < k; ++c) {
      x_int8[c] = static_cast<int32_t>(std::lround(x_f[i * k + c] / x_scale));
    }
    for (int64_t j = 0; j < n; ++j) {
      int64_t acc = 0;
      for (int64_t c = 0; c < k; ++c) {
        acc += static_cast<int64_t>(x_int8[c]) * static_cast<int64_t>(w_int8[j * k + c]);
      }
      // Dequantize: x_scale for the activation column, scale_w (absmax / 127) for the weight row.
      want[i * n + j] = static_cast<float>(static_cast<double>(acc) * x_scale * scale_w[j]);
    }
  }

  DevBuf<uint16_t> dx(x);
  DevBuf<int8_t> dw(w_int8);
  // The kernel takes the scale in max-abs form (dequant scale * 127); the V4 loader converts the checkpoint's
  // dequant scale once at load time, so feed the same converted values here.
  std::vector<float> scale_kernel(n);
  for (int64_t r = 0; r < n; ++r) scale_kernel[r] = scale_w[r] * 127.0f;
  DevBuf<float> dscale(scale_kernel);
  DevBuf<uint16_t> dy(m * n);
  int ret = XpuInt8ScaledMM<bfloat16>(ctx(), reinterpret_cast<const bfloat16*>(dx.get()), dw.get(), dscale.get(),
                                      reinterpret_cast<bfloat16*>(dy.get()), m, n, k, nullptr);
  ASSERT_EQ(ret, 0);
  ExpectClose(Bf16VecToFloat(dy.Download(stream())), want, 5e-2f, "int8 per-row linear");
}

}  // namespace ksana_llm
