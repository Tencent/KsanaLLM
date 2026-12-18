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
#include "kernels/kunlun/engram_kernel_wrapper.h"
#include "kernels/kunlun/quant_gemm_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "runtime/xpu_context.h"
#include "test.h"

namespace ksana_llm {

static constexpr int kHc = 4;
static constexpr int kEngramD = 256;
static constexpr float kEps = 1e-20f;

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

static void ExpectClose(const std::vector<float>& got, const std::vector<float>& want, float tolerance,
                        const char* name) {
  SCOPED_TRACE(name);
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < want.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], tolerance) << "index " << i;
  }
}

template <typename T>
class EngramBuffer {
 public:
  explicit EngramBuffer(const std::vector<T>& host) : n_(host.size()) {
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&ptr_), n_ * sizeof(T), XPU_MEM_MAIN));
    XPU_CHECK(xpu_memcpy(ptr_, host.data(), n_ * sizeof(T), XPU_HOST_TO_DEVICE));
  }
  explicit EngramBuffer(size_t n) : EngramBuffer(std::vector<T>(n, T{})) {}
  ~EngramBuffer() { xpu_free(ptr_); }
  EngramBuffer(const EngramBuffer&) = delete;
  EngramBuffer& operator=(const EngramBuffer&) = delete;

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

class EngramKernelTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
    xpu_ctx_ = xmlir_rt::getXpuKernelContext(/*useCpu=*/false);
    xpu_ctx_->set_stream(stream_, false);
  }

  // The xpytorch context retains this stream through process shutdown.
  static void TearDownTestSuite() { XPU_CHECK(xpu_wait(stream_)); }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  static XPUStream stream() { return stream_; }
  static xdnn::Context* ctx() { return ctx_; }
  static xpytorch::xpu::api::Context* xpu_ctx() { return xpu_ctx_; }

 private:
  inline static XPUStream stream_ = nullptr;
  inline static xdnn::Context* ctx_ = nullptr;
  inline static xpytorch::xpu::api::Context* xpu_ctx_ = nullptr;
};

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

static std::vector<float> RefGate(const std::vector<uint16_t>& residual, const std::vector<uint16_t>& kv,
                                  const std::vector<uint16_t>& qw, const std::vector<uint16_t>& kw, int tokens) {
  const auto r = HalfToFloat<bfloat16>(residual), k = HalfToFloat<bfloat16>(kv);
  const auto q = HalfToFloat<bfloat16>(qw), w = HalfToFloat<bfloat16>(kw);
  std::vector<float> out(residual.size());
  for (int t = 0; t < tokens; ++t) {
    for (int c = 0; c < kHc; ++c) {
      const float* h = &r[(t * kHc + c) * kEngramD];
      const float* key = &k[(t * (kHc + 1) + c) * kEngramD];
      const float* value = &k[(t * (kHc + 1) + kHc) * kEngramD];
      double sh = 0.0, sk = 0.0, dot = 0.0;
      for (int d = 0; d < kEngramD; ++d) {
        sh += static_cast<double>(h[d]) * h[d];
        sk += static_cast<double>(key[d]) * key[d];
        dot += static_cast<double>(h[d]) * q[c * kEngramD + d] * key[d] * w[c * kEngramD + d];
      }
      const float rstd = static_cast<float>(1.0 / std::sqrt(sh / kEngramD + kEps) / std::sqrt(sk / kEngramD + kEps));
      const float g = static_cast<float>(dot) * rstd / std::sqrt(static_cast<float>(kEngramD));
      const float mag = std::sqrt(std::max(std::fabs(g), 1e-6f));
      const float gate = 1.0f / (1.0f + std::exp(g >= 0 ? -mag : mag));
      for (int d = 0; d < kEngramD; ++d) out[(t * kHc + c) * kEngramD + d] = h[d] + gate * value[d];
    }
  }
  return out;
}

TEST_F(EngramKernelTest, DequantFp8UE8M0MatchesReference) {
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

  EngramBuffer<uint8_t> dw(w), ds(s);
  EngramBuffer<uint16_t> dout(n);
  KunlunEngramDequant(dw.get(), ds.get(), dout.get(), n, 32, ctx());
  std::vector<uint16_t> want(n);
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t d = 0; d < kEngramD; ++d) {
      const float scale = std::ldexp(1.0f, static_cast<int>(s[r * (kEngramD / 32) + d / 32]) - 127);
      want[r * kEngramD + d] = kunlun_host::Fp32ToBf16Rounded(Fp8E4m3ToFloat(w[r * kEngramD + d]) * scale);
    }
  }
  // The device decodes FP8 -0 as +0, so compare exact numerical values.
  ExpectClose(HalfToFloat<bfloat16>(dout.Download(stream())), HalfToFloat<bfloat16>(want), 0.0f, "fp8 dequant");
}

TEST_F(EngramKernelTest, CastF16ToBf16PreservesRoundedValues) {
  std::mt19937 rng(29);
  const auto src = FloatToHalf<float16>(RandomFloat(rng, 4 * kEngramD, 4.0f));
  EngramBuffer<float16> dsrc(src);
  EngramBuffer<uint16_t> dout(src.size());
  KunlunEngramCastF16ToBf16(dsrc.get(), dout.get(), src.size(), ctx());
  EXPECT_EQ(dout.Download(stream()), FloatToHalf<bfloat16>(HalfToFloat<float16>(src)));
}

TEST_F(EngramKernelTest, GateMatchesReferenceWithImageMaskAndAliasing) {
  constexpr int tokens = 5;
  std::mt19937 rng(31);
  auto residual = RandomBf16(rng, tokens * kHc * kEngramD, 1.0f);
  auto kv = RandomBf16(rng, tokens * (kHc + 1) * kEngramD, 1.0f);
  auto qw = RandomBf16(rng, kHc * kEngramD, 1.0f);
  auto kw = RandomBf16(rng, kHc * kEngramD, 1.0f);
  EngramBuffer<uint16_t> dres(residual), dkv(kv), dqw(qw), dkw(kw), dout(residual.size());
  KunlunEngramGate(dres.get(), dkv.get(), dqw.get(), dkw.get(), dout.get(), tokens, kHc, kEngramD, kEps, ctx(),
                   xpu_ctx());
  const auto gated = dout.Download(stream());
  ExpectClose(HalfToFloat<bfloat16>(gated), RefGate(residual, kv, qw, kw, tokens), 5e-2f, "gate");

  struct MaskCase {
    const char* name;
    std::vector<int32_t> ids;
    int32_t image_id;
  };
  const std::vector<MaskCase> cases = {
      {"mixed", {7, 3, 9, 3, 11}, 3},
      {"no images", {7, 8, 9, 10, 11}, 3},
      {"all images", {3, 3, 3, 3, 3}, 3},
      {"mask disabled", {-1, -1, -1, -1, -1}, -1},
  };
  EngramBuffer<uint8_t> workspace(residual.size() * sizeof(uint16_t) + tokens);
  for (const auto& mask : cases) {
    SCOPED_TRACE(mask.name);
    auto want = gated;
    for (int t = 0; t < tokens; ++t) {
      if (mask.image_id >= 0 && mask.ids[t] == mask.image_id) {
        std::copy_n(residual.begin() + t * kHc * kEngramD, kHc * kEngramD, want.begin() + t * kHc * kEngramD);
      }
    }
    EngramBuffer<int32_t> ids(mask.ids);
    for (const bool in_place : {false, true}) {
      SCOPED_TRACE(testing::Message() << "in_place=" << in_place);
      EngramBuffer<uint16_t> input(residual), output(residual.size());
      auto* dest = in_place ? input.get() : output.get();
      KunlunEngramGate(input.get(), dkv.get(), dqw.get(), dkw.get(), dest, tokens, kHc, kEngramD, kEps, ctx(),
                       xpu_ctx(), ids.get(), mask.image_id, mask.image_id >= 0 ? workspace.get() : nullptr);
      EXPECT_EQ(in_place ? input.Download(stream()) : output.Download(stream()), want);
      if (!in_place) {
        EXPECT_EQ(input.Download(stream()), residual);
      }
    }
  }
}

TEST_F(EngramKernelTest, WkvInt8PerRowScaleMatchesReference) {
  // Engram checkpoints store [N, K] INT8 weights with a dequant scale per row.
  constexpr int64_t m = 4, n = 96, k = 256;
  std::mt19937 rng(37);
  auto x = RandomBf16(rng, m * k, 1.0f);
  std::vector<int8_t> weights(n * k);
  std::uniform_int_distribution<int> weight_dist(-127, 127);
  for (auto& value : weights) value = static_cast<int8_t>(weight_dist(rng));
  auto scale = RandomFloat(rng, n, 0.001f);
  for (auto& value : scale) value = std::fabs(value) + 0.0001f;

  const auto x_f = HalfToFloat<bfloat16>(x);
  std::vector<float> want(m * n);
  for (int64_t i = 0; i < m; ++i) {
    float max_abs = 0.0f;
    for (int64_t c = 0; c < k; ++c) max_abs = std::max(max_abs, std::fabs(x_f[i * k + c]));
    const float x_scale = max_abs / 127.0f;
    std::vector<int32_t> quantized(k);
    for (int64_t c = 0; c < k; ++c) quantized[c] = std::lround(x_f[i * k + c] / x_scale);
    for (int64_t j = 0; j < n; ++j) {
      int32_t acc = 0;
      for (int64_t c = 0; c < k; ++c) acc += quantized[c] * weights[j * k + c];
      want[i * n + j] = acc * x_scale * scale[j];
    }
  }
  // The loader converts checkpoint dequant scales to the kernel's max-abs convention.
  for (auto& value : scale) value *= 127.0f;
  EngramBuffer<uint16_t> dx(x), dy(m * n);
  EngramBuffer<int8_t> dw(weights);
  EngramBuffer<float> dscale(scale);
  ASSERT_EQ(XpuInt8ScaledMM<bfloat16>(ctx(), dx.get(), dw.get(), dscale.get(), dy.get(), m, n, k, nullptr), 0);
  ExpectClose(HalfToFloat<bfloat16>(dy.Download(stream())), want, 5e-2f, "wkv INT8 per-row scale");
}

TEST_F(EngramKernelTest, RejectsInvalidGeometryAndMissingMaskWorkspace) {
  EXPECT_THROW(KunlunEngramDequant(nullptr, nullptr, nullptr, kEngramD, 16, ctx()), std::runtime_error);
  EXPECT_THROW(KunlunEngramDequant(nullptr, nullptr, nullptr, 100, 32, ctx()), std::runtime_error);
  EXPECT_THROW(KunlunEngramGate(nullptr, nullptr, nullptr, nullptr, nullptr, 2, 2, kEngramD, kEps, ctx(), xpu_ctx()),
               std::runtime_error);
  EngramBuffer<int32_t> ids(std::vector<int32_t>{3, 3});
  EXPECT_THROW(KunlunEngramGate(nullptr, nullptr, nullptr, nullptr, nullptr, 2, kHc, kEngramD, kEps, ctx(), xpu_ctx(),
                                ids.get(), 3, nullptr),
               std::runtime_error);
}

TEST_F(EngramKernelTest, EmptyInputsAreNoops) {
  EXPECT_NO_THROW(KunlunEngramDequant(nullptr, nullptr, nullptr, 0, 32, ctx()));
  EXPECT_NO_THROW(KunlunEngramCastF16ToBf16(nullptr, nullptr, 0, ctx()));
  EXPECT_NO_THROW(
      KunlunEngramGate(nullptr, nullptr, nullptr, nullptr, nullptr, 0, kHc, kEngramD, kEps, ctx(), xpu_ctx()));
}

}  // namespace ksana_llm
