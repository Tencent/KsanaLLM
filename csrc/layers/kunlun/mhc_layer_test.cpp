/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <any>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/mhc_layer.h"
#include "test.h"

namespace ksana_llm {

static constexpr size_t kHcMult = 4;
static constexpr size_t kHidden = 64;
static constexpr size_t kHiddenFlat = kHcMult * kHidden;
static constexpr size_t kMixes = (2 + kHcMult) * kHcMult;

static std::vector<uint16_t> MhcRandomBf16(std::mt19937& rng, size_t n, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = kunlun_host::Fp32ToBf16Rounded(dist(rng));
  return v;
}

static std::vector<float> MhcBf16VecToFloat(const std::vector<uint16_t>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = kunlun_host::HalfToFp32<bfloat16>(v[i]);
  return out;
}

static void MhcExpectNear(const std::vector<float>& got, const std::vector<float>& want, float tolerance) {
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], tolerance) << "index " << i;
  }
}

class MhcLayerKunlunTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, /*env=*/nullptr);
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = 16;
  }

  // Init parameters: rms_eps, hc_mult, sinkhorn_iters, hc_eps, hidden_dim.
  std::vector<std::any> Params(uint32_t hc_mult = kHcMult, uint32_t hidden_dim = kHidden) const {
    return {1e-6f, hc_mult, uint32_t{20}, 1e-6f, hidden_dim};
  }

  template <typename T>
  Tensor Upload(const std::vector<T>& host, DataType dtype, const std::vector<size_t>& shape) {
    Tensor tensor(LOCATION_DEVICE, dtype, shape);
    MemcpyAsync(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return tensor;
  }

  template <typename T>
  std::vector<T> Download(const Tensor& tensor, size_t count) {
    std::vector<T> host(count);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    Memcpy(host.data(), tensor.GetPtr<void>(), count * sizeof(T), MEMCPY_DEVICE_TO_HOST);
    return host;
  }

  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_{nullptr};
};

// Init must reject any hc_mult other than 4, the only size the Kunlun kernels are written for.
TEST_F(MhcLayerKunlunTest, InitRejectsHcMultNotFour) {
  MhcLayer layer;
  EXPECT_THROW(layer.Init(Params(/*hc_mult=*/2), runtime_config_, context_, 0), std::runtime_error);
}

TEST_F(MhcLayerKunlunTest, PostForwardInPlaceForLongPrefillAndDecode) {
  constexpr size_t kMaxTokens = 12288, kPrefillTokens = 10742, kModelHidden = 5120, kGuardBytes = 64;
  runtime_config_.max_step_token_num = kMaxTokens;
  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(kHcMult, kModelHidden), runtime_config_, context_, 0).OK());

  Tensor hidden(LOCATION_DEVICE, TYPE_BF16, {kPrefillTokens, kModelHidden});
  Tensor residual(LOCATION_DEVICE, TYPE_BF16,
                  {kPrefillTokens * kHcMult * kModelHidden + kGuardBytes / sizeof(uint16_t)});
  residual.shape = {kPrefillTokens, kHcMult * kModelHidden};
  Tensor post(LOCATION_DEVICE, TYPE_FP32, {kPrefillTokens, kHcMult});
  Tensor comb(LOCATION_DEVICE, TYPE_FP32, {kPrefillTokens, kHcMult * kHcMult});
  const std::vector<uint8_t> guard(kGuardBytes, 0xa5);
  for (const size_t tokens : {kPrefillTokens, size_t{3}}) {
    SCOPED_TRACE(testing::Message() << "tokens=" << tokens);
    hidden.shape[0] = residual.shape[0] = post.shape[0] = comb.shape[0] = tokens;
    std::vector<uint16_t> host_x(tokens * kModelHidden), host_res(tokens * kHcMult * kModelHidden);
    std::vector<float> host_post(tokens * kHcMult), host_comb(tokens * kHcMult * kHcMult);
    for (size_t t = 0; t < tokens; ++t) {
      std::fill_n(host_x.begin() + t * kModelHidden, kModelHidden,
                  kunlun_host::Fp32ToBf16Rounded(t % 2 ? -0.5f : 0.5f));
      for (size_t j = 0; j < kHcMult; ++j) {
        std::fill_n(host_res.begin() + (t * kHcMult + j) * kModelHidden, kModelHidden,
                    kunlun_host::Fp32ToBf16Rounded(j + 1.0f));
        host_post[t * kHcMult + j] = j + 1.0f;
        for (size_t i = 0; i < kHcMult; ++i) {
          host_comb[(t * kHcMult + j) * kHcMult + i] = j == (i + 1) % kHcMult ? 1.0f : 0.25f;
        }
      }
    }
    Memcpy(hidden.GetPtr<void>(), host_x.data(), host_x.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
    Memcpy(residual.GetPtr<void>(), host_res.data(), host_res.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
    Memcpy(post.GetPtr<void>(), host_post.data(), host_post.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE);
    Memcpy(comb.GetPtr<void>(), host_comb.data(), host_comb.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE);
    const size_t residual_bytes = host_res.size() * sizeof(uint16_t);
    Memcpy(residual.GetPtr<uint8_t>() + residual_bytes, guard.data(), kGuardBytes, MEMCPY_HOST_TO_DEVICE);
    ASSERT_TRUE(layer.ForwardPost(&hidden, &post, &comb, &residual).OK());
    auto got = Download<uint16_t>(residual, host_res.size());
    for (size_t t = 0; t < tokens; ++t) {
      for (size_t i = 0; i < kHcMult; ++i) {
        const float x = t % 2 ? -0.5f : 0.5f;
        const float mixed_residual = 2.5f + 0.75f * ((i + 1) % kHcMult + 1.0f);
        const uint16_t expected = kunlun_host::Fp32ToBf16Rounded((i + 1.0f) * x + mixed_residual);
        auto begin = got.begin() + (t * kHcMult + i) * kModelHidden;
        ASSERT_TRUE(std::all_of(begin, begin + kModelHidden, [expected](uint16_t value) { return value == expected; }))
            << "token " << t << " stream " << i;
      }
    }
    std::vector<uint8_t> actual_guard(kGuardBytes);
    Memcpy(actual_guard.data(), residual.GetPtr<uint8_t>() + residual_bytes, kGuardBytes, MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(actual_guard, guard);
  }
}

TEST_F(MhcLayerKunlunTest, InitialBroadcastPreservesBitsAcrossDtypesAndShapes) {
  for (const auto dtype : {TYPE_BF16, TYPE_FP16, TYPE_FP32}) {
    runtime_config_.inter_data_type = dtype;
    for (const size_t hidden_dim : {size_t{65}, size_t{5120}}) {
      for (const size_t tokens : {size_t{0}, size_t{1}, size_t{64}}) {
        SCOPED_TRACE(testing::Message() << "dtype=" << dtype << " hidden=" << hidden_dim << " tokens=" << tokens);
        const size_t capacity = std::max(tokens, size_t{1});
        const size_t element_bytes = dtype == TYPE_FP32 ? sizeof(float) : sizeof(uint16_t);
        const size_t row_bytes = hidden_dim * element_bytes;
        std::vector<uint8_t> source(capacity * row_bytes);
        for (size_t i = 0; i < source.size(); ++i) source[i] = static_cast<uint8_t>(i * 127 + 17);
        std::vector<uint8_t> want(capacity * kHcMult * row_bytes, 0x5a);
        for (size_t t = 0; t < tokens; ++t) {
          for (size_t m = 0; m < kHcMult; ++m) {
            std::copy_n(source.begin() + t * row_bytes, row_bytes, want.begin() + (t * kHcMult + m) * row_bytes);
          }
        }
        MhcLayer mhc;
        ASSERT_TRUE(mhc.Init(Params(), runtime_config_, context_, 0).OK());
        Tensor hidden = Upload(source, dtype, {capacity, hidden_dim});
        Tensor out = Upload(std::vector<uint8_t>(want.size(), 0x5a), dtype, {capacity, kHcMult * hidden_dim});
        hidden.shape[0] = tokens;
        ASSERT_TRUE(mhc.ForwardInitial(&hidden, &out).OK());
        EXPECT_EQ(out.shape, (std::vector<size_t>{tokens, kHcMult * hidden_dim}));
        EXPECT_EQ(out.dtype, dtype);
        EXPECT_EQ(Download<uint8_t>(out, want.size()), want);
      }
    }
  }
}

// Apply-shift collapses the residual with the previous sublayer's pre mix: out[t,h] = sum_i pre[t,i] * res[t,i,h].
// The float reference uses the same bf16-rounded residual the device reads.
TEST_F(MhcLayerKunlunTest, ApplyShiftCollapsesResidualWithPreMix) {
  constexpr size_t kTokens = 4;
  std::mt19937 rng(43);
  auto res_host = MhcRandomBf16(rng, kTokens * kHiddenFlat, 1.0f);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> pre_host(kTokens * kHcMult);
  for (auto& v : pre_host) v = dist(rng);

  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(), runtime_config_, context_, 0).OK());

  Tensor residual = Upload(res_host, TYPE_BF16, {kTokens, kHiddenFlat});
  Tensor prev_pre = Upload(pre_host, TYPE_FP32, {kTokens, kHcMult});
  Tensor out(LOCATION_DEVICE, TYPE_BF16, {kTokens, kHidden});
  ASSERT_TRUE(layer.ForwardApplyShift(&residual, &prev_pre, &out).OK());

  auto res_f = MhcBf16VecToFloat(res_host);
  std::vector<float> want(kTokens * kHidden, 0.0f);
  for (size_t t = 0; t < kTokens; ++t) {
    for (size_t h = 0; h < kHidden; ++h) {
      float s = 0.0f;
      for (size_t i = 0; i < kHcMult; ++i) s += pre_host[t * kHcMult + i] * res_f[(t * kHcMult + i) * kHidden + h];
      want[t * kHidden + h] = s;
    }
  }
  auto got = MhcBf16VecToFloat(Download<uint16_t>(out, kTokens * kHidden));
  // bf16 output: 2e-2 covers one-ulp rounding at these magnitudes.
  MhcExpectNear(got, want, 2e-2f);
}

TEST_F(MhcLayerKunlunTest, PreWithNormMatchesShiftedStagesAndReusesScratch) {
  constexpr size_t kTokens = 3;
  std::mt19937 rng(47);
  auto x_host = MhcRandomBf16(rng, kTokens * kHiddenFlat, 1.0f);
  auto norm_host = MhcRandomBf16(rng, kHidden, 1.0f);
  std::vector<float> fn_host(kMixes * kHiddenFlat);
  std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
  for (auto& v : fn_host) v = dist(rng);

  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(), runtime_config_, context_, 0).OK());
  Tensor hidden = Upload(x_host, TYPE_BF16, {kTokens, kHiddenFlat});
  Tensor fn = Upload(fn_host, TYPE_FP32, {kMixes, kHiddenFlat});
  Tensor scale = Upload(std::vector<float>{1.0f, 1.0f, 1.0f}, TYPE_FP32, {3});
  Tensor base = Upload(std::vector<float>(kMixes, 0.0f), TYPE_FP32, {kMixes});
  Tensor norm_w = Upload(norm_host, TYPE_BF16, {kHidden});
  Tensor h_pre(LOCATION_DEVICE, TYPE_FP32, {kTokens, kHcMult});
  Tensor h_post(LOCATION_DEVICE, TYPE_FP32, {kTokens, kHcMult});
  Tensor h_res(LOCATION_DEVICE, TYPE_FP32, {kTokens, kHcMult * kHcMult});
  Tensor mix_h(LOCATION_DEVICE, TYPE_FP32, {kTokens, kMixes});
  Tensor norm_buf(LOCATION_DEVICE, TYPE_FP32, {kTokens});
  Tensor staged_out(LOCATION_DEVICE, TYPE_BF16, {kTokens, kHidden});
  Tensor fused_out(LOCATION_DEVICE, TYPE_BF16, {kTokens, kHidden});

  ASSERT_TRUE(layer.ForwardPreShift(&hidden, &fn, &scale, &base, &h_pre, &h_post, &h_res, &mix_h, &norm_buf).OK());
  ASSERT_TRUE(layer.ForwardApplyWithNormShift(&hidden, &h_pre, &norm_w, &staged_out).OK());
  const auto want = Download<uint16_t>(staged_out, kTokens * kHidden);
  const auto post = Download<float>(h_post, kTokens * kHcMult);
  const auto comb = Download<float>(h_res, kTokens * kHcMult * kHcMult);

  // Shifted pre changes these shapes; restore the capacity used by non-shifted pre.
  mix_h.shape = {kTokens, kMixes};
  norm_buf.shape = {kTokens};
  // Exercise allocation and reuse of the internal scratch.
  for (int pass = 0; pass < 2; ++pass) {
    SCOPED_TRACE(testing::Message() << "pass=" << pass);
    ASSERT_TRUE(
        layer.ForwardPreWithNorm(&hidden, &fn, &scale, &base, &norm_w, &fused_out, &mix_h, &norm_buf, &h_post, &h_res)
            .OK());
    EXPECT_EQ(fused_out.shape, (std::vector<size_t>{kTokens, kHidden}));
    EXPECT_EQ(Download<uint16_t>(fused_out, want.size()), want);
    MhcExpectNear(Download<float>(h_post, post.size()), post, 1e-4f);
    MhcExpectNear(Download<float>(h_res, comb.size()), comb, 1e-4f);
  }
}

TEST_F(MhcLayerKunlunTest, FinalForwardWithoutHeadWeightsAveragesOverHcAxis) {
  constexpr size_t kTokens = 3;
  std::mt19937 rng(53);
  auto res_host = MhcRandomBf16(rng, kTokens * kHiddenFlat, 1.0f);

  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(), runtime_config_, context_, 0).OK());

  Tensor hidden = Upload(res_host, TYPE_BF16, {kTokens, kHiddenFlat});
  // Default tensors represent absent hc_head weights.
  Tensor unused;
  Tensor out(LOCATION_DEVICE, TYPE_BF16, {kTokens, kHidden});
  auto res_f = MhcBf16VecToFloat(res_host);
  std::vector<float> want(kTokens * kHidden, 0.0f);
  for (size_t t = 0; t < kTokens; ++t) {
    for (size_t h = 0; h < kHidden; ++h) {
      float s = 0.0f;
      for (size_t i = 0; i < kHcMult; ++i) s += res_f[(t * kHcMult + i) * kHidden + h];
      want[t * kHidden + h] = s / static_cast<float>(kHcMult);
    }
  }
  for (const size_t tokens : {kTokens, size_t{0}}) {
    SCOPED_TRACE(testing::Message() << "tokens=" << tokens);
    hidden.shape[0] = tokens;
    ASSERT_TRUE(layer.ForwardFinal(&hidden, &unused, &unused, &unused, &out, &unused, &unused).OK());
    EXPECT_EQ(out.shape, (std::vector<size_t>{tokens, kHidden}));
    // An empty batch updates the shape and leaves the previous output untouched.
    auto got = MhcBf16VecToFloat(Download<uint16_t>(out, kTokens * kHidden));
    MhcExpectNear(got, want, 2e-2f);
  }
}

TEST_F(MhcLayerKunlunTest, FinalForwardRejectsInvalidHeadShape) {
  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(), runtime_config_, context_, 0).OK());
  Tensor hidden(LOCATION_DEVICE, TYPE_BF16, {1, kHiddenFlat});
  // A head projection must have 2 * hc_mult rows.
  Tensor fn(LOCATION_DEVICE, TYPE_FP32, {1, kHiddenFlat});
  Tensor unused;
  Tensor out(LOCATION_DEVICE, TYPE_BF16, {1, kHidden});

  EXPECT_THROW(layer.ForwardFinal(&hidden, &fn, &unused, &unused, &out, &unused, &unused), std::runtime_error);
}

}  // namespace ksana_llm
