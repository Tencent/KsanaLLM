/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/mhc_layer.h"
#include "models/base/base_weight.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "modules/basic/mhc.h"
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

constexpr size_t kFusionHidden = 5120;

class BoundaryWeights : public BaseWeight {
 public:
  Tensor GetModelWeights(const std::string& name) override { return weights_map_.at(name); }
  void Add(const std::string& name, Tensor tensor) { weights_map_.emplace(name, std::move(tensor)); }
};

class MhcPostPreTest : public MhcLayerKunlunTest, public testing::WithParamInterface<size_t> {
 protected:
  void SetUp() override {
    MhcLayerKunlunTest::SetUp();
    runtime_config_.max_step_token_num = GetParam();
    config_.hidden_units = kFusionHidden;
    config_.layernorm_eps = 1e-6f;
    config_.mhc = &config_.mhc_config;
    config_.mhc_config.hc_mult = kHcMult;
    config_.mhc_config.hc_sinkhorn_iters = 20;
    config_.mhc_config.hc_eps = 1e-6f;
    config_.mhc_config.hc_use_shift = true;
  }

  void ExpectBf16Close(const Tensor& got, const Tensor& reference, double tolerance, bool exact) {
    ASSERT_EQ(got.shape, reference.shape);
    auto actual = Download<uint16_t>(got, got.GetElementNumber());
    auto expected = Download<uint16_t>(reference, reference.GetElementNumber());
    ASSERT_EQ(actual.size(), expected.size());
    if (exact) {
      EXPECT_EQ(actual, expected);
      return;
    }
    double error = 0, norm = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
      const double a = kunlun_host::HalfToFp32<bfloat16>(actual[i]);
      const double b = kunlun_host::HalfToFp32<bfloat16>(expected[i]);
      ASSERT_TRUE(std::isfinite(a));
      error += (a - b) * (a - b);
      norm += b * b;
    }
    EXPECT_LT(std::sqrt(error / std::max(norm, 1e-30)), tolerance);
  }

  std::shared_ptr<BoundaryWeights> MakeWeights() {
    auto weights = std::make_shared<BoundaryWeights>();
    for (size_t stage = 0; stage < 2; ++stage) {
      const std::string prefix = stage == 0 ? "first" : "next";
      std::vector<float> fn(kMixes * kHcMult * kFusionHidden, 0.f), base(kMixes);
      for (size_t row = 0; row < kMixes; ++row) {
        fn[row * kHcMult * kFusionHidden + (row * 71 + stage * 17) % (kHcMult * kFusionHidden)] = 0.5f;
        base[row] = 0.025f * (static_cast<float>(row) - 12.f);
      }
      std::vector<uint16_t> norm(kFusionHidden);
      for (size_t i = 0; i < norm.size(); ++i) {
        norm[i] = kunlun_host::Fp32ToBf16Rounded(stage == 0 ? 0.7f : (i % 2 ? 1.3f : -0.4f));
      }
      weights->Add(prefix + "_fn", Upload(fn, TYPE_FP32, {kMixes, kHcMult * kFusionHidden}));
      weights->Add(prefix + "_base", Upload(base, TYPE_FP32, {kMixes}));
      weights->Add(prefix + "_scale", Upload(std::vector<float>{0.1f, 0.2f, 0.3f}, TYPE_FP32, {3}));
      weights->Add(prefix + "_norm", Upload(norm, TYPE_BF16, {kFusionHidden}));
    }
    return weights;
  }

  DeepSeekV4Config config_;
  std::mt19937 rng_{20261104};
};

TEST_P(MhcPostPreTest, PostPreMatchesSeparateStagesAcrossConsecutiveBoundaries) {
  const size_t tokens = GetParam();
  SCOPED_TRACE(testing::Message() << "tokens=" << tokens);
  auto weights = MakeWeights();
  LayerCreationContext creation;
  creation.base_cfg = &config_;
  creation.context = context_;
  creation.runtime_config = runtime_config_;
  creation.base_weight = weights;
  creation.rank = 0;
  creation.workspace_mgr = std::make_shared<LayerWorkspaceManager>(0);
  BufferManager reference_manager, fused_manager;
  reference_manager.SetRank(0);
  fused_manager.SetRank(0);
  MhcBuffers reference_buffers{}, fused_buffers{};
  ASSERT_TRUE(Mhc::CreateBuffers(&reference_manager, config_.mhc_config, runtime_config_, reference_buffers).OK());
  ASSERT_TRUE(Mhc::CreateBuffers(&fused_manager, config_.mhc_config, runtime_config_, fused_buffers).OK());
  Mhc first_reference("first", creation, reference_buffers, "first_norm");
  Mhc next_reference("next", creation, reference_buffers, "next_norm");
  Mhc first_fused("first", creation, fused_buffers, "first_norm");
  Mhc next_fused("next", creation, fused_buffers, "next_norm");

  auto residual_bits = MhcRandomBf16(rng_, tokens * kHcMult * kFusionHidden, 1.f);
  std::vector<Tensor> residual_reference{Upload(residual_bits, TYPE_BF16, {tokens, kHcMult * kFusionHidden})};
  std::vector<Tensor> residual_fused{Upload(residual_bits, TYPE_BF16, {tokens, kHcMult * kFusionHidden})};
  std::vector<Tensor> scratch_reference{Tensor(LOCATION_DEVICE, TYPE_BF16, {tokens, kFusionHidden})};
  std::vector<Tensor> scratch_fused{Tensor(LOCATION_DEVICE, TYPE_BF16, {tokens, kFusionHidden})};
  // Seed the shared coefficients through the real first-sublayer identity path.
  ASSERT_TRUE(first_reference.PreShiftForwardWithNorm(residual_reference, scratch_reference, true).OK());
  ASSERT_TRUE(first_fused.PreShiftForwardWithNorm(residual_fused, scratch_fused, true).OK());
  ExpectBf16Close(scratch_fused[0], scratch_reference[0], 0, true);

  const bool eligible = tokens <= 256 || tokens >= 289;
  // Two boundaries exercise both directions, with different norm weights and
  // nonconstant stats. The fused sublayer output aliases its next normed input.
  for (size_t stage = 0; stage < 2; ++stage) {
    SCOPED_TRACE(stage);
    auto x_bits = MhcRandomBf16(rng_, tokens * kFusionHidden, 1.f);
    std::vector<Tensor> x_reference{Upload(x_bits, TYPE_BF16, {tokens, kFusionHidden})};
    std::vector<Tensor> x_fused{Upload(x_bits, TYPE_BF16, {tokens, kFusionHidden})};
    Mhc& reference = stage == 0 ? next_reference : first_reference;
    Mhc& fused = stage == 0 ? next_fused : first_fused;
    ASSERT_TRUE(reference.PostForward(x_reference, residual_reference).OK());
    ASSERT_TRUE(reference.PreShiftForwardWithNorm(residual_reference, scratch_reference, false).OK());
    ASSERT_TRUE(fused.PostPreShiftForwardWithNorm(x_fused, residual_fused).OK());
    ExpectBf16Close(residual_fused[0], residual_reference[0], 0.001, !eligible);
    ExpectBf16Close(x_fused[0], scratch_reference[0], 0.01, !eligible);
    for (auto buffers : {std::pair{fused_buffers.h_pre_buffer, reference_buffers.h_pre_buffer},
                         std::pair{fused_buffers.h_post_buffer, reference_buffers.h_post_buffer},
                         std::pair{fused_buffers.h_res_buffer, reference_buffers.h_res_buffer}}) {
      TensorBufferScope actual_scope(buffers.first, "actual coefficients");
      TensorBufferScope expected_scope(buffers.second, "reference coefficients");
      auto actual = Download<float>(actual_scope.GetTensors()[0], actual_scope.GetTensors()[0].GetElementNumber());
      auto expected =
          Download<float>(expected_scope.GetTensors()[0], expected_scope.GetTensors()[0].GetElementNumber());
      MhcExpectNear(actual, expected, 2e-4f);
    }
  }
  // The final fold must consume the last newly-published pre, without another norm.
  ASSERT_TRUE(first_reference.FinalShiftForward(residual_reference, scratch_reference).OK());
  ASSERT_TRUE(first_fused.FinalShiftForward(residual_fused, scratch_fused).OK());
  ExpectBf16Close(scratch_fused[0], scratch_reference[0], 0.01, !eligible);
}

INSTANTIATE_TEST_SUITE_P(TokenRoutes, MhcPostPreTest,
                         testing::Values(size_t{1}, size_t{256}, size_t{257}, size_t{288}, size_t{289}, size_t{320},
                                         size_t{321}, size_t{384}, size_t{511}, size_t{512}, size_t{1025}));

TEST_F(MhcLayerKunlunTest, PostPreSupportsFp16InPlace) {
  runtime_config_.inter_data_type = TYPE_FP16;
  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(kHcMult, kFusionHidden), runtime_config_, context_, 0).OK());
  for (const size_t tokens : {size_t{1}, size_t{289}}) {
    SCOPED_TRACE(tokens);
    Tensor hidden = Upload(std::vector<uint16_t>(tokens * kFusionHidden, kunlun_host::Fp32ToHalf<float16>(1.f)),
                           TYPE_FP16, {tokens, kFusionHidden});
    Tensor residual =
        Upload(std::vector<uint16_t>(tokens * kHcMult * kFusionHidden, kunlun_host::Fp32ToHalf<float16>(2.f)),
               TYPE_FP16, {tokens, kHcMult * kFusionHidden});
    Tensor norm = Upload(std::vector<uint16_t>(kFusionHidden, kunlun_host::Fp32ToHalf<float16>(0.5f)), TYPE_FP16,
                         {kFusionHidden});
    Tensor pre = Upload(std::vector<float>(tokens * kHcMult, 0.25f), TYPE_FP32, {tokens, kHcMult});
    Tensor post = Upload(std::vector<float>(tokens * kHcMult, 0.5f), TYPE_FP32, {tokens, kHcMult});
    std::vector<float> identity(tokens * kHcMult * kHcMult, 0.f);
    for (size_t t = 0; t < tokens; ++t) {
      for (size_t i = 0; i < kHcMult; ++i) identity[(t * kHcMult + i) * kHcMult + i] = 1.f;
    }
    Tensor comb = Upload(identity, TYPE_FP32, {tokens, kHcMult * kHcMult});
    ASSERT_TRUE(layer.ForwardPostApplyWithNormShift(&hidden, &pre, &post, &comb, &norm, &residual, &hidden).OK());
    EXPECT_EQ(Download<uint16_t>(residual, residual.GetElementNumber()),
              std::vector<uint16_t>(residual.GetElementNumber(), kunlun_host::Fp32ToHalf<float16>(2.5f)));
    EXPECT_EQ(Download<uint16_t>(hidden, hidden.GetElementNumber()),
              std::vector<uint16_t>(hidden.GetElementNumber(), kunlun_host::Fp32ToHalf<float16>(0.5f)));
  }
}

TEST_F(MhcLayerKunlunTest, PostPreEmptyBatchPreservesStorage) {
  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(kHcMult, kFusionHidden), runtime_config_, context_, 0).OK());
  Tensor hidden(LOCATION_DEVICE, TYPE_BF16, {1, kFusionHidden});
  Tensor norm(LOCATION_DEVICE, TYPE_BF16, {kFusionHidden});
  Tensor pre(LOCATION_DEVICE, TYPE_FP32, {1, kHcMult});
  Tensor post(LOCATION_DEVICE, TYPE_FP32, {1, kHcMult});
  Tensor comb(LOCATION_DEVICE, TYPE_FP32, {1, kHcMult * kHcMult});
  const std::vector<uint16_t> sentinel(kHcMult * kFusionHidden, 0x1234);
  Tensor residual = Upload(sentinel, TYPE_BF16, {1, kHcMult * kFusionHidden});
  hidden.shape[0] = residual.shape[0] = pre.shape[0] = post.shape[0] = comb.shape[0] = 0;
  ASSERT_TRUE(layer.ForwardPostApplyWithNormShift(&hidden, &pre, &post, &comb, &norm, &residual, &hidden).OK());
  EXPECT_EQ(hidden.shape, (std::vector<size_t>{0, kFusionHidden}));
  EXPECT_EQ(residual.shape, (std::vector<size_t>{0, kHcMult * kFusionHidden}));
  EXPECT_EQ(Download<uint16_t>(residual, sentinel.size()), sentinel);
}

}  // namespace ksana_llm
