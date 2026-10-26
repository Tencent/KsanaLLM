/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "layers/mhc_layer.h"
#include "test.h"
#include "utils/logger.h"

namespace ksana_llm {

// File-local test helpers: static, not an anonymous namespace (banned by the repo lint standard).
static constexpr int64_t kHcMult = 4;
static constexpr int64_t kHidden = 64;

// Round-to-nearest-even f32 -> bf16 bit pattern.
static uint16_t MhcFloatToBf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7FFF + ((u >> 16) & 1);
  return static_cast<uint16_t>(u >> 16);
}

static float MhcBf16ToFloat(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static std::vector<uint16_t> MhcRandomBf16(std::mt19937& rng, size_t n, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = MhcFloatToBf16(dist(rng));
  return v;
}

static std::vector<float> MhcBf16VecToFloat(const std::vector<uint16_t>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = MhcBf16ToFloat(v[i]);
  return out;
}

// Copies a host bf16 buffer to a fresh device tensor and waits for the copy.
static Tensor MhcUploadBf16(const std::shared_ptr<Context>& context, const std::vector<uint16_t>& host,
                            const std::vector<size_t>& shape) {
  Tensor t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, shape);
  MemcpyAsync(t.GetPtr<void>(), host.data(), host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context->device->GetMemoryManageStream());
  StreamSynchronize(context->device->GetMemoryManageStream());
  return t;
}

static std::vector<uint16_t> MhcDownloadBf16(const std::shared_ptr<Context>& context, const Tensor& t, size_t n) {
  std::vector<uint16_t> host(n);
  StreamSynchronize(context->device->GetPrimaryComputeStream());
  Memcpy(host.data(), t.GetPtr<void>(), n * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  return host;
}

// Max absolute error between device output (bf16) and a float reference.
static float MhcMaxAbsErr(const std::vector<float>& got, const std::vector<float>& want) {
  float e = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) e = std::max(e, std::fabs(got[i] - want[i]));
  return e;
}

class MhcLayerKunlunTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    // BaseLayer::Init dereferences context_->global, so the fixture must provide it (see KunlunCosSinCacheTest).
    context_->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, /*env=*/nullptr);
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = 16;
  }

  // Init parameters: rms_eps, hc_mult, sinkhorn_iters, hc_eps, hidden_dim.
  std::vector<std::any> Params(uint32_t hc_mult = kHcMult) const {
    return {std::any(1e-6f), std::any(hc_mult), std::any(uint32_t{20}), std::any(1e-6f),
            std::any(static_cast<uint32_t>(kHidden))};
  }

  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_{nullptr};
};

// Init must reject any hc_mult other than 4, the only size the Kunlun kernels are written for.
TEST_F(MhcLayerKunlunTest, InitRejectsHcMultNotFour) {
  MhcLayer layer;
  const Status status = layer.Init(Params(/*hc_mult=*/2), runtime_config_, context_, 0);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);
}

// Initial forward replicates the hidden state into each of the hc_mult residual copies. Pure copy, so exact.
TEST_F(MhcLayerKunlunTest, InitialForwardReplicatesHiddenIntoEveryCopy) {
  constexpr int64_t kTokens = 3;
  std::mt19937 rng(41);
  auto hidden_host = MhcRandomBf16(rng, kTokens * kHidden, 1.0f);

  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(), runtime_config_, context_, 0).OK());

  Tensor hidden = MhcUploadBf16(context_, hidden_host, {kTokens, kHidden});
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, kHcMult * kHidden});
  ASSERT_TRUE(layer.ForwardInitial(&hidden, &output).OK());

  auto got = MhcDownloadBf16(context_, output, kTokens * kHcMult * kHidden);
  for (int64_t t = 0; t < kTokens; ++t) {
    for (int64_t i = 0; i < kHcMult; ++i) {
      for (int64_t h = 0; h < kHidden; ++h) {
        EXPECT_EQ(got[t * kHcMult * kHidden + i * kHidden + h], hidden_host[t * kHidden + h])
            << "copy " << i << " token " << t << " col " << h;
      }
    }
  }
}

// Apply-shift collapses the residual with the previous sublayer's pre mix: out[t,h] = sum_i pre[t,i] * res[t,i,h].
// The float reference uses the same bf16-rounded residual the device reads.
TEST_F(MhcLayerKunlunTest, ApplyShiftCollapsesResidualWithPreMix) {
  constexpr int64_t kTokens = 4;
  std::mt19937 rng(43);
  auto res_host = MhcRandomBf16(rng, kTokens * kHcMult * kHidden, 1.0f);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> pre_host(kTokens * kHcMult);
  for (auto& v : pre_host) v = dist(rng);

  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(), runtime_config_, context_, 0).OK());

  Tensor residual = MhcUploadBf16(context_, res_host, {kTokens, kHcMult * kHidden});
  Tensor prev_pre(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, kHcMult});
  MemcpyAsync(prev_pre.GetPtr<void>(), pre_host.data(), pre_host.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());
  Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, kHidden});
  ASSERT_TRUE(layer.ForwardApplyShift(&residual, &prev_pre, &out).OK());

  auto res_f = MhcBf16VecToFloat(res_host);
  std::vector<float> want(kTokens * kHidden, 0.0f);
  for (int64_t t = 0; t < kTokens; ++t) {
    for (int64_t h = 0; h < kHidden; ++h) {
      float s = 0.0f;
      for (int64_t i = 0; i < kHcMult; ++i) s += pre_host[t * kHcMult + i] * res_f[(t * kHcMult + i) * kHidden + h];
      want[t * kHidden + h] = s;
    }
  }
  auto got = MhcBf16VecToFloat(MhcDownloadBf16(context_, out, kTokens * kHidden));
  // bf16 output: 2e-2 covers one-ulp rounding at these magnitudes.
  EXPECT_LT(MhcMaxAbsErr(got, want), 2e-2f);
}

// Shifted pre stage: the three outputs must have the declared shapes and finite values. h_pre is the sigmoid-gated
// mix and must lie in [0, 1]. This is a structural check only; numeric parity is covered by the kernel tests.
TEST_F(MhcLayerKunlunTest, PreShiftProducesFiniteOutputsWithDeclaredShapes) {
  constexpr int64_t kTokens = 2;
  std::mt19937 rng(47);
  const int64_t hidden_flat = kHcMult * kHidden;
  auto x_host = MhcRandomBf16(rng, kTokens * hidden_flat, 1.0f);
  // fn is [mix_hc, hidden_flat] with mix_hc = (2 + hc) * hc.
  std::vector<float> fn_full((2 + kHcMult) * kHcMult * hidden_flat);
  for (auto& v : fn_full) v = std::uniform_real_distribution<float>(-0.05f, 0.05f)(rng);
  std::vector<float> scale_host = {1.0f, 1.0f, 1.0f};
  std::vector<float> base_host((2 + kHcMult) * kHcMult, 0.0f);

  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(), runtime_config_, context_, 0).OK());

  Tensor hidden = MhcUploadBf16(context_, x_host, {kTokens, static_cast<size_t>(hidden_flat)});
  auto upload_f32 = [&](const std::vector<float>& host, std::vector<size_t> shape) {
    Tensor t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, shape);
    MemcpyAsync(t.GetPtr<void>(), host.data(), host.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return t;
  };
  Tensor fn = upload_f32(fn_full, {static_cast<size_t>((2 + kHcMult) * kHcMult), static_cast<size_t>(hidden_flat)});
  Tensor scale = upload_f32(scale_host, {3});
  Tensor base = upload_f32(base_host, {static_cast<size_t>((2 + kHcMult) * kHcMult)});
  Tensor h_pre(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, kHcMult});
  Tensor h_post(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, kHcMult});
  Tensor h_res(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, kHcMult * kHcMult});
  Tensor mix_h(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, (2 + kHcMult) * kHcMult});
  Tensor norm_buf(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens});
  ASSERT_TRUE(layer.ForwardPreShift(&hidden, &fn, &scale, &base, &h_pre, &h_post, &h_res, &mix_h, &norm_buf).OK());

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  std::vector<float> pre(kTokens * kHcMult);
  Memcpy(pre.data(), h_pre.GetPtr<void>(), pre.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
  for (float v : pre) {
    EXPECT_TRUE(std::isfinite(v));
    EXPECT_GE(v, 0.0f);
    // Upper bound is 1 + eps: the reference is pre = Sigmoid(...) + hc_eps (hc_eps = 1e-6), so a plain <= 1.0
    // would be a wrong bound. Whether the vendor kernel really adds sinkhorn_eps to pre is not verifiable from
    // this repo (libapiinfer.so is not in-tree) -- unverified. This check only catches structural errors; the
    // numeric comparison lives in PreShiftMatchesHostReference (1e-4).
    EXPECT_LE(v, 1.0f + 1e-5f);
  }
  EXPECT_EQ(h_pre.shape, (std::vector<size_t>{kTokens, kHcMult}));
  EXPECT_EQ(h_post.shape, (std::vector<size_t>{kTokens, kHcMult}));
  EXPECT_EQ(h_res.shape, (std::vector<size_t>{kTokens, kHcMult * kHcMult}));
}

// Final forward with no hc_head weights averages the expanded residual over the hc axis (GLM5-next path).
// pre = 1/hc for every copy, so out[t,h] = mean_i res[t,i,h] exactly.
TEST_F(MhcLayerKunlunTest, FinalForwardWithoutHeadWeightsAveragesOverHcAxis) {
  constexpr int64_t kTokens = 3;
  std::mt19937 rng(53);
  auto res_host = MhcRandomBf16(rng, kTokens * kHcMult * kHidden, 1.0f);

  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(), runtime_config_, context_, 0).OK());

  Tensor hidden = MhcUploadBf16(context_, res_host, {kTokens, kHcMult * kHidden});
  // No hc_head weights: FinalForwardT selects the averaging branch on fn_w.shape.empty(). Tensor() rejects an
  // explicit empty shape (tensor.cpp: "Tensor could not be created with empty shape"), so the absent weights are
  // default-constructed Tensors -- dtype TYPE_INVALID (tensor.h:93), shape empty (tensor.h:96), which the default
  // constructor leaves untouched (tensor.cpp:22) -- and that is what Mhc passes when weight_name is empty. The
  // TYPE_INVALID path also skips allocation.
  Tensor empty_fn;
  Tensor empty_scale;
  Tensor empty_base;
  Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, kHidden});
  Tensor mix_h(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1});
  Tensor norm_buf(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1});
  ASSERT_TRUE(layer.ForwardFinal(&hidden, &empty_fn, &empty_scale, &empty_base, &out, &mix_h, &norm_buf).OK());

  auto res_f = MhcBf16VecToFloat(res_host);
  std::vector<float> want(kTokens * kHidden, 0.0f);
  for (int64_t t = 0; t < kTokens; ++t) {
    for (int64_t h = 0; h < kHidden; ++h) {
      float s = 0.0f;
      for (int64_t i = 0; i < kHcMult; ++i) s += res_f[(t * kHcMult + i) * kHidden + h];
      want[t * kHidden + h] = s / static_cast<float>(kHcMult);
    }
  }
  auto got = MhcBf16VecToFloat(MhcDownloadBf16(context_, out, kTokens * kHidden));
  EXPECT_LT(MhcMaxAbsErr(got, want), 2e-2f);
}


// GLM's decode path runs PreWithNorm once per sublayer and Post once after each
// attention/FFN block; the earlier tests only covered the shifted (DeepSeek-V4.1)
// entry points and the weightless final reduce. This drives the pair the model
// actually calls, twice, so the shared scratch growth path and its reuse path
// both run.
TEST_F(MhcLayerKunlunTest, PreWithNormAndPostCoverTheGlmDecodePath) {
  constexpr int64_t kTokens = 3;
  std::mt19937 rng(61);
  const int64_t hidden_flat = kHcMult * kHidden;
  const size_t mixes = static_cast<size_t>((2 + kHcMult) * kHcMult);
  auto x_host = MhcRandomBf16(rng, kTokens * hidden_flat, 1.0f);
  auto norm_host = MhcRandomBf16(rng, kHidden, 1.0f);
  std::vector<float> fn_full(mixes * static_cast<size_t>(hidden_flat));
  for (auto& v : fn_full) v = std::uniform_real_distribution<float>(-0.05f, 0.05f)(rng);
  std::vector<float> scale_host = {1.0f, 1.0f, 1.0f};
  std::vector<float> base_host(mixes, 0.0f);

  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(), runtime_config_, context_, 0).OK());

  auto upload_f32 = [&](const std::vector<float>& host, std::vector<size_t> shape) {
    Tensor t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, shape);
    MemcpyAsync(t.GetPtr<void>(), host.data(), host.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return t;
  };
  Tensor fn = upload_f32(fn_full, {mixes, static_cast<size_t>(hidden_flat)});
  Tensor scale = upload_f32(scale_host, {3});
  Tensor base = upload_f32(base_host, {mixes});
  Tensor norm_w = MhcUploadBf16(context_, norm_host, {static_cast<size_t>(kHidden)});

  for (int pass = 0; pass < 2; ++pass) {
    Tensor hidden = MhcUploadBf16(context_, x_host, {kTokens, static_cast<size_t>(hidden_flat)});
    Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, static_cast<size_t>(kHidden)});
    Tensor mix_h(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, mixes});
    Tensor norm_buf(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens});
    Tensor h_post(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, kHcMult});
    Tensor h_res(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, kHcMult * kHcMult});

    ASSERT_TRUE(layer.ForwardPreWithNorm(&hidden, &fn, &scale, &base, &norm_w, &out, &mix_h, &norm_buf, &h_post,
                                         &h_res)
                    .OK())
        << "pass " << pass;
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    EXPECT_EQ(out.shape, (std::vector<size_t>{kTokens, static_cast<size_t>(kHidden)}));
    std::vector<float> got(kTokens * kHidden);
    Memcpy(got.data(), out.GetPtr<void>(), got.size() * sizeof(bfloat16), MEMCPY_DEVICE_TO_HOST);
    for (float v : got) {
      EXPECT_TRUE(std::isfinite(v));
    }

    // Post consumes the mix buffers PreWithNorm produced and writes the expanded
    // residual in place, so it is the second half of the same contract.
    Tensor post_out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, static_cast<size_t>(hidden_flat)});
    // Post consumes the collapsed [tokens, hidden_dim] stream (the pre output),
    // not the expanded residual input.
    ASSERT_TRUE(layer.ForwardPost(&out, &h_post, &h_res, &post_out).OK()) << "pass " << pass;
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    EXPECT_EQ(post_out.shape, (std::vector<size_t>{kTokens, static_cast<size_t>(hidden_flat)}));
    std::vector<float> post_got(kTokens * hidden_flat);
    Memcpy(post_got.data(), post_out.GetPtr<void>(), post_got.size() * sizeof(bfloat16), MEMCPY_DEVICE_TO_HOST);
    for (float v : post_got) {
      EXPECT_TRUE(std::isfinite(v));
    }
  }
}

// GLM builds the last mHC block without hc_head weights; supplying them is a call
// contract error, not a silently different reduction.
TEST_F(MhcLayerKunlunTest, FinalForwardRejectsHeadWeights) {
  constexpr int64_t kTokens = 1;
  const int64_t hidden_flat = kHcMult * kHidden;
  std::mt19937 rng(67);
  auto x_host = MhcRandomBf16(rng, kTokens * hidden_flat, 1.0f);
  std::vector<float> fn_full(static_cast<size_t>(hidden_flat), 0.1f);
  std::vector<float> scale_host = {1.0f, 1.0f, 1.0f};
  std::vector<float> base_host(static_cast<size_t>(kHcMult * kHcMult), 0.0f);

  MhcLayer layer;
  ASSERT_TRUE(layer.Init(Params(), runtime_config_, context_, 0).OK());
  auto upload_f32 = [&](const std::vector<float>& host, std::vector<size_t> shape) {
    Tensor t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, shape);
    MemcpyAsync(t.GetPtr<void>(), host.data(), host.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return t;
  };
  Tensor hidden = MhcUploadBf16(context_, x_host, {kTokens, static_cast<size_t>(hidden_flat)});
  Tensor fn = upload_f32(fn_full, {1, static_cast<size_t>(hidden_flat)});
  Tensor scale = upload_f32(scale_host, {3});
  Tensor base = upload_f32(base_host, {static_cast<size_t>(kHcMult * kHcMult)});
  Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, static_cast<size_t>(kHidden)});
  Tensor mix_h(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, 1});
  Tensor norm_buf(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens});

  const Status status = layer.ForwardFinal(&hidden, &fn, &scale, &base, &out, &mix_h, &norm_buf);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);
}

}  // namespace ksana_llm
