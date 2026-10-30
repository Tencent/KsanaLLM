/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// SiluMulLayer has two entry points (row-split and two-input) and a gated
// swiglu_limit variant of each; the fused MLP path the model runs picks one of
// the four, so every test here is the only caller its branch gets.

#include <algorithm>
#include <any>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <random>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/silu_mul_layer.h"
#include "test.h"

namespace ksana_llm {
namespace {

constexpr size_t kRows = 4;
constexpr size_t kCols = 8;

class SiluMulLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, /*env=*/nullptr);
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = 16;
  }

  Tensor Upload(const std::vector<float>& host, std::vector<size_t> shape) {
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, shape);
    std::vector<uint16_t> bits(host.size());
    for (size_t i = 0; i < host.size(); ++i) {
      bits[i] = kunlun_host::Fp32ToBf16Rounded(host[i]);
    }
    MemcpyAsync(tensor.GetPtr<void>(), bits.data(), bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return tensor;
  }

  std::vector<float> Download(const Tensor& tensor, size_t n) {
    std::vector<uint16_t> bits(n);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    Memcpy(bits.data(), tensor.GetPtr<void>(), n * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t wide = static_cast<uint32_t>(bits[i]) << 16;
      std::memcpy(&out[i], &wide, sizeof(wide));
    }
    return out;
  }

  static float Silu(float x) { return x / (1.0f + std::exp(-x)); }

  std::vector<float> MakeValues(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> values(n);
    for (auto& v : values) v = dist(rng);
    return values;
  }

  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_{nullptr};
};

TEST_F(SiluMulLayerTest, FusedRowSplitMultipliesSiluOfTheGateHalf) {
  SiluMulLayer layer;
  ASSERT_TRUE(layer.Init({}, runtime_config_, context_, 0).OK());

  auto host = MakeValues(kRows * 2 * kCols, 11);
  Tensor fused = Upload(host, {kRows, 2 * kCols});
  Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kRows, kCols});
  ASSERT_TRUE(layer.Forward(&fused, &out).OK());

  EXPECT_EQ(out.shape, (std::vector<size_t>{kRows, kCols}));
  const std::vector<float> got = Download(out, kRows * kCols);
  for (size_t r = 0; r < kRows; ++r) {
    for (size_t c = 0; c < kCols; ++c) {
      // The fused layout is [gate half | up half] per row; bf16 keeps ~3 decimal
      // digits, so compare with a relative tolerance.
      const float gate = host[r * 2 * kCols + c];
      const float up = host[r * 2 * kCols + kCols + c];
      const float want = Silu(gate) * up;
      EXPECT_NEAR(got[r * kCols + c], want, 1e-2f * std::max(1.0f, std::fabs(want)))
          << "row " << r << " col " << c;
    }
  }
}

TEST_F(SiluMulLayerTest, FusedRowSplitHonoursTheSwigluLimit) {
  constexpr float kLimit = 0.5f;
  SiluMulLayer layer;
  ASSERT_TRUE(layer.Init({std::any(kLimit)}, runtime_config_, context_, 0).OK());

  auto host = MakeValues(kRows * 2 * kCols, 13);
  Tensor fused = Upload(host, {kRows, 2 * kCols});
  Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kRows, kCols});
  ASSERT_TRUE(layer.Forward(&fused, &out).OK());

  const std::vector<float> got = Download(out, kRows * kCols);
  for (size_t r = 0; r < kRows; ++r) {
    for (size_t c = 0; c < kCols; ++c) {
      // The reference form clamps the gate from above only, and the up half on
      // both sides (limit_mode=1).
      const float gate = std::min(host[r * 2 * kCols + c], kLimit);
      const float up = std::clamp(host[r * 2 * kCols + kCols + c], -kLimit, kLimit);
      const float want = Silu(gate) * up;
      EXPECT_NEAR(got[r * kCols + c], want, 1e-2f * std::max(1.0f, std::fabs(want)))
          << "row " << r << " col " << c;
    }
  }
}

TEST_F(SiluMulLayerTest, SplitInputsMultiplySiluOfTheGate) {
  SiluMulLayer layer;
  ASSERT_TRUE(layer.Init({}, runtime_config_, context_, 0).OK());

  auto gate_host = MakeValues(kRows * kCols, 17);
  auto up_host = MakeValues(kRows * kCols, 19);
  Tensor gate = Upload(gate_host, {kRows, kCols});
  Tensor up = Upload(up_host, {kRows, kCols});
  Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kRows, kCols});
  ASSERT_TRUE(layer.Forward(&gate, &up, &out).OK());

  const std::vector<float> got = Download(out, kRows * kCols);
  for (size_t i = 0; i < kRows * kCols; ++i) {
    const float want = Silu(gate_host[i]) * up_host[i];
    EXPECT_NEAR(got[i], want, 1e-2f * std::max(1.0f, std::fabs(want))) << "index " << i;
  }
}

TEST_F(SiluMulLayerTest, SplitInputsHonourTheSwigluLimit) {
  constexpr float kLimit = 0.75f;
  SiluMulLayer layer;
  ASSERT_TRUE(layer.Init({std::any(kLimit)}, runtime_config_, context_, 0).OK());

  auto gate_host = MakeValues(kRows * kCols, 23);
  auto up_host = MakeValues(kRows * kCols, 29);
  Tensor gate = Upload(gate_host, {kRows, kCols});
  Tensor up = Upload(up_host, {kRows, kCols});
  Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kRows, kCols});
  ASSERT_TRUE(layer.Forward(&gate, &up, &out).OK());

  const std::vector<float> got = Download(out, kRows * kCols);
  for (size_t i = 0; i < kRows * kCols; ++i) {
    const float clamped_gate = std::min(gate_host[i], kLimit);
    const float clamped_up = std::clamp(up_host[i], -kLimit, kLimit);
    const float want = Silu(clamped_gate) * clamped_up;
    EXPECT_NEAR(got[i], want, 1e-2f * std::max(1.0f, std::fabs(want))) << "index " << i;
  }
}

}  // namespace
}  // namespace ksana_llm
