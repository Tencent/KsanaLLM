/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
//
// int8_weight_quant_test.cpp — models/quant/kunlun_int8_weight_quant.h 的设备单测（昆仑）。
//
// 覆盖载入期 W8A8 的 **W 侧**：把 bf16/fp16 权重原地换成 INT8 + per-output-channel scale。
// 覆盖四个分支：
//   * bf16 权重量化（主路径）；
//   * fp16 权重（同一模板的另一个实例化）；
//   * 不支持的 dtype / 1-D 权重 → 返回错误（不静默跳过）；
//   * key 不存在 → no-op（调用方可以无条件按层遍历）。
//
// 数值判据（scale 的约定）：
//   `infer_ops::quant2d` 写出的 per-channel scale 就是该输出行的 **absmax**，
//   即反量化 = q * scale / 127。所以这里断言 q 的逐元素取值、max|q| == 127，
//   以及 scale == max_abs 三者；只断言前两者会漏掉"scale 差一个 127 倍"的错误。
//
// 运行：
//   ./bin/kunlun_layer_test --gtest_filter='Int8WeightQuantTest.*'

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "device/common_device.h"
#include "device/device_types.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"  // kunlun_host::Fp32ToHalf / HalfToFp32
#include "models/quant/kunlun_int8_weight_quant.h"
#include "test.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

using kunlun_host::Fp32ToHalf;
using kunlun_host::HalfToFp32;

// 4 行 32 列：行数 = 输出通道数（scale 的个数），列数 = 归约维 k。
// 列取 32 的倍数，和真实权重（k=1024+）一样对齐量化 kernel 的向量化宽度。
constexpr int64_t kRows = 4;
constexpr int64_t kCols = 32;
const char* const kWeightName = "test.weight";

// bf16 往返（host 侧是截断），让"host 参考"和"device 实际吃进去的值"是同一组数。
inline float RoundTripBf16(float v) { return HalfToFp32<bfloat16>(Fp32ToHalf<bfloat16>(v)); }

class Int8WeightQuantTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
  }

  void TearDown() override {
    if (context_ && context_->device) {
      StreamSynchronize(context_->device->GetMemoryManageStream());
    }
  }

  // host float → device 张量（target dtype 决定位宽）；返回实际落盘的（往返后的）值。
  std::vector<float> Upload(const Tensor& tensor, const std::vector<float>& host, DataType dtype) {
    std::vector<float> round_tripped(host.size());
    if (dtype == TYPE_FP16) {
      std::vector<uint16_t> bits(host.size());
      for (size_t i = 0; i < host.size(); ++i) {
        bits[i] = Fp32ToHalf<float16>(host[i]);
        round_tripped[i] = HalfToFp32<float16>(bits[i]);
      }
      Memcpy(tensor.GetPtr<void>(), bits.data(), bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
    } else {
      std::vector<uint16_t> bits(host.size());
      for (size_t i = 0; i < host.size(); ++i) {
        bits[i] = Fp32ToHalf<bfloat16>(host[i]);
        round_tripped[i] = HalfToFp32<bfloat16>(bits[i]);
      }
      Memcpy(tensor.GetPtr<void>(), bits.data(), bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
    }
    return round_tripped;
  }

  // 每行幅值不同，才能验证 scale 是 per-output-channel 而不是整张量一个。
  static std::vector<float> MakeHostWeight() {
    std::vector<float> h(static_cast<size_t>(kRows * kCols));
    for (int64_t r = 0; r < kRows; ++r) {
      for (int64_t c = 0; c < kCols; ++c) {
        const float scale = (r == 0) ? 1.0f : (r == 1 ? 0.25f : 4.0f);
        const float sign = ((r + c) % 2 == 0) ? 1.0f : -1.0f;
        h[static_cast<size_t>(r * kCols + c)] = sign * scale * static_cast<float>(c + 1) / kCols;
      }
    }
    return h;
  }

  // 校验一组已经量化好的权重：dtype/shape/scale 绑定 + 逐元素 q 值。
  void VerifyQuantized(const std::unordered_map<std::string, Tensor>& weights, const std::vector<size_t>& shape,
                       const std::vector<float>& host_ref) {
    const auto it = weights.find(kWeightName);
    ASSERT_NE(it, weights.end());
    const Tensor& q_weight = it->second;
    EXPECT_EQ(q_weight.dtype, TYPE_INT8);
    EXPECT_EQ(q_weight.shape, shape);

    const std::string scale_name = std::string(kWeightName) + ".int8_scale";
    const auto sit = weights.find(scale_name);
    ASSERT_NE(sit, weights.end()) << "per-channel scale tensor missing: " << scale_name;
    EXPECT_EQ(sit->second.dtype, TYPE_FP32);
    EXPECT_EQ(sit->second.GetElementNumber(), static_cast<size_t>(kRows));
    // `weight_scales` 是借用指针，必须指向 map 里那个张量（map 保活）。
    EXPECT_EQ(q_weight.weight_scales, &sit->second);

    std::vector<int8_t> h_q(static_cast<size_t>(kRows * kCols));
    std::vector<float> h_scale(static_cast<size_t>(kRows));
    Memcpy(h_q.data(), q_weight.GetPtr<void>(), h_q.size() * sizeof(int8_t), MEMCPY_DEVICE_TO_HOST);
    Memcpy(h_scale.data(), sit->second.GetPtr<void>(), h_scale.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

    for (int64_t r = 0; r < kRows; ++r) {
      float max_abs = 0.0f;
      for (int64_t c = 0; c < kCols; ++c) {
        max_abs = std::max(max_abs, std::fabs(host_ref[static_cast<size_t>(r * kCols + c)]));
      }
      ASSERT_GT(max_abs, 0.0f) << "row " << r << " is all zero; scale would be undefined";
      const float k = 127.0f / max_abs;

      int max_abs_q = 0;
      for (int64_t c = 0; c < kCols; ++c) {
        const size_t idx = static_cast<size_t>(r * kCols + c);
        int expect_q = static_cast<int>(std::lround(host_ref[idx] * k));
        expect_q = std::max(-127, std::min(127, expect_q));
        // ±1：round 的边界 / 设备侧舍入策略差异。
        EXPECT_NEAR(static_cast<int>(h_q[idx]), expect_q, 1) << "row=" << r << " col=" << c
                                                             << " x=" << host_ref[idx];
        max_abs_q = std::max(max_abs_q, std::abs(static_cast<int>(h_q[idx])));
      }
      // int8 量程必须被用到（否则退化成了"缩小 copy"）。
      EXPECT_EQ(max_abs_q, 127) << "row " << r << " did not use the full int8 range";

      // scale == 本行的 absmax，即反量化是 x ≈ q * scale / 127 —— 与 q = round(x*127/max_abs) 自洽。
      const float s = h_scale[static_cast<size_t>(r)];
      EXPECT_GT(s, 0.0f) << "row " << r;
      EXPECT_NEAR(s, max_abs, 1e-3f * max_abs + 1e-6f)
          << "row " << r << ": scale must be the per-output-channel absmax (dequant = q * scale / 127)";
    }
  }

 protected:
  std::shared_ptr<Context> context_{nullptr};
};

// ── bf16 权重：主路径（enable_gdn_int8 / enable_mlp_int8 / enable_lm_head_int8 都走它）──
TEST_F(Int8WeightQuantTest, QuantizesBf16WeightPerOutputChannel) {
  const std::vector<float> h_weight = MakeHostWeight();
  Tensor weight = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                         {static_cast<size_t>(kRows), static_cast<size_t>(kCols)});
  const std::vector<float> h_ref = Upload(weight, h_weight, TYPE_BF16);

  std::unordered_map<std::string, Tensor> weights;
  weights[kWeightName] = weight;

  const Status st = QuantizeWeightToInt8(context_, weights, kWeightName);
  ASSERT_TRUE(st.OK()) << st.GetMessage();
  StreamSynchronize(context_->device->GetMemoryManageStream());

  VerifyQuantized(weights, {static_cast<size_t>(kRows), static_cast<size_t>(kCols)}, h_ref);
}

// ── fp16 权重：同一模板的另一份实例化（dtype 分发分支）──
TEST_F(Int8WeightQuantTest, QuantizesFp16Weight) {
  const std::vector<float> h_weight = MakeHostWeight();
  Tensor weight = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                         {static_cast<size_t>(kRows), static_cast<size_t>(kCols)});
  const std::vector<float> h_ref = Upload(weight, h_weight, TYPE_FP16);

  std::unordered_map<std::string, Tensor> weights;
  weights[kWeightName] = weight;

  const Status st = QuantizeWeightToInt8(context_, weights, kWeightName);
  ASSERT_TRUE(st.OK()) << st.GetMessage();
  StreamSynchronize(context_->device->GetMemoryManageStream());

  VerifyQuantized(weights, {static_cast<size_t>(kRows), static_cast<size_t>(kCols)}, h_ref);
}

// ── key 不存在：静默 no-op（调用方按层无条件遍历，缺层不能报错）──
TEST_F(Int8WeightQuantTest, MissingKeyIsNoOp) {
  std::unordered_map<std::string, Tensor> weights;
  weights["other.weight"] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {2, 2});

  const Status st = QuantizeWeightToInt8(context_, weights, kWeightName);
  EXPECT_TRUE(st.OK()) << st.GetMessage();
  EXPECT_EQ(weights.count(kWeightName), 0u);
  EXPECT_EQ(weights.count(std::string(kWeightName) + ".int8_scale"), 0u);
  EXPECT_EQ(weights.size(), 1u);
}

// ── 不支持的 dtype：报错而不是静默跳过（否则调用方以为量化成功了）──
TEST_F(Int8WeightQuantTest, RejectsUnsupportedDtype) {
  std::unordered_map<std::string, Tensor> weights;
  weights[kWeightName] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                                {static_cast<size_t>(kRows), static_cast<size_t>(kCols)});

  const Status st = QuantizeWeightToInt8(context_, weights, kWeightName);
  EXPECT_FALSE(st.OK());
  EXPECT_EQ(weights[kWeightName].dtype, TYPE_FP32) << "a rejected weight must stay untouched";
}

// ── 1-D 权重：没有归约维（k），必须报错 ──
TEST_F(Int8WeightQuantTest, Rejects1DWeight) {
  std::unordered_map<std::string, Tensor> weights;
  weights[kWeightName] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kCols)});

  const Status st = QuantizeWeightToInt8(context_, weights, kWeightName);
  EXPECT_FALSE(st.OK());
  EXPECT_EQ(weights[kWeightName].dtype, TYPE_BF16);
}

}  // namespace

}  // namespace ksana_llm
