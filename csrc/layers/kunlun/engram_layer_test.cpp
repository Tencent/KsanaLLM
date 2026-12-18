/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/engram_layer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "test.h"

namespace ksana_llm {
namespace {

constexpr size_t kTokens = 2, kHcMult = 4, kHidden = 256;

class EngramLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
    RuntimeConfig config;
    config.inter_data_type = TYPE_BF16;
    ASSERT_TRUE(layer_.Init({kTokens, kHcMult, kHidden}, config, context_, 0).OK());
    auto workspace =
        std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_BYTES, std::vector<size_t>{layer_.GetWorkspaceSize()});
    ASSERT_TRUE(layer_.SetWorkspaceBuffer(workspace).OK());
  }

  template <typename T>
  Tensor Upload(const std::vector<T>& values, DataType dtype, const std::vector<size_t>& shape) {
    Tensor tensor(LOCATION_DEVICE, dtype, shape);
    Memcpy(tensor.GetPtr<void>(), values.data(), values.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE);
    return tensor;
  }

  std::vector<uint16_t> Download(const Tensor& tensor) {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<uint16_t> values(tensor.GetElementNumber());
    Memcpy(values.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    return values;
  }

  std::shared_ptr<Context> context_;
  EngramLayer layer_;
};

TEST_F(EngramLayerTest, DequantAppliesPerBlockScales) {
  constexpr size_t kBlockSize = 32, kElements = 2 * kHidden;
  const uint8_t fp8_values[] = {0x38, 0xc0, 0x30, 0x3c};  // 1, -2, 0.5, 1.5 in E4M3.
  const float values[] = {1.0f, -2.0f, 0.5f, 1.5f};
  std::vector<uint8_t> data(kElements), scales(kElements / kBlockSize);
  std::vector<uint16_t> expected(kElements);
  for (size_t b = 0; b < scales.size(); ++b) scales[b] = 125 + b % 5;
  for (size_t i = 0; i < kElements; ++i) {
    data[i] = fp8_values[i % 4];
    const float scale = std::ldexp(1.0f, static_cast<int>(scales[i / kBlockSize]) - 127);
    expected[i] = kunlun_host::Fp32ToBf16Rounded(values[i % 4] * scale);
  }
  Tensor input = Upload(data, TYPE_FP8_E4M3, {2, kHidden});
  Tensor scale = Upload(scales, TYPE_FP8_E8M0, {2, kHidden / kBlockSize});
  Tensor output(LOCATION_DEVICE, TYPE_BF16, {2, kHidden});

  ASSERT_TRUE(layer_
                  .Dequant(input.GetPtr<void>(), scale.GetPtr<void>(), output.GetPtr<void>(), kElements, kBlockSize,
                           context_->device->GetPrimaryComputeStream())
                  .OK());
  EXPECT_EQ(Download(output), expected);
}

TEST_F(EngramLayerTest, CastF16ToBf16RoundsValues) {
  // Include BF16 halfway values to exercise rounding to even.
  const std::vector<float> values = {0.0f, 1.0f, -2.0f, 0.5f, 1.00390625f, 1.01171875f, -1.00390625f, 64.5f};
  std::vector<uint16_t> input(values.size()), expected(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    input[i] = kunlun_host::Fp32ToHalf<float16>(values[i]);
    expected[i] = kunlun_host::Fp32ToBf16Rounded(values[i]);
  }
  Tensor source = Upload(input, TYPE_FP16, {values.size()});
  Tensor output(LOCATION_DEVICE, TYPE_BF16, {values.size()});

  ASSERT_TRUE(layer_
                  .CastF16ToBf16(source.GetPtr<void>(), output.GetPtr<void>(), values.size(),
                                 context_->device->GetPrimaryComputeStream())
                  .OK());
  EXPECT_EQ(Download(output), expected);
}

TEST_F(EngramLayerTest, GateMatchesReferenceAndPreservesImageRowsInPlace) {
  constexpr float kEps = 1e-6f;
  constexpr int32_t kImageTokenId = 7;
  std::vector<uint16_t> residual(kTokens * kHcMult * kHidden), kv(kTokens * (kHcMult + 1) * kHidden);
  std::vector<uint16_t> q_weight(kHcMult * kHidden), k_weight(q_weight.size());
  std::vector<float> expected(residual.size());
  for (size_t t = 0; t < kTokens; ++t) {
    for (size_t c = 0; c < kHcMult; ++c) {
      const float r = (t + 1) * (c + 1) * 0.25f;
      const float key = (t + 1) * (c % 2 ? -0.5f : 0.5f);
      const float qw = (c + 1) * 0.25f, kw = 0.5f;
      // Constant rows reduce the RMS-normalized dot product to a scalar reference.
      const float score = std::sqrt(static_cast<float>(kHidden)) * r * key * qw * kw / std::sqrt(r * r + kEps) /
                          std::sqrt(key * key + kEps);
      const float gate = 1.0f / (1.0f + std::exp(-std::copysign(std::sqrt(std::fabs(score)), score)));
      for (size_t h = 0; h < kHidden; ++h) {
        const size_t offset = (t * kHcMult + c) * kHidden + h;
        residual[offset] = kunlun_host::Fp32ToBf16Rounded(r);
        kv[(t * (kHcMult + 1) + c) * kHidden + h] = kunlun_host::Fp32ToBf16Rounded(key);
        q_weight[c * kHidden + h] = kunlun_host::Fp32ToBf16Rounded(qw);
        k_weight[c * kHidden + h] = kunlun_host::Fp32ToBf16Rounded(kw);
        expected[offset] = r + gate * (t + 1) * (h % 4 + 1) * 0.25f;
      }
    }
    for (size_t h = 0; h < kHidden; ++h) {
      kv[(t * (kHcMult + 1) + kHcMult) * kHidden + h] = kunlun_host::Fp32ToBf16Rounded((t + 1) * (h % 4 + 1) * 0.25f);
    }
  }
  Tensor hidden = Upload(residual, TYPE_BF16, {kTokens, kHcMult, kHidden});
  Tensor key_value = Upload(kv, TYPE_BF16, {kTokens, kHcMult + 1, kHidden});
  Tensor qw = Upload(q_weight, TYPE_BF16, {kHcMult, kHidden});
  Tensor kw = Upload(k_weight, TYPE_BF16, {kHcMult, kHidden});
  Tensor output(LOCATION_DEVICE, TYPE_BF16, {kTokens, kHcMult, kHidden});
  Stream& stream = context_->device->GetPrimaryComputeStream();

  ASSERT_TRUE(layer_
                  .Gate(hidden.GetPtr<void>(), key_value.GetPtr<void>(), qw.GetPtr<void>(), kw.GetPtr<void>(),
                        output.GetPtr<void>(), kTokens, kHcMult, kHidden, kEps, stream, nullptr, -1)
                  .OK());
  auto gated = Download(output);
  for (size_t i = 0; i < gated.size(); ++i) {
    EXPECT_NEAR(kunlun_host::HalfToFp32<bfloat16>(gated[i]), expected[i], 1e-2f) << "index " << i;
  }
  EXPECT_EQ(Download(hidden), residual);

  Tensor ids = Upload<int32_t>({3, kImageTokenId}, TYPE_INT32, {kTokens});
  ASSERT_TRUE(layer_
                  .Gate(hidden.GetPtr<void>(), key_value.GetPtr<void>(), qw.GetPtr<void>(), kw.GetPtr<void>(),
                        hidden.GetPtr<void>(), kTokens, kHcMult, kHidden, kEps, stream, ids.GetPtr<int32_t>(),
                        kImageTokenId)
                  .OK());
  std::copy_n(residual.begin() + kHcMult * kHidden, kHcMult * kHidden, gated.begin() + kHcMult * kHidden);
  EXPECT_EQ(Download(hidden), gated);
}

TEST_F(EngramLayerTest, LocalGateMatchesFullBatchWithUnevenAndEmptyShards) {
  for (auto [tokens, hidden] : {std::pair<size_t, size_t>{13, kHidden}, {13, 5120}, {132, 5120}, {133, 5120}}) {
    const size_t residual_width = kHcMult * hidden, kv_width = (kHcMult + 1) * hidden;
    constexpr int32_t image_token_id = 7;
    RuntimeConfig config;
    config.inter_data_type = TYPE_BF16;
    ASSERT_TRUE(layer_.Init({tokens, kHcMult, hidden}, config, context_, 0).OK());
    ASSERT_TRUE(layer_
                    .SetWorkspaceBuffer(std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_BYTES,
                                                                 std::vector<size_t>{layer_.GetWorkspaceSize()}))
                    .OK());

    auto values = [](size_t count, float phase) {
      std::vector<uint16_t> result(count);
      for (size_t i = 0; i < count; ++i) {
        result[i] = kunlun_host::Fp32ToBf16Rounded(std::sin(i * 0.17f + phase));
      }
      return result;
    };
    const auto residual = values(tokens * residual_width, 0.1f);
    Tensor kv = Upload(values(tokens * kv_width, 0.3f), TYPE_BF16, {tokens, kv_width});
    Tensor qw = Upload(values(residual_width, 0.5f), TYPE_BF16, {kHcMult, hidden});
    Tensor kw = Upload(values(residual_width, 0.7f), TYPE_BF16, {kHcMult, hidden});
    std::vector<int32_t> ids(tokens, 3);
    ids[0] = ids[4] = ids[tokens - 1] = image_token_id;
    Tensor input_ids = Upload(ids, TYPE_INT32, {tokens});
    auto& stream = context_->device->GetPrimaryComputeStream();

    for (bool masked : {false, true}) {
      Tensor full = Upload(residual, TYPE_BF16, {tokens, residual_width});
      ASSERT_TRUE(layer_
                      .Gate(full.GetPtr<void>(), kv.GetPtr<void>(), qw.GetPtr<void>(), kw.GetPtr<void>(),
                            full.GetPtr<void>(), tokens, kHcMult, hidden, 1e-6f, stream,
                            masked ? input_ids.GetPtr<int32_t>() : nullptr, image_token_id)
                      .OK());
      const auto expected = Download(full);
      for (size_t world : {size_t{4}, tokens + 3}) {
        Tensor local = Upload(residual, TYPE_BF16, {tokens, residual_width});
        const size_t shard_rows = (tokens + world - 1) / world;
        for (size_t rank = 0; rank < world; ++rank) {
          const size_t offset = std::min(rank * shard_rows, tokens);
          const size_t rows = std::min(shard_rows, tokens - offset);
          Tensor shard = local.GetView({rows, residual_width}, offset * residual_width);
          Tensor local_kv = kv.GetView({rows, kv_width}, offset * kv_width);
          ASSERT_TRUE(layer_
                          .Gate(shard.GetPtr<void>(), local_kv.GetPtr<void>(), qw.GetPtr<void>(), kw.GetPtr<void>(),
                                shard.GetPtr<void>(), rows, kHcMult, hidden, 1e-6f, stream,
                                masked ? input_ids.GetPtr<int32_t>() + offset : nullptr, image_token_id)
                          .OK());
        }
        EXPECT_EQ(Download(local), expected) << "hidden=" << hidden << " world=" << world << " masked=" << masked;
      }
    }
  }
}

}  // namespace
}  // namespace ksana_llm
