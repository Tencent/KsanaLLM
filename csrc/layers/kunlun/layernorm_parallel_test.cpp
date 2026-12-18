/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cmath>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/layernorm_layer.h"
#include "tests/test.h"
#include "utils/utils.h"

namespace ksana_llm {
namespace {

TEST(KunlunParallelNormTest, NextNContiguousAndStridedInputsMatchWeightedHostReference) {
  auto context = std::make_shared<Context>();
  context->device = std::make_shared<DeviceContext>(1);
  context->global = std::make_shared<GlobalContext>(1, 1, 8, nullptr);
  RuntimeConfig runtime;
  runtime.inter_data_type = TYPE_BF16;
  LayernormLayer layer;
  ASSERT_TRUE(layer.Init({1e-5f, NormType::RMSNORM}, runtime, context, 0).OK());
  constexpr size_t kRows = 3;
  for (size_t gap : {size_t{0}, size_t{128}}) {
    std::vector<Tensor> backings, inputs, weights, outputs;
    std::vector<std::vector<uint16_t>> host_inputs, host_weights;
    for (size_t width : {size_t{256}, size_t{128}}) {
      const size_t stride = width + gap;
      std::vector<uint16_t> data(kRows * stride, kunlun_host::Fp32ToBf16Rounded(8.f));
      std::vector<uint16_t> weight(width);
      for (size_t c = 0; c < width; ++c) {
        weight[c] = kunlun_host::Fp32ToBf16Rounded(0.75f + (c % 3) * 0.125f);
      }
      for (size_t r = 0; r < kRows; ++r) {
        for (size_t c = 0; c < width; ++c) {
          data[r * stride + c] = kunlun_host::Fp32ToBf16Rounded((static_cast<int>((r + c) % 5) - 2) * 0.125f);
        }
      }
      backings.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, std::vector<size_t>{kRows, stride});
      Memcpy(backings.back().GetPtr<void>(), data.data(), data.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
      inputs.push_back(backings.back().GetView({kRows, width}, 0));
      weights.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, std::vector<size_t>{width});
      Memcpy(weights.back().GetPtr<void>(), weight.data(), weight.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
      outputs.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, std::vector<size_t>{kRows, width});
      host_inputs.push_back(std::move(data));
      host_weights.push_back(std::move(weight));
    }
    ASSERT_TRUE(
        layer.Forward(&inputs[0], &weights[0], &inputs[1], &weights[1], &outputs[0], &outputs[1], 256 + gap, 128 + gap)
            .OK());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    for (size_t path = 0; path < 2; ++path) {
      const size_t width = inputs[path].shape[1];
      const size_t stride = width + gap;
      std::vector<uint16_t> actual(kRows * width);
      Memcpy(actual.data(), outputs[path].GetPtr<void>(), actual.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
      for (size_t r = 0; r < kRows; ++r) {
        double square = 0;
        for (size_t c = 0; c < width; ++c) {
          const double value = kunlun_host::HalfToFp32<bfloat16>(host_inputs[path][r * stride + c]);
          square += value * value;
        }
        const double inv = 1.0 / std::sqrt(square / width + 1e-5);
        for (size_t c = 0; c < width; ++c) {
          const double value = kunlun_host::HalfToFp32<bfloat16>(host_inputs[path][r * stride + c]);
          const double weight = kunlun_host::HalfToFp32<bfloat16>(host_weights[path][c]);
          const uint16_t expected = kunlun_host::Fp32ToBf16Rounded(static_cast<float>(value * inv * weight));
          // Compare values, not bit patterns: the encoding is sign-magnitude, so neighbouring codes across zero
          // (or a sign flip) look like a huge integer gap while two adjacent codes differ by 1 ULP in value.
          const float got = kunlun_host::HalfToFp32<bfloat16>(actual[r * width + c]);
          const float want = kunlun_host::HalfToFp32<bfloat16>(expected);
          ASSERT_TRUE(std::isfinite(got));
          const double tolerance = std::max(1.0, static_cast<double>(std::fabs(want))) * (1.0 / 128.0);
          EXPECT_NEAR(got, want, tolerance) << "path " << path << " row " << r << " col " << c << " gap " << gap;
        }
      }
    }
  }
}

}  // namespace
}  // namespace ksana_llm
