/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/kunlun_int8_matmul_layer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "test.h"

namespace ksana_llm {
namespace {

using QuantCase = std::tuple<DataType, DataType, size_t>;

class KunlunInt8InputDtypeTest : public testing::TestWithParam<QuantCase> {};

TEST_P(KunlunInt8InputDtypeTest, QuantizesActualInputAndKeepsModelOutputDtype) {
  const auto [input_dtype, model_dtype, m] = GetParam();
  constexpr size_t k = 6144, n = 64;  // Real Engram input width.
  auto context = std::make_shared<Context>();
  context->device = std::make_shared<DeviceContext>(1);
  context->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
  RuntimeConfig config;
  config.inter_data_type = model_dtype;
  config.max_step_token_num = std::max(m, size_t{1});
  KunlunInt8MatMulLayer layer;
  ASSERT_TRUE(layer.Init({k}, config, context, 0).OK());
  auto workspace = std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_BYTES, std::vector<size_t>{layer.GetWorkspaceSize()});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(workspace).OK());

  // Allocate a trailing guard row and exercise an unaligned token count and zero tokens.
  Tensor input(LOCATION_DEVICE, input_dtype, {m, k});
  Tensor weight(LOCATION_DEVICE, TYPE_INT8, {n, k});
  Tensor scales(LOCATION_DEVICE, TYPE_FP32, {n});
  Tensor output(LOCATION_DEVICE, model_dtype, {m + 1, n});
  weight.weight_scales = &scales;
  std::vector<uint16_t> x(m * k), result((m + 1) * n, 0x5555);
  std::vector<float> x_reference(m * k), weight_scales(n);
  std::vector<int8_t> w(n * k);
  for (size_t i = 0; i < x.size(); ++i) {
    // Include FP16 values that require rounding in BF16, unlike the sampled checkpoint rows.
    const float value = static_cast<float>(static_cast<int>(i % 251) - 125) / 128.0f + 0.0009765625f;
    x[i] =
        input_dtype == TYPE_FP16 ? kunlun_host::Fp32ToHalf<float16>(value) : kunlun_host::Fp32ToHalf<bfloat16>(value);
    x_reference[i] =
        input_dtype == TYPE_FP16 ? kunlun_host::HalfToFp32<float16>(x[i]) : kunlun_host::HalfToFp32<bfloat16>(x[i]);
  }
  for (size_t j = 0; j < n; ++j) {
    weight_scales[j] = 0.125f + static_cast<float>(j % 5) / 64.0f;
    for (size_t h = 0; h < k; ++h) w[j * k + h] = static_cast<int8_t>(static_cast<int>((h + j * 13) % 127) - 63);
  }
  if (!x.empty()) Memcpy(input.GetPtr<void>(), x.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Memcpy(weight.GetPtr<void>(), w.data(), weight.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Memcpy(scales.GetPtr<void>(), weight_scales.data(), scales.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Memcpy(output.GetPtr<void>(), result.data(), result.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

  const Status status = layer.Forward(&input, &weight, &output);
  ASSERT_TRUE(status.OK()) << status.ToString();
  StreamSynchronize(context->device->GetPrimaryComputeStream());
  EXPECT_EQ(output.dtype, model_dtype);
  EXPECT_EQ(output.shape, (std::vector<size_t>{m, n}));
  Memcpy(result.data(), output.GetPtr<void>(), result.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  for (size_t j = m * n; j < result.size(); ++j) EXPECT_EQ(result[j], 0x5555) << "output guard overwritten";

  // Compare to a CPU matmul on the stored input values, allowing INT8 quantization and output rounding.
  double squared_error = 0.0, squared_reference = 0.0;
  for (size_t t = 0; t < m; ++t) {
    for (size_t j = 0; j < n; ++j) {
      double reference = 0.0;
      for (size_t h = 0; h < k; ++h) reference += x_reference[t * k + h] * w[j * k + h];
      reference *= weight_scales[j] / 127.0;
      const float actual = model_dtype == TYPE_FP16 ? kunlun_host::HalfToFp32<float16>(result[t * n + j])
                                                    : kunlun_host::HalfToFp32<bfloat16>(result[t * n + j]);
      EXPECT_TRUE(std::isfinite(actual));
      squared_error += (actual - reference) * (actual - reference);
      squared_reference += reference * reference;
    }
  }
  if (m != 0) {
    EXPECT_LT(std::sqrt(squared_error / squared_reference), 0.03);
  }

  // Explicit quantization followed by ordinary Forward must reuse the workspace even if the
  // original floating-point input changes, and preserve the model dtype and output guard.
  KunlunInt8MatMulLayer reuse_layer;
  ASSERT_TRUE(reuse_layer.Init({k, true}, config, context, 0).OK());
  ASSERT_TRUE(reuse_layer.SetWorkspaceBuffer(workspace).OK());
  Tensor quantized, input_scales;
  ASSERT_TRUE(layer.QuantizeInput(input, quantized, input_scales).OK());
  EXPECT_EQ(quantized.dtype, TYPE_INT8);
  EXPECT_EQ(quantized.shape, (std::vector<size_t>{m, k}));
  EXPECT_EQ(input_scales.dtype, TYPE_FP32);
  if (m != 0) MemsetAsync(input.GetPtr<void>(), 0, input.GetTotalBytes(), context->device->GetPrimaryComputeStream());
  EXPECT_FALSE(layer.Forward(&quantized, &weight, &output).OK());
  ASSERT_TRUE(reuse_layer.Forward(&quantized, &weight, &output).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());
  EXPECT_EQ(output.dtype, model_dtype);
  EXPECT_EQ(output.shape, (std::vector<size_t>{m, n}));
  std::vector<uint16_t> reused(result.size());
  Memcpy(reused.data(), output.GetPtr<void>(), reused.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(reused, result);
}

TEST(KunlunInt8SubviewTest, SharesDataAndScaleRowsAndRejectsWrongWorkspace) {
  constexpr size_t rows = 4, k = 128, n = 32, offset = 1, count = 2;
  auto context = std::make_shared<Context>();
  context->device = std::make_shared<DeviceContext>(1);
  context->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
  RuntimeConfig config;
  config.inter_data_type = TYPE_BF16;
  config.max_step_token_num = rows;
  KunlunInt8MatMulLayer producer, consumer, reference, wrong_workspace;
  ASSERT_TRUE(producer.Init({k, false}, config, context, 0).OK());
  ASSERT_TRUE(consumer.Init({k, true}, config, context, 0).OK());
  ASSERT_TRUE(reference.Init({k, false}, config, context, 0).OK());
  ASSERT_TRUE(wrong_workspace.Init({k, true}, config, context, 0).OK());
  auto shared = std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_BYTES, std::vector<size_t>{producer.GetWorkspaceSize()});
  auto independent =
      std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_BYTES, std::vector<size_t>{reference.GetWorkspaceSize()});
  ASSERT_TRUE(producer.SetWorkspaceBuffer(shared).OK());
  ASSERT_TRUE(consumer.SetWorkspaceBuffer(shared).OK());
  ASSERT_TRUE(reference.SetWorkspaceBuffer(independent).OK());
  ASSERT_TRUE(wrong_workspace.SetWorkspaceBuffer(independent).OK());
  Tensor input(LOCATION_DEVICE, TYPE_BF16, {rows, k});
  Tensor weight(LOCATION_DEVICE, TYPE_INT8, {n, k});
  Tensor scales(LOCATION_DEVICE, TYPE_FP32, {n});
  weight.weight_scales = &scales;
  std::vector<uint16_t> x(rows * k);
  std::vector<int8_t> w(n * k);
  std::vector<float> ws(n, 0.5f);
  for (size_t t = 0; t < rows; ++t)
    for (size_t h = 0; h < k; ++h)
      x[t * k + h] = kunlun_host::Fp32ToBf16Rounded(
          static_cast<float>(static_cast<size_t>(1) << t) * (static_cast<int>((h + t * 7) % 19) - 9) / 8.f);
  for (size_t j = 0; j < n; ++j)
    for (size_t h = 0; h < k; ++h) w[j * k + h] = static_cast<int8_t>(static_cast<int>((h * 3 + j * 5) % 11) - 5);
  Memcpy(input.GetPtr<void>(), x.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Memcpy(weight.GetPtr<void>(), w.data(), weight.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Memcpy(scales.GetPtr<void>(), ws.data(), scales.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Tensor quantized, activation_scales;
  ASSERT_TRUE(producer.QuantizeInput(input, quantized, activation_scales).OK());
  Tensor float_tail = input.GetView({count, k}, offset * k);
  Tensor int8_tail = quantized.GetView({count, k}, offset * k);
  Tensor expected(LOCATION_DEVICE, TYPE_BF16, {count, n});
  Tensor actual(LOCATION_DEVICE, TYPE_BF16, {count, n});
  ASSERT_TRUE(reference.Forward(&float_tail, &weight, &expected).OK());
  ASSERT_TRUE(consumer.Forward(&int8_tail, &weight, &actual).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());
  std::vector<uint16_t> ref(count * n), result(count * n);
  Memcpy(ref.data(), expected.GetPtr<void>(), expected.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  Memcpy(result.data(), actual.GetPtr<void>(), actual.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(result, ref);
  EXPECT_FALSE(producer.Forward(&int8_tail, &weight, &actual).OK());
  EXPECT_FALSE(wrong_workspace.Forward(&int8_tail, &weight, &actual).OK());
  Tensor misaligned = quantized.GetView({1, k}, 1);
  EXPECT_FALSE(consumer.Forward(&misaligned, &weight, &actual).OK());
}

INSTANTIATE_TEST_SUITE_P(Fp16AndBf16, KunlunInt8InputDtypeTest,
                         testing::Combine(testing::Values(TYPE_FP16, TYPE_BF16), testing::Values(TYPE_BF16, TYPE_FP16),
                                          testing::Values(size_t{0}, size_t{1}, size_t{7}, size_t{64})));

}  // namespace
}  // namespace ksana_llm
