/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/attention_kernel_wrapper.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "device/device_context.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "test.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace {

constexpr int kBatch = 2, kHeads = 16, kHeadDim = 512;
constexpr int kCacheRows = 8, kWindow = 4, kTopk = 2;

template <typename T>
class AttentionKernelWrapperTest : public testing::Test {
 protected:
  void SetUp() override { device_ = std::make_unique<DeviceContext>(1); }

  template <typename Value>
  Tensor Upload(const std::vector<Value>& values, DataType dtype, const std::vector<size_t>& shape) {
    Tensor tensor(LOCATION_DEVICE, dtype, shape);
    Memcpy(tensor.GetPtr<void>(), values.data(), values.size() * sizeof(Value), MEMCPY_HOST_TO_DEVICE);
    return tensor;
  }

  Tensor UploadInput(const std::vector<float>& values, const std::vector<size_t>& shape) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      // Inputs are exactly representable in both formats; XBF16 uses the FP16 bit layout.
      if constexpr (std::is_same_v<T, bfloat16>) {
        bits[i] = kunlun_host::Fp32ToBf16Rounded(values[i]);
      } else {
        bits[i] = kunlun_host::Fp32ToHalf<float16>(values[i]);
      }
    }
    return Upload(bits, TYPE_BF16, shape);
  }

  void CheckHybrid(bool compressed) {
    std::vector<float> query(kBatch * kHeads * kHeadDim);
    std::vector<float> window(kCacheRows * kHeadDim), compact(window.size()), sinks(kHeads);
    for (size_t i = 0; i < query.size(); ++i) query[i] = (static_cast<int>(i % 13) - 6) / 16.0f;
    for (size_t i = 0; i < window.size(); ++i) {
      window[i] = (static_cast<int>(i % 17) - 8) / 16.0f;
      compact[i] = (static_cast<int>(i % 11) - 5) / 8.0f;
    }
    // Distinct key components make the result sensitive to Q and the selected cache rows.
    for (int t = 0; t < kBatch; ++t) {
      for (int h = 0; h < kHeads; ++h) query[(t * kHeads + h) * kHeadDim] = (t == 0 ? 0.5f : -0.5f) * (h + 1);
    }
    for (int r = 0; r < kCacheRows; ++r) {
      window[r * kHeadDim] = (r - 3) * 0.25f;
      compact[r * kHeadDim] = (3 - r) * 0.125f;
    }
    for (int h = 0; h < kHeads; ++h) sinks[h] = -0.5f + h / 16.0f;
    const std::vector<int32_t> win_indices = {6, 1, 4, 0, 3, 7, 2, 5};
    const std::vector<int32_t> com_indices = {3, 0, 6, 2};
    const std::vector<int32_t> qlod = {0, 1, 2}, kv_lens = {4, 6};
    Tensor q = UploadInput(query, {kBatch, kHeads, kHeadDim});
    Tensor win_cache = UploadInput(window, {kCacheRows, kHeadDim});
    Tensor com_cache = UploadInput(compact, {kCacheRows, kHeadDim});
    Tensor win_ids = Upload(win_indices, TYPE_INT32, {kBatch, kWindow});
    Tensor com_ids = Upload(com_indices, TYPE_INT32, {kBatch, kTopk});
    Tensor q_lod = Upload(qlod, TYPE_INT32, {qlod.size()});
    Tensor lengths = Upload(kv_lens, TYPE_INT32, {kv_lens.size()});
    Tensor sink = Upload(sinks, TYPE_FP32, {kHeads});
    Tensor output = Upload(std::vector<uint16_t>(query.size(), 0x7fc0), TYPE_BF16, {kBatch, kHeads, kHeadDim});

    Stream& stream = device_->GetPrimaryComputeStream();
    const bool multistream = IsXpuHybridAttentionMultiStreamEnabled() && compressed && std::is_same_v<T, xbfloat16_t>;
    auto* ctx = static_cast<xdnn::Context*>(multistream ? device_->ext->GetMultiStreamContext()
                                                        : device_->ext->GetXdnnContext(stream.Get()));
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    ASSERT_EQ(
        (XpuHybridAttention<T, int32_t>(
            ctx, q.GetPtr<T>(), win_cache.GetPtr<T>(), win_ids.GetPtr<int32_t>(),
            compressed ? com_cache.GetPtr<T>() : nullptr, compressed ? com_ids.GetPtr<int32_t>() : nullptr,
            output.GetPtr<bfloat16>(), /*max_logits=*/nullptr, /*lse=*/nullptr, kBatch, /*max_seq_q=*/1,
            /*max_seq_kv=*/6, compressed ? kTopk : 0, kHeads, kHeadDim, qlod.data(), qlod.size(),
            q_lod.GetPtr<int32_t>(), kv_lens.data(), kv_lens.size(), lengths.GetPtr<int32_t>(), scale,
            /*is_causal=*/true, kWindow, /*compress_ratio=*/2, compressed ? kTopk : 0, sink.GetPtr<float>(), kCacheRows,
            compressed ? kCacheRows : -1, multistream ? device_->GetSecondaryComputeStream().Get() : nullptr)),
        0);

    // Queue the read on the primary stream to check that it waits for the side stream.
    std::vector<uint16_t> actual(query.size());
    MemcpyAsync(actual.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
    StreamSynchronize(stream);
    for (int t = 0; t < kBatch; ++t) {
      std::vector<const float*> rows;
      for (int i = 0; i < kWindow; ++i) rows.push_back(window.data() + win_indices[t * kWindow + i] * kHeadDim);
      if (compressed) {
        for (int i = 0; i < kTopk; ++i) rows.push_back(compact.data() + com_indices[t * kTopk + i] * kHeadDim);
      }
      for (int h = 0; h < kHeads; ++h) {
        const size_t offset = (t * kHeads + h) * kHeadDim;
        std::vector<double> weights(rows.size());
        double max_logit = sinks[h];
        for (size_t i = 0; i < rows.size(); ++i) {
          double dot = 0.0;
          for (int d = 0; d < kHeadDim; ++d) dot += query[offset + d] * rows[i][d];
          weights[i] = dot * scale;
          max_logit = std::max(max_logit, weights[i]);
        }
        // The sink contributes once to the joint softmax denominator and has zero value.
        double denominator = std::exp(sinks[h] - max_logit);
        for (double& weight : weights) {
          weight = std::exp(weight - max_logit);
          denominator += weight;
        }
        for (int d = 0; d < kHeadDim; ++d) {
          double expected = 0.0;
          for (size_t i = 0; i < rows.size(); ++i) expected += weights[i] * rows[i][d] / denominator;
          EXPECT_NEAR(kunlun_host::HalfToFp32<bfloat16>(actual[offset + d]), expected, 5e-3f)
              << "token " << t << " head " << h << " dim " << d;
        }
      }
    }
  }

  std::unique_ptr<DeviceContext> device_;
};

using HybridInputTypes = testing::Types<bfloat16, xbfloat16_t>;
TYPED_TEST_SUITE(AttentionKernelWrapperTest, HybridInputTypes);

TYPED_TEST(AttentionKernelWrapperTest, HybridWindowOnlyMatchesReference) { this->CheckHybrid(false); }

TYPED_TEST(AttentionKernelWrapperTest, HybridWindowAndCompressedCacheMatchReference) { this->CheckHybrid(true); }

}  // namespace
}  // namespace ksana_llm
