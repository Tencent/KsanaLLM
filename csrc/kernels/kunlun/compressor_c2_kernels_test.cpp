/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <infer_ops_compress.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/compressor_kernels_launcher.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "test.h"

namespace ksana_llm {
namespace {
constexpr int kDim = 512, kRow = 1024;
constexpr float kEps = 1e-6f;

class CompressorC2KernelTest : public testing::TestWithParam<bool> {
 protected:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
  }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

  template <typename T>
  T* Upload(xdnn::ctx_guard& guard, const std::vector<T>& values) {
    auto* ptr = guard.alloc_l3_or_gm<T>(values.size());
    if (ptr) XPU_CHECK(xpu_memcpy(ptr, values.data(), values.size() * sizeof(T), XPU_HOST_TO_DEVICE));
    return ptr;
  }

  template <typename T>
  std::vector<T> Download(const T* ptr, size_t count) {
    XPU_CHECK(xpu_wait(stream_));
    std::vector<T> values(count);
    XPU_CHECK(xpu_memcpy(values.data(), ptr, count * sizeof(T), XPU_DEVICE_TO_HOST));
    return values;
  }

  static uint16_t Bf16(float value) { return kunlun_host::Fp32ToBf16Rounded(value); }
  static float Float(uint16_t bits) { return kunlun_host::HalfToFp32<bfloat16>(bits); }

  void Check(const std::vector<int>& lengths, const std::vector<int>& starts, int ring, bool invalid_slots) {
    const bool use_fp32 = GetParam();
    const int reqs = lengths.size();
    const int block_stride = (ring + 1) * kRow;  // Padding verifies that strides count dtype elements.
    std::vector<int32_t> qsl{0}, req_ids;
    std::vector<int64_t> positions, slots;
    for (int req = 0; req < reqs; ++req) {
      for (int i = 0; i < lengths[req]; ++i) {
        const int pos = starts[req] + i;
        positions.push_back(pos);
        slots.push_back(invalid_slots && (req == 1 || i == 2) ? -1 : req * ring + pos % ring);
        req_ids.push_back(req);
      }
      qsl.push_back(positions.size());
    }
    const int tokens = positions.size();
    ASSERT_GT(tokens, 0);
    std::vector<float> input(tokens * kRow), state(reqs * block_stride);
    std::vector<uint16_t> weights(kDim), initial_latent(tokens * kDim, Bf16(-123.0f));
    for (size_t i = 0; i < input.size(); ++i) {
      const int d = i % kRow;
      // Equal, close and widely separated gates exercise stable per-dimension softmax.
      input[i] = d < kDim ? std::sin(i * 0.013f) * (1 + i % 5)
                          : (d % 3 == 0 ? 0.0f : (d % 3 == 1 ? (i / kRow % 2 ? 32.0f : -32.0f) : std::cos(i * 0.017f)));
      if (!use_fp32) input[i] = Float(Bf16(input[i]));
    }
    for (size_t i = 0; i < state.size(); ++i) {
      state[i] = std::sin(i * 0.011f) * 0.5f;
      if (!use_fp32) state[i] = Float(Bf16(state[i]));
    }
    for (int d = 0; d < kDim; ++d) weights[d] = Bf16(0.5f + (d % 7) * 0.125f);

    auto expected_state = state;
    std::vector<float> expected_latent(tokens * kDim, -123.0f), pooled(kDim);
    std::vector<bool> published(tokens, false);
    for (int req = 0; req < reqs; ++req) {
      const int begin = qsl[req], end = qsl[req + 1];
      if (begin == end || slots[begin] < 0) continue;
      for (int t = begin; t < end; ++t) {
        if ((positions[t] & 1) == 0 || slots[t] < 0) continue;
        const float* prev = t == begin ? state.data() + req * block_stride + (positions[t] - 1) % ring * kRow
                                       : input.data() + (t - 1) * kRow;
        const float* curr = input.data() + t * kRow;
        float square = 0.0f;
        for (int d = 0; d < kDim; ++d) {
          const float peak = std::max(prev[kDim + d], curr[kDim + d]);
          const float e0 = std::exp(prev[kDim + d] - peak), e1 = std::exp(curr[kDim + d] - peak);
          pooled[d] = (e0 * prev[d] + e1 * curr[d]) / (e0 + e1);
          square += pooled[d] * pooled[d];
        }
        const float inv = 1.0f / std::sqrt(square / kDim + kEps);
        for (int d = 0; d < kDim; ++d) expected_latent[t * kDim + d] = pooled[d] * inv * Float(weights[d]);
        published[t] = true;
      }
      for (int t = std::max(begin, end - ring); t < end; ++t) {
        if (slots[t] < 0) continue;
        const int64_t offset = slots[t] / ring * block_stride + slots[t] % ring * kRow;
        std::copy_n(input.data() + t * kRow, kRow, expected_state.data() + offset);
      }
    }

    xdnn::ctx_guard guard(ctx_);
    auto* pos = Upload(guard, positions);
    auto* mapping = Upload(guard, slots);
    auto* query_start = Upload(guard, qsl);
    auto* token_to_req = Upload(guard, req_ids);
    auto* weight = Upload(guard, weights);
    auto* latent = Upload(guard, initial_latent);
    auto* ref_latent = Upload(guard, initial_latent);
    auto* ref_input = Upload(guard, input);
    auto* ref_state = Upload(guard, state);
    ASSERT_TRUE(pos && mapping && query_start && token_to_req && weight && latent && ref_latent && ref_input &&
                ref_state);
    void* raw;
    void* ring_state;
    if (use_fp32) {
      raw = Upload(guard, input);
      ring_state = Upload(guard, state);
    } else {
      std::vector<uint16_t> raw_bits(input.size()), state_bits(state.size());
      std::transform(input.begin(), input.end(), raw_bits.begin(), Bf16);
      std::transform(state.begin(), state.end(), state_bits.begin(), Bf16);
      raw = Upload(guard, raw_bits);
      ring_state = Upload(guard, state_bits);
    }
    ASSERT_TRUE(raw && ring_state);
    ASSERT_EQ(launch_compressor_c2_save_compress_norm(raw, pos, ring_state, mapping, query_start, token_to_req, weight,
                                                      latent, kEps, tokens, reqs, reqs, block_stride, kRow, ring,
                                                      use_fp32, ctx_->ncluster(), stream_),
              0);
    const auto actual = Download(latent, initial_latent.size());
    if (use_fp32) {
      EXPECT_EQ(Download(static_cast<float*>(ring_state), state.size()), expected_state);
    } else {
      std::vector<uint16_t> expected_bits(expected_state.size());
      std::transform(expected_state.begin(), expected_state.end(), expected_bits.begin(), Bf16);
      EXPECT_EQ(Download(static_cast<uint16_t*>(ring_state), state.size()), expected_bits);
    }
    for (int t = 0; t < tokens; ++t) {
      for (int d = 0; d < kDim; ++d) {
        if (!published[t]) {
          ASSERT_EQ(actual[t * kDim + d], initial_latent[t * kDim + d]) << "token=" << t;
        } else {
          const float expected = expected_latent[t * kDim + d];
          ASSERT_NEAR(Float(actual[t * kDim + d]), expected, 2e-4f + std::abs(expected) * 0.008f)
              << "token=" << t << " dim=" << d;
        }
      }
    }
    // Same quantized values through the former FP32 op should produce identical BF16 latents.
    using Bf16Type = ::bfloat16;
    ASSERT_EQ(
        (infer_ops::fused_save_compress_norm<Bf16Type, Bf16Type>(
            ctx_, ref_input, pos, ref_state, mapping, query_start, token_to_req, reinterpret_cast<Bf16Type*>(weight),
            reinterpret_cast<Bf16Type*>(ref_latent), kEps, 2, tokens, reqs, reqs, block_stride, kRow, ring)),
        0);
    EXPECT_EQ(actual, Download(ref_latent, initial_latent.size()));
  }

  static xdnn::Context* ctx_;
  static XPUStream stream_;
};
xdnn::Context* CompressorC2KernelTest::ctx_ = nullptr;
XPUStream CompressorC2KernelTest::stream_ = nullptr;

TEST_P(CompressorC2KernelTest, MixedPrefillDecodeAndEmptyRequests) {
  Check({3, 0, 5, 1, 8}, {0, 0, 1, 3, 7}, 4, false);
}
TEST_P(CompressorC2KernelTest, NegativeSlotsPreserveSkippedRows) { Check({3, 5, 1, 8}, {0, 1, 3, 7}, 4, true); }
TEST_P(CompressorC2KernelTest, RefillSharedIndicesAndParkLongChunks) {
  Check({8201, 3, 0, 17}, {0, 5, 0, 1}, 8, false);
}
INSTANTIATE_TEST_SUITE_P(StateDtypes, CompressorC2KernelTest, testing::Values(false, true));

TEST(CompressorC2LauncherTest, EmptyBatchAndInvalidArguments) {
  EXPECT_EQ(launch_compressor_c2_save_compress_norm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                    nullptr, kEps, 0, 0, 0, 0, 0, 0, false, 0, nullptr),
            0);
  EXPECT_NE(launch_compressor_c2_save_compress_norm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                    nullptr, kEps, 1, 1, 1, 2048, 1024, 2, false, 1, nullptr),
            0);
}
}  // namespace
}  // namespace ksana_llm
