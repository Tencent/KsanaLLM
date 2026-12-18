/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <infer_ops_rope.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "test.h"

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/compressor_kernels_launcher.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"

namespace ksana_llm {

class CompressorKernelTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
  }

  // Keep the context and stream alive until process exit, as in the other Kunlun kernel fixtures.
  static void TearDownTestSuite() { XPU_CHECK(xpu_wait(stream_)); }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  void CheckRopeKvInsert(int num_tokens, int compress_ratio, bool all_slots_invalid = false) {
    SCOPED_TRACE(testing::Message() << "tokens=" << num_tokens << " ratio=" << compress_ratio
                                    << " all_slots_invalid=" << all_slots_invalid);
    using Bf16 = xdnn_t<bfloat16>;
    constexpr int kHeadDim = 512, kRopeDim = 64, kMaxPosition = 32, kPageSize = 4;
    constexpr int kSlotOffset = kPageSize - 1;
    constexpr int kPageStrideElements = (kPageSize + 1) * kHeadDim;  // One padding row per page.
    constexpr int64_t kPageStrideBytes = kPageStrideElements * sizeof(uint16_t);
    const int num_pages = (kSlotOffset + num_tokens + kPageSize - 1) / kPageSize;
    const int cache_elements = num_pages * kPageStrideElements;
    const size_t input_bytes = num_tokens * kHeadDim * sizeof(Bf16);
    const size_t cache_bytes = cache_elements * sizeof(uint16_t);

    xdnn::ctx_guard guard(ctx_);
    auto* input = guard.alloc_l3_or_gm<Bf16>(num_tokens * kHeadDim);
    auto* scratch = guard.alloc_l3_or_gm<float>(num_tokens * kHeadDim);
    auto* cos_sin = guard.alloc_l3_or_gm<float>(kMaxPosition * kRopeDim);
    auto* positions = guard.alloc_l3_or_gm<int64_t>(num_tokens);
    auto* ref_positions = guard.alloc_l3_or_gm<int64_t>(num_tokens);
    auto* slots = guard.alloc_l3_or_gm<int64_t>(num_tokens);
    auto* cache = guard.alloc_l3_or_gm<xbfloat16_t>(cache_elements);
    ASSERT_TRUE(input && scratch && cos_sin && positions && ref_positions && slots && cache);

    std::vector<Bf16> host_input(num_tokens * kHeadDim), input_after(host_input.size());
    std::vector<float> host_scratch(host_input.size());
    for (size_t i = 0; i < host_input.size(); ++i) {
      host_input[i] = Bf16(std::sin(i * 1.718f) * std::ldexp(1.0f, static_cast<int>(i % 9) - 4));
      host_scratch[i] = static_cast<float>(host_input[i]);
    }
    std::vector<float> host_cos_sin(kMaxPosition * kRopeDim);
    for (int p = 0; p < kMaxPosition; ++p) {
      for (int d = 0; d < kRopeDim / 2; ++d) {
        const float angle = p * (d + 1) * 0.02f;
        host_cos_sin[p * kRopeDim + d] = std::cos(angle);
        host_cos_sin[p * kRopeDim + kRopeDim / 2 + d] = std::sin(angle);
      }
    }
    std::vector<int64_t> host_positions(num_tokens), aligned_positions(num_tokens), host_slots(num_tokens);
    for (int t = 0; t < num_tokens; ++t) {
      host_positions[t] = (t + 1) % kMaxPosition;
      aligned_positions[t] = host_positions[t] - host_positions[t] % compress_ratio;
      host_slots[t] = all_slots_invalid || t % 3 == 1 ? -1 : t + kSlotOffset;
    }
    std::vector<uint16_t> initial_cache(cache_elements, 0x1234), actual(cache_elements);
    std::vector<bool> written_rows(cache_elements / kHeadDim, false);
    ASSERT_EQ(xpu_memcpy(input, host_input.data(), input_bytes, XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(cos_sin, host_cos_sin.data(), host_cos_sin.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(positions, host_positions.data(), num_tokens * sizeof(int64_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(slots, host_slots.data(), num_tokens * sizeof(int64_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(cache, initial_cache.data(), cache_bytes, XPU_HOST_TO_DEVICE), 0);

    if (!all_slots_invalid) {
      ASSERT_EQ(xpu_memcpy(ref_positions, aligned_positions.data(), num_tokens * sizeof(int64_t), XPU_HOST_TO_DEVICE),
                0);
      // Expand the actual BF16 latent, then keep RoPE in FP32 until the final XB conversion.
      ASSERT_EQ(xpu_memcpy(scratch, host_scratch.data(), host_scratch.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
      ASSERT_EQ((infer_ops::rotary_embedding<float, int64_t, float>(
                    ctx_, ref_positions, scratch, nullptr, cos_sin, kRopeDim, kHeadDim, 0, kHeadDim, 1, 0, kHeadDim,
                    num_tokens, kMaxPosition, false, kHeadDim - kRopeDim, false, false)),
                0);
    }
    ASSERT_EQ(launch_compressor_rope_kv_insert(input, cos_sin, positions, slots, cache, num_tokens, kPageSize,
                                               kPageStrideBytes, compress_ratio, ctx_->ncluster(), stream_),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(actual.data(), cache, cache_bytes, XPU_DEVICE_TO_HOST), 0);
    if (!all_slots_invalid) {
      ASSERT_EQ(xpu_memcpy(host_scratch.data(), scratch, host_scratch.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
      for (int t = 0; t < num_tokens; ++t) {
        if (host_slots[t] < 0) continue;
        const int64_t offset = host_slots[t] / kPageSize * kPageStrideElements + host_slots[t] % kPageSize * kHeadDim;
        written_rows[offset / kHeadDim] = true;
        for (int h = 0; h < kHeadDim; ++h) {
          const float expected = host_scratch[t * kHeadDim + h];
          // Final XB (FP16 layout) rounding plus FP32 arithmetic error. SDK and kernel
          // can fall on opposite sides of a half-ULP boundary; no intermediate BF16 rounding is allowed.
          ASSERT_NEAR(kunlun_host::HalfToFp32<float16>(actual[offset + h]), expected,
                      2e-6f + std::abs(expected) * 0.0005f)
              << "token=" << t << " dim=" << h;
        }
      }
    }
    // Keep exact guards for skipped slots and page padding.
    for (size_t row = 0; row < written_rows.size(); ++row) {
      if (written_rows[row]) continue;
      for (int h = 0; h < kHeadDim; ++h) {
        const size_t offset = row * kHeadDim + h;
        ASSERT_EQ(actual[offset], initial_cache[offset]) << "offset=" << offset;
      }
    }
    ASSERT_EQ(xpu_memcpy(input_after.data(), input, input_bytes, XPU_DEVICE_TO_HOST), 0);
    EXPECT_EQ(std::memcmp(input_after.data(), host_input.data(), input_bytes), 0);  // Preserve the pre-RoPE latent.
  }

  static XPUStream stream_;
  static xdnn::Context* ctx_;
};

XPUStream CompressorKernelTest::stream_ = nullptr;
xdnn::Context* CompressorKernelTest::ctx_ = nullptr;

TEST_F(CompressorKernelTest, EmptyInputIsNoOp) {
  EXPECT_EQ(launch_compressor_rope_kv_insert(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 4, 4096, 1,
                                             ctx_->ncluster(), stream_),
            0);
}

TEST_F(CompressorKernelTest, RopeKvInsertMatchesFp32Sdk) {
  const int small_limit = ctx_->ncluster() * 64;
  // Single token, both sides of dispatch, and the 32-row index batch boundary in prefill.
  for (int num_tokens : {1, small_limit, small_limit + 1, small_limit * 32 + 1}) {
    for (int compress_ratio : {1, 2}) {
      ASSERT_NO_FATAL_FAILURE(CheckRopeKvInsert(num_tokens, compress_ratio));
    }
  }
}

TEST_F(CompressorKernelTest, NegativeSlotsLeaveCacheUnchanged) {
  for (int num_tokens : {1, ctx_->ncluster() * 64 * 32 + 1}) {
    ASSERT_NO_FATAL_FAILURE(CheckRopeKvInsert(num_tokens, 1, true));
  }
}

}  // namespace ksana_llm
