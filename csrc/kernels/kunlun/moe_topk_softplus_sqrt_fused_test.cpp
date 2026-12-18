/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <infer_ops.h>
#include <xpu/kernel/cluster3_type.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "test.h"

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/moe_topk_softplus_sqrt_fused_launcher.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"

namespace ksana_llm {

class MoeTopkSoftplusSqrtFusedTest : public testing::TestWithParam<int> {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
  }

  static void TearDownTestSuite() { XPU_CHECK(xpu_wait(stream_)); }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  static XPUStream stream_;
  static xdnn::Context* ctx_;
};

XPUStream MoeTopkSoftplusSqrtFusedTest::stream_ = nullptr;
xdnn::Context* MoeTopkSoftplusSqrtFusedTest::ctx_ = nullptr;

TEST_P(MoeTopkSoftplusSqrtFusedTest, MatchesSdkWeightsIndicesAndStatistics) {
  struct Case {
    int rows, experts, topk;
    bool renormalize;
    float scale;
    int bias_mode;  // 0: none, 1: text, 2: alternating text/vision rows.
    bool statistics;
    bool zero_activations = false;
  };
  const int clusters = ctx_->ncluster();
  const Case cases[] = {{1, 16, 1, true, 1.f, 0, false},       {7, 48, 2, false, 1.5f, 0, true},
                        {33, 128, 8, true, 2.5f, 1, true},     {257, 384, 8, false, 1.5f, 1, false},
                        {7, 32, 2, true, 1.5f, 2, true},       {clusters * 64 + 1, 384, 8, true, 2.5f, 2, true},
                        {7, 384, 8, true, 2.5f, 1, true, true}};
  const int dtype = GetParam();
  std::mt19937 rng(20261202);
  std::uniform_real_distribution<float> bias_dist(-1.f, 1.f);
  for (const auto& c : cases) {
    SCOPED_TRACE(testing::Message() << "dtype=" << dtype << " rows=" << c.rows << " experts=" << c.experts
                                    << " topk=" << c.topk << " bias=" << c.bias_mode);
    std::vector<float> logits(c.rows * c.experts), bias(c.experts), vl_bias(c.experts);
    std::vector<uint16_t> packed(logits.size());
    std::vector<int32_t> mask(c.rows);
    for (int row = 0; row < c.rows; ++row) {
      mask[row] = row % 2;
      for (int e = 0; e < c.experts; ++e) {
        // A permutation of separated logits avoids ambiguous top-k cutoff ties
        // after FP16/BF16 conversion, while exercising negative/positive inputs.
        const int rank = (37 * e + 17 * row) % c.experts;
        const size_t i = row * c.experts + e;
        const float offset = row % 7 == 6 ? 32.f : (row % 7 - 3) * 2.f;
        logits[i] = c.zero_activations ? -100.f : offset - (c.experts - 1 - rank) * 0.125f;
        packed[i] =
            dtype == 1 ? kunlun_host::Fp32ToHalf<float16>(logits[i]) : kunlun_host::Fp32ToBf16Rounded(logits[i]);
      }
    }
    for (int e = 0; e < c.experts; ++e) {
      bias[e] = bias_dist(rng);
      vl_bias[e] = bias_dist(rng);
    }

    xdnn::ctx_guard guard(ctx_);
    auto* x = guard.alloc_l3_or_gm<float>(logits.size());
    auto* b = guard.alloc_l3_or_gm<float>(bias.size());
    auto* vb = guard.alloc_l3_or_gm<float>(vl_bias.size());
    auto* im = guard.alloc_l3_or_gm<int32_t>(mask.size());
    auto* weights = guard.alloc_l3_or_gm<float>(c.rows * c.topk);
    auto* ref_weights = guard.alloc_l3_or_gm<float>(c.rows * c.topk);
    auto* indices = guard.alloc_l3_or_gm<int32_t>(c.rows * c.topk);
    auto* ref_indices = guard.alloc_l3_or_gm<int32_t>(c.rows * c.topk);
    auto* stats = guard.alloc_l3_or_gm<int32_t>(clusters * c.experts);
    auto* ref_stats = guard.alloc_l3_or_gm<int32_t>(clusters * c.experts);
    ASSERT_TRUE(x && b && vb && im && weights && ref_weights && indices && ref_indices && stats && ref_stats);
    ASSERT_EQ(xpu_memcpy(x, dtype == 0 ? static_cast<const void*>(logits.data()) : packed.data(),
                         logits.size() * (dtype == 0 ? sizeof(float) : sizeof(uint16_t)), XPU_HOST_TO_DEVICE),
              0);
    ASSERT_EQ(xpu_memcpy(b, bias.data(), bias.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(vb, vl_bias.data(), vl_bias.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(im, mask.data(), mask.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    std::vector<int32_t> stale_stats(clusters * c.experts, -1);
    ASSERT_EQ(xpu_memcpy(stats, stale_stats.data(), stale_stats.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(ref_stats, stale_stats.data(), stale_stats.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    const float* text_bias = c.bias_mode ? b : nullptr;
    const float* vision_bias = c.bias_mode == 2 ? vb : nullptr;
    const int32_t* image_mask = c.bias_mode == 2 ? im : nullptr;
    const int block_num = c.statistics ? clusters : 0;
    ASSERT_EQ(launch_moe_topk_softplus_sqrt_fused(x, dtype, text_bias, vision_bias, image_mask, weights, indices,
                                                  c.statistics ? stats : nullptr, c.rows, c.experts, c.topk,
                                                  c.renormalize, c.scale, clusters, block_num, stream_),
              0);
    // Call the SDK directly: the Ksana wrapper would select the fused kernel.
    int ret;
    if (dtype == 0) {
      ret = infer_ops::moe_topk_softplus_sqrt<float, float, int32_t, float>(
          ctx_, x, text_bias, nullptr, nullptr, ref_weights, ref_indices, c.statistics ? ref_stats : nullptr, c.rows,
          c.experts, c.topk, c.renormalize, c.scale, block_num, 0, -1, vision_bias, image_mask);
    } else if (dtype == 1) {
      ret = infer_ops::moe_topk_softplus_sqrt<::float16, float, int32_t, float>(
          ctx_, reinterpret_cast<const ::float16*>(x), text_bias, nullptr, nullptr, ref_weights, ref_indices,
          c.statistics ? ref_stats : nullptr, c.rows, c.experts, c.topk, c.renormalize, c.scale, block_num, 0, -1,
          vision_bias, image_mask);
    } else {
      ret = infer_ops::moe_topk_softplus_sqrt<::bfloat16, float, int32_t, float>(
          ctx_, reinterpret_cast<const ::bfloat16*>(x), text_bias, nullptr, nullptr, ref_weights, ref_indices,
          c.statistics ? ref_stats : nullptr, c.rows, c.experts, c.topk, c.renormalize, c.scale, block_num, 0, -1,
          vision_bias, image_mask);
    }
    ASSERT_EQ(ret, 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<float> actual(c.rows * c.topk), expected(actual.size());
    std::vector<int32_t> ids(actual.size()), ref_ids(actual.size());
    ASSERT_EQ(xpu_memcpy(actual.data(), weights, actual.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(expected.data(), ref_weights, expected.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(ids.data(), indices, ids.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(ref_ids.data(), ref_indices, ref_ids.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
    for (int row = 0; row < c.rows; ++row) {
      std::vector<std::pair<int32_t, float>> got, ref;
      for (int k = 0; k < c.topk; ++k) {
        const int i = row * c.topk + k;
        got.emplace_back(ids[i], actual[i]);
        ref.emplace_back(ref_ids[i], expected[i]);
      }
      // SDK top-k output order is not part of the routing contract.
      std::sort(got.begin(), got.end());
      std::sort(ref.begin(), ref.end());
      for (int k = 0; k < c.topk; ++k) {
        ASSERT_EQ(got[k].first, ref[k].first) << "row=" << row << " k=" << k;
        // SIMD exp/log/sqrt approximations differ slightly from the SDK.
        EXPECT_NEAR(got[k].second, ref[k].second, 1e-4f * std::max(1.f, std::fabs(ref[k].second)))
            << "row=" << row << " expert=" << ref[k].first;
        if (c.zero_activations) {
          EXPECT_EQ(got[k].second, 0.f);
        }
      }
    }
    if (c.statistics) {
      std::vector<int32_t> actual_stats(stale_stats.size()), expected_stats(stale_stats.size());
      ASSERT_EQ(xpu_memcpy(actual_stats.data(), stats, actual_stats.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
      ASSERT_EQ(
          xpu_memcpy(expected_stats.data(), ref_stats, expected_stats.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
      EXPECT_EQ(actual_stats, expected_stats);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(FloatFp16Bf16, MoeTopkSoftplusSqrtFusedTest, testing::Values(0, 1, 2));

TEST_F(MoeTopkSoftplusSqrtFusedTest, EmptyBatchClearsStatistics) {
  constexpr int kExperts = 384;
  const int clusters = ctx_->ncluster();
  xdnn::ctx_guard guard(ctx_);
  auto* stats = guard.alloc_l3_or_gm<int32_t>(clusters * kExperts);
  ASSERT_NE(stats, nullptr);
  std::vector<int32_t> actual(clusters * kExperts, -1);
  ASSERT_EQ(xpu_memcpy(stats, actual.data(), actual.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(launch_moe_topk_softplus_sqrt_fused(nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, stats, 0,
                                                kExperts, 8, true, 1.f, clusters, clusters, stream_),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  ASSERT_EQ(xpu_memcpy(actual.data(), stats, actual.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(actual, std::vector<int32_t>(actual.size(), 0));
  EXPECT_EQ(launch_moe_topk_softplus_sqrt_fused(nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                                kExperts, 8, true, 1.f, clusters, 0, stream_),
            0);
}

}  // namespace ksana_llm
