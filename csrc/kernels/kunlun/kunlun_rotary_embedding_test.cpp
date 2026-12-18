/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <memory>
#include <vector>

#include "test.h"

#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"

namespace ksana_llm {

// Keep this fixture independent of the large MLA baseline generator. The
// current device is selected by the test runner (use cards 4-7 for GLM review).
template <typename T>
class KunlunRotaryEmbeddingTypeTest : public testing::Test {};
using RotaryTypes = testing::Types<float16, bfloat16, float>;
TYPED_TEST_SUITE(KunlunRotaryEmbeddingTypeTest, RotaryTypes);

TYPED_TEST(KunlunRotaryEmbeddingTypeTest, PartialRotationAndStrides) {
  using T = TypeParam;
  using Storage = xdnn_t<T>;  // Ksana fp16/bf16 aliases are raw 16-bit integers.
  std::unique_ptr<xdnn::Context> ctx(xdnn::create_context());
  ASSERT_NE(ctx, nullptr);
  XPUStream stream = nullptr;
  ASSERT_EQ(xpu_stream_create(&stream), 0);
  ctx->set_stream(stream);
  {
    xdnn::ctx_guard guard(ctx.get());
    constexpr int tokens = 2, heads = 2, kv_heads = 1, head_size = 8, rot_dim = 4;
    constexpr int q_stride = heads * head_size + 8, k_stride = kv_heads * head_size + 8;
    // Cache position 0 is identity, position 1 is a 90-degree rotation.
    const std::vector<Storage> cache = {Storage(1.f), Storage(1.f), Storage(0.f), Storage(0.f),
                                        Storage(0.f), Storage(0.f), Storage(1.f), Storage(1.f)};
    const int64_t positions[tokens] = {1, 0};
    std::vector<Storage> q(tokens * q_stride), k(tokens * k_stride);
    for (size_t i = 0; i < q.size(); ++i) q[i] = Storage(static_cast<float>(i + 1));
    for (size_t i = 0; i < k.size(); ++i) k[i] = Storage(static_cast<float>(i + 1));
    auto* dq = guard.alloc<T>(q.size());
    auto* dk = guard.alloc<T>(k.size());
    auto* dc = guard.alloc<T>(cache.size());
    auto* dp = guard.alloc<int64_t>(tokens);
    ASSERT_NE(dq, nullptr);
    ASSERT_NE(dk, nullptr);
    ASSERT_NE(dc, nullptr);
    ASSERT_NE(dp, nullptr);
    ASSERT_EQ(xpu_memcpy(dq, q.data(), q.size() * sizeof(T), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(dk, k.data(), k.size() * sizeof(T), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(dc, cache.data(), cache.size() * sizeof(T), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(dp, positions, sizeof(positions), XPU_HOST_TO_DEVICE), 0);

    for (bool neox : {false, true}) {
      ASSERT_EQ(xpu_memcpy(dq, q.data(), q.size() * sizeof(T), XPU_HOST_TO_DEVICE), 0);
      ASSERT_EQ(xpu_memcpy(dk, k.data(), k.size() * sizeof(T), XPU_HOST_TO_DEVICE), 0);
      ASSERT_EQ(XpuRotaryEmbedding<T>(ctx.get(), dp, dq, dk, dc, rot_dim, q_stride, k_stride, head_size, heads,
                                      kv_heads, head_size, tokens, 2, neox),
                0);
      ASSERT_EQ(xpu_wait(stream), 0);
      std::vector<Storage> out_q(q.size()), out_k(k.size());
      ASSERT_EQ(xpu_memcpy(out_q.data(), dq, q.size() * sizeof(T), XPU_DEVICE_TO_HOST), 0);
      ASSERT_EQ(xpu_memcpy(out_k.data(), dk, k.size() * sizeof(T), XPU_DEVICE_TO_HOST), 0);
      auto check = [&](const std::vector<Storage>& input, const std::vector<Storage>& output, int nheads, int stride) {
        std::vector<Storage> reference = input;
        for (int h = 0; h < nheads; ++h) {
          const int base = h * head_size;
          for (int j = 0; j < rot_dim / 2; ++j) {
            const int a = neox ? j : 2 * j;
            const int b = neox ? j + rot_dim / 2 : 2 * j + 1;
            reference[base + a] = Storage(-static_cast<float>(input[base + b]));
            reference[base + b] = input[base + a];
          }
        }
        // Includes unrotated head dimensions, row padding, and the entire
        // identity-position row, so no-op or wrong-stride kernels cannot pass.
        for (int i = 0; i < tokens * stride; ++i) {
          EXPECT_FLOAT_EQ(static_cast<float>(output[i]), static_cast<float>(reference[i]))
              << "index=" << i << " neox=" << neox;
        }
      };
      check(q, out_q, heads, q_stride);
      check(k, out_k, kv_heads, k_stride);
    }
    ASSERT_EQ(xpu_wait(stream), 0);
  }
  ctx.reset();
  ASSERT_EQ(xpu_stream_destroy(stream), 0);
}

}  // namespace ksana_llm
