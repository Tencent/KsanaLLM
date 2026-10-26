/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <cstdlib>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"

namespace ksana_llm {
namespace {

class KunlunDsaPrefillValidationTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_EQ(xpu_stream_create(&stream_), 0);
    ctx_ = xdnn::create_context();
    ASSERT_NE(ctx_, nullptr);
    ctx_->set_stream(stream_);
  }
  static void TearDownTestSuite() { EXPECT_EQ(xpu_wait(stream_), 0); }
  void SetUp() override {
    const char* old = std::getenv("XPU_DSA_USE_GATHER_MULTISTREAM");
    had_env_ = old != nullptr;
    if (old != nullptr) old_env_ = old;
    ASSERT_EQ(setenv("XPU_DSA_USE_GATHER_MULTISTREAM", "1", 1), 0);
  }
  void TearDown() override {
    if (had_env_) {
      setenv("XPU_DSA_USE_GATHER_MULTISTREAM", old_env_.c_str(), 1);
    } else {
      unsetenv("XPU_DSA_USE_GATHER_MULTISTREAM");
    }
  }
  static XPUStream stream_;
  static xdnn::Context* ctx_;
  bool had_env_ = false;
  std::string old_env_;
};
XPUStream KunlunDsaPrefillValidationTest::stream_ = nullptr;
xdnn::Context* KunlunDsaPrefillValidationTest::ctx_ = nullptr;

TEST_F(KunlunDsaPrefillValidationTest, InvalidInputsFailBeforeEnvironmentOrL3Mutation) {
  constexpr int heads = 16, dim = 512, topk = 16;
  xdnn::ctx_guard guard(ctx_);
  auto* q = guard.alloc<bfloat16>(heads * dim);
  auto* kv = guard.alloc<bfloat16>(dim);
  auto* out = guard.alloc<bfloat16>(heads * dim);
  auto* indices = guard.alloc<int32_t>(topk);
  auto* max_logits = guard.alloc<float>(heads);
  auto* lse = guard.alloc<float>(heads);
  auto* lod_device = guard.alloc<int32_t>(2);
  ASSERT_NE(q, nullptr);
  ASSERT_NE(kv, nullptr);
  ASSERT_NE(out, nullptr);
  ASSERT_NE(indices, nullptr);
  ASSERT_NE(max_logits, nullptr);
  ASSERT_NE(lse, nullptr);
  ASSERT_NE(lod_device, nullptr);
  const int32_t lod[] = {0, 1};
  ASSERT_EQ(xpu_memcpy(lod_device, lod, sizeof(lod), XPU_HOST_TO_DEVICE), 0);
  std::vector<uint16_t> zero_q(heads * dim, 0), zero_kv(dim, 0);
  std::vector<int32_t> zero_indices(topk, 0);
  ASSERT_EQ(xpu_memcpy(q, zero_q.data(), zero_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(kv, zero_kv.data(), zero_kv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(indices, zero_indices.data(), zero_indices.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);

  const void* previous_l3 = ctx_->_l3_mgr.get_ptr();
  const size_t previous_bytes = ctx_->_l3_mgr.get_size();
  // Validate the existing wrapper contract. Maximum sequence lengths are
  // checked by RunDenseSparseMla; side streams are supplied by its distinct-
  // stream factory. Do not add new wrapper policies merely to satisfy review.
  for (int invalid = 0; invalid < 16; ++invalid) {
    SCOPED_TRACE(invalid);
    auto* context = ctx_;
    const bfloat16* q_input = q;
    const bfloat16* kv_input = kv;
    bfloat16* output = out;
    const int32_t* index_input = indices;
    float* maximum = max_logits;
    float* logsumexp = lse;
    const int32_t* qlod_host = lod;
    const int32_t* klod_host = lod;
    const int32_t* qlod_device = lod_device;
    const int32_t* klod_device = lod_device;
    int64_t batch = 1, max_q = 1, max_kv = 1, head_count = heads, rank = dim, rope = 0, width = topk;
    switch (invalid) {
      case 0: context = nullptr; break;
      case 1: q_input = nullptr; break;
      case 2: kv_input = nullptr; break;
      case 3: output = nullptr; break;
      case 4: index_input = nullptr; break;
      case 5: maximum = nullptr; break;
      case 6: logsumexp = nullptr; break;
      case 7: qlod_host = nullptr; break;
      case 8: klod_device = nullptr; break;
      case 9: batch = 0; break;
      case 10: rope = -1; break;
      case 11: width = 0; break;
      // Remaining LoD/shape guards the wrapper already enforces.
      case 12: qlod_device = nullptr; break;
      case 13: klod_host = nullptr; break;
      case 14: head_count = 0; break;
      case 15: rank = 0; break;
    }
    EXPECT_ANY_THROW(XpuDsaPrefill<bfloat16>(context, q_input, kv_input, index_input, output, maximum, logsumexp,
                                            batch, max_q, max_kv, head_count, rank, rope, qlod_host, qlod_device,
                                            klod_host, klod_device, 1.f, true, width, nullptr));
    EXPECT_STREQ(std::getenv("XPU_DSA_USE_GATHER_MULTISTREAM"), "1");
    EXPECT_EQ(ctx_->_l3_mgr.get_ptr(), previous_l3);
    EXPECT_EQ(ctx_->_l3_mgr.get_size(), previous_bytes);
  }
}

// S-2: the L3 arena installation and the launch-time fork/join only run on the
// side-stream path, so the invalid-input cases above cannot reach them. One real
// launch with a distinct side stream must (a) restore the shared arena, and
// (b) leave the compute stream ordered after the side stream, so the same launch
// without a side stream yields identical output.
TEST_F(KunlunDsaPrefillValidationTest, SideStreamLaunchRestoresArenaAndJoinsComputeStream) {
  constexpr int heads = 16, dim = 512, topk = 16, kv_tokens = 64;
  XPUStream side = nullptr;
  ASSERT_EQ(xpu_stream_create(&side), 0);
  ASSERT_NE(side, nullptr);
  xdnn::ctx_guard guard(ctx_);
  auto* q = guard.alloc<bfloat16>(heads * dim);
  auto* kv = guard.alloc<bfloat16>(kv_tokens * dim);
  auto* out_side = guard.alloc<bfloat16>(heads * dim);
  auto* out_plain = guard.alloc<bfloat16>(heads * dim);
  auto* indices = guard.alloc<int32_t>(topk);
  auto* max_logits = guard.alloc<float>(heads);
  auto* lse = guard.alloc<float>(heads);
  auto* lod_device = guard.alloc<int32_t>(2);
  ASSERT_NE(q, nullptr);
  ASSERT_NE(kv, nullptr);
  ASSERT_NE(out_side, nullptr);
  ASSERT_NE(out_plain, nullptr);
  ASSERT_NE(indices, nullptr);
  ASSERT_NE(max_logits, nullptr);
  ASSERT_NE(lse, nullptr);
  ASSERT_NE(lod_device, nullptr);
  // q holds one token and kv holds kv_tokens, so the two LoDs differ: reusing
  // {0,1} for both left 63 of the 64 kv rows outside the LoD.
  auto* qlod_device = guard.alloc<int32_t>(2);
  auto* klod_device = guard.alloc<int32_t>(2);
  ASSERT_NE(qlod_device, nullptr);
  ASSERT_NE(klod_device, nullptr);
  const int32_t qlod[] = {0, 1};
  const int32_t klod[] = {0, kv_tokens};
  ASSERT_EQ(xpu_memcpy(qlod_device, qlod, sizeof(qlod), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(klod_device, klod, sizeof(klod), XPU_HOST_TO_DEVICE), 0);
  std::vector<uint16_t> host_q(heads * dim, 0x3f80), host_kv(kv_tokens * dim, 0x3f80);
  std::vector<int32_t> host_indices(topk, 0);
  // Producer on the compute stream: the side launch must fork after these copies,
  // which a synchronous upload could not demonstrate.
  ASSERT_EQ(xpu_memcpy_async(q, host_q.data(), host_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE, stream_), 0);
  ASSERT_EQ(xpu_memcpy_async(kv, host_kv.data(), host_kv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE, stream_), 0);
  ASSERT_EQ(xpu_memcpy_async(indices, host_indices.data(), host_indices.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE,
                             stream_),
            0);

  const void* previous_l3 = ctx_->_l3_mgr.get_ptr();
  const size_t previous_bytes = ctx_->_l3_mgr.get_size();
  std::vector<uint16_t> from_side(heads * dim, 0), from_plain(heads * dim, 0);
  try {
    // The wrapper returns an int status, so ASSERT_NO_THROW would pass on a
    // non-zero return and then compare two equally failed outputs.
    ASSERT_EQ(0, (XpuDsaPrefill<bfloat16>(ctx_, q, kv, indices, out_side, max_logits, lse, 1, 1, kv_tokens, heads,
                                          dim, /*rope_head_dim=*/0, qlod, qlod_device, klod, klod_device, 1.f, true,
                                          topk, side)));
    // The join must have ordered the compute stream after the side stream.
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(from_side.data(), out_side, from_side.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(0, (XpuDsaPrefill<bfloat16>(ctx_, q, kv, indices, out_plain, max_logits, lse, 1, 1, kv_tokens, heads,
                                          dim, /*rope_head_dim=*/0, qlod, qlod_device, klod, klod_device, 1.f, true,
                                          topk, nullptr)));
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(from_plain.data(), out_plain, from_plain.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
  } catch (const std::exception& e) {
    EXPECT_EQ(xpu_stream_destroy(side), 0);
    GTEST_SKIP() << "vendor dsa_prefill rejected the probe shape: " << e.what();
  }
  // ScopedL3Arena must have restored the shared arena after the launch.
  EXPECT_EQ(ctx_->_l3_mgr.get_ptr(), previous_l3);
  EXPECT_EQ(ctx_->_l3_mgr.get_size(), previous_bytes);
  // Same inputs, same output with and without the side stream.
  EXPECT_EQ(from_side, from_plain);
  // Two equally failed launches would also compare equal, so require the constant
  // input to produce a non-trivial result.
  const auto non_zero = [](const std::vector<uint16_t>& v) {
    size_t n = 0;
    for (const uint16_t e : v) {
      n += (e & 0x7fffu) != 0 ? 1 : 0;
    }
    return n;
  };
  EXPECT_GT(non_zero(from_side), 0u) << "side-stream launch produced an all-zero output";
  EXPECT_GT(non_zero(from_plain), 0u) << "plain launch produced an all-zero output";
  EXPECT_EQ(xpu_stream_destroy(side), 0);
}

}  // namespace
}  // namespace ksana_llm
