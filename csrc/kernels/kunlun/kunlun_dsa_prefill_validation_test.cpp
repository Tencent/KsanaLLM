/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_runtime.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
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
  void CheckLongDecodePadding(bool replay);
  void CheckMappedLocalIndices(bool replay);
  static XPUStream stream_;
  static xdnn::Context* ctx_;
  bool had_env_ = false;
  std::string old_env_;
};
XPUStream KunlunDsaPrefillValidationTest::stream_ = nullptr;
xdnn::Context* KunlunDsaPrefillValidationTest::ctx_ = nullptr;

// Long ranked rows have pad columns inside the kernel's active topk width.
// A poisoned row before KV makes an accidental -1 dereference deterministic;
// unlike constant short histories, this catches the original NaN failure.
void KunlunDsaPrefillValidationTest::CheckLongDecodePadding(bool replay) {
  constexpr int heads = 16, dim = 512, width = 2052, valid = 2048, max_seq = 8192;
  for (const int batch : {1, 3}) {
    SCOPED_TRACE(batch);
    xdnn::ctx_guard guard(ctx_);
    auto* q = guard.alloc<bfloat16>(batch * heads * dim);
    auto* storage = guard.alloc<bfloat16>((batch * max_seq + 2) * dim);
    auto* kv = storage + dim;  // guarded pad sink, then packed histories
    auto* local = guard.alloc<int32_t>(batch * width);
    auto* mapped = guard.alloc<int32_t>(batch * width);
    auto* out = guard.alloc<bfloat16>(batch * heads * dim);
    auto* stats = guard.alloc<float>(2 * batch * heads);
    auto* lod = guard.alloc<int32_t>(2 * (batch + 1));
    ASSERT_TRUE(q && storage && local && mapped && out && stats && lod);
    const std::vector<uint16_t> zero_q(batch * heads * dim, 0);
    ASSERT_EQ(xpu_memcpy(q, zero_q.data(), zero_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    std::vector<int32_t> qlod(batch + 1), kvlod(batch + 1), host_local(batch * width);
    auto prepare = [&](int growth) {
      std::vector<uint16_t> host_kv((batch * max_seq + 2) * dim, 0x7fc1);
      std::fill(host_kv.begin() + dim, host_kv.begin() + 2 * dim, 0);
      kvlod[0] = 0;
      for (int row = 0; row < batch; ++row) {
        qlod[row] = row;
        const int length = 4096 + row + growth;
        kvlod[row + 1] = kvlod[row] + length;
        // The input is independent of row width. q=0 gives a uniform softmax;
        // the FP64 oracle below counts the actual zero-slot lanes explicitly.
        const uint16_t value = row == 0 ? 0x4000 : (row == 1 ? 0x4040 : 0x4080);  // 2.0 / 3.0 / 4.0
        std::fill(host_kv.begin() + (kvlod[row] + 2) * dim,
                  host_kv.begin() + (kvlod[row + 1] + 2) * dim, value);
        for (int col = 0; col < width; ++col) {
          host_local[row * width + col] = col < valid ? col : -1;
        }
        // Out-of-request positives must not address a peer's KV either.
        host_local[(row + 1) * width - 1] = length;
      }
      qlod[batch] = batch;
      EXPECT_EQ(xpu_memcpy(storage, host_kv.data(), host_kv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
      EXPECT_EQ(xpu_memcpy(local, host_local.data(), host_local.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
      EXPECT_EQ(xpu_memcpy(lod, qlod.data(), qlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
      EXPECT_EQ(xpu_memcpy(lod + batch + 1, kvlod.data(), kvlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    };
    auto launch = [&]() {
      int rc = XpuMlaGlobalIndices(stream_, local, mapped, lod, lod + batch + 1, batch, width, batch);
      if (rc != 0) return rc;
      return XpuDsaPrefill<bfloat16>(ctx_, q, kv, mapped, out, stats, stats + batch * heads, batch, 1, max_seq,
                                     heads, dim, 0, qlod.data(), lod, kvlod.data(), lod + batch + 1,
                                     1.f, false, width, nullptr);
    };
    auto check = [&]() {
      ASSERT_EQ(xpu_wait(stream_), 0);
      std::vector<uint16_t> got(batch * heads * dim);
      std::vector<float> logsumexp(batch * heads);
      std::vector<int32_t> ids(batch * width), unchanged(batch * width);
      ASSERT_EQ(xpu_memcpy(got.data(), out, got.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
      ASSERT_EQ(xpu_memcpy(logsumexp.data(), stats + batch * heads, logsumexp.size() * sizeof(float),
                           XPU_DEVICE_TO_HOST), 0);
      ASSERT_EQ(xpu_memcpy(ids.data(), mapped, ids.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
      ASSERT_EQ(xpu_memcpy(unchanged.data(), local, unchanged.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
      EXPECT_EQ(unchanged, host_local);
      for (int row = 0; row < batch; ++row) {
        for (int col = 0; col < width; ++col) {
          EXPECT_EQ(ids[row * width + col], col < valid ? kvlod[row] + col + 1 : 0);
        }
        const double expected = static_cast<double>(row + 2) * valid / width;
        for (int head = 0; head < heads; ++head) {
          ASSERT_TRUE(std::isfinite(logsumexp[row * heads + head]));
          EXPECT_NEAR(logsumexp[row * heads + head], std::log(static_cast<double>(width)), 3e-4);
        }
        // One BF16 representable step at this magnitude covers storage rounding,
        // not a blanket relative tolerance that could hide an extra 60 pad lanes.
        int exponent = 0;
        std::frexp(expected, &exponent);
        const double ulp = std::ldexp(1.0, exponent - 8);
        for (int col = 0; col < heads * dim; ++col) {
          const uint32_t bits = static_cast<uint32_t>(got[row * heads * dim + col]) << 16;
          float actual = 0;
          std::memcpy(&actual, &bits, sizeof(actual));
          ASSERT_TRUE(std::isfinite(actual)) << "row=" << row << " col=" << col;
          EXPECT_LE(std::abs(static_cast<double>(actual) - expected), ulp)
              << "row=" << row << " col=" << col << " expected=" << expected << " actual=" << actual;
        }
      }
    };
    prepare(0);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(launch(), 0);
    check();
    ASSERT_FALSE(HasFatalFailure());
    if (!replay) continue;
    struct GraphGuard {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      ~GraphGuard() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
      }
    } captured;
    auto stream = reinterpret_cast<cudaStream_t>(stream_);
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
    const int rc = launch();
    const cudaError_t end_rc = cudaStreamEndCapture(stream, &captured.graph);
    ASSERT_EQ(rc, 0);
    ASSERT_EQ(end_rc, cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), cudaSuccess);
    for (const int growth : {1, 3, 0}) {
      prepare(growth);
      ASSERT_FALSE(HasFatalFailure());
      ASSERT_EQ(cudaGraphLaunch(captured.exec, stream), cudaSuccess);
      check();
      ASSERT_FALSE(HasFatalFailure());
    }
  }
}

TEST_F(KunlunDsaPrefillValidationTest, LongDecodePaddingUsesZeroSlotInEager) { CheckLongDecodePadding(false); }

TEST_F(KunlunDsaPrefillValidationTest, LongDecodePaddingUsesZeroSlotInReplay) { CheckLongDecodePadding(true); }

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
TEST_F(KunlunDsaPrefillValidationTest, BatchedMqaLogitsMatchPerRequestScoring) {
  constexpr int batch = 8, heads = 32, dim = 128, max_keys = 4;
  const int32_t qhost[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  const int32_t khost[] = {0, 1, 3, 6, 10, 11, 13, 16, 20};
  xdnn::ctx_guard guard(ctx_);
  auto* q = guard.alloc<bfloat16>(batch * heads * dim);
  auto* k = guard.alloc<bfloat16>(khost[batch] * dim);
  auto* w = guard.alloc<float>(batch * heads);
  auto* logits = guard.alloc<float>(batch * max_keys);
  auto* reference = guard.alloc<float>(batch * max_keys);
  auto* qlod = guard.alloc<int32_t>(batch + 1);
  auto* klod = guard.alloc<int32_t>(batch + 1);
  auto* single_lod = guard.alloc<int32_t>(4);
  ASSERT_TRUE(q && k && w && logits && reference && qlod && klod && single_lod);
  std::vector<uint16_t> qdata(batch * heads * dim), kdata(khost[batch] * dim);
  for (size_t i = 0; i < qdata.size(); ++i) qdata[i] = 0x3f00 + i % 128;
  for (size_t i = 0; i < kdata.size(); ++i) kdata[i] = 0x3e80 + i % 256;
  std::vector<float> weights(batch * heads, 1.f / heads);
  ASSERT_EQ(xpu_memcpy(q, qdata.data(), qdata.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(k, kdata.data(), kdata.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(w, weights.data(), weights.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(qlod, qhost, sizeof(qhost), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(klod, khost, sizeof(khost), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuDsaMqaLogits<bfloat16>(ctx_, q, w, k, logits, batch, 1, max_keys, heads, dim,
                                     qhost, qlod, khost, klod, false), 0);
  for (int row = 0; row < batch; ++row) {
    const int32_t lod[] = {0, 1, 0, khost[row + 1] - khost[row]};
    ASSERT_EQ(xpu_memcpy(single_lod, lod, sizeof(lod), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(XpuDsaMqaLogits<bfloat16>(ctx_, q + row * heads * dim, w + row * heads,
                                       k + khost[row] * dim, reference + row * max_keys, 1, 1, max_keys, heads, dim,
                                       lod, single_lod, lod + 2, single_lod + 2, false), 0);
  }
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<float> got(batch * max_keys), expected(batch * max_keys);
  ASSERT_EQ(xpu_memcpy(got.data(), logits, got.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
  ASSERT_EQ(xpu_memcpy(expected.data(), reference, expected.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
  for (int row = 0; row < batch; ++row) {
    for (int col = 0; col < khost[row + 1] - khost[row]; ++col) {
      EXPECT_EQ(got[row * max_keys + col], expected[row * max_keys + col]) << "row=" << row << " col=" << col;
    }
  }
}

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
    // This shape is accepted by the installed vendor, so a throw here is a real
    // failure: converting it to a skip would hide a broken wrapper or a regression.
    EXPECT_EQ(xpu_stream_destroy(side), 0);
    FAIL() << "vendor dsa_prefill threw on a supported probe shape: " << e.what();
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

// Distinguish true LoD consumption from two equally wrong constant outputs:
// q=0 makes attention uniform, and KV rows 0..3 are 1, 4..7 are 3. With topk=16,
// varying the first request's length from 4 to 8 must change its mean from 1 to 2.
// KV indices are absolute row ids, not offsets relative to each LoD segment.
TEST_F(KunlunDsaPrefillValidationTest, ReplayLoDMirrorsMatchLengthSensitiveEager) {
  constexpr int batch = 2, heads = 16, dim = 512, topk = 16, total_kv = 32;
  xdnn::ctx_guard guard(ctx_);
  auto* q = guard.alloc<bfloat16>(batch * heads * dim);
  auto* kv = guard.alloc<bfloat16>(total_kv * dim);
  auto* indices = guard.alloc<int32_t>(batch * topk);
  auto* out = guard.alloc<bfloat16>(batch * heads * dim);
  auto* max_logits = guard.alloc<float>(batch * heads);
  auto* lse = guard.alloc<float>(batch * heads);
  auto* qlod_device = guard.alloc<int32_t>(batch + 1);
  auto* kvlod_device = guard.alloc<int32_t>(batch + 1);
  ASSERT_NE(q, nullptr);
  ASSERT_NE(kv, nullptr);
  ASSERT_NE(indices, nullptr);
  ASSERT_NE(out, nullptr);
  ASSERT_NE(max_logits, nullptr);
  ASSERT_NE(lse, nullptr);
  ASSERT_NE(qlod_device, nullptr);
  ASSERT_NE(kvlod_device, nullptr);
  const std::array<int32_t, 3> qlod = {0, 1, 2};
  std::array<int32_t, 3> host_kvlod = {0, 4, total_kv};
  std::vector<uint16_t> host_q(batch * heads * dim, 0);
  std::vector<uint16_t> host_kv(total_kv * dim, 0x4000);  // 2.0
  std::fill(host_kv.begin(), host_kv.begin() + 4 * dim, 0x3f80);  // 1.0
  std::fill(host_kv.begin() + 4 * dim, host_kv.begin() + 8 * dim, 0x4040);  // 3.0
  std::vector<int32_t> host_indices(batch * topk);
  for (int i = 0; i < batch * topk; ++i) host_indices[i] = i;
  ASSERT_EQ(xpu_memcpy(q, host_q.data(), host_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(kv, host_kv.data(), host_kv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(indices, host_indices.data(), host_indices.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(qlod_device, qlod.data(), sizeof(qlod), XPU_HOST_TO_DEVICE), 0);
  const auto upload_lod = [&](int boundary) {
    const int32_t lod[] = {0, boundary, total_kv};
    return xpu_memcpy(kvlod_device, lod, sizeof(lod), XPU_HOST_TO_DEVICE);
  };
  const auto launch = [&]() {
    return XpuDsaPrefill<bfloat16>(ctx_, q, kv, indices, out, max_logits, lse, batch, 1, total_kv,
                                   heads, dim, 0, qlod.data(), qlod_device, host_kvlod.data(), kvlod_device,
                                   1.f, false, topk, nullptr);
  };
  const auto read = [&](std::vector<uint16_t>& result) {
    return xpu_memcpy(result.data(), out, result.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST);
  };
  std::array<std::vector<uint16_t>, 2> eager;
  for (int step = 0; step < 2; ++step) {
    const int boundary = step == 0 ? 4 : 8;
    host_kvlod[1] = boundary;
    ASSERT_EQ(upload_lod(boundary), 0);
    ASSERT_EQ(launch(), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    eager[step].resize(batch * heads * dim);
    ASSERT_EQ(read(eager[step]), 0);
    std::cout << "LOD_EAGER boundary=" << boundary << " first_bits=" << eager[step][0]
              << " second_bits=" << eager[step][heads * dim] << std::endl;
  }
  ASSERT_FALSE(std::equal(eager[0].begin(), eager[0].end(), eager[1].begin()))
      << "probe is invalid: eager must respond to changing the number of selected KV rows";
  for (int i = 0; i < heads * dim; ++i) {
    ASSERT_EQ(eager[0][i], uint16_t{0x3f80}) << "uniform attention over four 1.0 rows";
    ASSERT_EQ(eager[1][i], uint16_t{0x4000}) << "uniform attention over four 1.0 plus four 3.0 rows";
  }

  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream_);
  host_kvlod[1] = 4;
  ASSERT_EQ(upload_lod(4), 0);
  struct GraphGuard {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~GraphGuard() {
      if (exec) cudaGraphExecDestroy(exec);
      if (graph) cudaGraphDestroy(graph);
    }
  } captured;
  ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
  const int capture_rc = launch();
  const cudaError_t end_rc = cudaStreamEndCapture(cuda_stream, &captured.graph);
  ASSERT_EQ(capture_rc, 0);
  ASSERT_EQ(end_rc, cudaSuccess);
  ASSERT_NE(captured.graph, nullptr);
  ASSERT_EQ(cudaGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), cudaSuccess);

  // Keep the capture-time host LoD at length 4 while updating its device mirror
  // to 8. This separately verifies what the replay reads for this fixed shape.
  ASSERT_EQ(upload_lod(8), 0);
  ASSERT_EQ(cudaGraphLaunch(captured.exec, cuda_stream), cudaSuccess);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<uint16_t> device_only(batch * heads * dim);
  ASSERT_EQ(read(device_only), 0);
  std::cout << "LOD_DEVICE_ONLY host_boundary=4 device_boundary=8 first_bits=" << device_only[0] << std::endl;
  const auto device_mismatch = std::mismatch(device_only.begin(), device_only.end(), eager[1].begin());
  EXPECT_EQ(device_mismatch.first, device_only.end())
      << "device-only replay differs at element " << (device_mismatch.first - device_only.begin());

  for (int step = 0; step < 2; ++step) {
    SCOPED_TRACE("updated_host_and_device_step=" + std::to_string(step));
    host_kvlod[1] = step == 0 ? 4 : 8;
    ASSERT_EQ(upload_lod(host_kvlod[1]), 0);
    ASSERT_EQ(cudaGraphLaunch(captured.exec, cuda_stream), cudaSuccess);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> got(batch * heads * dim);
    ASSERT_EQ(read(got), 0);
    std::cout << "LOD_REPLAY boundary=" << host_kvlod[1] << " first_bits=" << got[0]
              << " second_bits=" << got[heads * dim] << std::endl;
    const auto mismatch = std::mismatch(got.begin(), got.end(), eager[step].begin());
    EXPECT_EQ(mismatch.first, got.end()) << "first mismatch at element " << (mismatch.first - got.begin());
  }
}

TEST_F(KunlunDsaPrefillValidationTest, MqaReplayReadsOneToRankedPoolCountWithinFixedEnvelope) {
  constexpr int heads = 16, dim = 128, max_kv = 1024;
  xdnn::ctx_guard guard(ctx_);
  auto* q = guard.alloc<bfloat16>(heads * dim);
  auto* k = guard.alloc<bfloat16>(max_kv * dim);
  auto* weights = guard.alloc<float>(heads);
  auto* out = guard.alloc<float>(max_kv);
  auto* qlod_dev = guard.alloc<int32_t>(2);
  auto* klod_dev = guard.alloc<int32_t>(2);
  ASSERT_TRUE(q && k && weights && out && qlod_dev && klod_dev);
  const std::vector<uint16_t> q_host(heads * dim, 0x3f80), k_host(max_kv * dim, 0x3f80);
  const std::vector<float> weights_host(heads, 1.f), clear(max_kv, -std::numeric_limits<float>::infinity());
  const int32_t qlod[] = {0, 1};
  int32_t klod[] = {0, 1};
  ASSERT_EQ(xpu_memcpy(q, q_host.data(), q_host.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(k, k_host.data(), k_host.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(weights, weights_host.data(), weights_host.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(qlod_dev, qlod, sizeof(qlod), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(klod_dev, klod, sizeof(klod), XPU_HOST_TO_DEVICE), 0);
  auto launch = [&]() {
    return XpuDsaMqaLogits<bfloat16>(ctx_, q, weights, k, out, 1, 1, max_kv, heads, dim,
                                     qlod, qlod_dev, klod, klod_dev, false);
  };
  ASSERT_EQ(launch(), 0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  auto stream = reinterpret_cast<cudaStream_t>(stream_);
  struct GraphGuard {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~GraphGuard() {
      if (exec) cudaGraphExecDestroy(exec);
      if (graph) cudaGraphDestroy(graph);
    }
  } captured;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
  const int capture_rc = launch();
  const cudaError_t end_rc = cudaStreamEndCapture(stream, &captured.graph);
  ASSERT_EQ(capture_rc, 0);
  ASSERT_EQ(end_rc, cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), cudaSuccess);
  for (int count : {1, 513, 1}) {
    SCOPED_TRACE("pool_count=" + std::to_string(count));
    klod[1] = count;
    ASSERT_EQ(xpu_memcpy(klod_dev, klod, sizeof(klod), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(out, clear.data(), clear.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(cudaGraphLaunch(captured.exec, stream), cudaSuccess);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<float> got(max_kv), expected(max_kv);
    ASSERT_EQ(xpu_memcpy(got.data(), out, got.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(out, clear.data(), clear.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(launch(), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(expected.data(), out, expected.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    for (int i = 0; i < count; ++i) {
      ASSERT_GT(expected[i], 0.f) << "eager must write every valid pool score";
      EXPECT_FLOAT_EQ(got[i], expected[i]) << "pool=" << i;
    }
  }
}

// Establish the installed sparse-attention index ABI with two different KV
// histories. Allocate guard rows so either local or global interpretation stays
// addressable: this probe must never turn an ABI mismatch into an XPU fault.
// The layer sizes dense_kv to the configured envelope and passes that envelope as
// max_seq_kv, while only the rows inside the device KV LoD hold this step's
// history; everything past them is whatever the previous step left there. Pin
// that the kernel reads the LoD and not the envelope: the same valid rows with a
// NaN, a huge, and a zeroed tail must produce bit-identical output.
TEST_F(KunlunDsaPrefillValidationTest, PrefillIgnoresKvRowsBeyondTheDeviceLod) {
  constexpr int heads = 16, dim = 512, topk = 16, valid = 64, envelope = 256;
  xdnn::ctx_guard guard(ctx_);
  auto* q = guard.alloc<bfloat16>(heads * dim);
  auto* kv = guard.alloc<bfloat16>(envelope * dim);
  auto* indices = guard.alloc<int32_t>(topk);
  auto* out = guard.alloc<bfloat16>(heads * dim);
  auto* maximum = guard.alloc<float>(heads);
  auto* lse = guard.alloc<float>(heads);
  auto* qlod_device = guard.alloc<int32_t>(2);
  auto* kvlod_device = guard.alloc<int32_t>(2);
  ASSERT_TRUE(q && kv && indices && out && maximum && lse && qlod_device && kvlod_device);
  const int32_t qlod[] = {0, 1}, kvlod[] = {0, valid};
  const std::vector<uint16_t> host_q(heads * dim, 0x3f80);
  std::vector<int32_t> host_indices(topk);
  for (int col = 0; col < topk; ++col) host_indices[col] = (col * 3) % valid;
  ASSERT_EQ(xpu_memcpy(q, host_q.data(), host_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(indices, host_indices.data(), host_indices.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(qlod_device, qlod, sizeof(qlod), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(kvlod_device, kvlod, sizeof(kvlod), XPU_HOST_TO_DEVICE), 0);
  // 0x7fc1 is a bf16 NaN, 0x7f00 is 3.4e38: either one poisons the sum if read.
  const std::vector<uint16_t> tails[] = {{0x7fc1}, {0x7f00}, {0x0000}};
  std::vector<uint16_t> reference;
  for (const auto& tail : tails) {
    std::vector<uint16_t> host_kv(envelope * dim, tail[0]);
    for (int row = 0; row < valid; ++row) {
      for (int col = 0; col < dim; ++col) {
        host_kv[static_cast<size_t>(row) * dim + col] = static_cast<uint16_t>(0x3f00 + (row * 7 + col) % 0x40);
      }
    }
    ASSERT_EQ(xpu_memcpy(kv, host_kv.data(), host_kv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(0, (XpuDsaPrefill<bfloat16>(ctx_, q, kv, indices, out, maximum, lse, 1, 1, envelope, heads, dim, 0, qlod,
                                          qlod_device, kvlod, kvlod_device, 1.f, false, topk, nullptr)));
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> got(heads * dim);
    ASSERT_EQ(xpu_memcpy(got.data(), out, got.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    for (size_t col = 0; col < got.size(); ++col) {
      ASSERT_TRUE((got[col] & 0x7f80) != 0x7f80) << "tail bits " << std::hex << tail[0] << " leaked a NaN/inf at "
                                                 << std::dec << col;
    }
    if (reference.empty()) {
      reference = got;
    } else {
      EXPECT_EQ(got, reference) << "tail bits " << std::hex << tail[0] << " changed the output";
    }
  }
  EXPECT_GT(std::count_if(reference.begin(), reference.end(), [](uint16_t v) { return (v & 0x7fff) != 0; }), 0);
}

TEST_F(KunlunDsaPrefillValidationTest, SparseIndicesAddressConcatenatedKvGlobally) {
  constexpr int batch = 2, heads = 16, dim = 512, topk = 16, allocated_kv = 16;
  xdnn::ctx_guard guard(ctx_);
  auto* q = guard.alloc<bfloat16>(batch * heads * dim);
  auto* kv = guard.alloc<bfloat16>(allocated_kv * dim);
  auto* indices = guard.alloc<int32_t>(batch * topk);
  auto* out = guard.alloc<bfloat16>(batch * heads * dim);
  auto* maximum = guard.alloc<float>(batch * heads);
  auto* lse = guard.alloc<float>(batch * heads);
  auto* qlod_device = guard.alloc<int32_t>(3);
  auto* kvlod_device = guard.alloc<int32_t>(3);
  ASSERT_TRUE(q && kv && indices && out && maximum && lse && qlod_device && kvlod_device);
  const int32_t qlod[] = {0, 1, 2}, kvlod[] = {0, 4, 8};
  const std::vector<uint16_t> host_q(batch * heads * dim, 0);
  std::vector<uint16_t> host_kv(allocated_kv * dim, 0x40a0);  // guard rows: 5.0
  std::fill(host_kv.begin(), host_kv.begin() + 4 * dim, 0x3f80);  // request A: 1.0
  std::fill(host_kv.begin() + 4 * dim, host_kv.begin() + 8 * dim, 0x4040);  // request B: 3.0
  ASSERT_EQ(xpu_memcpy(q, host_q.data(), host_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(kv, host_kv.data(), host_kv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(qlod_device, qlod, sizeof(qlod), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(kvlod_device, kvlod, sizeof(kvlod), XPU_HOST_TO_DEVICE), 0);
  for (const bool global : {false, true}) {
    SCOPED_TRACE(global ? "global indices" : "local indices");
    std::vector<int32_t> host_indices(batch * topk, 0);
    for (int col = 0; col < 4; ++col) {
      host_indices[col] = col;
      host_indices[topk + col] = col + (global ? 4 : 0);
    }
    ASSERT_EQ(xpu_memcpy(indices, host_indices.data(), host_indices.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(0, (XpuDsaPrefill<bfloat16>(ctx_, q, kv, indices, out, maximum, lse, batch, 1, 4, heads,
                                          dim, 0, qlod, qlod_device, kvlod, kvlod_device, 1.f, false, topk, nullptr)));
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> got(batch * heads * dim);
    ASSERT_EQ(xpu_memcpy(got.data(), out, got.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    std::cout << "SPARSE_INDEX_ABI global=" << global << " A_bits=" << got[0]
              << " B_bits=" << got[heads * dim] << std::endl;
    for (int col = 0; col < heads * dim; ++col) {
      ASSERT_EQ(got[col], uint16_t{0x3f80});
      ASSERT_EQ(got[heads * dim + col], global ? uint16_t{0x4040} : uint16_t{0x3f80})
          << "LoD does not automatically add the request's concatenated-KV base to each index";
    }
  }
}

void KunlunDsaPrefillValidationTest::CheckMappedLocalIndices(bool replay) {
  constexpr int batch = 2, heads = 16, dim = 512, topk = 16, allocated_kv = 16;
  xdnn::ctx_guard guard(ctx_);
  auto* q = guard.alloc<bfloat16>(batch * heads * dim);
  auto* storage = guard.alloc<bfloat16>((allocated_kv + 2) * dim);
  ASSERT_NE(storage, nullptr);
  auto* kv = storage + dim;  // Poison guard, zero sink, then packed histories.
  auto* local = guard.alloc<int32_t>(batch * topk);
  auto* mapped = guard.alloc<int32_t>(batch * topk);
  auto* out = guard.alloc<bfloat16>(batch * heads * dim);
  auto* maximum = guard.alloc<float>(batch * heads);
  auto* lse = guard.alloc<float>(batch * heads);
  auto* qlod_device = guard.alloc<int32_t>(3);
  auto* kvlod_device = guard.alloc<int32_t>(3);
  ASSERT_TRUE(q && local && mapped && out && maximum && lse && qlod_device && kvlod_device);
  const int32_t qlod[] = {0, 1, 2};
  int32_t kvlod[] = {0, 4, 8};
  const std::vector<uint16_t> zero_q(batch * heads * dim, 0);
  std::vector<int32_t> host_local(batch * topk);
  ASSERT_EQ(xpu_memcpy(q, zero_q.data(), zero_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(qlod_device, qlod, sizeof(qlod), XPU_HOST_TO_DEVICE), 0);
  auto set_inputs = [&](int base) {
    // LoD still counts unpadded rows; only the physical KV view is shifted.
    kvlod[1] = base;
    kvlod[2] = base + 4;
    std::vector<uint16_t> data((allocated_kv + 2) * dim, 0x7fc1);
    std::fill(data.begin() + dim, data.begin() + 2 * dim, 0);
    std::fill(data.begin() + 2 * dim, data.begin() + (base + 2) * dim, 0x3f80);
    std::fill(data.begin() + (base + 2) * dim, data.begin() + (base + 6) * dim, 0x4040);
    host_local.assign(batch * topk, -1);
    for (int i = 0; i < base; ++i) host_local[i] = i;
    for (int i = 0; i < 4; ++i) host_local[topk + i] = i;
    host_local[topk - 1] = base;
    host_local[batch * topk - 1] = 4;
    ASSERT_EQ(xpu_memcpy(storage, data.data(), data.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(local, host_local.data(), host_local.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(kvlod_device, kvlod, sizeof(kvlod), XPU_HOST_TO_DEVICE), 0);
  };
  auto launch = [&]() -> int {
    const int rc = XpuMlaGlobalIndices(stream_, local, mapped, qlod_device, kvlod_device, batch, topk, batch);
    if (rc != 0) return rc;
    return XpuDsaPrefill<bfloat16>(ctx_, q, kv, mapped, out, maximum, lse, batch, 1, 5, heads, dim, 0, qlod,
                                   qlod_device, kvlod, kvlod_device, 1.f, false, topk, nullptr);
  };
  auto check = [&]() {
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> values(batch * heads * dim), sink(dim), poison(dim);
    std::vector<int32_t> ids(batch * topk), unchanged(batch * topk);
    ASSERT_EQ(xpu_memcpy(values.data(), out, values.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(sink.data(), kv, sink.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(poison.data(), storage, poison.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(ids.data(), mapped, ids.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(unchanged.data(), local, unchanged.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
    EXPECT_EQ(unchanged, host_local);
    for (int row = 0; row < batch; ++row) {
      const int length = kvlod[row + 1] - kvlod[row];
      for (int col = 0; col < topk; ++col) {
        const int i = row * topk + col;
        EXPECT_EQ(ids[i], host_local[i] >= 0 && host_local[i] < length ? kvlod[row] + host_local[i] + 1 : 0);
      }
    }
    for (int i = 0; i < dim; ++i) {
      EXPECT_EQ(sink[i], 0);
      EXPECT_EQ(poison[i], uint16_t{0x7fc1});
    }
    for (int i = 0; i < heads * dim; ++i) {
      ASSERT_EQ(values[i], uint16_t{0x3f80});
      ASSERT_EQ(values[heads * dim + i], uint16_t{0x4040});
    }
  };
  for (int base : {4, 5}) {
    SCOPED_TRACE("eager_base=" + std::to_string(base));
    set_inputs(base);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(launch(), 0);
    check();
    ASSERT_FALSE(HasFatalFailure());
  }
  if (!replay) return;
  set_inputs(4);
  ASSERT_FALSE(HasFatalFailure());
  auto stream = reinterpret_cast<cudaStream_t>(stream_);
  struct GraphGuard {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~GraphGuard() {
      if (exec) cudaGraphExecDestroy(exec);
      if (graph) cudaGraphDestroy(graph);
    }
  } captured;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
  const int launch_rc = launch();
  const cudaError_t end_rc = cudaStreamEndCapture(stream, &captured.graph);
  ASSERT_EQ(launch_rc, 0);
  ASSERT_EQ(end_rc, cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), cudaSuccess);
  for (int base : {4, 5}) {
    set_inputs(base);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(cudaGraphLaunch(captured.exec, stream), cudaSuccess);
    check();
    ASSERT_FALSE(HasFatalFailure());
  }
}

TEST_F(KunlunDsaPrefillValidationTest, MappedLocalIndicesMatchSeparateHistoriesInEager) {
  CheckMappedLocalIndices(false);
}

TEST_F(KunlunDsaPrefillValidationTest, MappedLocalIndicesMatchSeparateHistoriesInReplay) {
  CheckMappedLocalIndices(true);
}

// Exercise real multi-request causal prefill, not just a single constant key.
// Absolute indices stay inside each request's KV segment. The side gather must
// preserve the BF16 output and join before downstream reads it. FP32 LSE is
// scratch (the GLM path has no attention sink); report its rounding difference
// separately rather than requiring an unused intermediate to be bit-identical.
TEST_F(KunlunDsaPrefillValidationTest, CausalMultiRequestSideGatherMatchesSerial) {
  constexpr int batch = 4, per_request = 64, tokens = batch * per_request;
  constexpr int heads = 16, dim = 512, topk = 32;
  xdnn::ctx_guard guard(ctx_);
  auto* q = guard.alloc<bfloat16>(tokens * heads * dim);
  auto* kv = guard.alloc<bfloat16>(tokens * dim);
  auto* indices = guard.alloc<int32_t>(tokens * topk);
  auto* out = guard.alloc<bfloat16>(tokens * heads * dim);
  auto* max_logits = guard.alloc<float>(tokens * heads);
  auto* lse = guard.alloc<float>(tokens * heads);
  auto* lod = guard.alloc<int32_t>(batch + 1);
  ASSERT_TRUE(q && kv && indices && out && max_logits && lse && lod);
  const int32_t host_lod[] = {0, 64, 128, 192, 256};
  std::vector<uint16_t> host_q(tokens * heads * dim), host_kv(tokens * dim);
  for (size_t i = 0; i < host_q.size(); ++i) host_q[i] = (i % 3 == 0) ? 0x3d80 : 0xbd80;
  for (int row = 0; row < tokens; ++row) {
    for (int col = 0; col < dim; ++col) {
      const uint16_t values[] = {0x3e80, 0x3f00, 0x3f40, 0x3f80};
      host_kv[row * dim + col] = values[(row / per_request + row + col) % 4];
    }
  }
  std::vector<int32_t> host_indices(tokens * topk);
  for (int row = 0; row < tokens; ++row) {
    for (int col = 0; col < topk; ++col) {
      host_indices[row * topk + col] = (row / per_request) * per_request +
                                      (col * 7) % (row % per_request + 1);
    }
  }
  ASSERT_EQ(xpu_memcpy(q, host_q.data(), host_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(kv, host_kv.data(), host_kv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(indices, host_indices.data(), host_indices.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(lod, host_lod, sizeof(host_lod), XPU_HOST_TO_DEVICE), 0);
  XPUStream side = nullptr;
  ASSERT_EQ(xpu_stream_create(&side), 0);
  std::vector<uint16_t> reference(host_q.size()), actual(host_q.size());
  std::vector<float> reference_lse(tokens * heads), actual_lse(tokens * heads);
  for (int path = 0; path < 2; ++path) {
    ASSERT_EQ(XpuDsaPrefill<bfloat16>(ctx_, q, kv, indices, out, max_logits, lse, batch, per_request,
                                      per_request, heads, dim, 0, host_lod, lod, host_lod, lod,
                                      0.04419417f, true, topk, path == 0 ? nullptr : side), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    auto& values = path == 0 ? reference : actual;
    auto& ls = path == 0 ? reference_lse : actual_lse;
    ASSERT_EQ(xpu_memcpy(values.data(), out, values.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(ls.data(), lse, ls.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
  }
  EXPECT_EQ(reference, actual);
  float max_lse_diff = 0.f;
  for (size_t i = 0; i < actual_lse.size(); ++i) {
    ASSERT_TRUE(std::isfinite(reference_lse[i]) && std::isfinite(actual_lse[i]));
    max_lse_diff = std::max(max_lse_diff, std::abs(reference_lse[i] - actual_lse[i]));
  }
  std::cout << "CAUSAL_SIDE_GATHER bf16_bits_equal=" << (reference == actual)
            << " scratch_lse_max_abs_diff=" << max_lse_diff << std::endl;
  EXPECT_GT(std::count_if(actual.begin(), actual.end(), [](uint16_t v) { return (v & 0x7fff) != 0; }), 0);
  EXPECT_EQ(xpu_stream_destroy(side), 0);
}

}  // namespace
}  // namespace ksana_llm
