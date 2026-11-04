/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_runtime.h>
#include <infer_ops.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"

namespace ksana_llm {
namespace {

class KunlunPrefillKvStoreTest : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(xpu_stream_create(&stream_), 0);
    ctx_ = xdnn::create_context();
    ASSERT_NE(ctx_, nullptr);
    ctx_->set_stream(stream_);
  }
  void TearDown() override {
    EXPECT_EQ(xpu_wait(stream_), 0);
    for (void* p : buffers_) EXPECT_EQ(xpu_free(p), 0);
    xdnn::destroy_context(ctx_);
    EXPECT_EQ(xpu_stream_destroy(stream_), 0);
  }
  template <typename T>
  T* Alloc(size_t count) {
    void* p = nullptr;
    if (xpu_malloc(&p, count * sizeof(T)) != 0) return nullptr;
    buffers_.push_back(p);
    return static_cast<T*>(p);
  }
  void Compare(const std::vector<uint16_t>& actual, const std::vector<uint16_t>& expected) {
    auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
    ASSERT_EQ(mismatch.first, actual.end()) << "first differing element=" << (mismatch.first - actual.begin());
  }
  XPUStream stream_ = nullptr;
  xdnn::Context* ctx_ = nullptr;
  std::vector<void*> buffers_;
};

TEST_F(KunlunPrefillKvStoreTest, RaggedCrossPagePayloadAndCanaries) {
  constexpr int block_tokens = 64;
  constexpr int64_t stride = 813824 / sizeof(uint16_t);
  constexpr int guard = 32, layer_offset = 123;
  for (int width : {255, 512, 641}) {
    const std::vector<int32_t> lod = {0, 0, 63, 128, 129, 4129};
    const int batch = static_cast<int>(lod.size()) - 1;
    const int tokens = lod.back();
    const int cols = 63, blocks = 140;
    const size_t cache_count = static_cast<size_t>(blocks) * stride + layer_offset + 2 * guard;
    auto* packed = Alloc<uint16_t>(static_cast<size_t>(tokens) * width);
    auto* cache_base = Alloc<uint16_t>(cache_count);
    auto* table = Alloc<int32_t>(batch * cols);
    auto* d_lod = Alloc<int32_t>(lod.size());
    ASSERT_NE(packed, nullptr);
    ASSERT_NE(cache_base, nullptr);
    ASSERT_NE(table, nullptr);
    ASSERT_NE(d_lod, nullptr);
    std::vector<uint16_t> payload(static_cast<size_t>(tokens) * width);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint16_t>(i * 37 + 123);
    std::vector<int32_t> pages(batch * cols, -1);
    std::vector<uint16_t> blank(cache_count, 0x5a5a), expected = blank;
    int physical = blocks - 1;
    for (int seq = 0; seq < batch; ++seq) {
      const int length = lod[seq + 1] - lod[seq];
      for (int page = 0; page < (length + block_tokens - 1) / block_tokens; ++page) {
        pages[seq * cols + page] = physical--;
      }
      for (int pos = 0; pos < length; ++pos) {
        const int block = pages[seq * cols + pos / block_tokens];
        const int64_t dst = guard + layer_offset + static_cast<int64_t>(block) * stride + (pos % block_tokens) * width;
        std::copy_n(payload.data() + static_cast<size_t>(lod[seq] + pos) * width, width, expected.data() + dst);
      }
    }
    ASSERT_EQ(xpu_memcpy(packed, payload.data(), payload.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(cache_base, blank.data(), cache_count * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(table, pages.data(), pages.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(d_lod, lod.data(), lod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(XpuMlaStorePrefillKv(ctx_, packed, cache_base + guard + layer_offset, table, d_lod, tokens, batch,
                                   blocks, cols, block_tokens, width, stride), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> actual(cache_count);
    ASSERT_EQ(xpu_memcpy(actual.data(), cache_base, cache_count * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    Compare(actual, expected);
    ASSERT_FALSE(HasFatalFailure());
  }
}

TEST_F(KunlunPrefillKvStoreTest, ReplayReadsUpdatedDeviceBoundariesAndPages) {
  constexpr int tokens = 128, width = 512, cols = 2, blocks = 6;
  constexpr int64_t stride = 813824 / sizeof(uint16_t);
  auto* packed = Alloc<uint16_t>(tokens * width);
  auto* cache = Alloc<uint16_t>(blocks * stride);
  auto* table = Alloc<int32_t>(2 * cols);
  auto* lod = Alloc<int32_t>(3);
  ASSERT_NE(packed, nullptr);
  ASSERT_NE(cache, nullptr);
  ASSERT_NE(table, nullptr);
  ASSERT_NE(lod, nullptr);
  const int32_t initial_lod[] = {0, 65, tokens}, initial_pages[] = {5, 4, 3, 2};
  ASSERT_EQ(xpu_memcpy(lod, initial_lod, sizeof(initial_lod), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(table, initial_pages, sizeof(initial_pages), XPU_HOST_TO_DEVICE), 0);
  const auto stream = reinterpret_cast<cudaStream_t>(stream_);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
  const int rc = XpuMlaStorePrefillKv(ctx_, packed, cache, table, lod, tokens, 2, blocks, cols, 64, width, stride);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(rc, 0);
  ASSERT_NE(graph, nullptr);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  for (int boundary : {63, 65, 0, 128}) {
    const int32_t host_lod[] = {0, boundary, tokens};
    const int32_t pages[] = {1, 5, 4, 2};
    std::vector<uint16_t> input(tokens * width, static_cast<uint16_t>(boundary + 777));
    std::vector<uint16_t> blank(blocks * stride, 0x5a5a), expected = blank;
    for (int seq = 0; seq < 2; ++seq) {
      for (int pos = 0; pos < host_lod[seq + 1] - host_lod[seq]; ++pos) {
        const int64_t dst = static_cast<int64_t>(pages[seq * cols + pos / 64]) * stride + (pos % 64) * width;
        std::copy_n(input.data() + (host_lod[seq] + pos) * width, width, expected.data() + dst);
      }
    }
    ASSERT_EQ(xpu_memcpy(packed, input.data(), input.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(cache, blank.data(), blank.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(lod, host_lod, sizeof(host_lod), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(table, pages, sizeof(pages), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> actual(blank.size());
    ASSERT_EQ(xpu_memcpy(actual.data(), cache, actual.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    Compare(actual, expected);
    ASSERT_FALSE(HasFatalFailure());
  }
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
}

TEST_F(KunlunPrefillKvStoreTest, PrefixCrossPageAndGatherAreBitExact) {
  // Mixed first/continuation chunks, an empty segment, unaligned prefixes and
  // a full 8K continuation. Physical pages are reversed and separated by gaps.
  constexpr int width = 512, block_tokens = 64, guard = 32, layer_offset = 123;
  constexpr int64_t stride = 813824 / sizeof(uint16_t);
  const std::vector<int> prefixes = {0, 1, 63, 64, 8192};
  const std::vector<int> queries = {0, 1, 63, 65, 8192};
  const int batch = static_cast<int>(prefixes.size());
  std::vector<int32_t> qlod(1, 0), kvlod(1, 0);
  std::vector<uint64_t> prefix_lod(1, 0);
  int cols = 0, page_count = 0;
  for (int seq = 0; seq < batch; ++seq) {
    qlod.push_back(qlod.back() + queries[seq]);
    kvlod.push_back(kvlod.back() + prefixes[seq] + queries[seq]);
    prefix_lod.push_back(prefix_lod.back() + prefixes[seq]);
    const int pages = (prefixes[seq] + queries[seq] + block_tokens - 1) / block_tokens;
    cols = std::max(cols, pages);
    page_count += pages;
  }
  const int blocks = page_count * 2 + 5;
  const size_t cache_size = static_cast<size_t>(blocks) * stride + layer_offset + 2 * guard;
  std::vector<int32_t> pages(batch * cols, -1);
  int physical = blocks - 1;
  for (int seq = 0; seq < batch; ++seq) {
    for (int p = 0; p < (prefixes[seq] + queries[seq] + block_tokens - 1) / block_tokens; ++p) {
      pages[seq * cols + p] = physical;
      physical -= 2;
    }
  }
  std::vector<uint16_t> input(static_cast<size_t>(qlod.back()) * width);
  for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<uint16_t>(i * 37 + 123);
  std::vector<uint16_t> initial(cache_size), expected;
  for (size_t i = 0; i < initial.size(); ++i) initial[i] = static_cast<uint16_t>(i * 13 + i / 65536 + 7);
  expected = initial;
  for (int seq = 0; seq < batch; ++seq) {
    for (int t = 0; t < queries[seq]; ++t) {
      const int pos = prefixes[seq] + t;
      const int64_t dst =
          guard + layer_offset + static_cast<int64_t>(pages[seq * cols + pos / 64]) * stride + (pos % 64) * width;
      std::copy_n(input.data() + static_cast<size_t>(qlod[seq] + t) * width, width, expected.data() + dst);
    }
  }
  auto* packed = Alloc<uint16_t>(input.size());
  auto* cache_base = Alloc<uint16_t>(cache_size);
  auto* table = Alloc<int32_t>(pages.size());
  auto* d_qlod = Alloc<int32_t>(qlod.size());
  auto* d_kvlod = Alloc<int32_t>(kvlod.size());
  auto* d_prefix = Alloc<uint64_t>(prefix_lod.size());
  const size_t dense_size = static_cast<size_t>(kvlod.back()) * width;
  auto* dense = Alloc<uint16_t>(dense_size + 2 * guard);
  ASSERT_TRUE(packed && cache_base && table && d_qlod && d_kvlod && d_prefix && dense);
  ASSERT_EQ(xpu_memcpy(packed, input.data(), input.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(cache_base, initial.data(), cache_size * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(table, pages.data(), pages.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_qlod, qlod.data(), qlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_kvlod, kvlod.data(), kvlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_prefix, prefix_lod.data(), prefix_lod.size() * sizeof(uint64_t), XPU_HOST_TO_DEVICE), 0);
  std::vector<uint16_t> dense_expected(dense_size + 2 * guard, 0x5a5a);
  ASSERT_EQ(xpu_memcpy(dense, dense_expected.data(), dense_expected.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  uint16_t* cache = cache_base + guard + layer_offset;
  ASSERT_EQ(XpuMlaStorePrefillKv(ctx_, packed, cache, table, d_qlod, qlod.back(), batch, blocks, cols, block_tokens,
                                 width, stride, d_prefix),
            0);
  // Deliberately no wait between store and gather: both must stay ordered on
  // the compute stream, exactly as the production continuation does.
  ASSERT_EQ((infer_ops::gather_cache_mla<::bfloat16, int32_t>(
                ctx_, reinterpret_cast<const ::bfloat16*>(cache), reinterpret_cast<::bfloat16*>(dense + guard), table,
                d_kvlod, nullptr, block_tokens, width, batch, cols, stride, width, width)),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<uint16_t> actual(cache_size);
  ASSERT_EQ(xpu_memcpy(actual.data(), cache_base, cache_size * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
  Compare(actual, expected);  // Includes all history, unused pages, gaps and canaries.
  ASSERT_FALSE(HasFatalFailure());
  for (int seq = 0; seq < batch; ++seq) {
    for (int t = 0; t < prefixes[seq] + queries[seq]; ++t) {
      const int64_t src =
          guard + layer_offset + static_cast<int64_t>(pages[seq * cols + t / 64]) * stride + (t % 64) * width;
      std::copy_n(expected.data() + src, width,
                  dense_expected.data() + guard + static_cast<size_t>(kvlod[seq] + t) * width);
    }
  }
  actual.resize(dense_expected.size());
  ASSERT_EQ(xpu_memcpy(actual.data(), dense, actual.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
  Compare(actual, dense_expected);
}

TEST_F(KunlunPrefillKvStoreTest, PrefixReplayReadsUpdatedDeviceOrigin) {
  constexpr int tokens = 65, width = 255, blocks = 6, cols = 3;
  constexpr int64_t stride = 813824 / sizeof(uint16_t);
  auto* packed = Alloc<uint16_t>(tokens * width);
  auto* cache = Alloc<uint16_t>(blocks * stride);
  auto* table = Alloc<int32_t>(cols);
  auto* lod = Alloc<int32_t>(2);
  auto* prefix = Alloc<uint64_t>(2);
  ASSERT_TRUE(packed && cache && table && lod && prefix);
  const int32_t pages[] = {5, 1, 3}, qlod[] = {0, tokens};
  const uint64_t initial_prefix[] = {0, 0};
  ASSERT_EQ(xpu_memcpy(table, pages, sizeof(pages), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(lod, qlod, sizeof(qlod), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(prefix, initial_prefix, sizeof(initial_prefix), XPU_HOST_TO_DEVICE), 0);
  cudaGraph_t graph = nullptr;
  const auto stream = reinterpret_cast<cudaStream_t>(stream_);
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
  const int rc =
      XpuMlaStorePrefillKv(ctx_, packed, cache, table, lod, tokens, 1, blocks, cols, 64, width, stride, prefix);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(rc, 0);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  for (int start : {0, 1, 63, 64, 127}) {
    const uint64_t origin[] = {0, static_cast<uint64_t>(start)};
    std::vector<uint16_t> input(tokens * width, static_cast<uint16_t>(start + 777));
    std::vector<uint16_t> blank(blocks * stride, 0x5a5a), expected = blank;
    for (int t = 0; t < tokens; ++t) {
      const int pos = start + t;
      const int64_t dst = static_cast<int64_t>(pages[pos / 64]) * stride + (pos % 64) * width;
      std::copy_n(input.data() + t * width, width, expected.data() + dst);
    }
    ASSERT_EQ(xpu_memcpy(packed, input.data(), input.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(cache, blank.data(), blank.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(prefix, origin, sizeof(origin), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> actual(blank.size());
    ASSERT_EQ(xpu_memcpy(actual.data(), cache, actual.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    Compare(actual, expected);
    ASSERT_FALSE(HasFatalFailure());
  }
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
}

TEST_F(KunlunPrefillKvStoreTest, InvalidPrefixOriginDoesNotWrite) {
  constexpr int tokens = 1, width = 512, blocks = 2;
  constexpr int64_t stride = 813824 / sizeof(uint16_t);
  auto* packed = Alloc<uint16_t>(tokens * width);
  auto* cache = Alloc<uint16_t>(blocks * stride);
  auto* table = Alloc<int32_t>(1);
  auto* lod = Alloc<int32_t>(2);
  auto* prefix = Alloc<uint64_t>(2);
  ASSERT_TRUE(packed && cache && table && lod && prefix);
  const int32_t pages[] = {0}, qlod[] = {0, tokens};
  ASSERT_EQ(xpu_memcpy(table, pages, sizeof(pages), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(lod, qlod, sizeof(qlod), XPU_HOST_TO_DEVICE), 0);
  std::vector<uint16_t> blank(blocks * stride, 0x5a5a), actual(blank.size());
  for (const auto& origin :
       {std::vector<uint64_t>{1, 0}, std::vector<uint64_t>{0, 64}, std::vector<uint64_t>{0, ~uint64_t{0}}}) {
    ASSERT_EQ(xpu_memcpy(cache, blank.data(), blank.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(prefix, origin.data(), origin.size() * sizeof(uint64_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(XpuMlaStorePrefillKv(ctx_, packed, cache, table, lod, tokens, 1, blocks, 1, 64, width, stride, prefix),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(actual.data(), cache, actual.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    Compare(actual, blank);
    ASSERT_FALSE(HasFatalFailure());
  }
}

TEST_F(KunlunPrefillKvStoreTest, InvalidPagesDoNotWrite) {
  constexpr int width = 512, tokens = 128, blocks = 2;
  constexpr int64_t stride = 813824 / sizeof(uint16_t);
  auto* packed = Alloc<uint16_t>(tokens * width);
  auto* cache = Alloc<uint16_t>(blocks * stride);
  auto* table = Alloc<int32_t>(2);
  auto* lod = Alloc<int32_t>(2);
  ASSERT_NE(packed, nullptr);
  ASSERT_NE(cache, nullptr);
  ASSERT_NE(table, nullptr);
  ASSERT_NE(lod, nullptr);
  const int32_t pages[] = {-1, blocks}, host_lod[] = {0, tokens};
  std::vector<uint16_t> blank(blocks * stride, 0x5a5a);
  ASSERT_EQ(xpu_memcpy(cache, blank.data(), blank.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(table, pages, sizeof(pages), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(lod, host_lod, sizeof(host_lod), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuMlaStorePrefillKv(ctx_, packed, cache, table, lod, tokens, 1, blocks, 2, 64, width, stride), 0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<uint16_t> actual(blank.size());
  ASSERT_EQ(xpu_memcpy(actual.data(), cache, actual.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
  Compare(actual, blank);
  EXPECT_NE(XpuMlaStorePrefillKv(ctx_, packed, cache, table, lod, tokens, 1, blocks, 2, 64, width, width), 0);
}

// 192 tokens need three pages of 64, but the table row holds two: the step does
// not fit and must be rejected instead of running off the end of the row.
TEST_F(KunlunPrefillKvStoreTest, TableNarrowerThanTheStepIsRejected) {
  constexpr int width = 512, tokens = 192, blocks = 4, table_cols = 2;
  constexpr int64_t stride = 813824 / sizeof(uint16_t);
  auto* packed = Alloc<uint16_t>(tokens * width);
  auto* cache = Alloc<uint16_t>(blocks * stride);
  auto* table = Alloc<int32_t>(table_cols);
  auto* lod = Alloc<int32_t>(2);
  ASSERT_NE(packed, nullptr);
  ASSERT_NE(cache, nullptr);
  ASSERT_NE(table, nullptr);
  ASSERT_NE(lod, nullptr);
  const int32_t table_host[] = {0, 1}, lod_host[] = {0, tokens};
  ASSERT_EQ(xpu_memcpy(table, table_host, sizeof(table_host), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(lod, lod_host, sizeof(lod_host), XPU_HOST_TO_DEVICE), 0);
  EXPECT_NE(XpuMlaStorePrefillKv(ctx_, packed, cache, table, lod, tokens, 1, blocks, table_cols, 64, width, stride), 0);
}

}  // namespace
}  // namespace ksana_llm
