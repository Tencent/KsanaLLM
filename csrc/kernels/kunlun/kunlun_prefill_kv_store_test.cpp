/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_runtime.h>
#include <infer_ops.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "cache_manager/cache_layout/glm5_int8_kv.h"
#include "gtest/gtest.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"
#include "modules/attention/kda_snapshot_copy.h"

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

constexpr int kInt8Rank = 512;
constexpr int kInt8TokenBytes = 528;
constexpr int kInt8BlockTokens = 64;
constexpr uint8_t kInt8Canary = 0xA5;

uint16_t RoundBf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float Bf16ToFloat(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float Int8Sample(int row, int col) { return std::sin(0.01f * row + 0.02f * col) * (1.f + col / 128); }

void ExpectInt8RowNear(const uint8_t* row, const uint16_t* original, int src) {
  const float* scales = reinterpret_cast<const float*>(row + kInt8Rank);
  for (int tile = 0; tile < 4; ++tile) {
    float amax = 0.f;
    for (int j = 0; j < 128; ++j) {
      amax = std::max(amax, std::fabs(Bf16ToFloat(original[src * kInt8Rank + tile * 128 + j])));
    }
    EXPECT_GT(scales[tile], 0.f);
    EXPECT_NEAR(scales[tile], std::max(amax / 127.f, 1e-30f), std::max(amax, 1.f) * 1e-3f);
    for (int j = 0; j < 128; ++j) {
      const float got = static_cast<float>(static_cast<int8_t>(row[tile * 128 + j])) * scales[tile];
      const float want = Bf16ToFloat(original[src * kInt8Rank + tile * 128 + j]);
      EXPECT_NEAR(got, want, std::max(std::fabs(want), 1.f) * (1.f / 64.f) + 1e-3f);
    }
  }
}

TEST_F(KunlunPrefillKvStoreTest, Int8NoncontiguousBlocksKeepNeighborLayerCanary) {
  constexpr int batch = 2;
  constexpr int cols = 2;
  constexpr int num_blocks = 8;
  const int lengths[2] = {65, 63};
  const int pages[2][2] = {{3, 1}, {2, -1}};
  const int tokens = lengths[0] + lengths[1];
  std::vector<int32_t> lod = {0, lengths[0], tokens};
  std::vector<int32_t> table(batch * cols, -1);
  table[0] = pages[0][0];
  table[1] = pages[0][1];
  table[2] = pages[1][0];
  std::vector<uint16_t> packed(static_cast<size_t>(tokens) * kInt8Rank);
  for (int row = 0; row < tokens; ++row) {
    for (int col = 0; col < kInt8Rank; ++col) packed[row * kInt8Rank + col] = RoundBf16(Int8Sample(row, col));
  }
  const size_t cache_bytes = static_cast<size_t>(num_blocks) * kInt8BlockTokens * kInt8TokenBytes;
  auto* d_packed = Alloc<uint16_t>(packed.size());
  auto* d_cache = Alloc<int8_t>(cache_bytes);
  auto* d_table = Alloc<int32_t>(table.size());
  auto* d_lod = Alloc<int32_t>(lod.size());
  auto* d_loc = Alloc<int32_t>(tokens);
  ASSERT_NE(d_packed, nullptr);
  ASSERT_NE(d_cache, nullptr);
  ASSERT_NE(d_table, nullptr);
  ASSERT_NE(d_lod, nullptr);
  ASSERT_NE(d_loc, nullptr);
  std::vector<uint8_t> blank(cache_bytes, kInt8Canary);
  ASSERT_EQ(xpu_memcpy(d_packed, packed.data(), packed.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_cache, blank.data(), cache_bytes, XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_table, table.data(), table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_lod, lod.data(), lod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);

  ASSERT_EQ(XpuGlm5Int8PrefillLoc(stream_, d_loc, d_table, d_lod, nullptr, tokens, batch, num_blocks, cols,
                                  kInt8BlockTokens),
            0);
  ASSERT_EQ((infer_ops::quantize_mla_kv_cache_split<::bfloat16, int32_t, int8_t, ::bfloat16>(
                ctx_, reinterpret_cast<const ::bfloat16*>(d_packed), d_loc, d_cache, tokens, kInt8Rank, 0, kInt8Rank,
                kInt8TokenBytes, 128, static_cast<int64_t>(num_blocks) * kInt8BlockTokens)),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);

  std::vector<int32_t> loc(tokens);
  std::vector<uint8_t> cache(cache_bytes);
  ASSERT_EQ(xpu_memcpy(loc.data(), d_loc, loc.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  ASSERT_EQ(xpu_memcpy(cache.data(), d_cache, cache_bytes, XPU_DEVICE_TO_HOST), 0);

  auto expect_slot = [&](int seq, int pos) {
    const int page = pos / kInt8BlockTokens;
    return pages[seq][page] * kInt8BlockTokens + pos % kInt8BlockTokens;
  };
  int src = 0;
  for (int seq = 0; seq < batch; ++seq) {
    for (int pos = 0; pos < lengths[seq]; ++pos, ++src) {
      const int slot = expect_slot(seq, pos);
      EXPECT_EQ(loc[src], slot) << "seq " << seq << " pos " << pos;
      ExpectInt8RowNear(cache.data() + static_cast<size_t>(slot) * kInt8TokenBytes, packed.data(), src);
    }
  }
  EXPECT_EQ(loc[63], 3 * kInt8BlockTokens + 63);
  EXPECT_EQ(loc[64], kInt8BlockTokens);

  auto row_is_canary = [&](int slot) {
    const uint8_t* row = cache.data() + static_cast<size_t>(slot) * kInt8TokenBytes;
    for (int i = 0; i < kInt8TokenBytes; ++i) {
      if (row[i] != kInt8Canary) return false;
    }
    return true;
  };
  EXPECT_TRUE(row_is_canary(0));
  EXPECT_TRUE(row_is_canary(kInt8BlockTokens + 1));
  EXPECT_TRUE(row_is_canary(4 * kInt8BlockTokens));
  EXPECT_TRUE(row_is_canary(2 * kInt8BlockTokens + 63));

  auto* d_dense = Alloc<uint16_t>(static_cast<size_t>(tokens) * kInt8Rank);
  ASSERT_NE(d_dense, nullptr);
  ASSERT_EQ(XpuGlm5Int8DequantGather(stream_, d_cache, d_dense, d_table, d_lod, batch, cols, kInt8BlockTokens,
                                    num_blocks, kInt8Rank),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<uint16_t> dense(static_cast<size_t>(tokens) * kInt8Rank);
  ASSERT_EQ(xpu_memcpy(dense.data(), d_dense, dense.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
  src = 0;
  for (int seq = 0; seq < batch; ++seq) {
    for (int pos = 0; pos < lengths[seq]; ++pos, ++src) {
      const uint8_t* row = cache.data() + static_cast<size_t>(expect_slot(seq, pos)) * kInt8TokenBytes;
      const float* scales = reinterpret_cast<const float*>(row + kInt8Rank);
      for (int col = 0; col < kInt8Rank; ++col) {
        const float recon = static_cast<float>(static_cast<int8_t>(row[col])) * scales[col / 128];
        EXPECT_EQ(dense[src * kInt8Rank + col], RoundBf16(recon)) << "src " << src << " col " << col;
      }
    }
  }
}

TEST_F(KunlunPrefillKvStoreTest, Int8SplitFuseAndDecodeUsePhysicalRows) {
  constexpr int num_blocks = 8;
  constexpr int cols = 2;
  constexpr int prefix = 60;
  constexpr int fresh = 10;
  std::vector<int32_t> qlod = {0, fresh};
  std::vector<uint64_t> prefix_lod = {0, prefix};
  std::vector<int32_t> table = {3, 1};
  auto* d_qlod = Alloc<int32_t>(qlod.size());
  auto* d_prefix = Alloc<uint64_t>(prefix_lod.size());
  auto* d_table = Alloc<int32_t>(table.size());
  auto* d_loc = Alloc<int32_t>(fresh);
  ASSERT_NE(d_qlod, nullptr);
  ASSERT_NE(d_prefix, nullptr);
  ASSERT_NE(d_table, nullptr);
  ASSERT_NE(d_loc, nullptr);
  ASSERT_EQ(xpu_memcpy(d_qlod, qlod.data(), qlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_prefix, prefix_lod.data(), prefix_lod.size() * sizeof(uint64_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_table, table.data(), table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuGlm5Int8PrefillLoc(stream_, d_loc, d_table, d_qlod, d_prefix, fresh, 1, num_blocks, cols,
                                  kInt8BlockTokens),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<int32_t> loc(fresh);
  ASSERT_EQ(xpu_memcpy(loc.data(), d_loc, loc.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(loc[0], 3 * kInt8BlockTokens + 60);
  EXPECT_EQ(loc[3], 3 * kInt8BlockTokens + 63);
  EXPECT_EQ(loc[4], kInt8BlockTokens);

  std::vector<int32_t> lens = {64, 65};
  std::vector<int32_t> decode_table = {5, -1, 6, 7};
  auto* d_lens = Alloc<int32_t>(lens.size());
  auto* d_decode_table = Alloc<int32_t>(decode_table.size());
  auto* d_decode_loc = Alloc<int32_t>(2);
  ASSERT_NE(d_lens, nullptr);
  ASSERT_NE(d_decode_table, nullptr);
  ASSERT_NE(d_decode_loc, nullptr);
  ASSERT_EQ(xpu_memcpy(d_lens, lens.data(), lens.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_decode_table, decode_table.data(), decode_table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE),
            0);
  ASSERT_EQ(XpuGlm5Int8DecodeLoc(stream_, d_decode_loc, d_decode_table, d_lens, 2, num_blocks, cols, kInt8BlockTokens),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<int32_t> decode_loc(2);
  ASSERT_EQ(xpu_memcpy(decode_loc.data(), d_decode_loc, decode_loc.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(decode_loc[0], 5 * kInt8BlockTokens + 63);
  EXPECT_EQ(decode_loc[1], 7 * kInt8BlockTokens);
}

// A later request aliases the producer's physical block. Token 0 of that page is the same slot.
TEST_F(KunlunPrefillKvStoreTest, Int8AliasedBlockTableAddressesTheSameRow) {
  constexpr int num_blocks = 8;
  constexpr int cols = 1;
  constexpr int32_t shared_block = 5;
  std::vector<int32_t> qlod = {0, 1};
  std::vector<int32_t> producer_table = {shared_block};
  std::vector<int32_t> hitter_table = {shared_block};
  auto* d_qlod = Alloc<int32_t>(qlod.size());
  auto* d_producer = Alloc<int32_t>(producer_table.size());
  auto* d_hitter = Alloc<int32_t>(hitter_table.size());
  auto* d_producer_loc = Alloc<int32_t>(1);
  auto* d_hitter_loc = Alloc<int32_t>(1);
  ASSERT_NE(d_qlod, nullptr);
  ASSERT_NE(d_producer, nullptr);
  ASSERT_NE(d_hitter, nullptr);
  ASSERT_NE(d_producer_loc, nullptr);
  ASSERT_NE(d_hitter_loc, nullptr);
  ASSERT_EQ(xpu_memcpy(d_qlod, qlod.data(), qlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_producer, producer_table.data(), producer_table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE),
            0);
  ASSERT_EQ(xpu_memcpy(d_hitter, hitter_table.data(), hitter_table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuGlm5Int8PrefillLoc(stream_, d_producer_loc, d_producer, d_qlod, nullptr, 1, 1, num_blocks, cols,
                                  kInt8BlockTokens),
            0);
  ASSERT_EQ(
      XpuGlm5Int8PrefillLoc(stream_, d_hitter_loc, d_hitter, d_qlod, nullptr, 1, 1, num_blocks, cols, kInt8BlockTokens),
      0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  int32_t producer_loc = -1;
  int32_t hitter_loc = -1;
  ASSERT_EQ(xpu_memcpy(&producer_loc, d_producer_loc, sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  ASSERT_EQ(xpu_memcpy(&hitter_loc, d_hitter_loc, sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(producer_loc, shared_block * kInt8BlockTokens);
  EXPECT_EQ(hitter_loc, producer_loc);
}

TEST_F(KunlunPrefillKvStoreTest, Int8InvalidIndexFoldsToRow0) {
  constexpr int batch = 2;
  constexpr int width = 4;
  constexpr int cols = 2;
  constexpr int num_blocks = 8;
  std::vector<int32_t> qlod = {0, 1, 2};
  std::vector<int32_t> kvlod = {0, 65, 128};
  std::vector<int32_t> table = {3, 1, 2, -1};
  std::vector<int32_t> local = {0, 64, -1, 100, 62, 63, -1, 0};
  const std::vector<int32_t> expected = {3 * kInt8BlockTokens, kInt8BlockTokens, 0, 0,
                                         2 * kInt8BlockTokens + 62, 0, 0, 2 * kInt8BlockTokens};
  auto* d_local = Alloc<int32_t>(local.size());
  auto* d_physical = Alloc<int32_t>(local.size());
  auto* d_table = Alloc<int32_t>(table.size());
  auto* d_qlod = Alloc<int32_t>(qlod.size());
  auto* d_kvlod = Alloc<int32_t>(kvlod.size());
  ASSERT_NE(d_local, nullptr);
  ASSERT_NE(d_physical, nullptr);
  ASSERT_NE(d_table, nullptr);
  ASSERT_NE(d_qlod, nullptr);
  ASSERT_NE(d_kvlod, nullptr);
  ASSERT_EQ(xpu_memcpy(d_local, local.data(), local.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_table, table.data(), table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_qlod, qlod.data(), qlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_kvlod, kvlod.data(), kvlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuGlm5Int8PagedIndices(stream_, d_local, d_physical, d_table, d_qlod, d_kvlod, batch, width, batch, cols,
                                   kInt8BlockTokens, num_blocks),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<int32_t> physical(local.size());
  ASSERT_EQ(xpu_memcpy(physical.data(), d_physical, physical.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(physical, expected);

  std::vector<int32_t> odd = {3};
  std::vector<int32_t> odd_table = {2};
  std::vector<int32_t> odd_lod = {0, 1};
  std::vector<int32_t> odd_kv = {0, 10};
  auto* d_odd = Alloc<int32_t>(1);
  auto* d_odd_out = Alloc<int32_t>(2);
  auto* d_odd_table = Alloc<int32_t>(1);
  auto* d_odd_lod = Alloc<int32_t>(2);
  auto* d_odd_kv = Alloc<int32_t>(2);
  ASSERT_NE(d_odd_out, nullptr);
  ASSERT_EQ(xpu_memcpy(d_odd, odd.data(), sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_odd_table, odd_table.data(), sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_odd_lod, odd_lod.data(), odd_lod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_odd_kv, odd_kv.data(), odd_kv.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuGlm5Int8PagedIndices(stream_, d_odd, d_odd_out, d_odd_table, d_odd_lod, d_odd_kv, 1, 1, 1, 1,
                                   kInt8BlockTokens, num_blocks, 2),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<int32_t> odd_physical(2);
  ASSERT_EQ(xpu_memcpy(odd_physical.data(), d_odd_out, odd_physical.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(odd_physical[0], 2 * kInt8BlockTokens + 3);
  EXPECT_EQ(odd_physical[1], 0);
}

TEST_F(KunlunPrefillKvStoreTest, Int8DummyBlockLocIsSkipped) {
  constexpr int num_blocks = 4;
  std::vector<int32_t> qlod = {0, 2};
  std::vector<uint64_t> prefix = {0, 63};
  std::vector<int32_t> table = {0, 2};
  auto* d_qlod = Alloc<int32_t>(qlod.size());
  auto* d_prefix = Alloc<uint64_t>(prefix.size());
  auto* d_table = Alloc<int32_t>(table.size());
  auto* d_loc = Alloc<int32_t>(2);
  ASSERT_NE(d_loc, nullptr);
  ASSERT_EQ(xpu_memcpy(d_qlod, qlod.data(), qlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_prefix, prefix.data(), prefix.size() * sizeof(uint64_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_table, table.data(), table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuGlm5Int8PrefillLoc(stream_, d_loc, d_table, d_qlod, d_prefix, 2, 1, num_blocks, 2, kInt8BlockTokens), 0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<int32_t> loc(2);
  ASSERT_EQ(xpu_memcpy(loc.data(), d_loc, loc.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(loc[0], -1);
  EXPECT_EQ(loc[1], 2 * kInt8BlockTokens);
}

TEST_F(KunlunPrefillKvStoreTest, Int8MixedCachePrefillMatchesBf16Reference) {
  constexpr int tokens = 8;
  constexpr int heads = 2;
  constexpr int topk = 2;
  constexpr int num_blocks = 2;
  constexpr int cols = 1;
  std::vector<uint16_t> q(static_cast<size_t>(tokens) * heads * kInt8Rank);
  std::vector<uint16_t> kv(static_cast<size_t>(tokens) * kInt8Rank);
  for (int i = 0; i < tokens; ++i) {
    for (int col = 0; col < kInt8Rank; ++col) kv[i * kInt8Rank + col] = RoundBf16(Int8Sample(i + 3, col));
    for (int h = 0; h < heads; ++h) {
      for (int col = 0; col < kInt8Rank; ++col) {
        q[(i * heads + h) * kInt8Rank + col] = RoundBf16(Int8Sample(100 + h, i * kInt8Rank + col) * 0.1f);
      }
    }
  }
  std::vector<int32_t> indices(static_cast<size_t>(tokens) * topk);
  for (int i = 0; i < tokens; ++i) {
    indices[i * topk] = 0;
    indices[i * topk + 1] = i;
  }
  std::vector<int32_t> lod = {0, tokens};
  std::vector<int32_t> table = {1};
  const size_t cache_bytes = static_cast<size_t>(num_blocks) * kInt8BlockTokens * kInt8TokenBytes;
  auto* d_q = Alloc<uint16_t>(q.size());
  auto* d_kv = Alloc<uint16_t>(kv.size());
  auto* d_indices = Alloc<int32_t>(indices.size());
  auto* d_physical = Alloc<int32_t>(indices.size());
  auto* d_lod = Alloc<int32_t>(lod.size());
  auto* d_table = Alloc<int32_t>(table.size());
  auto* d_loc = Alloc<int32_t>(tokens);
  auto* d_cache = Alloc<int8_t>(cache_bytes);
  auto* d_xq = Alloc<uint16_t>(q.size());
  auto* d_xo = Alloc<uint16_t>(q.size());
  auto* d_mixed = Alloc<uint16_t>(q.size());
  auto* d_ref = Alloc<uint16_t>(q.size());
  auto* d_stats_m = Alloc<float>(static_cast<size_t>(tokens) * heads * 2);
  auto* d_stats_r = Alloc<float>(static_cast<size_t>(tokens) * heads * 2);
  ASSERT_NE(d_q, nullptr);
  ASSERT_NE(d_cache, nullptr);
  ASSERT_NE(d_stats_m, nullptr);
  std::vector<uint8_t> blank(cache_bytes, 0);
  ASSERT_EQ(xpu_memcpy(d_q, q.data(), q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_kv, kv.data(), kv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_indices, indices.data(), indices.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_lod, lod.data(), lod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_table, table.data(), table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_cache, blank.data(), cache_bytes, XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuGlm5Int8PrefillLoc(stream_, d_loc, d_table, d_lod, nullptr, tokens, 1, num_blocks, cols,
                                  kInt8BlockTokens),
            0);
  ASSERT_EQ((infer_ops::quantize_mla_kv_cache_split<::bfloat16, int32_t, int8_t, ::bfloat16>(
                ctx_, reinterpret_cast<const ::bfloat16*>(d_kv), d_loc, d_cache, tokens, kInt8Rank, 0, kInt8Rank,
                kInt8TokenBytes, 128, static_cast<int64_t>(num_blocks) * kInt8BlockTokens)),
            0);
  ASSERT_EQ(XpuGlm5Int8PagedIndices(stream_, d_indices, d_physical, d_table, d_lod, d_lod, tokens, topk, 1, cols,
                                   kInt8BlockTokens, num_blocks),
            0);
  ASSERT_EQ((XpuBf16ToXbf16<bfloat16, xbfloat16_t>(ctx_, reinterpret_cast<const bfloat16*>(d_q),
                                                   reinterpret_cast<xbfloat16_t*>(d_xq),
                                                   static_cast<int64_t>(q.size()))),
            0);
  XPUStream side = nullptr;
  ASSERT_EQ(xpu_stream_create(&side), 0);
  ASSERT_EQ(XpuDsaPrefillMixedCache(ctx_, d_xq, d_cache, d_physical, d_xo, d_stats_m, d_stats_m + tokens * heads, 1,
                                    tokens, tokens, heads, kInt8Rank, lod.data(), d_lod, lod.data(), d_lod,
                                    1.f / std::sqrt(static_cast<float>(kInt8Rank)), true, topk,
                                    static_cast<int64_t>(num_blocks) * kInt8BlockTokens, side),
            0);
  // Destroying a stream with in-flight work is undefined, and the device read below must see the result.
  ASSERT_EQ(xpu_wait(side), 0);
  ASSERT_EQ(xpu_stream_destroy(side), 0);
  ASSERT_EQ((XpuXbf16ToBf16<xbfloat16_t, bfloat16>(ctx_, reinterpret_cast<const xbfloat16_t*>(d_xo),
                                                   reinterpret_cast<bfloat16*>(d_mixed),
                                                   static_cast<int64_t>(q.size()))),
            0);
  ASSERT_EQ((XpuDsaPrefill<bfloat16>(ctx_, reinterpret_cast<const bfloat16*>(d_q),
                                     reinterpret_cast<const bfloat16*>(d_kv), d_indices,
                                     reinterpret_cast<bfloat16*>(d_ref), d_stats_r, d_stats_r + tokens * heads, 1,
                                     tokens, tokens, heads, kInt8Rank, 0, lod.data(), d_lod, lod.data(), d_lod,
                                     1.f / std::sqrt(static_cast<float>(kInt8Rank)), true, topk, nullptr)),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<uint16_t> mixed(q.size());
  std::vector<uint16_t> ref(q.size());
  ASSERT_EQ(xpu_memcpy(mixed.data(), d_mixed, mixed.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
  ASSERT_EQ(xpu_memcpy(ref.data(), d_ref, ref.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
  double max_abs = 0.0;
  for (size_t i = 0; i < mixed.size(); ++i) {
    const double actual = Bf16ToFloat(mixed[i]);
    const double expected = Bf16ToFloat(ref[i]);
    ASSERT_TRUE(std::isfinite(actual) && std::isfinite(expected)) << "non-finite output at " << i;
    max_abs = std::max(max_abs, std::fabs(actual - expected));
  }
  EXPECT_LT(max_abs, 0.05) << "max abs mixed-cache vs bf16";
}

TEST_F(KunlunPrefillKvStoreTest, Int8SidecarBlockCopyKeepsLatentScaleAndAttention) {
  constexpr int layers = 2;
  constexpr int num_blocks = 4;
  constexpr int src_block = 1;
  constexpr int dst_block = 3;
  constexpr int stored = 8;
  constexpr int heads = 2;
  constexpr int topk = 4;
  const size_t block_bytes = static_cast<size_t>(kInt8BlockTokens) * kInt8TokenBytes;
  const size_t layer_bytes = static_cast<size_t>(num_blocks) * block_bytes;
  const size_t pool_bytes = static_cast<size_t>(layers) * layer_bytes;
  std::vector<uint8_t> host(pool_bytes, kInt8Canary);
  for (int layer = 0; layer < layers; ++layer) {
    uint8_t* block =
        host.data() + static_cast<size_t>(layer) * layer_bytes + static_cast<size_t>(src_block) * block_bytes;
    for (int token = 0; token < kInt8BlockTokens; ++token) {
      uint8_t* row = block + static_cast<size_t>(token) * kInt8TokenBytes;
      for (int i = 0; i < kInt8Rank; ++i) {
        row[i] = static_cast<uint8_t>((layer * 17 + token * 3 + i) & 0xFF);
      }
      float* scales = reinterpret_cast<float*>(row + kInt8Rank);
      for (int tile = 0; tile < 4; ++tile) {
        scales[tile] = 0.01f * (layer + 1) + 0.001f * token + 0.0001f * tile;
      }
    }
  }
  auto* pool = Alloc<uint8_t>(pool_bytes);
  ASSERT_NE(pool, nullptr);
  ASSERT_EQ(xpu_memcpy(pool, host.data(), pool_bytes, XPU_HOST_TO_DEVICE), 0);
  int copy_rc = 0;
  ASSERT_TRUE(CopyGlm5Int8SidecarBlock(pool, pool_bytes, num_blocks, kInt8BlockTokens, src_block, dst_block,
                                       [&](uint8_t* dst, const uint8_t* src, size_t bytes) {
                                         if (xpu_memcpy(dst, src, bytes, XPU_DEVICE_TO_DEVICE) != 0) {
                                           copy_rc = 1;
                                         }
                                       }));
  ASSERT_EQ(copy_rc, 0);
  std::vector<uint8_t> copied(pool_bytes);
  ASSERT_EQ(xpu_memcpy(copied.data(), pool, pool_bytes, XPU_DEVICE_TO_HOST), 0);
  for (int layer = 0; layer < layers; ++layer) {
    const uint8_t* layer_base = copied.data() + static_cast<size_t>(layer) * layer_bytes;
    EXPECT_EQ(std::memcmp(layer_base + static_cast<size_t>(dst_block) * block_bytes,
                          layer_base + static_cast<size_t>(src_block) * block_bytes, block_bytes),
              0)
        << "layer " << layer;
    for (int block = 0; block < num_blocks; ++block) {
      if (block == src_block || block == dst_block) {
        continue;
      }
      const uint8_t* row = layer_base + static_cast<size_t>(block) * block_bytes;
      for (size_t i = 0; i < block_bytes; ++i) {
        ASSERT_EQ(row[i], kInt8Canary) << "layer " << layer << " block " << block;
      }
    }
  }

  std::vector<uint16_t> kv(static_cast<size_t>(stored) * kInt8Rank);
  std::vector<uint16_t> q(static_cast<size_t>(heads) * kInt8Rank);
  for (int token = 0; token < stored; ++token) {
    for (int col = 0; col < kInt8Rank; ++col) {
      kv[token * kInt8Rank + col] = RoundBf16(Int8Sample(token + 11, col));
    }
  }
  for (int h = 0; h < heads; ++h) {
    for (int col = 0; col < kInt8Rank; ++col) {
      q[h * kInt8Rank + col] = RoundBf16(Int8Sample(80 + h, col) * 0.1f);
    }
  }
  std::vector<int32_t> locs(stored);
  for (int token = 0; token < stored; ++token) {
    locs[token] = src_block * kInt8BlockTokens + token;
  }
  auto* d_kv = Alloc<uint16_t>(kv.size());
  auto* d_loc = Alloc<int32_t>(locs.size());
  auto* d_q = Alloc<uint16_t>(q.size());
  ASSERT_NE(d_kv, nullptr);
  ASSERT_NE(d_loc, nullptr);
  ASSERT_NE(d_q, nullptr);
  ASSERT_EQ(xpu_memcpy(d_kv, kv.data(), kv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_loc, locs.data(), locs.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_q, q.data(), q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ((infer_ops::quantize_mla_kv_cache_split<::bfloat16, int32_t, int8_t, ::bfloat16>(
                ctx_, reinterpret_cast<const ::bfloat16*>(d_kv), d_loc, reinterpret_cast<int8_t*>(pool), stored,
                kInt8Rank, 0, kInt8Rank, kInt8TokenBytes, 128, static_cast<int64_t>(num_blocks) * kInt8BlockTokens)),
            0);
  copy_rc = 0;
  ASSERT_TRUE(CopyGlm5Int8SidecarBlock(pool, pool_bytes, num_blocks, kInt8BlockTokens, src_block, dst_block,
                                       [&](uint8_t* dst, const uint8_t* src, size_t bytes) {
                                         if (xpu_memcpy(dst, src, bytes, XPU_DEVICE_TO_DEVICE) != 0) {
                                           copy_rc = 1;
                                         }
                                       }));
  ASSERT_EQ(copy_rc, 0);

  std::vector<int32_t> src_indices(topk);
  std::vector<int32_t> dst_indices(topk);
  for (int i = 0; i < topk; ++i) {
    src_indices[i] = src_block * kInt8BlockTokens + i;
    dst_indices[i] = dst_block * kInt8BlockTokens + i;
  }
  std::vector<int32_t> qlod = {0, 1};
  std::vector<int32_t> kvlod = {0, stored};
  auto* d_src_idx = Alloc<int32_t>(src_indices.size());
  auto* d_dst_idx = Alloc<int32_t>(dst_indices.size());
  auto* d_qlod = Alloc<int32_t>(qlod.size());
  auto* d_kvlod = Alloc<int32_t>(kvlod.size());
  auto* d_src_out = Alloc<uint16_t>(q.size());
  auto* d_dst_out = Alloc<uint16_t>(q.size());
  auto* d_stats = Alloc<float>(static_cast<size_t>(heads) * 4);
  ASSERT_NE(d_src_idx, nullptr);
  ASSERT_NE(d_dst_out, nullptr);
  ASSERT_NE(d_stats, nullptr);
  ASSERT_EQ(xpu_memcpy(d_src_idx, src_indices.data(), src_indices.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_dst_idx, dst_indices.data(), dst_indices.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_qlod, qlod.data(), qlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_kvlod, kvlod.data(), kvlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  XPUStream side = nullptr;
  ASSERT_EQ(xpu_stream_create(&side), 0);
  const float scale = 1.f / std::sqrt(static_cast<float>(kInt8Rank));
  const int64_t slots = static_cast<int64_t>(num_blocks) * kInt8BlockTokens;
  ASSERT_EQ(XpuDsaPrefillMixedCacheBf16(ctx_, d_q, pool, d_src_idx, d_src_out, d_stats, d_stats + heads, 1, 1, stored,
                                        heads, kInt8Rank, qlod.data(), d_qlod, kvlod.data(), d_kvlod, scale, false,
                                        topk, slots, side),
            0);
  ASSERT_EQ(XpuDsaPrefillMixedCacheBf16(ctx_, d_q, pool, d_dst_idx, d_dst_out, d_stats + 2 * heads, d_stats + 3 * heads,
                                        1, 1, stored, heads, kInt8Rank, qlod.data(), d_qlod, kvlod.data(), d_kvlod,
                                        scale, false, topk, slots, side),
            0);
  ASSERT_EQ(xpu_wait(side), 0);
  ASSERT_EQ(xpu_stream_destroy(side), 0);
  std::vector<uint16_t> src_out(q.size());
  std::vector<uint16_t> dst_out(q.size());
  ASSERT_EQ(xpu_memcpy(src_out.data(), d_src_out, src_out.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
  ASSERT_EQ(xpu_memcpy(dst_out.data(), d_dst_out, dst_out.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(src_out, dst_out);
}

TEST_F(KunlunPrefillKvStoreTest, KdaSnapshotCopyIsByteExactAndSkipsNegativeTasks) {
  constexpr size_t block_bytes = 8192;
  constexpr int work_rows = 2;
  constexpr int snap_blocks = 3;
  std::vector<uint8_t> work(work_rows * block_bytes, 0);
  std::vector<uint8_t> snap(snap_blocks * block_bytes, 0x11);
  for (size_t i = 0; i < block_bytes; ++i) {
    work[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
    work[block_bytes + i] = 0xA5;
  }
  auto* d_work = Alloc<uint8_t>(work.size());
  auto* d_snap = Alloc<uint8_t>(snap.size());
  ASSERT_NE(d_work, nullptr);
  ASSERT_NE(d_snap, nullptr);
  ASSERT_EQ(xpu_memcpy(d_work, work.data(), work.size(), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(d_snap, snap.data(), snap.size(), XPU_HOST_TO_DEVICE), 0);
  const int32_t publish[] = {0, 1, 0, -1, 2, 0};
  int copy_rc = 0;
  auto copy = [&](void* dst, const void* src, size_t bytes) {
    if (xpu_memcpy(dst, src, bytes, XPU_DEVICE_TO_DEVICE) != 0) {
      copy_rc = 1;
    }
  };
  CopyKdaSnapshotBlocks(d_work, d_snap, block_bytes, work_rows, snap_blocks, publish, 2, /*restore=*/false, copy);
  ASSERT_EQ(copy_rc, 0);
  std::vector<uint8_t> snap_out(snap.size());
  ASSERT_EQ(xpu_memcpy(snap_out.data(), d_snap, snap_out.size(), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(std::memcmp(snap_out.data() + block_bytes, work.data(), block_bytes), 0);
  EXPECT_EQ(std::memcmp(snap_out.data(), snap.data(), block_bytes), 0);
  EXPECT_EQ(std::memcmp(snap_out.data() + 2 * block_bytes, snap.data() + 2 * block_bytes, block_bytes), 0);

  std::vector<uint8_t> junk(block_bytes, 0x5A);
  ASSERT_EQ(xpu_memcpy(d_work, junk.data(), junk.size(), XPU_HOST_TO_DEVICE), 0);
  const int32_t restore[] = {0, 1, 0};
  CopyKdaSnapshotBlocks(d_work, d_snap, block_bytes, work_rows, snap_blocks, restore, 1, /*restore=*/true, copy);
  ASSERT_EQ(copy_rc, 0);
  std::vector<uint8_t> work_out(work.size());
  ASSERT_EQ(xpu_memcpy(work_out.data(), d_work, work_out.size(), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(std::memcmp(work_out.data(), work.data(), block_bytes), 0);
  EXPECT_EQ(std::memcmp(work_out.data() + block_bytes, work.data() + block_bytes, block_bytes), 0);

  // 越界的行是缺陷，不能拷出去：丢掉并计数，池内容必须保持不变。
  std::vector<uint8_t> snap_before(snap.size());
  ASSERT_EQ(xpu_memcpy(snap_before.data(), d_snap, snap_before.size(), XPU_DEVICE_TO_HOST), 0);
  const int32_t bad_mem[] = {0, snap_blocks, 0};  // mem 超出快照池块数
  const int32_t bad_slot[] = {work_rows, 1, 0};   // working 行超出状态池
  EXPECT_EQ(CopyKdaSnapshotBlocks(d_work, d_snap, block_bytes, work_rows, snap_blocks, bad_mem, 1, false, copy), 1u);
  EXPECT_EQ(CopyKdaSnapshotBlocks(d_work, d_snap, block_bytes, work_rows, snap_blocks, bad_slot, 1, false, copy), 1u);
  ASSERT_EQ(copy_rc, 0);
  std::vector<uint8_t> snap_after(snap.size());
  ASSERT_EQ(xpu_memcpy(snap_after.data(), d_snap, snap_after.size(), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(snap_after, snap_before);

  // 空入参一个块都没拷，不能与「零丢弃」共用返回值：调用方 kimi_delta_attention 用 dropped == 0 证明
  // 「所有行都落在池内」，共用 0 会让未分配 state 池的情况被当成成功。
  const int32_t ok_task[] = {0, 0, 0};
  EXPECT_EQ(CopyKdaSnapshotBlocks(nullptr, d_snap, block_bytes, work_rows, snap_blocks, ok_task, 1, false, copy),
            SIZE_MAX);
  EXPECT_EQ(CopyKdaSnapshotBlocks(d_work, nullptr, block_bytes, work_rows, snap_blocks, ok_task, 1, false, copy),
            SIZE_MAX);
  EXPECT_EQ(CopyKdaSnapshotBlocks(d_work, d_snap, /*block_bytes=*/0, work_rows, snap_blocks, ok_task, 1, false, copy),
            SIZE_MAX);
  EXPECT_EQ(CopyKdaSnapshotBlocks(d_work, d_snap, block_bytes, work_rows, snap_blocks, nullptr, 0, false, copy),
            SIZE_MAX);
}

}  // namespace
}  // namespace ksana_llm
