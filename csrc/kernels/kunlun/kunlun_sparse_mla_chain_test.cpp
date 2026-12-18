/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// MTP verify chain for the Kunlun sparse MLA decode path (T13/T05 of the recovery plan).
//
// The verify step consumes T = 1 + mtp tokens per request against the cache rows it has just
// written. Two things must hold and neither can be inferred from a single-token decode test:
//   1. every one of the T packed latents is stored once, at `prefix + t`, leaving the prefix rows
//      and the surrounding canaries untouched (the chain store kernel);
//   2. query j sees exactly the rows of its own causal window [0, prefix + j], so a T-query step
//      produces the same rows as T single-query decode steps fed the same inputs.
// The reference here is an independent host softmax over the same visible rows: a device path can
// agree with another device path while both read the wrong window, which is exactly how the
// previous "q2 text looks fine" conclusion was reached.
#include <cuda_runtime.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"

namespace ksana_llm {
namespace {
namespace xpukernel = xpytorch::xpu::api;

class KunlunSparseMlaChainTest : public testing::Test {
 protected:
  static constexpr int kHeads = 4;
  static constexpr int kDim = 512;
  static constexpr int kPage = 64;
  static constexpr int kBlocks = 2;
  static constexpr int64_t kStride = 813824 / sizeof(uint16_t);
  static constexpr int kPrefix = 3;
  static constexpr int kChain = 2;
  static constexpr int kTopk = 8;
  static constexpr int kCanary = 0x5150;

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

  // Small integers are exact in bf16, so the host reference can be computed from the same values
  // the device sees without introducing rounding that a loose tolerance would have to hide.
  static uint16_t ToBf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;  // round to nearest even
    return static_cast<uint16_t>(bits >> 16);
  }
  static float FromBf16(uint16_t bits16) {
    const uint32_t bits = static_cast<uint32_t>(bits16) << 16;
    float value = 0.f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  static float LatentValue(int row, int col) {
    const int bucket = (row * 37 + col * 11) % 7;
    return static_cast<float>(bucket - 3);
  }
  static float QueryValue(int query, int head, int col) {
    const int bucket = (query * 17 + head * 7 + col * 5) % 5;
    return 0.5f * static_cast<float>(bucket) - 1.f;
  }

  // Independent host reference: softmax(scale * q . k) over the visible rows of one query.
  std::vector<float> Reference(int query, int visible) {
    std::vector<float> out(static_cast<size_t>(kHeads) * kDim, 0.f);
    const float scale = 1.f / std::sqrt(static_cast<float>(kDim));
    for (int head = 0; head < kHeads; ++head) {
      std::vector<float> scores(static_cast<size_t>(visible));
      float max_score = -INFINITY;
      for (int row = 0; row < visible; ++row) {
        float dot = 0.f;
        for (int c = 0; c < kDim; ++c) {
          dot += QueryValue(query, head, c) * LatentValue(row, c);
        }
        scores[static_cast<size_t>(row)] = scale * dot;
        max_score = std::max(max_score, scores[static_cast<size_t>(row)]);
      }
      float total = 0.f;
      for (int row = 0; row < visible; ++row) {
        scores[static_cast<size_t>(row)] = std::exp(scores[static_cast<size_t>(row)] - max_score);
        total += scores[static_cast<size_t>(row)];
      }
      for (int row = 0; row < visible; ++row) scores[static_cast<size_t>(row)] /= total;
      for (int c = 0; c < kDim; ++c) {
        float acc = 0.f;
        for (int row = 0; row < visible; ++row) {
          acc += scores[static_cast<size_t>(row)] * LatentValue(row, c);
        }
        out[static_cast<size_t>(head) * kDim + c] = acc;
      }
    }
    return out;
  }

  // Runs one chain step on a cache that already contains `kPrefix` rows, then checks both the
  // stored latents and the two per-query attention rows.
  // `query` selects which causal query of the chain the assertions inspect: every query sees a different
  // visible window, so running all of them is what covers the per-query addressing.
  void RunCase(int query) {
    const int kv_rows = kPrefix + kChain;
    const int tokens = 1 + kChain;  // packed rows for one request
    auto* cache = Alloc<uint16_t>(static_cast<size_t>(kBlocks) * kStride);
    auto* packed = Alloc<uint16_t>(static_cast<size_t>(tokens) * kDim);
    auto* table = Alloc<int32_t>(1);
    auto* seq_lens = Alloc<int32_t>(1);
    auto* q = Alloc<uint16_t>(static_cast<size_t>(kChain) * kHeads * kDim);
    auto* kv_pad = Alloc<uint16_t>(static_cast<size_t>(kv_rows + 1) * kDim);
    auto* local = Alloc<int32_t>(static_cast<size_t>(kChain) * kTopk);
    auto* mapped = Alloc<int32_t>(static_cast<size_t>(kChain) * kTopk);
    auto* out = Alloc<uint16_t>(static_cast<size_t>(kChain) * kHeads * kDim);
    auto* stats = Alloc<float>(static_cast<size_t>(2 * kChain * kHeads));
    auto* lod = Alloc<int32_t>(4);
    ASSERT_TRUE(cache && packed && table && seq_lens && q && kv_pad && local && mapped && out && stats && lod);

    (void)query;
    // Cache: prefix rows hold their latent value, the rest is canary.
    std::vector<uint16_t> initial(static_cast<size_t>(kBlocks) * kStride, static_cast<uint16_t>(kCanary));
    for (int row = 0; row < kPrefix; ++row) {
      for (int c = 0; c < kDim; ++c) {
        initial[static_cast<size_t>(row) * kDim + c] = ToBf16(LatentValue(row, c));
      }
    }
    // Packed payload: the chain's own two latents.
    std::vector<uint16_t> payload(static_cast<size_t>(tokens) * kDim);
    for (int t = 0; t < kChain; ++t) {
      for (int c = 0; c < kDim; ++c) {
        payload[static_cast<size_t>(t) * kDim + c] = ToBf16(LatentValue(kPrefix + t, c));
      }
    }
    std::vector<int32_t> host_table = {0};
    std::vector<int32_t> host_seq_lens = {kv_rows};  // consumed length after this step
    ASSERT_EQ(xpu_memcpy(cache, initial.data(), initial.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(packed, payload.data(), payload.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(table, host_table.data(), host_table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(seq_lens, host_seq_lens.data(), host_seq_lens.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE),
              0);

    ASSERT_EQ(XpuMlaStoreChainKv(ctx_, packed, cache, table, seq_lens, kChain, /*batch=*/1, kBlocks, /*table_cols=*/1,
                                 kPage, kDim, kStride),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);

    // The prefix rows must be untouched and both chain latents must have landed in order.
    std::vector<uint16_t> after(initial.size());
    ASSERT_EQ(xpu_memcpy(after.data(), cache, after.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    for (int row = 0; row < kPrefix; ++row) {
      for (int c = 0; c < kDim; ++c) {
        ASSERT_EQ(after[static_cast<size_t>(row) * kDim + c], initial[static_cast<size_t>(row) * kDim + c])
            << "prefix row " << row << " was modified";
      }
    }
    for (int t = 0; t < kChain; ++t) {
      const size_t dst = static_cast<size_t>(kPrefix + t) * kDim;
      for (int c = 0; c < kDim; ++c) {
        ASSERT_EQ(after[dst + c], payload[static_cast<size_t>(t) * kDim + c])
            << "chain token " << t << " missing at logical row " << (kPrefix + t) << " col " << c;
      }
    }
    for (size_t i = static_cast<size_t>(kv_rows) * kDim; i < after.size(); ++i) {
      ASSERT_EQ(after[i], static_cast<uint16_t>(kCanary)) << "write ran past the chain at element " << i;
    }

    // Attention: the zero pad sink is KV row 0, so every mapped index shifts by one.
    std::vector<uint16_t> host_qkv(static_cast<size_t>(kv_rows + 1) * kDim, 0);
    for (int row = 0; row < kv_rows; ++row) {
      for (int c = 0; c < kDim; ++c) {
        host_qkv[static_cast<size_t>(row + 1) * kDim + c] = ToBf16(LatentValue(row, c));
      }
    }
    std::vector<uint16_t> host_q(static_cast<size_t>(kChain) * kHeads * kDim);
    for (int t = 0; t < kChain; ++t) {
      for (int head = 0; head < kHeads; ++head) {
        for (int c = 0; c < kDim; ++c) {
          host_q[(static_cast<size_t>(t) * kHeads + head) * kDim + c] = ToBf16(QueryValue(t, head, c));
        }
      }
    }
    // Per-query causal visible set: prefix + j + 1 rows.
    std::vector<int32_t> host_local(static_cast<size_t>(kChain) * kTopk, -1);
    for (int j = 0; j < kChain; ++j) {
      const int visible = kPrefix + j + 1;
      for (int col = 0; col < visible; ++col) host_local[static_cast<size_t>(j) * kTopk + col] = col;
    }
    ASSERT_EQ(xpu_memcpy(q, host_q.data(), host_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(kv_pad, host_qkv.data(), host_qkv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(local, host_local.data(), host_local.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    const int32_t host_lod[] = {0, kChain, 0, kv_rows};
    ASSERT_EQ(xpu_memcpy(lod, host_lod, sizeof(host_lod), XPU_HOST_TO_DEVICE), 0);

    ASSERT_EQ(XpuMlaGlobalIndices(stream_, local, mapped, lod, lod + 2, kChain, kTopk, /*batch=*/1), 0);
    const float scale = 1.f / std::sqrt(static_cast<float>(kDim));
    ASSERT_EQ(XpuDsaPrefill<bfloat16>(
                  ctx_, reinterpret_cast<const bfloat16*>(q), reinterpret_cast<const bfloat16*>(kv_pad), mapped,
                  reinterpret_cast<bfloat16*>(out), stats, stats + kChain * kHeads,
                  /*batch=*/1, /*max_seq_q=*/kChain, /*max_seq_kv=*/kv_rows, kHeads, kDim,
                  /*rope=*/0, host_lod, lod, host_lod + 2, lod + 2, scale, /*causal=*/true, kTopk, nullptr),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> got(static_cast<size_t>(kChain) * kHeads * kDim);
    ASSERT_EQ(xpu_memcpy(got.data(), out, got.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);

    for (int j = 0; j < kChain; ++j) {
      const auto expected = Reference(j, kPrefix + j + 1);
      for (int head = 0; head < kHeads; ++head) {
        for (int c = 0; c < kDim; ++c) {
          const float actual_v = FromBf16(got[(static_cast<size_t>(j) * kHeads + head) * kDim + c]);
          const float want = expected[static_cast<size_t>(head) * kDim + c];
          ASSERT_NEAR(actual_v, want, 4e-2f)
              << "query " << j << " head " << head << " col " << c << ": window must end at prefix + j";
        }
      }
    }
  }

  XPUStream stream_ = nullptr;
  xdnn::Context* ctx_ = nullptr;
  std::vector<void*> buffers_;
};

constexpr int KunlunSparseMlaChainTest::kHeads;
constexpr int KunlunSparseMlaChainTest::kDim;
constexpr int KunlunSparseMlaChainTest::kPage;
constexpr int KunlunSparseMlaChainTest::kBlocks;
constexpr int64_t KunlunSparseMlaChainTest::kStride;
constexpr int KunlunSparseMlaChainTest::kPrefix;
constexpr int KunlunSparseMlaChainTest::kChain;
constexpr int KunlunSparseMlaChainTest::kTopk;
constexpr int KunlunSparseMlaChainTest::kCanary;

// The chain store plus the per-query causal window, against an independent host softmax.
TEST_F(KunlunSparseMlaChainTest, VerifyChainMatchesHostReferencePerQuery) { RunCase(0); }

// T13: the T-query verify step and T sequential single-query decode steps must produce the same
// rows from the same inputs. The visible set of each decode step is frozen in advance, so a
// divergence cannot be blamed on the sampler choosing a different token.
TEST_F(KunlunSparseMlaChainTest, ChainMatchesSequentialSingleQueryDecode) {
  const int kv_rows = kPrefix + kChain;
  auto* q = Alloc<uint16_t>(static_cast<size_t>(kChain) * kHeads * kDim);
  auto* kv_pad = Alloc<uint16_t>(static_cast<size_t>(kv_rows + 1) * kDim);
  auto* local = Alloc<int32_t>(static_cast<size_t>(kChain) * kTopk);
  auto* mapped = Alloc<int32_t>(static_cast<size_t>(kChain) * kTopk);
  auto* chain_out = Alloc<uint16_t>(static_cast<size_t>(kChain) * kHeads * kDim);
  auto* decode_out = Alloc<uint16_t>(static_cast<size_t>(kHeads) * kDim);
  auto* stats = Alloc<float>(static_cast<size_t>(2 * kChain * kHeads));
  auto* lod = Alloc<int32_t>(4);
  auto* decode_lod = Alloc<int32_t>(4);
  ASSERT_TRUE(q && kv_pad && local && mapped && chain_out && decode_out && stats && lod && decode_lod);

  std::vector<uint16_t> host_kv(static_cast<size_t>(kv_rows + 1) * kDim, 0);
  for (int row = 0; row < kv_rows; ++row) {
    for (int c = 0; c < kDim; ++c) {
      host_kv[static_cast<size_t>(row + 1) * kDim + c] = ToBf16(LatentValue(row, c));
    }
  }
  std::vector<uint16_t> host_q(static_cast<size_t>(kChain) * kHeads * kDim);
  for (int t = 0; t < kChain; ++t) {
    for (int head = 0; head < kHeads; ++head) {
      for (int c = 0; c < kDim; ++c) {
        host_q[(static_cast<size_t>(t) * kHeads + head) * kDim + c] = ToBf16(QueryValue(t, head, c));
      }
    }
  }
  std::vector<int32_t> host_local(static_cast<size_t>(kChain) * kTopk, -1);
  for (int j = 0; j < kChain; ++j) {
    for (int col = 0; col < kPrefix + j + 1; ++col) host_local[static_cast<size_t>(j) * kTopk + col] = col;
  }
  ASSERT_EQ(xpu_memcpy(q, host_q.data(), host_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(kv_pad, host_kv.data(), host_kv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(local, host_local.data(), host_local.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  const int32_t host_chain_lod[] = {0, kChain, 0, kv_rows};
  ASSERT_EQ(xpu_memcpy(lod, host_chain_lod, sizeof(host_chain_lod), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuMlaGlobalIndices(stream_, local, mapped, lod, lod + 2, kChain, kTopk, 1), 0);
  const float scale = 1.f / std::sqrt(static_cast<float>(kDim));
  ASSERT_EQ(XpuDsaPrefill<bfloat16>(
                ctx_, reinterpret_cast<const bfloat16*>(q), reinterpret_cast<const bfloat16*>(kv_pad), mapped,
                reinterpret_cast<bfloat16*>(chain_out), stats, stats + kChain * kHeads, 1, kChain, kv_rows, kHeads,
                kDim, 0, host_chain_lod, lod, host_chain_lod + 2, lod + 2, scale, true, kTopk, nullptr),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<uint16_t> chain(static_cast<size_t>(kChain) * kHeads * kDim);
  ASSERT_EQ(xpu_memcpy(chain.data(), chain_out, chain.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);

  for (int j = 0; j < kChain; ++j) {
    // Single-query decode over exactly the rows this query may see.
    const int visible = kPrefix + j + 1;
    auto* single_local = Alloc<int32_t>(kTopk);
    auto* single_mapped = Alloc<int32_t>(kTopk);
    std::vector<int32_t> host_single(kTopk, -1);
    for (int col = 0; col < visible; ++col) host_single[static_cast<size_t>(col)] = col;
    ASSERT_EQ(xpu_memcpy(single_local, host_single.data(), host_single.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE),
              0);
    const int32_t host_decode_lod[] = {0, 1, 0, visible};
    ASSERT_EQ(xpu_memcpy(decode_lod, host_decode_lod, sizeof(host_decode_lod), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(XpuMlaGlobalIndices(stream_, single_local, single_mapped, decode_lod, decode_lod + 2, 1, kTopk, 1), 0);
    ASSERT_EQ(XpuDsaPrefill<bfloat16>(
                  ctx_, reinterpret_cast<const bfloat16*>(q) + static_cast<size_t>(j) * kHeads * kDim,
                  reinterpret_cast<const bfloat16*>(kv_pad), single_mapped, reinterpret_cast<bfloat16*>(decode_out),
                  stats, stats + kHeads, 1, 1, visible, kHeads, kDim, 0, host_decode_lod, decode_lod,
                  host_decode_lod + 2, decode_lod + 2, scale, false, kTopk, nullptr),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> single(static_cast<size_t>(kHeads) * kDim);
    ASSERT_EQ(xpu_memcpy(single.data(), decode_out, single.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    for (int head = 0; head < kHeads; ++head) {
      for (int c = 0; c < kDim; ++c) {
        const float verify_v = FromBf16(chain[(static_cast<size_t>(j) * kHeads + head) * kDim + c]);
        const float decode_v = FromBf16(single[static_cast<size_t>(head) * kDim + c]);
        ASSERT_NEAR(verify_v, decode_v, 2e-2f) << "query " << j << " head " << head << " col " << c;
      }
    }
  }
}

TEST_F(KunlunSparseMlaChainTest, TwoAndThreeTokenStoresPreservePrefixLayerGapAndOtherBlocks) {
  constexpr int kBatch = 2;
  constexpr int kNumBlocks = 4;
  constexpr size_t kLayerOffset = 128;
  const std::vector<int32_t> pages = {0, 1, 2, 3};
  auto* table = Alloc<int32_t>(pages.size());
  auto* lengths = Alloc<int32_t>(kBatch);
  ASSERT_EQ(xpu_memcpy(table, pages.data(), pages.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  for (int steps : {2, 3}) {
    const size_t count = kLayerOffset + kNumBlocks * kStride;
    auto* allocation = Alloc<uint16_t>(count);
    auto* packed = Alloc<uint16_t>(kBatch * steps * kDim);
    std::vector<uint16_t> expected(count, kCanary);
    std::vector<uint16_t> payload(kBatch * steps * kDim);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint16_t>(0x3f00 + i % 255);
    const std::vector<int32_t> seq = {63 + steps, 62 + steps};
    ASSERT_EQ(xpu_memcpy(allocation, expected.data(), count * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(packed, payload.data(), payload.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(lengths, seq.data(), seq.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(XpuMlaStoreChainKv(ctx_, packed, allocation + kLayerOffset, table, lengths, steps, kBatch, kNumBlocks, 2,
                                 kPage, kDim, kStride),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    for (int b = 0; b < kBatch; ++b) {
      for (int t = 0; t < steps; ++t) {
        const int pos = seq[b] - steps + t;
        const int block = pages[b * 2 + pos / kPage];
        const size_t dst = kLayerOffset + block * kStride + (pos % kPage) * kDim;
        std::copy_n(payload.data() + (b * steps + t) * kDim, kDim, expected.data() + dst);
      }
    }
    std::vector<uint16_t> actual(count);
    ASSERT_EQ(xpu_memcpy(actual.data(), allocation, count * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    EXPECT_EQ(actual, expected);
  }
}

}  // namespace
}  // namespace ksana_llm
