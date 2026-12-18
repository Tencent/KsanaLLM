/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Read-only comparison for the decode indexer: the current per-request loop
// (gather into a dense buffer, then one MQA launch + one copy per request)
// against one paged MQA launch for the whole batch.
//
// Why this test exists first: the slope of `mla_indexer` is +0.0163 ms per extra
// request per layer, which for bs8 across 11 layers is 88 host-to-device copies
// and 176 launches per decode step. The paged kernel removes all of them, but it
// also reads the pool through a block table instead of a dense buffer, and that
// access pattern can be slower. So measure before wiring: correctness against the
// loop, then cost at batch 1/2/4/8.
//
// The synthetic pool keeps the real layout: `rows_per_block` rows of `head_dim`
// per physical block, consecutive blocks `block_stride` elements apart, with the
// gap filled by a poison value so a wrong stride shows up as a wrong logit.

#include <flash_api.h>
#include <xpu/refactor/context/buffer_mgr.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"

namespace ksana_llm {
namespace {

constexpr int kHeadDim = 128;
constexpr int kHeads = 64;
constexpr int kRowsPerBlock = 64;
// Real layout has a gap: the indexer score plane and the other layers' rows sit
// between two blocks of this layer.
constexpr int64_t kBlockStride = kRowsPerBlock * kHeadDim + 4096;

uint16_t FloatToBf16(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return static_cast<uint16_t>(bits >> 16);
}

float Pseudo(int64_t seed) {
  uint64_t x = static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1442695040888963407ULL;
  x ^= x >> 33;
  return static_cast<float>((x >> 11) % 2001) / 1000.f - 1.f;
}

template <typename T>
T* Alloc(size_t count) {
  void* p = nullptr;
  if (xpu_malloc(&p, count * sizeof(T)) != 0) return nullptr;
  return static_cast<T*>(p);
}

double TimeMs(XPUStream stream, const std::function<void()>& fn, int reps = 5) {
  double best = 1e18;
  for (int r = 0; r < reps; ++r) {
    EXPECT_EQ(xpu_wait(stream), 0);
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    EXPECT_EQ(xpu_wait(stream), 0);
    const auto t1 = std::chrono::steady_clock::now();
    best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  return best;
}

class KunlunPagedIndexerLogitsTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_EQ(xpu_stream_create(&stream_), 0);
    ctx_ = xdnn::create_context();
    ASSERT_NE(ctx_, nullptr);
    ctx_->set_stream(stream_);
  }
  static void TearDownTestSuite() {
    if (ctx_ != nullptr) EXPECT_EQ(xpu_wait(stream_), 0);
  }
  static XPUStream stream_;
  static xdnn::Context* ctx_;
};
XPUStream KunlunPagedIndexerLogitsTest::stream_ = nullptr;
xdnn::Context* KunlunPagedIndexerLogitsTest::ctx_ = nullptr;

// One request's pooled rows, handed out as (physical block, row) pairs so the
// same data can be read either densely or through the block table.
struct Layout {
  int batch = 0;
  int rows_per_req = 0;
  std::vector<std::vector<int32_t>> blocks;  // [batch][block index] physical block ids
  int num_blocks = 0;
};

Layout MakeLayout(int batch, int rows_per_req, int blocks_per_req) {
  Layout l;
  l.batch = batch;
  l.rows_per_req = rows_per_req;
  // Physical blocks are unique per request and deliberately not in ascending
  // order, so an implementation that ignores the table reads the wrong rows.
  l.num_blocks = batch * blocks_per_req * 2 + 3;
  l.blocks.resize(batch);
  for (int b = 0; b < batch; ++b) {
    for (int k = 0; k < blocks_per_req; ++k) {
      l.blocks[b].push_back(l.num_blocks - 1 - (b * blocks_per_req + k) * 2);
    }
  }
  return l;
}

struct Buffers {
  bfloat16* pool = nullptr;   // [num_blocks * block_stride] with gaps
  bfloat16* dense = nullptr;  // gathered rows for the loop path
  bfloat16* q = nullptr;
  float* weight = nullptr;
  float* logits_loop = nullptr;
  float* logits_paged = nullptr;
  int32_t* table = nullptr;
  int32_t* ctx_lens = nullptr;
  int32_t* scratch = nullptr;  // single-request LoD staging for the loop path
  void Free() {
    if (pool) xpu_free(pool);
    if (dense) xpu_free(dense);
    if (q) xpu_free(q);
    if (weight) xpu_free(weight);
    if (logits_loop) xpu_free(logits_loop);
    if (logits_paged) xpu_free(logits_paged);
    if (table) xpu_free(table);
    if (ctx_lens) xpu_free(ctx_lens);
    if (scratch) xpu_free(scratch);
  }
};

// Fills pool rows with a deterministic pattern keyed by (request, row), and the
// gap between blocks with a poison value that is easy to detect downstream.
void BuildPool(const Layout& l, std::vector<uint16_t>* host_pool) {
  const size_t elems = static_cast<size_t>(l.num_blocks) * kBlockStride;
  host_pool->assign(elems, FloatToBf16(-7.f));  // poison in the gaps
  for (int b = 0; b < l.batch; ++b) {
    for (int r = 0; r < l.rows_per_req; ++r) {
      const int block = l.blocks[static_cast<size_t>(b)][static_cast<size_t>(r / kRowsPerBlock)];
      const int row_in_block = r % kRowsPerBlock;
      const size_t base = static_cast<size_t>(block) * kBlockStride + static_cast<size_t>(row_in_block) * kHeadDim;
      for (int d = 0; d < kHeadDim; ++d) {
        (*host_pool)[base + static_cast<size_t>(d)] = FloatToBf16(Pseudo(b * 100000 + r * 1000 + d));
      }
    }
  }
}

TEST_F(KunlunPagedIndexerLogitsTest, PagedMatchesThePerRequestLoop) {
  const int batches[] = {1, 2, 4, 8};
  printf("%8s %12s %12s %10s\n", "batch", "loop(ms)", "paged(ms)", "saved");
  fflush(stdout);
  for (const int batch : batches) {
    const int blocks_per_req = 4;
    const int rows_per_req = blocks_per_req * kRowsPerBlock;  // 256 pooled rows per request
    const Layout l = MakeLayout(batch, rows_per_req, blocks_per_req);

    Buffers buf;
    buf.pool = Alloc<bfloat16>(static_cast<size_t>(l.num_blocks) * kBlockStride);
    buf.dense = Alloc<bfloat16>(static_cast<size_t>(batch) * rows_per_req * kHeadDim);
    buf.q = Alloc<bfloat16>(static_cast<size_t>(batch) * kHeads * kHeadDim);
    buf.weight = Alloc<float>(static_cast<size_t>(batch) * kHeads);
    buf.logits_loop = Alloc<float>(static_cast<size_t>(batch) * rows_per_req);
    buf.logits_paged = Alloc<float>(static_cast<size_t>(batch) * rows_per_req);
    buf.table = Alloc<int32_t>(static_cast<size_t>(batch) * blocks_per_req);
    buf.ctx_lens = Alloc<int32_t>(batch);
    buf.scratch = Alloc<int32_t>(8);
    ASSERT_NE(buf.pool, nullptr);
    ASSERT_NE(buf.dense, nullptr);
    ASSERT_NE(buf.q, nullptr);
    ASSERT_NE(buf.weight, nullptr);
    ASSERT_NE(buf.logits_loop, nullptr);
    ASSERT_NE(buf.logits_paged, nullptr);
    ASSERT_NE(buf.table, nullptr);
    ASSERT_NE(buf.ctx_lens, nullptr);

    std::vector<uint16_t> host_pool;
    BuildPool(l, &host_pool);
    std::vector<uint16_t> host_q(static_cast<size_t>(batch) * kHeads * kHeadDim);
    std::vector<float> host_w(static_cast<size_t>(batch) * kHeads);
    for (size_t i = 0; i < host_q.size(); ++i) host_q[i] = FloatToBf16(Pseudo(700000 + static_cast<int64_t>(i)));
    for (size_t i = 0; i < host_w.size(); ++i) host_w[i] = 0.01f + 0.001f * static_cast<float>(i % 11);
    std::vector<int32_t> host_table(static_cast<size_t>(batch) * blocks_per_req);
    for (int b = 0; b < batch; ++b) {
      for (int k = 0; k < blocks_per_req; ++k) {
        host_table[static_cast<size_t>(b) * blocks_per_req + k] =
            l.blocks[static_cast<size_t>(b)][static_cast<size_t>(k)];
      }
    }
    // Deliberately non-uniform: with one length for every request, a kernel that
    // ignored each request's own base and LoD would still match row for row.
    std::vector<int32_t> host_lens(static_cast<size_t>(batch));
    for (int b = 0; b < batch; ++b) {
      host_lens[static_cast<size_t>(b)] = rows_per_req - (b % blocks_per_req) * kRowsPerBlock;
    }

    ASSERT_EQ(xpu_memcpy(buf.pool, host_pool.data(), host_pool.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(buf.q, host_q.data(), host_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(buf.weight, host_w.data(), host_w.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(buf.table, host_table.data(), host_table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(buf.ctx_lens, host_lens.data(), host_lens.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);

    // Dense mirror of the same rows, exactly what the current loop path gathers.
    std::vector<uint16_t> host_dense(static_cast<size_t>(batch) * rows_per_req * kHeadDim);
    for (int b = 0; b < batch; ++b) {
      for (int r = 0; r < rows_per_req; ++r) {
        const int block = l.blocks[static_cast<size_t>(b)][static_cast<size_t>(r / kRowsPerBlock)];
        const size_t src =
            static_cast<size_t>(block) * kBlockStride + static_cast<size_t>(r % kRowsPerBlock) * kHeadDim;
        const size_t dst = (static_cast<size_t>(b) * rows_per_req + static_cast<size_t>(r)) * kHeadDim;
        std::memcpy(host_dense.data() + dst, host_pool.data() + src, kHeadDim * sizeof(uint16_t));
      }
    }
    ASSERT_EQ(xpu_memcpy(buf.dense, host_dense.data(), host_dense.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);

    // Path A: the current per-request loop (one MQA per request into its row).
    auto run_loop = [&] {
      for (int b = 0; b < batch; ++b) {
        const int len = host_lens[static_cast<size_t>(b)];
        const int lod_host[4] = {0, 1, 0, len};
        EXPECT_EQ(xpu_memcpy(buf.scratch, lod_host, sizeof(lod_host), XPU_HOST_TO_DEVICE), 0);
        EXPECT_EQ(XpuDsaMqaLogits<bfloat16>(ctx_, buf.q + static_cast<int64_t>(b) * kHeads * kHeadDim,
                                            buf.weight + static_cast<int64_t>(b) * kHeads,
                                            buf.dense + static_cast<int64_t>(b) * rows_per_req * kHeadDim,
                                            buf.logits_loop + static_cast<int64_t>(b) * rows_per_req, /*batch_num=*/1,
                                            /*max_seq_q=*/1, len, kHeads, kHeadDim,
                                            /*qlod_host=*/lod_host, buf.scratch, /*klod_host=*/lod_host + 2,
                                            buf.scratch + 2, /*causal=*/false),
                  0);
      }
    };
    run_loop();
    ASSERT_EQ(xpu_wait(stream_), 0);

    // Path B: one paged launch for the batch, reading the pool through the table.
    auto run_paged = [&] {
      EXPECT_EQ(XpuDsaPagedMqaLogits<bfloat16>(ctx_, buf.q, buf.weight, buf.pool, buf.logits_paged, batch, rows_per_req,
                                               kHeads, kHeadDim, kRowsPerBlock, blocks_per_req, kBlockStride,
                                               /*clean_logits=*/true, host_lens.data(), buf.ctx_lens, buf.table,
                                               /*qlod_host=*/nullptr, /*qlod_device=*/nullptr, batch),
                0);
    };
    ASSERT_EQ(XpuDsaPagedMqaLogits<bfloat16>(ctx_, buf.q, buf.weight, buf.pool, buf.logits_paged, batch, rows_per_req,
                                             kHeads, kHeadDim, kRowsPerBlock, blocks_per_req, kBlockStride, true,
                                             host_lens.data(), buf.ctx_lens, buf.table, nullptr, nullptr, batch),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);

    std::vector<float> host_loop(static_cast<size_t>(batch) * rows_per_req);
    std::vector<float> host_paged(host_loop.size());
    ASSERT_EQ(xpu_memcpy(host_loop.data(), buf.logits_loop, host_loop.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(host_paged.data(), buf.logits_paged, host_paged.size() * sizeof(float), XPU_DEVICE_TO_HOST),
              0);

    double max_abs = 0.0, max_rel = 0.0;
    // Only the columns each request actually owns are defined on both paths; the
    // paged call clears the tail to -inf while the loop path never writes it.
    for (int b = 0; b < batch; ++b) {
      for (int r = 0; r < host_lens[static_cast<size_t>(b)]; ++r) {
        const size_t i = static_cast<size_t>(b) * rows_per_req + static_cast<size_t>(r);
        // A NaN on the paged side would slip through std::max and leave the
        // threshold untouched, so require both sides finite before comparing.
        ASSERT_TRUE(std::isfinite(host_loop[i])) << "loop logit " << i << " is not finite";
        ASSERT_TRUE(std::isfinite(host_paged[i])) << "paged logit " << i << " is not finite";
        const double diff = std::fabs(static_cast<double>(host_loop[i]) - host_paged[i]);
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / (1e-6 + std::fabs(static_cast<double>(host_loop[i]))));
      }
    }
    EXPECT_LT(max_rel, 2e-2) << "batch " << batch << " max_abs=" << max_abs << " max_rel=" << max_rel;

    const double t_loop = TimeMs(stream_, run_loop);
    const double t_paged = TimeMs(stream_, run_paged);
    printf("%8d %12.3f %12.3f %10.3f   (max_rel=%.2e)\n", batch, t_loop, t_paged, t_loop - t_paged, max_rel);
    fflush(stdout);
    buf.Free();
  }
}

TEST_F(KunlunPagedIndexerLogitsTest, SharedBlockTablesCanExceedThePoolBlockCount) {
  constexpr int batch = 3;
  constexpr int pages = 2;
  constexpr int pool_blocks = 4;
  constexpr int total_q = 4;
  constexpr int width = pages * kRowsPerBlock;
  static_assert(batch * pages > pool_blocks);

  // Repeated table rows share physical blocks; the table span exceeds the pool.
  std::vector<int32_t> table_host{3, 1, 3, 1, 2, 0};
  std::vector<int32_t> lengths_host{width, width - 8, width - 18};
  std::vector<int32_t> qlod_host{0, 1, 3, 4};
  std::vector<float> pool_host(pool_blocks * kBlockStride, -7.f);
  for (int b = 0; b < pool_blocks; ++b) {
    std::fill_n(pool_host.begin() + b * kBlockStride, kRowsPerBlock * kHeadDim, static_cast<float>(b + 1));
  }
  std::vector<float> q_host(total_q * kHeads * kHeadDim);
  for (int row = 0; row < total_q; ++row) {
    std::fill_n(q_host.begin() + row * kHeads * kHeadDim, kHeads * kHeadDim, (row + 1) * 0.125f);
  }
  std::vector<float> weights_host(total_q * kHeads, 1.f / kHeads);

  xdnn::ctx_guard guard(ctx_);
  auto* pool_fp32 = guard.alloc<float>(pool_host.size());
  auto* q_fp32 = guard.alloc<float>(q_host.size());
  auto* pool = guard.alloc<xbfloat16>(pool_host.size());
  auto* q = guard.alloc<xbfloat16>(q_host.size());
  auto* weights = guard.alloc<float>(weights_host.size());
  auto* logits = guard.alloc<float>(total_q * width);
  auto* table = guard.alloc<int32_t>(table_host.size());
  auto* lengths = guard.alloc<int32_t>(lengths_host.size());
  auto* qlod = guard.alloc<int32_t>(qlod_host.size());
  ASSERT_NE(pool_fp32, nullptr);
  ASSERT_NE(q_fp32, nullptr);
  ASSERT_NE(pool, nullptr);
  ASSERT_NE(q, nullptr);
  ASSERT_NE(weights, nullptr);
  ASSERT_NE(logits, nullptr);
  ASSERT_NE(table, nullptr);
  ASSERT_NE(lengths, nullptr);
  ASSERT_NE(qlod, nullptr);
  ASSERT_EQ(xpu_memcpy(pool_fp32, pool_host.data(), pool_host.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(q_fp32, q_host.data(), q_host.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ((xdnn::cus_cast<float, xbfloat16>(ctx_, pool_fp32, pool, pool_host.size())), 0);
  ASSERT_EQ((xdnn::cus_cast<float, xbfloat16>(ctx_, q_fp32, q, q_host.size())), 0);
  ASSERT_EQ(xpu_memcpy(weights, weights_host.data(), weights_host.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(table, table_host.data(), table_host.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(lengths, lengths_host.data(), lengths_host.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(qlod, qlod_host.data(), qlod_host.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);

  const xdnn::VectorParam<int32_t> context_lens{lengths_host.data(), batch, lengths};
  for (const bool with_qlod : {false, true}) {
    SCOPED_TRACE(with_qlod ? "variable Q LOD" : "one query per row");
    const xdnn::VectorParam<int32_t> q_lod = with_qlod ? xdnn::VectorParam<int32_t>{qlod_host.data(), batch + 1, qlod}
                                                       : xdnn::VectorParam<int32_t>{nullptr, 0, nullptr};
    std::vector<float> output(total_q * width, std::numeric_limits<float>::quiet_NaN());
    ASSERT_EQ(xpu_memcpy(logits, output.data(), output.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
    // Match the decode layer's XBF16 specialization and clean_logits=false.
    ASSERT_EQ((baidu::xpu::xfa::dsa_paged_mqa_logits_strided<xbfloat16, float, xbfloat16, float, int32_t>(
                  ctx_, q, weights, pool, nullptr, logits, batch, with_qlod ? 2 : 1, width, kHeads, kHeadDim, 1,
                  context_lens, table, kRowsPerBlock, pages, kBlockStride, false, q_lod)),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(output.data(), logits, output.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);
    for (int b = 0; b < batch; ++b) {
      const int query_count = with_qlod ? qlod_host[b + 1] - qlod_host[b] : 1;
      for (int t = 0; t < query_count; ++t) {
        const int row = with_qlod ? qlod_host[b] + t : b;
        const int visible = lengths_host[b] - query_count + 1 + t;
        for (int c = 0; c < visible; ++c) {
          const int physical_block = table_host[b * pages + c / kRowsPerBlock];
          const float expected = kHeadDim * (row + 1) * 0.125f * (physical_block + 1);
          EXPECT_FLOAT_EQ(output[row * width + c], expected) << "row=" << row << " column=" << c;
        }
      }
    }
  }
}

// Production passes the same row width for every request (score_stride is
// max(max_pool, index_topk)), so a request shorter than the widest one leaves
// columns that the topk must see as -inf. Those columns also index the block
// table past the request's real pages, which is only safe if the kernel ignores
// them. Pin both properties before the layer starts relying on them.
TEST_F(KunlunPagedIndexerLogitsTest, ColumnsBeyondTheContextLengthStayMinusInf) {
  constexpr int batch = 2;
  constexpr int blocks_per_req = 2;                                            // 128 rows of real data
  constexpr int padded_rows = blocks_per_req * kRowsPerBlock + kRowsPerBlock;  // one pad block
  Layout l = MakeLayout(batch, blocks_per_req * kRowsPerBlock, blocks_per_req);
  // Request 0 keeps the pad block addressable, request 1 does not: its rows stop
  // after the real pages, and the pad columns must still be harmless.
  std::vector<int32_t> host_table(static_cast<size_t>(batch) * (blocks_per_req + 1));
  for (int b = 0; b < batch; ++b) {
    for (int k = 0; k < blocks_per_req; ++k) {
      host_table[static_cast<size_t>(b) * (blocks_per_req + 1) + k] =
          l.blocks[static_cast<size_t>(b)][static_cast<size_t>(k)];
    }
    host_table[static_cast<size_t>(b) * (blocks_per_req + 1) + blocks_per_req] = 0;
  }

  Buffers buf;
  buf.pool = Alloc<bfloat16>(static_cast<size_t>(l.num_blocks) * kBlockStride);
  buf.q = Alloc<bfloat16>(static_cast<size_t>(batch) * kHeads * kHeadDim);
  buf.weight = Alloc<float>(static_cast<size_t>(batch) * kHeads);
  buf.logits_paged = Alloc<float>(static_cast<size_t>(batch) * padded_rows);
  buf.table = Alloc<int32_t>(host_table.size());
  buf.ctx_lens = Alloc<int32_t>(batch);
  ASSERT_NE(buf.pool, nullptr);
  ASSERT_NE(buf.q, nullptr);
  ASSERT_NE(buf.weight, nullptr);
  ASSERT_NE(buf.logits_paged, nullptr);
  ASSERT_NE(buf.table, nullptr);
  ASSERT_NE(buf.ctx_lens, nullptr);

  std::vector<uint16_t> host_pool;
  BuildPool(l, &host_pool);
  // Force block 0 to a finite value: a pad column that reads it must not leak.
  std::fill(host_pool.begin(), host_pool.begin() + kHeadDim, FloatToBf16(3.f));
  std::vector<uint16_t> host_q(static_cast<size_t>(batch) * kHeads * kHeadDim);
  std::vector<float> host_w(static_cast<size_t>(batch) * kHeads, 0.01f);
  for (size_t i = 0; i < host_q.size(); ++i) host_q[i] = FloatToBf16(Pseudo(900000 + static_cast<int64_t>(i)));
  std::vector<int32_t> host_lens(batch, blocks_per_req * kRowsPerBlock);
  ASSERT_EQ(xpu_memcpy(buf.pool, host_pool.data(), host_pool.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(buf.q, host_q.data(), host_q.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(buf.weight, host_w.data(), host_w.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(buf.table, host_table.data(), host_table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(buf.ctx_lens, host_lens.data(), host_lens.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuDsaPagedMqaLogits<bfloat16>(ctx_, buf.q, buf.weight, buf.pool, buf.logits_paged, batch, padded_rows,
                                           kHeads, kHeadDim, kRowsPerBlock, blocks_per_req + 1, kBlockStride, true,
                                           host_lens.data(), buf.ctx_lens, buf.table, nullptr, nullptr, batch),
            0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  std::vector<float> host_out(static_cast<size_t>(batch) * padded_rows);
  ASSERT_EQ(xpu_memcpy(host_out.data(), buf.logits_paged, host_out.size() * sizeof(float), XPU_DEVICE_TO_HOST), 0);

  const int real = blocks_per_req * kRowsPerBlock;
  for (int b = 0; b < batch; ++b) {
    for (int c = real; c < padded_rows; ++c) {
      const float v = host_out[static_cast<size_t>(b) * padded_rows + c];
      EXPECT_EQ(v, -std::numeric_limits<float>::infinity())
          << "pad column " << c << " of request " << b << " is not -inf: " << v;
    }
    for (int c = 0; c < real; ++c) {
      EXPECT_TRUE(std::isfinite(host_out[static_cast<size_t>(b) * padded_rows + c]))
          << "real column " << c << " of request " << b << " is not finite";
    }
  }
  buf.Free();
}

}  // namespace
}  // namespace ksana_llm
