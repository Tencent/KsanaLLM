/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_runtime.h>
#include <infer_ops.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"
#include "runtime/xpu_context.h"
#include "xpu/refactor/xpukernel_aten.h"
#include "xpu/refactor/xpukernel_math.h"

namespace ksana_llm {
namespace {
namespace xpukernel = xpytorch::xpu::api;
constexpr int kTopk = 2048, kPool = 4, kPacked = kTopk + kPool - 1;
constexpr int kPageSize = 64, kPageStride = (kPacked + kPageSize - 1) / kPageSize;
constexpr int kCores = 768, kGmemCache = 4096, kGuard = 16;
constexpr int32_t kCanary = 0x12345678;

// Direct xsglang-route oracle, with request LoD and all buffers held by the test.
struct FusedScratch {
  std::vector<int32_t> qlod, pages;
  int32_t *qlod_device, *pages_device, *row_data, *pool_lengths, *tail_lengths;
  float *token_scores, *pool_scores;
  int32_t *packed, *topk_index, *g_input_idx, *g_local_index;
  float* g_input_val;
  FusedScratch(xpukernel::ctx_guard& guard, int rows) {
    qlod = rows >= 3 ? std::vector<int32_t>{0, rows / 3, rows * 2 / 3, rows}
                    : std::vector<int32_t>{0, rows};
    const int requests = static_cast<int>(qlod.size()) - 1;
    pages.resize(requests * kPageStride);
    for (int seq = 0; seq < requests; ++seq) {
      std::iota(pages.begin() + seq * kPageStride, pages.begin() + (seq + 1) * kPageStride, 0);
    }
    qlod_device = guard.alloc<int32_t>(qlod.size());
    pages_device = guard.alloc<int32_t>(pages.size());
    row_data = guard.alloc<int32_t>(KpoolVisibleRowDataElements(rows));
    pool_lengths = guard.alloc<int32_t>(rows);
    tail_lengths = guard.alloc<int32_t>(rows);
    token_scores = guard.alloc<float>(static_cast<size_t>(rows) * kTopk);
    pool_scores = guard.alloc<float>(static_cast<size_t>(rows) * kPacked);
    packed = guard.alloc<int32_t>(static_cast<size_t>(rows) * kPacked);
    topk_index = guard.alloc<int32_t>(kCores * kTopk);
    g_input_idx = guard.alloc<int32_t>(kCores * 2 * kGmemCache);
    g_input_val = guard.alloc<float>(kCores * 2 * kGmemCache);
    g_local_index = guard.alloc<int32_t>(kCores * kTopk);
  }
  bool Valid() const {
    return qlod_device && pages_device && row_data && pool_lengths && tail_lengths && token_scores && pool_scores &&
           packed && topk_index && g_input_idx && g_input_val && g_local_index;
  }
};

int DirectFusedVisibleIndices(xdnn::Context* vendor, xpukernel::Context* ctx, FusedScratch& scratch,
                              int32_t* dst, int rows, int stride, bool expand) {
  const int requests = static_cast<int>(scratch.qlod.size()) - 1;
  int rc;
  if (expand) {
    rc = XpuFastTopkTransformExpand(vendor, scratch.pool_scores, scratch.pool_lengths, scratch.tail_lengths,
                                   scratch.pages_device, scratch.packed, rows, requests, kPacked, kPageStride,
                                   kPacked, scratch.qlod.data(), scratch.qlod_device, kTopk / kPool, kPool, kPageSize);
  } else {
    rc = XpuConstant<float>(ctx, scratch.token_scores, static_cast<int64_t>(rows) * kTopk, 0.f);
    if (rc != 0) return rc;
    // Preserve -1 in zero-length rows that the token kernel can leave untouched.
    rc = XpuConstant<int32_t>(ctx, scratch.packed, static_cast<int64_t>(rows) * kTopk, -1);
    if (rc != 0) return rc;
    xdnn::VectorParam<int> lod{scratch.qlod.data(), static_cast<int64_t>(scratch.qlod.size()), scratch.qlod_device};
    rc = infer_ops::fast_topk_transform_fused<float>(
        vendor, scratch.token_scores, scratch.row_data, scratch.pages_device, scratch.packed, kTopk, rows,
        kTopk, kPageStride, lod, requests, kPageSize, kGmemCache, nullptr, scratch.topk_index,
        scratch.g_input_idx, scratch.g_input_val, scratch.g_local_index);
  }
  if (rc != 0) return rc;
  rc = XpuConstant<int32_t>(ctx, dst, static_cast<int64_t>(rows) * stride, -1);
  if (rc != 0) return rc;
  return xpukernel::copy2d<int32_t>(ctx, scratch.packed, dst, rows, expand ? kPacked : kTopk,
                                  stride, expand ? kPacked : kTopk);
}

int PrimitiveVisibleIndices(xpukernel::Context* ctx, const int32_t* lengths, int32_t* dst, int rows, int stride) {
  xpukernel::ctx_guard guard(ctx);
  auto* iota = guard.alloc<int32_t>(stride);
  auto* mask = guard.alloc<bool>(static_cast<size_t>(rows) * stride);
  if (!iota || !mask) return -1;
  int rc = XpuArange<int32_t, int64_t>(ctx, iota, 0, 1, stride);
  if (rc != 0) return rc;
  const std::vector<int64_t> row_shape = {1, stride}, length_shape = {rows, 1}, table_shape = {rows, stride};
  rc = xpukernel::broadcast_less_than<int32_t>(ctx, iota, lengths, mask, row_shape, length_shape);
  if (rc != 0) return rc;
  return xpukernel::where_scalar_other<int32_t>(ctx, mask, iota, int32_t{-1}, dst, table_shape, row_shape);
}

class KunlunVisibleIndicesFusedTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_EQ(xpu_stream_create(&stream_), 0);
    vendor_ = xdnn::create_context();
    ASSERT_NE(vendor_, nullptr);
    vendor_->set_stream(stream_);
    ctx_ = xmlir_rt::getXpuKernelContext(/*useCpu=*/false);
    ASSERT_NE(ctx_, nullptr);
    previous_stream_ = ctx_->xpu_stream;
    ctx_->set_stream(stream_, false);
  }
  static void TearDownTestSuite() {
    EXPECT_EQ(xpu_wait(stream_), 0);
    ctx_->set_stream(previous_stream_, false);
    // Match existing fixtures: raw xdnn context/stream remain process-owned
    // because destroy_context can deadlock on P800.
  }
  void SetUp() override { ASSERT_EQ(xpu_wait(stream_), 0); }
  void TearDown() override { EXPECT_EQ(xpu_wait(stream_), 0); }

  std::vector<int32_t> Lengths(int rows, int maximum, int offset = 0) {
    const int values[] = {0, 1, 2, 3, 4, 63, 64, 65, 123, 124, 511, 512, 1024, 2047, 2048, 2049, 2050, 2051};
    std::vector<int32_t> lengths(rows);
    for (int row = 0; row < rows; ++row) lengths[row] = std::min(values[(row + offset) % 18], maximum);
    return lengths;
  }
  void Prepare(FusedScratch& scratch, const std::vector<int32_t>& lengths) {
    ASSERT_TRUE(scratch.Valid());
    auto row_data = lengths;
    PackKpoolVisibleRowData(&row_data);
    ASSERT_EQ(xpu_memcpy(scratch.row_data, row_data.data(), row_data.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(scratch.pool_lengths, row_data.data() + lengths.size() + 2,
                        lengths.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(scratch.tail_lengths, row_data.data() + 2 * lengths.size() + 2,
                        lengths.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(scratch.qlod_device, scratch.qlod.data(), scratch.qlod.size() * sizeof(int32_t),
                        XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(scratch.pages_device, scratch.pages.data(), scratch.pages.size() * sizeof(int32_t),
                        XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(XpuConstant<float>(ctx_, scratch.pool_scores, static_cast<int64_t>(lengths.size()) * kPacked,
                                std::numeric_limits<float>::quiet_NaN()), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
  }
  void Check(const int32_t* device, const std::vector<int32_t>& lengths, int stride, const FusedScratch& scratch,
             bool physical = false) {
    const size_t elements = lengths.size() * stride;
    std::vector<int32_t> out(elements + 2 * kGuard);
    ASSERT_EQ(xpu_memcpy(out.data(), device, out.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
    for (int i = 0; i < kGuard; ++i) {
      ASSERT_EQ(out[i], kCanary);
      ASSERT_EQ(out[elements + kGuard + i], kCanary);
    }
    for (size_t row = 0; row < lengths.size(); ++row) {
      const int seq = static_cast<int>(std::upper_bound(scratch.qlod.begin(), scratch.qlod.end(), row) -
                                       scratch.qlod.begin()) - 1;
      for (int col = 0; col < stride; ++col) {
        int32_t expected = col < lengths[row] ? col : -1;
        if (physical && expected >= 0) {
          expected = scratch.pages[seq * kPageStride + col / kPageSize] * kPageSize + col % kPageSize;
        }
        ASSERT_EQ(out[kGuard + row * stride + col], expected) << "row=" << row << " col=" << col;
      }
    }
  }
  void RunCase(int rows, int stride, bool expand, bool physical = false) {
    SCOPED_TRACE("rows=" + std::to_string(rows) + " stride=" + std::to_string(stride));
    const auto lengths = Lengths(rows, expand ? kPacked : kTopk, 12);
    const size_t elements = static_cast<size_t>(rows) * stride;
    xpukernel::ctx_guard guard(ctx_);
    FusedScratch scratch(guard, rows);
    auto* dst = guard.alloc<int32_t>(elements + 2 * kGuard);
    ASSERT_NE(dst, nullptr);
    if (physical) {
      for (size_t i = 0; i < scratch.pages.size(); ++i) scratch.pages[i] = 100 + (i * 17) % 97;
    }
    Prepare(scratch, lengths);
    ASSERT_FALSE(HasFatalFailure());
    std::vector<int32_t> initial(elements + 2 * kGuard, kCanary);
    ASSERT_EQ(xpu_memcpy(dst, initial.data(), initial.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(DirectFusedVisibleIndices(vendor_, ctx_, scratch, dst + kGuard, rows, stride, expand), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    Check(dst, lengths, stride, scratch, physical);
    ASSERT_FALSE(HasFatalFailure());
    if (!physical) {
      const size_t bytes = XpuKpoolVisibleIndicesWorkspaceSize(rows);
      auto* workspace = guard.alloc<uint8_t>(bytes);
      ASSERT_NE(workspace, nullptr);
      // NaN score region: the pool-identity branch must not inspect logits.
      ASSERT_EQ(XpuConstant<float>(ctx_, reinterpret_cast<float*>(workspace), static_cast<int64_t>(rows) * kPacked,
                                  std::numeric_limits<float>::quiet_NaN()), 0);
      ASSERT_EQ(xpu_memcpy(dst, initial.data(), initial.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
      ASSERT_EQ(XpuKpoolVisibleIndices(vendor_, dst + kGuard, scratch.row_data, scratch.pages_device,
                                      rows, stride, workspace, bytes), 0);
      ASSERT_EQ(xpu_wait(stream_), 0);
      Check(dst, lengths, stride, scratch);
    }
  }
  void ReplayWorkspace(bool pool_length_range, bool alternate) {
    constexpr int rows = 65, stride = 2112, iterations = 16;
    const size_t elements = static_cast<size_t>(rows) * stride;
    xpukernel::ctx_guard guard(ctx_);
    FusedScratch scratch(guard, rows);
    Prepare(scratch, Lengths(rows, kTopk));
    ASSERT_FALSE(HasFatalFailure());
    const size_t bytes = XpuKpoolVisibleIndicesWorkspaceSize(rows);
    auto* workspace = guard.alloc<uint8_t>(bytes);
    auto* dst = guard.alloc<int32_t>(elements + 2 * kGuard);
    auto* snapshots = guard.alloc<int32_t>((elements + 2 * kGuard) * iterations);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(dst, nullptr);
    ASSERT_NE(snapshots, nullptr);
    std::vector<int32_t> initial(elements + 2 * kGuard, kCanary);
    ASSERT_EQ(xpu_memcpy(dst, initial.data(), initial.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    std::vector<std::vector<int32_t>> lengths, row_data;
    for (int i = 0; i < iterations; ++i) {
      const bool expand = alternate ? i % 2 != 0 : pool_length_range;
      lengths.push_back(Lengths(rows, expand ? kPacked : kTopk, i));
      row_data.push_back(lengths.back());
      PackKpoolVisibleRowData(&row_data.back());
    }
    for (int i = 0; i < iterations; ++i) {
      ASSERT_EQ(xpu_memcpy_async(scratch.row_data, row_data[i].data(), row_data[i].size() * sizeof(int32_t),
                                XPU_HOST_TO_DEVICE, stream_), 0);
      ASSERT_EQ(XpuKpoolVisibleIndices(vendor_, dst + kGuard, scratch.row_data, scratch.pages_device,
                                      rows, stride, workspace, bytes), 0);
      // SDK copy is the ordered sampling consumer. Naive native async-memcpy
      // snapshots can observe stale data on this runtime; that is a runtime
      // interop issue independent of the producer and is not worked around by
      // weakening the exact integer/padding/canary expectations here.
      ASSERT_EQ(infer_ops::copy<int32_t>(vendor_, dst, snapshots + (elements + 2 * kGuard) * i, initial.size()), 0);
    }
    ASSERT_EQ(xpu_wait(stream_), 0);
    for (int i = 0; i < iterations; ++i) {
      SCOPED_TRACE(i);
      Check(snapshots + (elements + 2 * kGuard) * i, lengths[i], stride, scratch);
      ASSERT_FALSE(HasFatalFailure());
    }
  }
  static XPUStream stream_, previous_stream_;
  static xdnn::Context* vendor_;
  static xpukernel::Context* ctx_;
};
XPUStream KunlunVisibleIndicesFusedTest::stream_ = nullptr;
XPUStream KunlunVisibleIndicesFusedTest::previous_stream_ = nullptr;
xdnn::Context* KunlunVisibleIndicesFusedTest::vendor_ = nullptr;
xpukernel::Context* KunlunVisibleIndicesFusedTest::ctx_ = nullptr;

TEST_F(KunlunVisibleIndicesFusedTest, TokenTransformMatchesShortSequenceAndPadding) {
  for (int stride : {2052, 2112}) {
    for (int rows : {1, 3, 64, 124, 512, 1024, 2048}) {
      RunCase(rows, stride, false);
      ASSERT_FALSE(HasFatalFailure());
    }
  }
}
TEST_F(KunlunVisibleIndicesFusedTest, ExpandMatchesIdentityAndPoolBoundaryTails) {
  for (int stride : {2051, 2052, 2112}) {
    for (int rows : {1, 3, 64, 124, 512, 1024, 2048}) {
      RunCase(rows, stride, true);
      ASSERT_FALSE(HasFatalFailure());
    }
  }
}
TEST_F(KunlunVisibleIndicesFusedTest, RealPageTableWouldProducePhysicalSlotsNotTokenPositions) {
  RunCase(65, 2112, true, true);
  ASSERT_FALSE(HasFatalFailure());
  RunCase(65, 2112, false, true);
}
TEST_F(KunlunVisibleIndicesFusedTest, SharedWorkspaceReplaysBothLengthEnvelopesWithoutIntermediateWaits) {
  ReplayWorkspace(false, true);
}
TEST_F(KunlunVisibleIndicesFusedTest, TokenLengthRangeReplayWithoutIntermediateWaits) {
  ReplayWorkspace(false, false);
}
TEST_F(KunlunVisibleIndicesFusedTest, ExpandWorkspaceReplayWithoutIntermediateWaits) {
  ReplayWorkspace(true, false);
}
TEST_F(KunlunVisibleIndicesFusedTest, PackedRowDataPreservesLengthsAndPoolBoundaryTails) {
  const std::vector<int32_t> lengths = {0, 1, 2, 3, 4, 2047, 2048, 2049, 2050, 2051};
  auto data = lengths;
  PackKpoolVisibleRowData(&data);
  const size_t rows = lengths.size();
  ASSERT_EQ(data.size(), KpoolVisibleRowDataElements(rows));
  EXPECT_EQ(data[rows], 0);
  EXPECT_EQ(data[rows + 1], static_cast<int32_t>(rows));
  for (size_t row = 0; row < rows; ++row) {
    EXPECT_EQ(data[row], lengths[row]);
    EXPECT_EQ(data[rows + 2 + row], lengths[row] / 4);
    EXPECT_EQ(data[2 * rows + 2 + row], lengths[row] % 4);
  }
  EXPECT_EQ(XpuKpoolVisibleIndices(nullptr, nullptr, nullptr, nullptr, 0, 2112, nullptr, 0), 0);
}

// Explicit benchmark only, not a noisy pass/fail timing assertion in CI.
// The token route ranks each row's prefix by score. Existing cases feed constant
// scores, so they only pin the lane layout; this one uses a known ranking and
// checks the selected set. The kernel does not promise an order, so the expect-
// ation is order-agnostic: same set, and -1 beyond min(topk, length).
TEST_F(KunlunVisibleIndicesFusedTest, TokenTransformRanksTopKSetWithinLengths) {
  constexpr int kRows = 4, kStride = 4, kTop = 2;
  xpukernel::ctx_guard guard(ctx_);
  auto* scores = guard.alloc<float>(kRows * kStride);
  auto* row_data = guard.alloc<int32_t>(KpoolVisibleRowDataElements(kRows));
  auto* pages = guard.alloc<int32_t>(kStride);
  auto* out = guard.alloc<int32_t>(kRows * kTop);
  const size_t workspace_bytes = XpuFastTopkTransformFusedWorkspaceSize(kRows, kTop);
  auto* workspace = guard.alloc<uint8_t>(workspace_bytes);
  auto* qlod_dev = guard.alloc<int32_t>(2);
  ASSERT_TRUE(scores && row_data && pages && out && workspace && qlod_dev);

  // Causal prefixes: row r keeps columns [0, r].
  std::vector<int32_t> lengths{1, 2, 3, 4};
  std::vector<float> host_scores{0.1f, 0.9f, 0.5f, 0.2f,
                                 0.7f, 0.3f, 0.8f, 0.6f,
                                 0.4f, 0.2f, 0.9f, 0.1f,
                                 0.5f, 0.6f, 0.2f, 0.8f};
  std::vector<int32_t> host_pages{0, 1, 2, 3};
  std::vector<int32_t> qlod{0, kRows};
  std::vector<int32_t> packed = lengths;
  PackKpoolVisibleRowData(&packed);

  ASSERT_EQ(xpu_memcpy(scores, host_scores.data(), host_scores.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(row_data, packed.data(), packed.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(pages, host_pages.data(), host_pages.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(qlod_dev, qlod.data(), qlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(XpuConstant<int32_t>(ctx_, out, static_cast<int64_t>(kRows) * kTop, -1), 0);

  ASSERT_EQ(0, (XpuFastTopkTransformFused<float, int32_t>(
                   vendor_, scores, row_data, pages, out, kTop, kRows, kStride, kStride, qlod.data(), qlod_dev,
                   /*prefill_bs=*/1, /*block_size=*/1, /*row_starts=*/nullptr, workspace, workspace_bytes)));
  ASSERT_EQ(xpu_wait(stream_), 0);

  std::vector<int32_t> got(kRows * kTop);
  ASSERT_EQ(xpu_memcpy(got.data(), out, got.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  // Row r keeps [0, r]: the two best of those columns, then -1 once the row has
  // fewer usable lanes than topk.
  const std::vector<std::vector<int32_t>> expected{{0, -1}, {0, 1}, {0, 2}, {1, 3}};
  for (int row = 0; row < kRows; ++row) {
    // Ranked order is part of the contract: best column first, -1 padding last.
    // Comparing sorted rows would accept a kernel that pads ahead of a hit.
    const std::vector<int32_t> row_got(got.begin() + row * kTop, got.begin() + (row + 1) * kTop);
    EXPECT_EQ(row_got, expected[row]) << "row=" << row;
  }
}

TEST_F(KunlunVisibleIndicesFusedTest, ExpandReplaySwitchesVisibleAndRankedFromDeviceLengths) {
  xpukernel::ctx_guard guard(ctx_);
  auto* scores = guard.alloc<float>(kPacked);
  auto* lengths = guard.alloc<int32_t>(1);
  auto* tails = guard.alloc<int32_t>(1);
  auto* pages = guard.alloc<int32_t>(kPageStride);
  auto* lod = guard.alloc<int32_t>(2);
  auto* out = guard.alloc<int32_t>(kPacked);
  ASSERT_TRUE(scores && lengths && tails && pages && lod && out);
  std::vector<float> host_scores(kPacked, -std::numeric_limits<float>::infinity());
  for (int p = 0; p <= kTopk / kPool; ++p) host_scores[p] = static_cast<float>(p);
  std::vector<int32_t> host_pages(kPageStride);
  std::iota(host_pages.begin(), host_pages.end(), 0);
  const int32_t host_lod[] = {0, 1};
  const int32_t initial_pools = 512, initial_tail = 3;
  ASSERT_EQ(xpu_memcpy(scores, host_scores.data(), host_scores.size() * sizeof(float), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(pages, host_pages.data(), host_pages.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(lod, host_lod, sizeof(host_lod), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(lengths, &initial_pools, sizeof(initial_pools), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(tails, &initial_tail, sizeof(initial_tail), XPU_HOST_TO_DEVICE), 0);
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream_);
  struct GraphGuard {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~GraphGuard() {
      if (exec) cudaGraphExecDestroy(exec);
      if (graph) cudaGraphDestroy(graph);
    }
  } captured;
  ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
  const int launch_rc = XpuFastTopkTransformExpand(vendor_, scores, lengths, tails, pages, out, 1, 1,
                                                    kPacked, kPageStride, kPacked, host_lod, lod, 512, 4, 64);
  const cudaError_t end_rc = cudaStreamEndCapture(cuda_stream, &captured.graph);
  ASSERT_EQ(launch_rc, 0);
  ASSERT_EQ(end_rc, cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), cudaSuccess);
  for (int len : {2051, 2052, 2051}) {
    SCOPED_TRACE("seq_len=" + std::to_string(len));
    const int32_t pools = len / 4, tail = len % 4;
    ASSERT_EQ(xpu_memcpy(lengths, &pools, sizeof(pools), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(tails, &tail, sizeof(tail), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(cudaGraphLaunch(captured.exec, cuda_stream), cudaSuccess);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<int32_t> got(kPacked), expected;
    ASSERT_EQ(xpu_memcpy(got.data(), out, got.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
    if (len == 2051) {
      expected.resize(kPacked);
      std::iota(expected.begin(), expected.end(), 0);
    } else {
      expected.assign(kPacked, -1);
      // Strictly increasing scores select pools 1..512, excluding pool 0.
      std::iota(expected.begin(), expected.begin() + kTopk, 4);
    }
    // Ascending pool order, then -1 padding: compare in order so a kernel that
    // emits padding before a visible pool is rejected.
    EXPECT_EQ(got, expected);
  }
}

TEST_F(KunlunVisibleIndicesFusedTest, DISABLED_CompareCustomPrimitiveAndXsglangFusedRoutes) {
  constexpr int stride = 2112, iterations = 16, rounds = 5;
  const std::vector<std::pair<int, int>> cases = {
      {1, 1}, {1, 32}, {1, 512}, {1, 1024}, {1, 2048}, {2, 2}, {2, 32}, {3, 3}, {4, 4}, {6, 6},
      {6, 32}, {64, 2048}, {124, 2048}, {512, 2048}, {1024, 2048}, {2048, 2048}};
  for (const auto& shape : cases) {
    const int rows = shape.first, maximum = shape.second;
    SCOPED_TRACE("rows=" + std::to_string(rows) + " max_length=" + std::to_string(maximum));
    const auto lengths = Lengths(rows, maximum, 12);
    const size_t elements = static_cast<size_t>(rows) * stride;
    xpukernel::ctx_guard guard(ctx_);
    FusedScratch scratch(guard, rows);
    auto* dst = guard.alloc<int32_t>(elements + 2 * kGuard);
    ASSERT_NE(dst, nullptr);
    Prepare(scratch, lengths);
    ASSERT_FALSE(HasFatalFailure());
    std::vector<int32_t> initial(elements + 2 * kGuard, kCanary);
    ASSERT_EQ(xpu_memcpy(dst, initial.data(), initial.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    const size_t bytes = XpuKpoolVisibleIndicesWorkspaceSize(rows);
    auto* workspace = guard.alloc<uint8_t>(bytes);
    ASSERT_NE(workspace, nullptr);
    auto launch = [&](int path) {
      if (path == 0) return PrimitiveVisibleIndices(ctx_, scratch.row_data, dst + kGuard, rows, stride);
      if (path == 3) {
        return XpuKpoolVisibleIndices(vendor_, dst + kGuard, scratch.row_data, scratch.pages_device,
                                     rows, stride, workspace, bytes);
      }
      return DirectFusedVisibleIndices(vendor_, ctx_, scratch, dst + kGuard, rows, stride, path == 2);
    };
    for (int path = 0; path < 4; ++path) {
      for (int i = 0; i < 4; ++i) ASSERT_EQ(launch(path), 0);
      ASSERT_EQ(xpu_wait(stream_), 0);
      Check(dst, lengths, stride, scratch);
      ASSERT_FALSE(HasFatalFailure());
    }
    std::vector<double> timings[4];
    for (int round = 0; round < rounds; ++round) {
      for (int path : {0, 1, 2, 3, 3, 2, 1, 0}) {
        ASSERT_EQ(xpu_wait(stream_), 0);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) ASSERT_EQ(launch(path), 0);
        ASSERT_EQ(xpu_wait(stream_), 0);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        timings[path].push_back(us / iterations);
      }
    }
    double p50[4];
    for (int path = 0; path < 4; ++path) {
      std::sort(timings[path].begin(), timings[path].end());
      p50[path] = (timings[path][4] + timings[path][5]) / 2;
    }
    std::cout << "FUSED_VISIBLE_BENCH rows=" << rows << " max_length=" << maximum
              << " primitive_us=" << p50[0] << " prepared_token_fused_us=" << p50[1]
              << " prepared_expand_fused_us=" << p50[2] << " complete_expand_fused_us=" << p50[3] << std::endl;
  }
}

}  // namespace
}  // namespace ksana_llm
