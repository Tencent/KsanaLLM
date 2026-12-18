/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_runtime.h>
#include <infer_ops.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"
#include "runtime/xpu_context.h"

namespace ksana_llm {
namespace {
namespace xpukernel = xpytorch::xpu::api;
constexpr int kCols = 512, kBlockTokens = 64, kGuard = 16;
constexpr uint16_t kCanary = 0x5a5a;

struct GatherLayout {
  int64_t block_stride;
  int64_t unit;
  int page_stride;
  std::vector<int32_t> lengths, lod, pages;
  std::vector<int64_t> offsets, chunks;
  std::vector<uint16_t> source, expected;

  GatherLayout(int64_t stride, const std::vector<int32_t>& lens) : block_stride(stride), lengths(lens) {
    unit = std::gcd(stride, static_cast<int64_t>(kCols));
    page_stride = (*std::max_element(lens.begin(), lens.end()) + kBlockTokens - 1) / kBlockTokens;
    pages.resize(lens.size() * page_stride);
    lod.push_back(0);
    const int physical_blocks = static_cast<int>(pages.size()) * 2 + 5;
    for (size_t i = 0; i < pages.size(); ++i) {
      // Unique, descending physical pages; alternating odd/even IDs exposes
      // the half-row gap in the real73984-element full-block stride.
      pages[i] = physical_blocks - 1 - static_cast<int>(i) * 2 - static_cast<int>(i % 2);
    }
    for (size_t seq = 0; seq < lengths.size(); ++seq) {
      for (int pos = 0; pos < lengths[seq]; ++pos) {
        const int block = pages[seq * page_stride + pos / kBlockTokens];
        const int64_t offset = static_cast<int64_t>(block) * stride + (pos % kBlockTokens) * kCols;
        offsets.push_back(offset);
        for (int col = 0; col < kCols; col += static_cast<int>(unit)) chunks.push_back((offset + col) / unit);
      }
      lod.push_back(lod.back() + lengths[seq]);
    }
    const int64_t source_elements = *std::max_element(offsets.begin(), offsets.end()) + kCols;
    source.resize(static_cast<size_t>(source_elements));
    for (size_t i = 0; i < source.size(); ++i) source[i] = static_cast<uint16_t>((i * 37 + i / 65536 + 5) & 0xffff);
    expected.reserve(offsets.size() * kCols);
    for (const int64_t offset : offsets) {
      expected.insert(expected.end(), source.begin() + offset, source.begin() + offset + kCols);
    }
  }
};

struct DeviceGather {
  uint16_t *source, *dst;
  int64_t *offsets, *chunks;
  int32_t *pages, *lod;
  DeviceGather(xpukernel::ctx_guard& guard, const GatherLayout& layout) {
    source = guard.alloc<uint16_t>(layout.source.size());
    dst = guard.alloc<uint16_t>(layout.expected.size() + 2 * kGuard);
    offsets = guard.alloc<int64_t>(layout.offsets.size());
    chunks = guard.alloc<int64_t>(layout.chunks.size());
    pages = guard.alloc<int32_t>(layout.pages.size());
    lod = guard.alloc<int32_t>(layout.lod.size());
  }
  bool Valid() const { return source && dst && offsets && chunks && pages && lod; }
};

class KunlunSparseMlaGatherTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_EQ(xpu_stream_create(&stream_), 0);
    vendor_ = xdnn::create_context();
    ASSERT_NE(vendor_, nullptr);
    vendor_->set_stream(stream_);
    ctx_ = xmlir_rt::getXpuKernelContext(false);
    ASSERT_NE(ctx_, nullptr);
    previous_stream_ = ctx_->xpu_stream;
    ctx_->set_stream(stream_, false);
  }
  static void TearDownTestSuite() {
    EXPECT_EQ(xpu_wait(stream_), 0);
    ctx_->set_stream(previous_stream_, false);
    // Match existing fixtures: retain raw xdnn context/stream until process exit.
  }
  void SetUp() override { ASSERT_EQ(xpu_wait(stream_), 0); }
  void TearDown() override { EXPECT_EQ(xpu_wait(stream_), 0); }

  void Upload(const GatherLayout& layout, DeviceGather& device) {
    ASSERT_TRUE(device.Valid());
    ASSERT_EQ(xpu_memcpy(device.source, layout.source.data(), layout.source.size() * sizeof(uint16_t),
                        XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(device.offsets, layout.offsets.data(), layout.offsets.size() * sizeof(int64_t),
                        XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(device.chunks, layout.chunks.data(), layout.chunks.size() * sizeof(int64_t),
                        XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(device.pages, layout.pages.data(), layout.pages.size() * sizeof(int32_t),
                        XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(device.lod, layout.lod.data(), layout.lod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  }
  void InitOutput(const GatherLayout& layout, DeviceGather& device) {
    std::vector<uint16_t> initial(layout.expected.size() + 2 * kGuard, kCanary);
    ASSERT_EQ(xpu_memcpy(device.dst, initial.data(), initial.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  }
  int Launch(int path, const GatherLayout& layout, DeviceGather& device) {
    auto* out = device.dst + kGuard;
    if (path == 0) {
      const std::vector<int64_t> shape = {static_cast<int64_t>(layout.source.size()) / layout.unit, layout.unit};
      return XpuIndexSelect<bfloat16, int64_t>(ctx_, device.source, device.chunks, out, shape,
                                              static_cast<int64_t>(layout.chunks.size()), 0);
    }
    return infer_ops::gather_cache_mla<::bfloat16, int32_t>(
        vendor_, reinterpret_cast<const ::bfloat16*>(device.source), reinterpret_cast<::bfloat16*>(out),
        device.pages, device.lod, nullptr, kBlockTokens, kCols, static_cast<int64_t>(layout.lengths.size()),
        layout.page_stride, layout.block_stride, kCols, kCols);
  }
  void Check(const GatherLayout& layout, const uint16_t* device) {
    std::vector<uint16_t> out(layout.expected.size() + 2 * kGuard);
    ASSERT_EQ(xpu_memcpy(out.data(), device, out.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    for (int i = 0; i < kGuard; ++i) {
      ASSERT_EQ(out[i], kCanary);
      ASSERT_EQ(out[out.size() - kGuard + i], kCanary);
    }
    for (size_t i = 0; i < layout.expected.size(); ++i) {
      ASSERT_EQ(out[kGuard + i], layout.expected[i]) << "row=" << i / kCols << " col=" << i % kCols;
    }
  }
  static XPUStream stream_, previous_stream_;
  static xdnn::Context* vendor_;
  static xpukernel::Context* ctx_;
};
XPUStream KunlunSparseMlaGatherTest::stream_ = nullptr;
XPUStream KunlunSparseMlaGatherTest::previous_stream_ = nullptr;
xdnn::Context* KunlunSparseMlaGatherTest::vendor_ = nullptr;
xpukernel::Context* KunlunSparseMlaGatherTest::ctx_ = nullptr;

TEST_F(KunlunSparseMlaGatherTest, FullBlockGapsAndNonContiguousPagesAreBitExact) {
  for (const int64_t stride :
       {int64_t{33792}, int64_t{73984}, int64_t{32896}, int64_t{32769}, int64_t{813824 / sizeof(uint16_t)}}) {
    for (const auto& lengths : {std::vector<int32_t>{65}, std::vector<int32_t>{129}, std::vector<int32_t>{65, 129}}) {
      SCOPED_TRACE("stride=" + std::to_string(stride) + " batch=" + std::to_string(lengths.size()));
      GatherLayout layout(stride, lengths);
      ASSERT_EQ(static_cast<int64_t>(layout.source.size()) % layout.unit, 0);
      for (const int64_t offset : layout.offsets) ASSERT_EQ(offset % layout.unit, 0);
      if (stride == 73984) {
        EXPECT_TRUE(std::any_of(layout.offsets.begin(), layout.offsets.end(),
                                [](int64_t x) { return x % kCols != 0; }));
      }
      xpukernel::ctx_guard guard(ctx_);
      DeviceGather device(guard, layout);
      Upload(layout, device);
      ASSERT_FALSE(HasFatalFailure());
      for (int path = 0; path < 2; ++path) {
        SCOPED_TRACE(path);
        InitOutput(layout, device);
        ASSERT_EQ(Launch(path, layout, device), 0);
        ASSERT_EQ(xpu_wait(stream_), 0);
        Check(layout, device.dst);
        ASSERT_FALSE(HasFatalFailure());
      }
    }
  }
}

TEST_F(KunlunSparseMlaGatherTest, DecodeUpdateAndSdkSnapshotsRemainOrdered) {
  constexpr int iterations = 8;
  GatherLayout layout(73984, {65, 129});
  xpukernel::ctx_guard guard(ctx_);
  DeviceGather device(guard, layout);
  Upload(layout, device);
  ASSERT_FALSE(HasFatalFailure());
  InitOutput(layout, device);
  const size_t elements = layout.expected.size() + 2 * kGuard;
  auto* snapshots = guard.alloc<uint16_t>(elements * iterations * 2);
  ASSERT_NE(snapshots, nullptr);
  std::vector<std::vector<uint16_t>> expected;
  for (int i = 0; i < iterations; ++i) {
    const ::bfloat16 value(static_cast<float>(i + 1));
    uint16_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    expected.push_back(layout.expected);
    const size_t last = (layout.offsets.size() - 1) * kCols;
    std::fill(expected.back().begin() + last, expected.back().end(), bits);
    ASSERT_EQ(infer_ops::constant<::bfloat16>(vendor_, reinterpret_cast<::bfloat16*>(device.source) +
                                                       layout.offsets.back(), kCols, value), 0);
    for (int path = 0; path < 2; ++path) {
      ASSERT_EQ(Launch(path, layout, device), 0);
      ASSERT_EQ(infer_ops::copy<::bfloat16>(vendor_, reinterpret_cast<const ::bfloat16*>(device.dst),
                    reinterpret_cast<::bfloat16*>(snapshots + (i * 2 + path) * elements), elements), 0);
    }
  }
  ASSERT_EQ(xpu_wait(stream_), 0);
  for (int i = 0; i < iterations; ++i) {
    layout.expected = expected[i];
    for (int path = 0; path < 2; ++path) {
      SCOPED_TRACE("iteration=" + std::to_string(i) + " path=" + std::to_string(path));
      Check(layout, snapshots + (i * 2 + path) * elements);
      ASSERT_FALSE(HasFatalFailure());
    }
  }
}

// Gather must consume the current device LoD on each replay, not the length
// from capture. Keep shape and destination fixed while crossing the 64-token
// page boundary; untouched destination rows must retain their canary.
TEST_F(KunlunSparseMlaGatherTest, GatherMlaReplayReadsUpdatedDeviceLod) {
  GatherLayout layout(73984, {65});
  xpukernel::ctx_guard guard(ctx_);
  DeviceGather device(guard, layout);
  Upload(layout, device);
  ASSERT_FALSE(HasFatalFailure());
  InitOutput(layout, device);
  ASSERT_FALSE(HasFatalFailure());
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream_);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
  const int launch_rc = Launch(1, layout, device);
  const cudaError_t end_rc = cudaStreamEndCapture(cuda_stream, &graph);
  ASSERT_EQ(launch_rc, 0);
  ASSERT_EQ(end_rc, cudaSuccess);
  ASSERT_NE(graph, nullptr);
  cudaGraphExec_t exec = nullptr;
  const cudaError_t instantiate_rc = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  ASSERT_EQ(instantiate_rc, cudaSuccess);
  ASSERT_NE(exec, nullptr);
  for (const int tokens : {63, 65}) {
    SCOPED_TRACE("kv_len=" + std::to_string(tokens));
    const int32_t lod[] = {0, tokens};
    ASSERT_EQ(xpu_memcpy(device.lod, lod, sizeof(lod), XPU_HOST_TO_DEVICE), 0);
    InitOutput(layout, device);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(cudaGraphLaunch(exec, cuda_stream), cudaSuccess);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> result(layout.expected.size() + 2 * kGuard);
    ASSERT_EQ(xpu_memcpy(result.data(), device.dst, result.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    for (size_t i = 0; i < result.size(); ++i) {
      const bool written = i >= kGuard && i < kGuard + static_cast<size_t>(tokens) * kCols;
      const uint16_t want = written ? layout.expected[i - kGuard] : kCanary;
      ASSERT_EQ(result[i], want) << "element=" << i;
    }
  }
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
}

TEST_F(KunlunSparseMlaGatherTest, HostStagingReplaySurvivesWorkspaceOverwrite) {
  xpukernel::ctx_guard guard(ctx_);
  auto* stage = guard.alloc<int32_t>(1);
  auto* result = guard.alloc<int32_t>(1);
  ASSERT_TRUE(stage && result);
  const int32_t one = 1, zero = 0;
  ASSERT_EQ(xpu_memcpy(stage, &one, sizeof(one), XPU_HOST_TO_DEVICE), 0);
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
  const int stage_rc = xpu_memcpy_async(stage, &one, sizeof(one), XPU_HOST_TO_DEVICE, stream_);
  const int copy_rc = XpuCopy<int32_t>(ctx_, stage, result, 1);
  const cudaError_t end_rc = cudaStreamEndCapture(stream, &captured.graph);
  ASSERT_EQ(stage_rc, 0);
  ASSERT_EQ(copy_rc, 0);
  ASSERT_EQ(end_rc, cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), cudaSuccess);
  // A prefill reuses the same workspace and writes has_initial=0.
  ASSERT_EQ(xpu_memcpy(stage, &zero, sizeof(zero), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(cudaGraphLaunch(captured.exec, stream), cudaSuccess);
  ASSERT_EQ(xpu_wait(stream_), 0);
  int32_t got = -1;
  ASSERT_EQ(xpu_memcpy(&got, result, sizeof(got), XPU_DEVICE_TO_HOST), 0);
  std::cout << "H2D_STAGING_REPLAY expected=1 got=" << got << std::endl;
  EXPECT_EQ(got, one) << "capture must replay the host-to-device initialization";
}

TEST_F(KunlunSparseMlaGatherTest, GlobalSparseIndicesUseZeroSlotForInvalidIds) {
  constexpr int queries = 4, width = 9, batch = 4;
  constexpr size_t elements = queries * width;
  xpukernel::ctx_guard guard(ctx_);
  auto* local = guard.alloc<int32_t>(elements);
  auto* mapped = guard.alloc<int32_t>(elements + 2 * kGuard);
  auto* qlod = guard.alloc<int32_t>(batch + 1);
  auto* kvlod = guard.alloc<int32_t>(batch + 1);
  ASSERT_TRUE(local && mapped && qlod && kvlod);
  // Request 1 has no queries; request 2 has queries but no KV. Request 3
  // must still include request 1's history in its concatenated-KV base.
  const int32_t qhost[] = {0, 1, 1, 3, 4}, khost[] = {0, 2, 5, 5, 9};
  const std::vector<int32_t> row = {
      0, 1, 2, 3, 4, -1, -7, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()};
  std::vector<int32_t> input;
  for (int i = 0; i < queries; ++i) input.insert(input.end(), row.begin(), row.end());
  const std::vector<int32_t> expected = {1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                         0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 0, 0, 0, 0, 0};
  std::vector<int32_t> got(elements + 2 * kGuard, -12345), unchanged(elements);
  ASSERT_EQ(xpu_memcpy(local, input.data(), elements * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(mapped, got.data(), got.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(qlod, qhost, sizeof(qhost), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(kvlod, khost, sizeof(khost), XPU_HOST_TO_DEVICE), 0);
  EXPECT_NE(XpuMlaGlobalIndices(stream_, local, local, qlod, kvlod, queries, width, batch), 0);
  ASSERT_EQ(XpuMlaGlobalIndices(stream_, local, mapped + kGuard, qlod, kvlod, queries, width, batch), 0);
  ASSERT_EQ(xpu_wait(stream_), 0);
  ASSERT_EQ(xpu_memcpy(got.data(), mapped, got.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  ASSERT_EQ(xpu_memcpy(unchanged.data(), local, elements * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
  EXPECT_EQ(std::vector<int32_t>(got.begin() + kGuard, got.begin() + kGuard + elements), expected);
  EXPECT_EQ(unchanged, input);
  for (int i = 0; i < kGuard; ++i) {
    EXPECT_EQ(got[i], -12345);
    EXPECT_EQ(got[kGuard + elements + i], -12345);
  }
}

TEST_F(KunlunSparseMlaGatherTest, GlobalSparseIndicesReplayUsesQuerySegmentsAndZeroSlot) {
  constexpr int queries = 3, width = 4, batch = 2;
  xpukernel::ctx_guard guard(ctx_);
  auto* local = guard.alloc<int32_t>(queries * width);
  auto* mapped = guard.alloc<int32_t>(queries * width);
  auto* qlod = guard.alloc<int32_t>(3);
  auto* kvlod = guard.alloc<int32_t>(3);
  ASSERT_TRUE(local && mapped && qlod && kvlod);
  const std::vector<int32_t> input = {0, 3, -1, -7, 0, 4, 2, -1, 0, 3, 4, -3};
  const int32_t qhost[] = {0, 2, 3}, khost[] = {0, 4, 8};
  ASSERT_EQ(xpu_memcpy(local, input.data(), input.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(qlod, qhost, sizeof(qhost), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(kvlod, khost, sizeof(khost), XPU_HOST_TO_DEVICE), 0);
  EXPECT_NE(XpuMlaGlobalIndices(stream_, local, local, qlod, kvlod, queries, width, batch), 0);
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
  const int launch_rc = XpuMlaGlobalIndices(stream_, local, mapped, qlod, kvlod, queries, width, batch);
  const cudaError_t end_rc = cudaStreamEndCapture(stream, &captured.graph);
  ASSERT_EQ(launch_rc, 0);
  ASSERT_EQ(end_rc, cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), cudaSuccess);
  for (int first_queries : {2, 1, 0, queries}) {
    for (int base : {4, 5, 0}) {
      SCOPED_TRACE("first_queries=" + std::to_string(first_queries) + " base=" + std::to_string(base));
      const int32_t updated_q[] = {0, first_queries, queries}, updated_kv[] = {0, base, base + 4};
      ASSERT_EQ(xpu_memcpy(qlod, updated_q, sizeof(updated_q), XPU_HOST_TO_DEVICE), 0);
      ASSERT_EQ(xpu_memcpy(kvlod, updated_kv, sizeof(updated_kv), XPU_HOST_TO_DEVICE), 0);
      ASSERT_EQ(cudaGraphLaunch(captured.exec, stream), cudaSuccess);
      ASSERT_EQ(xpu_wait(stream_), 0);
      std::vector<int32_t> got(queries * width), unchanged(queries * width), expected(queries * width);
      ASSERT_EQ(xpu_memcpy(got.data(), mapped, got.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
      ASSERT_EQ(xpu_memcpy(unchanged.data(), local, unchanged.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
      for (int row = 0; row < queries; ++row) {
        const int seq = row < first_queries ? 0 : 1;
        const int length = updated_kv[seq + 1] - updated_kv[seq];
        for (int col = 0; col < width; ++col) {
          const int i = row * width + col;
          expected[i] = input[i] >= 0 && input[i] < length ? updated_kv[seq] + input[i] + 1 : 0;
        }
      }
      EXPECT_EQ(got, expected);
      EXPECT_EQ(unchanged, input);
    }
  }
}

TEST_F(KunlunSparseMlaGatherTest, GlobalSparseIndicesTilesCoverUnevenRowsAndEmptySegments) {
  // Include widths around the DMA tile boundary and the production index width.
  // Equal qlod entries represent requests with no query rows in this step.
  for (int width : {1, 255, 256, 257, 2112}) {
    constexpr int queries = 1380, batch = 8;
    const int32_t qhost[] = {0, 0, 1, 230, 231, 690, 690, 1000, queries};
    const int32_t khost[] = {0, 4, 8, 300, 300, 900, 900, 1600, 2000};
    const size_t elements = static_cast<size_t>(queries) * width;
    xpukernel::ctx_guard guard(ctx_);
    auto* local = guard.alloc<int32_t>(elements);
    auto* mapped = guard.alloc<int32_t>(elements + 16);
    auto* qlod = guard.alloc<int32_t>(batch + 1);
    auto* kvlod = guard.alloc<int32_t>(batch + 1);
    ASSERT_TRUE(local && mapped && qlod && kvlod);
    std::vector<int32_t> input(elements), expected(elements), got(elements + 16, -12345);
    int seq = 0;
    for (int row = 0; row < queries; ++row) {
      while (seq + 1 < batch && row >= qhost[seq + 1]) ++seq;
      for (int col = 0; col < width; ++col) {
        const size_t i = static_cast<size_t>(row) * width + col;
        input[i] = col % 13 == 0  ? std::numeric_limits<int32_t>::max()
                   : col % 7 == 0 ? -7
                   : col % 5 == 0 ? -1
                                  : col % 97;
        const int length = khost[seq + 1] - khost[seq];
        expected[i] = input[i] >= 0 && input[i] < length ? input[i] + khost[seq] + 1 : 0;
      }
    }
    ASSERT_EQ(xpu_memcpy(local, input.data(), elements * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(mapped, got.data(), got.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(qlod, qhost, sizeof(qhost), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(kvlod, khost, sizeof(khost), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(XpuMlaGlobalIndices(stream_, local, mapped, qlod, kvlod, queries, width, batch), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    ASSERT_EQ(xpu_memcpy(got.data(), mapped, got.size() * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), got.begin())) << "width=" << width;
    for (size_t i = elements; i < got.size(); ++i) EXPECT_EQ(got[i], -12345);
    std::vector<int32_t> unchanged(elements);
    ASSERT_EQ(xpu_memcpy(unchanged.data(), local, elements * sizeof(int32_t), XPU_DEVICE_TO_HOST), 0);
    EXPECT_EQ(unchanged, input);
  }
}

TEST_F(KunlunSparseMlaGatherTest, QaSaveAfterDeviceProducerIsReplayed) {
  constexpr size_t n = 1536;
  xpukernel::ctx_guard guard(ctx_);
  auto* input = guard.alloc<bfloat16>(n);
  auto* source = guard.alloc<bfloat16>(n);
  auto* saved = guard.alloc<bfloat16>(n);
  auto* output = guard.alloc<bfloat16>(n);
  ASSERT_TRUE(input && source && saved && output);
  const std::vector<uint16_t> initial(n, 0x3f80);
  std::vector<uint16_t> initial_scratch = initial;
  for (auto* p : {input, source, saved}) {
    ASSERT_EQ(xpu_memcpy(p, initial.data(), n * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  }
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
  const int producer_rc = XpuMulScalar<bfloat16>(ctx_, input, source, 2.f, n);
  // Production saves through the kernel copy, not a DMA: keep the node the real
  // path installs so the test proves the ordering the service relies on.
  const int save_rc = XpuCopy<bfloat16>(ctx_, source, saved, n);
  const int consumer_rc = XpuCopy<bfloat16>(ctx_, saved, output, n);
  const cudaError_t end_rc = cudaStreamEndCapture(stream, &captured.graph);
  ASSERT_EQ(producer_rc, 0);
  ASSERT_EQ(save_rc, 0);
  ASSERT_EQ(consumer_rc, 0);
  ASSERT_EQ(end_rc, cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), cudaSuccess);
  // Replaying with different producer inputs proves the save node re-reads the
  // current value instead of replaying the data captured the first time.
  const std::pair<uint16_t, uint16_t> cases[] = {{0x3f80, 0x4000}, {0x4040, 0x40c0}, {0x3f00, 0x3f80}};
  for (const auto& [input_bits, want_bits] : cases) {
    SCOPED_TRACE("input_bits=" + std::to_string(input_bits));
    std::fill(initial_scratch.begin(), initial_scratch.end(), input_bits);
    ASSERT_EQ(xpu_memcpy(input, initial_scratch.data(), n * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(cudaGraphLaunch(captured.exec, stream), cudaSuccess);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> got(n), produced(n);
    ASSERT_EQ(xpu_memcpy(got.data(), output, n * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(produced.data(), source, n * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    std::cout << "QA_SAVE_REPLAY producer_bits=" << produced[0] << " consumer_bits=" << got[0] << std::endl;
    for (size_t i = 0; i < n; ++i) ASSERT_EQ(got[i], want_bits) << "element=" << i;
  }
}

// The physical GLM KV block does not hold an integral number of 512-wide latent
// rows. Check device-derived writes against the original host-addressed D2D,
// including an odd block id and the 64-token page transition.
TEST_F(KunlunSparseMlaGatherTest, SparseMlaDeviceStoreMatchesEagerD2DWithOddBlockStride) {
  constexpr int batch = 2, cols = 2, rank = 512, block_tokens = 64;
  constexpr int64_t stride = 813824 / sizeof(uint16_t), blocks = 4;
  static_assert(stride % rank != 0, "this must exercise a fractional latent row stride");
  const size_t cache_elems = static_cast<size_t>(blocks * stride);
  const std::vector<int32_t> table = {2, 0, 1, 3};
  std::vector<uint16_t> canaries(cache_elems, kCanary);
  xpukernel::ctx_guard guard(ctx_);
  auto* packed = guard.alloc<uint16_t>(static_cast<size_t>(batch) * rank);
  auto* dev_cache = guard.alloc<uint16_t>(cache_elems);
  auto* eager_cache = guard.alloc<uint16_t>(cache_elems);
  auto* dev_table = guard.alloc<int32_t>(table.size());
  auto* dev_lens = guard.alloc<int32_t>(batch);
  ASSERT_NE(packed, nullptr);
  ASSERT_NE(dev_cache, nullptr);
  ASSERT_NE(eager_cache, nullptr);
  ASSERT_NE(dev_table, nullptr);
  ASSERT_NE(dev_lens, nullptr);
  ASSERT_EQ(xpu_memcpy(dev_table, table.data(), table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
  for (auto* cache : {dev_cache, eager_cache}) {
    ASSERT_EQ(xpu_memcpy(cache, canaries.data(), canaries.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
  }
  for (int step = 0; step < 2; ++step) {
    SCOPED_TRACE("step=" + std::to_string(step));
    const std::vector<int32_t> lens = {64 + step, 1 + step};
    const std::vector<uint16_t> rows(static_cast<size_t>(batch) * rank,
                                      step == 0 ? uint16_t{0x3f80} : uint16_t{0x4000});
    ASSERT_EQ(xpu_memcpy(dev_lens, lens.data(), lens.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(packed, rows.data(), rows.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(XpuMlaStorePackedKv(vendor_, packed, dev_cache, dev_table, dev_lens, batch, blocks, cols,
                                  block_tokens, rank, stride), 0);
    for (int row = 0; row < batch; ++row) {
      const int pos = lens[row] - 1;
      const int blk = table[row * cols + pos / block_tokens];
      const int64_t off = static_cast<int64_t>(blk) * stride + (pos % block_tokens) * rank;
      ASSERT_EQ(xpu_memcpy_async(eager_cache + off, packed + row * rank, rank * sizeof(uint16_t),
                                 XPU_DEVICE_TO_DEVICE, stream_), 0);
    }
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> actual(cache_elems), expected(cache_elems);
    ASSERT_EQ(xpu_memcpy(actual.data(), dev_cache, cache_elems * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(expected.data(), eager_cache, cache_elems * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    for (size_t i = 0; i < cache_elems; ++i) ASSERT_EQ(actual[i], expected[i]) << "element=" << i;
  }
}

// A captured node must consume the *current* device length on every replay,
// instead of freezing the length or destination address seen during capture.
TEST_F(KunlunSparseMlaGatherTest, SparseMlaDeviceStoreReplayReadsUpdatedDeviceLengths) {
  constexpr int rank = 512, block_tokens = 64;
  constexpr int64_t stride = 813824 / sizeof(uint16_t), blocks = 4;
  const size_t elems = static_cast<size_t>(blocks * stride);
  xpukernel::ctx_guard guard(ctx_);
  auto* packed = guard.alloc<uint16_t>(rank);
  auto* cache = guard.alloc<uint16_t>(elems);
  auto* table = guard.alloc<int32_t>(2);
  auto* len = guard.alloc<int32_t>(1);
  ASSERT_NE(packed, nullptr);
  ASSERT_NE(cache, nullptr);
  ASSERT_NE(table, nullptr);
  ASSERT_NE(len, nullptr);
  const int32_t pages[] = {3, 1};
  const int32_t initial_len = 64;
  ASSERT_EQ(xpu_memcpy(table, pages, sizeof(pages), XPU_HOST_TO_DEVICE), 0);
  ASSERT_EQ(xpu_memcpy(len, &initial_len, sizeof(initial_len), XPU_HOST_TO_DEVICE), 0);
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream_);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
  const int launch_rc = XpuMlaStorePackedKv(vendor_, packed, cache, table, len, 1, blocks, 2,
                                             block_tokens, rank, stride);
  const cudaError_t end_rc = cudaStreamEndCapture(cuda_stream, &graph);
  ASSERT_EQ(launch_rc, 0);
  ASSERT_EQ(end_rc, cudaSuccess);
  ASSERT_NE(graph, nullptr);
  cudaGraphExec_t exec = nullptr;
  const cudaError_t instantiate_rc = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  ASSERT_EQ(instantiate_rc, cudaSuccess);
  ASSERT_NE(exec, nullptr);
  const std::vector<uint16_t> blank(elems, kCanary);
  for (int step = 0; step < 2; ++step) {
    SCOPED_TRACE("replay=" + std::to_string(step));
    const int32_t new_len = step == 0 ? 64 : 65;  // cross the token-page boundary
    const uint16_t value = step == 0 ? uint16_t{0x3f80} : uint16_t{0x4000};
    const std::vector<uint16_t> row(rank, value);
    std::vector<uint16_t> expected = blank;
    const int block = pages[(new_len - 1) / block_tokens];
    const int64_t off = static_cast<int64_t>(block) * stride + ((new_len - 1) % block_tokens) * rank;
    std::fill(expected.begin() + off, expected.begin() + off + rank, value);
    ASSERT_EQ(xpu_memcpy(len, &new_len, sizeof(new_len), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(packed, row.data(), row.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(cache, blank.data(), elems * sizeof(uint16_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(cudaGraphLaunch(exec, cuda_stream), cudaSuccess);
    ASSERT_EQ(xpu_wait(stream_), 0);
    std::vector<uint16_t> actual(elems);
    ASSERT_EQ(xpu_memcpy(actual.data(), cache, elems * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    for (size_t i = 0; i < elems; ++i) ASSERT_EQ(actual[i], expected[i]) << "element=" << i;
  }
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
}

// The current GLM decode path assembles a closed pool with F3 and scatters its
// last token with F6. Check the proposed F1 replacement on the *same* physical
// cache layout, including a second token page and state-slot != batch-row.
// This proves only tail/pool writes, not visible/ranked index selection.
TEST_F(KunlunSparseMlaGatherTest, KpoolF1MatchesAssembleAndScatterAcrossPoolAndPageBoundaries) {
  constexpr int batch = 2, max_req = 4, tail_size = 4, head_dim = 128;
  // The acceptance model's KV physical block is 813824 bytes. For 128-wide
  // bf16 kpool rows this is 3179 rows per physical block (not 64 or 256).
  constexpr int page_rows = 813824 / (128 * 2), slots_per_page = 16, table_cols = 5;
  constexpr int buf_rows = 42 * page_rows;
  const size_t tail_elems = static_cast<size_t>(max_req) * tail_size * head_dim;
  const size_t cache_elems = static_cast<size_t>(buf_rows) * head_dim;
  // Row 0 uses request state slot 3 and crosses the 64-token page; row 1
  // uses state slot 0, so the batch-row and state-slot indices differ.
  const std::vector<int64_t> req = {3, 0}, gate = {1, 1};
  std::vector<int64_t> pos = {67, 3};
  std::vector<int32_t> lens = {68, 4};
  std::vector<int32_t> table(static_cast<size_t>(max_req) * table_cols, 0);
  table[3 * table_cols] = 7;
  table[3 * table_cols + 4] = 41;
  table[0] = 2;
  const std::vector<int64_t> loc = {41 * page_rows, 2 * page_rows};
  const std::vector<int64_t> src = {0, 1};
  const std::vector<int32_t> from_tail = {3, 3}, base = {64, 0}, count = {1, 1};
  std::vector<int32_t> dst = {67, 3};
  std::vector<uint16_t> initial_tail(tail_elems, 0), initial_score(tail_elems, 0);
  for (int b = 0; b < batch; ++b) {
    const int req_slot = static_cast<int>(req[b]);
    for (int i = 0; i < 3; ++i) {
      for (int d = 0; d < head_dim; ++d) {
        const size_t off = (static_cast<size_t>(req_slot) * tail_size + i) * head_dim + d;
        initial_tail[off] = b == 0 ? uint16_t{0x3f80} : uint16_t{0x4000};  // 1.0 / 2.0 bf16
        initial_score[off] = 0x3f80;  // 1.0 bf16
      }
    }
  }
  const std::vector<uint16_t> chunk_k(static_cast<size_t>(batch) * head_dim, 0x4080);  // 4.0 bf16
  const std::vector<uint16_t> chunk_score(static_cast<size_t>(batch) * head_dim, 0x3f80);
  const std::vector<uint16_t> initial_cache(cache_elems, 0x3f80);  // unchanged rows are canaries
  const std::vector<float> ape(static_cast<size_t>(4) * head_dim, 0.f);

  xpukernel::ctx_guard guard(ctx_);
  auto alloc = [&](size_t bytes) -> void* { return guard.alloc<uint8_t>(bytes); };
  auto* d_chunk_k = static_cast<uint16_t*>(alloc(chunk_k.size() * sizeof(uint16_t)));
  auto* d_chunk_score = static_cast<uint16_t*>(alloc(chunk_score.size() * sizeof(uint16_t)));
  auto* d_ape = static_cast<float*>(alloc(ape.size() * sizeof(float)));
  auto* d_req = static_cast<int64_t*>(alloc(req.size() * sizeof(int64_t)));
  auto* d_pos = static_cast<int64_t*>(alloc(pos.size() * sizeof(int64_t)));
  auto* d_gate = static_cast<int64_t*>(alloc(gate.size() * sizeof(int64_t)));
  auto* d_lens = static_cast<int32_t*>(alloc(lens.size() * sizeof(int32_t)));
  auto* d_table = static_cast<int32_t*>(alloc(table.size() * sizeof(int32_t)));
  auto* d_loc = static_cast<int64_t*>(alloc(loc.size() * sizeof(int64_t)));
  auto* d_src = static_cast<int64_t*>(alloc(src.size() * sizeof(int64_t)));
  auto* d_from_tail = static_cast<int32_t*>(alloc(from_tail.size() * sizeof(int32_t)));
  auto* d_base = static_cast<int32_t*>(alloc(base.size() * sizeof(int32_t)));
  auto* d_dst = static_cast<int32_t*>(alloc(dst.size() * sizeof(int32_t)));
  auto* d_count = static_cast<int32_t*>(alloc(count.size() * sizeof(int32_t)));
  auto* f1_cache = static_cast<uint16_t*>(alloc(cache_elems * sizeof(uint16_t)));
  auto* f3_cache = static_cast<uint16_t*>(alloc(cache_elems * sizeof(uint16_t)));
  auto* f1_tail = static_cast<uint16_t*>(alloc(tail_elems * sizeof(uint16_t)));
  auto* f3_tail = static_cast<uint16_t*>(alloc(tail_elems * sizeof(uint16_t)));
  auto* f1_score = static_cast<uint16_t*>(alloc(tail_elems * sizeof(uint16_t)));
  auto* f3_score = static_cast<uint16_t*>(alloc(tail_elems * sizeof(uint16_t)));
  const auto put = [](void* device, const auto& host) {
    return xpu_memcpy(device, host.data(), host.size() * sizeof(host[0]), XPU_HOST_TO_DEVICE);
  };
  ASSERT_EQ(put(d_chunk_k, chunk_k), 0);
  ASSERT_EQ(put(d_chunk_score, chunk_score), 0);
  ASSERT_EQ(put(d_ape, ape), 0);
  ASSERT_EQ(put(d_req, req), 0);
  ASSERT_EQ(put(d_gate, gate), 0);
  ASSERT_EQ(put(d_table, table), 0);
  ASSERT_EQ(put(d_loc, loc), 0);
  ASSERT_EQ(put(d_src, src), 0);
  ASSERT_EQ(put(d_from_tail, from_tail), 0);
  ASSERT_EQ(put(d_base, base), 0);
  ASSERT_EQ(put(d_count, count), 0);
  auto compare = [&](const char* what, const uint16_t* a, const uint16_t* b, size_t n) {
    std::vector<uint16_t> got(n), expected(n);
    ASSERT_EQ(xpu_memcpy(got.data(), a, n * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    ASSERT_EQ(xpu_memcpy(expected.data(), b, n * sizeof(uint16_t), XPU_DEVICE_TO_HOST), 0);
    for (size_t i = 0; i < n; ++i) ASSERT_EQ(got[i], expected[i]) << what << " element=" << i;
  };
  for (int pool_mod = 0; pool_mod < 4; ++pool_mod) {
    SCOPED_TRACE("pool_mod=" + std::to_string(pool_mod));
    pos = {64 + pool_mod, pool_mod};
    lens = {65 + pool_mod, 1 + pool_mod};
    dst = {64 + pool_mod, pool_mod};
    ASSERT_EQ(put(d_pos, pos), 0);
    ASSERT_EQ(put(d_lens, lens), 0);
    ASSERT_EQ(put(d_dst, dst), 0);
    for (auto* cache : {f1_cache, f3_cache}) ASSERT_EQ(put(cache, initial_cache), 0);
    for (auto* tail : {f1_tail, f3_tail}) ASSERT_EQ(put(tail, initial_tail), 0);
    for (auto* score : {f1_score, f3_score}) ASSERT_EQ(put(score, initial_score), 0);
    ASSERT_EQ(xpu_wait(stream_), 0);

    ASSERT_EQ((infer_ops::kpool_decode_update_write<::bfloat16, ::bfloat16>(
                  vendor_, reinterpret_cast<::bfloat16*>(f1_cache), reinterpret_cast<::bfloat16*>(f1_tail),
                  reinterpret_cast<::bfloat16*>(f1_score), reinterpret_cast<const ::bfloat16*>(d_chunk_k),
                  reinterpret_cast<const ::bfloat16*>(d_chunk_score), d_ape, d_table, d_req, d_pos, d_lens, d_gate,
                  batch, max_req, tail_size, table_cols, table_cols, page_rows, slots_per_page, buf_rows,
                  /*buf_bytes_per_page=*/0, /*pool_size=*/4, head_dim)),
              0);
    if (pool_mod == 3) {
      ASSERT_EQ((XpuKpoolAssembleCompressWrite<bfloat16>(
                    vendor_, reinterpret_cast<bfloat16*>(f3_cache), reinterpret_cast<const bfloat16*>(d_chunk_k),
                    reinterpret_cast<const bfloat16*>(d_chunk_score), reinterpret_cast<const bfloat16*>(f3_tail),
                    reinterpret_cast<const bfloat16*>(f3_score), d_ape, d_req, d_from_tail, d_src, d_base, d_loc,
                    batch, max_req, tail_size, batch, buf_rows)),
                0);
    }
    ASSERT_EQ((XpuKpoolScatterTailUpdates<bfloat16>(
                  vendor_, reinterpret_cast<const bfloat16*>(d_chunk_k),
                  reinterpret_cast<const bfloat16*>(d_chunk_score), reinterpret_cast<bfloat16*>(f3_tail),
                  reinterpret_cast<bfloat16*>(f3_score), d_req, d_dst, d_src, d_count, batch, max_req, tail_size,
                  batch)),
              0);
    ASSERT_EQ(xpu_wait(stream_), 0);
    compare("pool cache", f1_cache, f3_cache, cache_elems);
    compare("tail key", f1_tail, f3_tail, tail_elems);
    compare("tail score", f1_score, f3_score, tail_elems);
  }
}

// Metadata construction/H2D are outside these operator timings, matching the
// existing per-step cached plan. Service integration must measure them too.
TEST_F(KunlunSparseMlaGatherTest, DISABLED_CompareIndexSelectAndGatherMla) {
  constexpr int iterations = 16, rounds = 5;
  for (const int rows : {1, 32, 64, 65, 129, 512, 1024, 2048}) {
    GatherLayout layout(73984, {rows});
    xpukernel::ctx_guard guard(ctx_);
    DeviceGather device(guard, layout);
    Upload(layout, device);
    ASSERT_FALSE(HasFatalFailure());
    InitOutput(layout, device);
    for (int path = 0; path < 2; ++path) {
      for (int i = 0; i < 4; ++i) ASSERT_EQ(Launch(path, layout, device), 0);
      ASSERT_EQ(xpu_wait(stream_), 0);
      Check(layout, device.dst);
      ASSERT_FALSE(HasFatalFailure());
    }
    std::vector<double> timings[2];
    for (int round = 0; round < rounds; ++round) {
      for (int path : {0, 1, 1, 0}) {
        ASSERT_EQ(xpu_wait(stream_), 0);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) ASSERT_EQ(Launch(path, layout, device), 0);
        ASSERT_EQ(xpu_wait(stream_), 0);
        timings[path].push_back(std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - start).count() / iterations);
      }
    }
    double p50[2];
    for (int path = 0; path < 2; ++path) {
      std::sort(timings[path].begin(), timings[path].end());
      p50[path] = (timings[path][4] + timings[path][5]) / 2;
    }
    std::cout << "MLA_GATHER_BENCH rows=" << rows << " block_stride=" << layout.block_stride
              << " unit=" << layout.unit << " index_select_us=" << p50[0]
              << " gather_mla_us=" << p50[1] << std::endl;
  }
}

}  // namespace
}  // namespace ksana_llm
