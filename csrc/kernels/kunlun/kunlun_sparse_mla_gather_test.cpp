/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <infer_ops.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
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
  for (const int64_t stride : {int64_t{33792}, int64_t{73984}, int64_t{32896}, int64_t{32769}}) {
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
