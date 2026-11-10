/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "device/device_types.h"
#include "device/hygon/hygon_device.h"
#include "device/hygon/hygon_device_context_impl.h"
#include "test.h"

namespace ksana_llm {

namespace {

constexpr int kDev = DEVICE_TYPE_HYGON;

// GTEST_SKIP expands to `return ...`, so the gate must live inline in the
// TEST body — wrapping it in a helper would only return from the helper.
#define SKIP_IF_NO_DCU()                                       \
  do {                                                         \
    int _dcu_count = 0;                                        \
    GetDeviceCountT<kDev>(&_dcu_count);                        \
    if (_dcu_count <= 0) {                                     \
      GTEST_SKIP() << "no HYGON DCU device visible, skipping"; \
    }                                                          \
    SetDeviceT<kDev>(0);                                       \
  } while (0)

}  // namespace

TEST(HygonDeviceTest, CpDcpInitializationRejectsBeforeAnyDeviceOrCollectiveAccess) {
  // A null base context is deliberate: unsupported topology must fail before
  // dereferencing it, setting initialization state, or calling an RCCL API.
  HygonDeviceContextExtension<kDev> extension(nullptr);
  const ncclUniqueId uid{};
  for (const auto& sizes : std::vector<std::pair<int, int>>{{2, 1}, {1, 2}, {2, 2}}) {
    SCOPED_TRACE(::testing::Message() << "cp=" << sizes.first << ", dcp=" << sizes.second);
    try {
      extension.InitNcclParam(uid, 1, sizes.first, sizes.second);
      FAIL() << "Missing CP/DCP initialization must fail before RCCL submission";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string(error.what()).find("CP/DCP communicator initialization is not implemented"),
                std::string::npos);
    }
    EXPECT_FALSE(extension.nccl_init_started_.load());
    EXPECT_FALSE(extension.init_done_.load());
  }
}

// ---------------------------------------------------------------------------
// Case 1 — H2D / D2H roundtrip via both sync and async Memcpy, plus Memset.
// Verifies that bytes survive a full host->device->host trip on a stream.
// ---------------------------------------------------------------------------
TEST(HygonDeviceTest, MemcpyH2DD2HRoundtripPreservesData) {
  SKIP_IF_NO_DCU();

  constexpr size_t kN = 4096;
  std::vector<int32_t> h_src(kN);
  std::iota(h_src.begin(), h_src.end(), 1);  // 1..kN, non-zero pattern.
  std::vector<int32_t> h_dst(kN, 0);

  void* d_buf = nullptr;
  MallocT<kDev>(&d_buf, kN * sizeof(int32_t));

  // Sync path.
  MemcpyT<kDev>(d_buf, h_src.data(), kN * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
  MemcpyT<kDev>(h_dst.data(), d_buf, kN * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(h_src, h_dst);

  // Async path on a fresh stream — sync the stream and re-check.
  std::fill(h_dst.begin(), h_dst.end(), 0);
  StreamT<kDev> stream;
  MemcpyAsyncT<kDev>(d_buf, h_src.data(), kN * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsyncT<kDev>(h_dst.data(), d_buf, kN * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST, stream);
  StreamSynchronizeT<kDev>(stream);
  EXPECT_EQ(h_src, h_dst);

  // MemsetT should zero the buffer; verify via D2H.
  MemsetT<kDev>(d_buf, 0, kN * sizeof(int32_t));
  MemcpyT<kDev>(h_dst.data(), d_buf, kN * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  for (size_t i = 0; i < kN; ++i) {
    ASSERT_EQ(h_dst[i], 0) << "MemsetT failed at index " << i;
  }

  FreeT<kDev>(d_buf);
  stream.Destroy();
}

// ---------------------------------------------------------------------------
// Case 2 — Event + StreamWaitEvent cross-stream dependency.
// Producer stream writes a pattern via MemsetAsync, records an event. Consumer
// stream waits on the event before issuing the D2H copy. After consumer sync,
// the host buffer must reflect the producer's write. EventElapsedTime is also
// exercised to confirm the timing path is wired.
// ---------------------------------------------------------------------------
TEST(HygonDeviceTest, EventStreamWaitOrdersCrossStreamOps) {
  SKIP_IF_NO_DCU();

  constexpr size_t kBytes = 64 * 1024;
  void* d_buf = nullptr;
  MallocT<kDev>(&d_buf, kBytes);

  StreamT<kDev> producer;
  StreamT<kDev> consumer;

  EventT<kDev> ready;
  EventT<kDev> start_ev;
  EventT<kDev> end_ev;
  EventCreateT<kDev>(&ready);
  EventCreateWithFlagsT<kDev>(&start_ev, hipEventDefault);
  EventCreateWithFlagsT<kDev>(&end_ev, hipEventDefault);

  // Producer: write 0xA5 byte pattern, then mark "ready".
  EventRecordT<kDev>(start_ev, producer);
  MemsetAsyncT<kDev>(d_buf, 0xA5, kBytes, producer);
  EventRecordT<kDev>(ready, producer);
  EventRecordT<kDev>(end_ev, producer);

  // Consumer waits for producer's ready event before reading.
  StreamWaitEventT<kDev>(consumer, ready);

  std::vector<uint8_t> h_dst(kBytes, 0);
  MemcpyAsyncT<kDev>(h_dst.data(), d_buf, kBytes, MEMCPY_DEVICE_TO_HOST, consumer);
  StreamSynchronizeT<kDev>(consumer);

  for (size_t i = 0; i < kBytes; ++i) {
    ASSERT_EQ(h_dst[i], 0xA5) << "cross-stream ordering broken at byte " << i;
  }

  // EventQuery must report completion after sync.
  EventSynchronizeT<kDev>(end_ev);
  EXPECT_TRUE(EventQueryT<kDev>(end_ev));

  // EventElapsedTime should yield a non-negative duration.
  float ms = -1.0f;
  EventElapsedTimeT<kDev>(&ms, start_ev, end_ev);
  EXPECT_GE(ms, 0.0f);

  EventDestroyT<kDev>(ready);
  EventDestroyT<kDev>(start_ev);
  EventDestroyT<kDev>(end_ev);
  FreeT<kDev>(d_buf);
  producer.Destroy();
  consumer.Destroy();
}

// ---------------------------------------------------------------------------
// Case 3 — MallocAsync / FreeAsync lifecycle.
// Hot-loops alloc+free on a single stream; if either leaked or aborted on a
// stale handle, free memory would either drop or HIP would surface an error.
// We bracket with MemGetInfo to assert the free-memory delta stays bounded.
// ---------------------------------------------------------------------------
TEST(HygonDeviceTest, MallocAsyncFreeAsyncLifecycle) {
  SKIP_IF_NO_DCU();

  StreamT<kDev> stream;
  size_t free_before = 0;
  size_t total = 0;
  DeviceSynchronizeT<kDev>();
  MemGetInfoT<kDev>(&free_before, &total);
  ASSERT_GT(total, 0u);

  constexpr size_t kBytes = 1u << 20;  // 1 MiB.
  constexpr int kIters = 64;
  for (int i = 0; i < kIters; ++i) {
    void* p = nullptr;
    MallocAsyncT<kDev>(&p, kBytes, stream);
    ASSERT_NE(p, nullptr);
    MemsetAsyncT<kDev>(p, 0, kBytes, stream);
    FreeAsyncT<kDev>(p, stream);
  }
  StreamSynchronizeT<kDev>(stream);

  size_t free_after = 0;
  DeviceSynchronizeT<kDev>();
  MemGetInfoT<kDev>(&free_after, &total);

  // Pool caching may hold onto some bytes, but the working-set delta should
  // stay well under what a leaked iteration count would consume.
  const size_t kBudget = static_cast<size_t>(kIters) * kBytes;
  if (free_before > free_after) {
    EXPECT_LT(free_before - free_after, kBudget)
        << "MallocAsync/FreeAsync appears to leak; before=" << free_before << " after=" << free_after;
  }

  stream.Destroy();
}

// ---------------------------------------------------------------------------
// Case 4 — Memcpy2D pitch boundary.
// Source rows are tightly packed (spitch == width). Destination rows have
// pitch > width to exercise the row-skip path on the device side. After D2H
// 2D copy back, the per-row payload must match and the inter-row padding
// must be left undisturbed (we pre-fill it with a sentinel byte).
// ---------------------------------------------------------------------------
TEST(HygonDeviceTest, Memcpy2DRespectsPitch) {
  SKIP_IF_NO_DCU();

  constexpr size_t kWidth = 128;   // bytes per row of payload.
  constexpr size_t kHeight = 16;   // number of rows.
  constexpr size_t kDpitch = 256;  // device row stride (padded).

  std::vector<uint8_t> h_src(kWidth * kHeight);
  for (size_t i = 0; i < h_src.size(); ++i) {
    h_src[i] = static_cast<uint8_t>(i & 0xFF);
  }

  // Device staging buffer is pitched.
  void* d_buf = nullptr;
  MallocT<kDev>(&d_buf, kDpitch * kHeight);
  MemsetT<kDev>(d_buf, 0x5A, kDpitch * kHeight);  // sentinel for padding.

  Memcpy2DT<kDev>(d_buf, kDpitch, h_src.data(), kWidth, kWidth, kHeight, MEMCPY_HOST_TO_DEVICE);

  // Read back the entire pitched buffer; payload rows match, padding stays.
  std::vector<uint8_t> h_full(kDpitch * kHeight, 0);
  MemcpyT<kDev>(h_full.data(), d_buf, kDpitch * kHeight, MEMCPY_DEVICE_TO_HOST);

  for (size_t row = 0; row < kHeight; ++row) {
    const uint8_t* row_ptr = h_full.data() + row * kDpitch;
    ASSERT_EQ(0, std::memcmp(row_ptr, h_src.data() + row * kWidth, kWidth)) << "payload mismatch at row " << row;
    for (size_t pad = kWidth; pad < kDpitch; ++pad) {
      ASSERT_EQ(row_ptr[pad], 0x5A) << "padding clobbered at row " << row << " offset " << pad;
    }
  }

  // Also verify the async 2D path on a stream.
  std::vector<uint8_t> h_back(kWidth * kHeight, 0);
  StreamT<kDev> stream;
  Memcpy2DAsyncT<kDev>(h_back.data(), kWidth, d_buf, kDpitch, kWidth, kHeight, MEMCPY_DEVICE_TO_HOST, stream);
  StreamSynchronizeT<kDev>(stream);
  EXPECT_EQ(h_back, h_src);

  FreeT<kDev>(d_buf);
  stream.Destroy();
}

// ---------------------------------------------------------------------------
// Case 5 — HostAllocMapped: writes via the host pointer must be visible on
// the device pointer (and vice versa) without an explicit Memcpy.
// ---------------------------------------------------------------------------
TEST(HygonDeviceTest, HostAllocMappedSharesBuffer) {
  SKIP_IF_NO_DCU();

  constexpr size_t kN = 1024;
  void* h_ptr = nullptr;
  void* d_ptr = nullptr;
  HostAllocMappedT<kDev>(&h_ptr, &d_ptr, kN * sizeof(uint32_t));
  ASSERT_NE(h_ptr, nullptr);
  ASSERT_NE(d_ptr, nullptr);

  auto* h_view = static_cast<uint32_t*>(h_ptr);
  for (size_t i = 0; i < kN; ++i) {
    h_view[i] = static_cast<uint32_t>(i * 7u + 3u);
  }

  // Round-trip through the device pointer back into a separate host buffer.
  std::vector<uint32_t> h_dst(kN, 0);
  StreamT<kDev> stream;
  MemcpyAsyncT<kDev>(h_dst.data(), d_ptr, kN * sizeof(uint32_t), MEMCPY_DEVICE_TO_HOST, stream);
  StreamSynchronizeT<kDev>(stream);

  for (size_t i = 0; i < kN; ++i) {
    ASSERT_EQ(h_dst[i], static_cast<uint32_t>(i * 7u + 3u)) << "mapped host write not visible to device at " << i;
  }

  FreeHostMappedT<kDev>(h_ptr, d_ptr);
  stream.Destroy();
}

}  // namespace ksana_llm
