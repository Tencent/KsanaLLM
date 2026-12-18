/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Unit test for the pd_v2 KV-migration byte-equality probe
// (pd_v2/public/pd_v2_device_checksum.h).
//
// The probe is the only tool that answers "did Prefill's RDMA WRITE land the
// exact bytes Decode later reads?" — a wrong digest on either side turns a real
// KV-corruption bug into a false all-clear (or the reverse), so the digest
// itself has to be pinned: same bytes ⇒ same value, different bytes ⇒ different
// value, and a failed copy ⇒ the sentinel rather than a plausible-looking hash.
//
// The digest is standard FNV-1a/64 over the host copy of the device buffer. The
// host reference below is itself pinned to the published FNV-1a/64 test vectors,
// and the device path is checked directly against one of them, so a wrong
// constant copied into both the header and this file cannot go unnoticed.

#include <gtest/gtest.h>

#include <cstdlib>
#include <vector>

#include "pd_v2/public/pd_v2_device_checksum.h"

namespace ksana_llm {
namespace pd_v2 {

namespace {

// Published FNV-1a/64 test vectors (http://www.isthe.com/chongo/tech/comp/fnv/).
constexpr uint64_t kFnv1a64Empty = 0xcbf29ce484222325ULL;
constexpr uint64_t kFnv1a64A = 0xaf63dc4c8601ec8cULL;
constexpr uint64_t kFnv1a64Foobar = 0x85944171f73967e8ULL;

std::vector<uint8_t> Bytes(const char* s) {
  std::vector<uint8_t> out;
  for (; *s != '\0'; ++s) {
    out.push_back(static_cast<uint8_t>(*s));
  }
  return out;
}

// Host-side FNV-1a/64 used to derive expected digests for large patterns. Only
// trusted because HostReferenceMatchesPublishedVectors pins it to the vectors.
uint64_t HostFnv1a(const std::vector<uint8_t>& bytes) {
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (uint8_t b : bytes) {
    hash ^= static_cast<uint64_t>(b);
    hash *= 0x100000001b3ULL;
  }
  return hash;
}

std::vector<uint8_t> Pattern(size_t len, uint8_t seed) {
  std::vector<uint8_t> out(len);
  for (size_t i = 0; i < len; ++i) {
    out[i] = static_cast<uint8_t>((i * 31u + seed) & 0xFF);
  }
  return out;
}

}  // namespace

class PdV2DeviceChecksumTest : public ::testing::Test {
 protected:
  // PdKvChecksumEnabled() caches the env read in a function-local static, so the
  // var has to be set before the FIRST call anywhere in this process. This suite
  // is the only caller in this binary, and SetUpTestSuite runs before its first
  // test body.
  static void SetUpTestSuite() { setenv("KLLM_PD_KVCHK", "1", /*overwrite=*/1); }
};

// KLLM_PD_KVCHK=1 is the operator's opt-in; without it neither call site runs
// the probe at all (each digest is a synchronous D2H copy on the serving path).
TEST_F(PdV2DeviceChecksumTest, ChecksumEnabledByEnvVar) { EXPECT_TRUE(PdKvChecksumEnabled()); }

// Digests must be cross-checkable against any standard FNV-1a/64 tool, so the
// host reference has to reproduce the published vectors exactly.
TEST_F(PdV2DeviceChecksumTest, HostReferenceMatchesPublishedVectors) {
  EXPECT_EQ(HostFnv1a({}), kFnv1a64Empty);
  EXPECT_EQ(HostFnv1a(Bytes("a")), kFnv1a64A);
  EXPECT_EQ(HostFnv1a(Bytes("foobar")), kFnv1a64Foobar);
}

// "Nothing to compare" must read as 0 on every backend — a null/empty buffer is
// the normal shape for a pool this stage does not host, not an error.
TEST_F(PdV2DeviceChecksumTest, NullOrEmptyBufferIsZero) {
  EXPECT_EQ(DeviceChecksumFNV(nullptr, 4096), 0u);
  int dummy = 0;
  EXPECT_EQ(DeviceChecksumFNV(&dummy, 0), 0u);
  EXPECT_EQ(DeviceChecksumFNV(nullptr, 0), 0u);
}

// DeviceScanNonZero answers a different question than the digest: not "what are
// these bytes" but "was this allocation ever written at all". A null/empty
// buffer must read as "could not scan" (false), never as "zero non-zero bytes"
// -- the latter is the exact symptom of the C2 double-registration bug the probe
// was written for, so a false positive would hide it.
TEST_F(PdV2DeviceChecksumTest, ScanNullOrEmptyIsFalse) {
  size_t nz = 123, first = 456;
  EXPECT_FALSE(DeviceScanNonZero(nullptr, 4096, &nz, &first));
  int dummy = 0;
  EXPECT_FALSE(DeviceScanNonZero(&dummy, 0, &nz, &first));
  EXPECT_FALSE(DeviceScanNonZero(nullptr, 0, &nz, &first));
}

#ifdef ENABLE_CUDA
// cuda_runtime.h already pulled in by the header under this same guard.

namespace {

// RAII device buffer preloaded with `bytes`. Returns nullptr-equivalent (ptr ==
// nullptr) when CUDA is unavailable so the tests can skip instead of failing.
class DeviceBuffer {
 public:
  explicit DeviceBuffer(const std::vector<uint8_t>& bytes) {
    if (cudaMalloc(&ptr_, bytes.size()) != cudaSuccess) {
      ptr_ = nullptr;
      return;
    }
    if (cudaMemcpy(ptr_, bytes.data(), bytes.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
      cudaFree(ptr_);
      ptr_ = nullptr;
    }
  }
  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void* ptr() const { return ptr_; }

 private:
  void* ptr_ = nullptr;
};

bool HasCuda() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count >= 1;
}

}  // namespace

// The device digest itself must equal the published FNV-1a/64 vectors, not just
// agree with a host reimplementation that could share the same mistake.
TEST_F(PdV2DeviceChecksumTest, DeviceDigestMatchesPublishedVectors) {
  if (!HasCuda()) {
    GTEST_SKIP() << "no CUDA device visible";
  }
  const std::vector<uint8_t> a = Bytes("a");
  DeviceBuffer buf_a(a);
  ASSERT_NE(buf_a.ptr(), nullptr);
  EXPECT_EQ(DeviceChecksumFNV(buf_a.ptr(), a.size()), kFnv1a64A);

  const std::vector<uint8_t> foobar = Bytes("foobar");
  DeviceBuffer buf_foobar(foobar);
  ASSERT_NE(buf_foobar.ptr(), nullptr);
  EXPECT_EQ(DeviceChecksumFNV(buf_foobar.ptr(), foobar.size()), kFnv1a64Foobar);
}

// The write side (Prefill) and read side (Decode) run this same function over
// their own copy of the buffer, so the digest must be a pure function of the
// bytes — matching an independent host-side FNV-1a over the same input.
TEST_F(PdV2DeviceChecksumTest, MatchesHostFnvOverDeviceBytes) {
  if (!HasCuda()) {
    GTEST_SKIP() << "no CUDA device visible";
  }
  const std::vector<uint8_t> bytes = Pattern(4096, /*seed=*/7);
  DeviceBuffer buf(bytes);
  ASSERT_NE(buf.ptr(), nullptr);
  EXPECT_EQ(DeviceChecksumFNV(buf.ptr(), bytes.size()), HostFnv1a(bytes));
}

// Same buffer digested twice must agree (the thread_local staging buffer is
// reused across calls — a stale-length bug would show up here), and a buffer
// differing in ONE byte must not collide, or a partial RDMA write would pass
// the equality check.
TEST_F(PdV2DeviceChecksumTest, DifferentBytesProduceDifferentDigest) {
  if (!HasCuda()) {
    GTEST_SKIP() << "no CUDA device visible";
  }
  std::vector<uint8_t> bytes = Pattern(1024, /*seed=*/3);
  DeviceBuffer a(bytes);
  ASSERT_NE(a.ptr(), nullptr);
  const uint64_t first = DeviceChecksumFNV(a.ptr(), bytes.size());
  EXPECT_EQ(DeviceChecksumFNV(a.ptr(), bytes.size()), first) << "digest must be stable across calls";

  bytes[bytes.size() / 2] = static_cast<uint8_t>(bytes[bytes.size() / 2] ^ 0x01);
  DeviceBuffer b(bytes);
  ASSERT_NE(b.ptr(), nullptr);
  EXPECT_NE(DeviceChecksumFNV(b.ptr(), bytes.size()), first) << "a single flipped byte must change the digest";
}

// A shorter call followed by a longer one exercises the thread_local host buffer
// growth path; the longer digest must still cover exactly `len` bytes (not the
// grown capacity), so it has to match the host reference for that prefix.
TEST_F(PdV2DeviceChecksumTest, GrowingLengthDigestsExactlyLenBytes) {
  if (!HasCuda()) {
    GTEST_SKIP() << "no CUDA device visible";
  }
  const std::vector<uint8_t> bytes = Pattern(8192, /*seed=*/11);
  DeviceBuffer buf(bytes);
  ASSERT_NE(buf.ptr(), nullptr);

  const std::vector<uint8_t> prefix(bytes.begin(), bytes.begin() + 64);
  EXPECT_EQ(DeviceChecksumFNV(buf.ptr(), 64), HostFnv1a(prefix));
  // Now grow well past the first request.
  EXPECT_EQ(DeviceChecksumFNV(buf.ptr(), bytes.size()), HostFnv1a(bytes));
  // And shrink again: the buffer stays large but only 64 bytes may be folded.
  EXPECT_EQ(DeviceChecksumFNV(buf.ptr(), 64), HostFnv1a(prefix));
}

// A failed D2H copy must report the all-ones sentinel, never a digest that could
// be mistaken for real bytes. A host pointer is not a valid device source, so
// cudaMemcpyDeviceToHost rejects it.
TEST_F(PdV2DeviceChecksumTest, CopyFailureReturnsSentinel) {
  if (!HasCuda()) {
    GTEST_SKIP() << "no CUDA device visible";
  }
  const std::vector<uint8_t> host_bytes = Pattern(256, /*seed=*/5);
  const uint64_t digest = DeviceChecksumFNV(host_bytes.data(), host_bytes.size());
  if (digest != 0xFFFFFFFFFFFFFFFFULL) {
    // Some CUDA runtimes resolve a plain host pointer through UVA and copy it
    // successfully. That is a valid outcome; what must never happen is a
    // silently truncated/garbage digest, so pin it to the host reference.
    EXPECT_EQ(digest, HostFnv1a(host_bytes));
  }
  // Clear the sticky error the rejected copy may have left on this thread so
  // later tests in this binary are not poisoned by it.
  cudaGetLastError();
}

// An allocation that was never written must report exactly zero non-zero bytes
// and a "first" offset past the end, so a caller can tell it apart from a scan
// that failed (which returns false).
TEST_F(PdV2DeviceChecksumTest, ScanAllZeroReportsNoNonZeroByte) {
  if (!HasCuda()) {
    GTEST_SKIP() << "no CUDA device visible";
  }
  const std::vector<uint8_t> zeros(4096, 0);
  DeviceBuffer buf(zeros);
  ASSERT_NE(buf.ptr(), nullptr);
  size_t nz = 123, first = 0;
  ASSERT_TRUE(DeviceScanNonZero(buf.ptr(), zeros.size(), &nz, &first));
  EXPECT_EQ(nz, 0u);
  EXPECT_EQ(first, zeros.size());
}

// A partially written allocation must report the exact byte count and the first
// non-zero offset: that offset divided by the slot stride is what identified the
// wrong ring in the C2 investigation, so an off-by-one here misplaces the slot.
TEST_F(PdV2DeviceChecksumTest, ScanCountsNonZeroBytesAndFirstOffset) {
  if (!HasCuda()) {
    GTEST_SKIP() << "no CUDA device visible";
  }
  std::vector<uint8_t> bytes(1024, 0);
  bytes[10] = 0x01;
  bytes[11] = 0xFF;
  bytes[900] = 0x7F;
  DeviceBuffer buf(bytes);
  ASSERT_NE(buf.ptr(), nullptr);
  size_t nz = 0, first = 0;
  ASSERT_TRUE(DeviceScanNonZero(buf.ptr(), bytes.size(), &nz, &first));
  EXPECT_EQ(nz, 3u);
  EXPECT_EQ(first, 10u);

  // A short scan must not look past its length.
  ASSERT_TRUE(DeviceScanNonZero(buf.ptr(), 10, &nz, &first));
  EXPECT_EQ(nz, 0u);
  EXPECT_EQ(first, 10u);

  // Optional outputs are optional.
  EXPECT_TRUE(DeviceScanNonZero(buf.ptr(), bytes.size(), nullptr, nullptr));
}

#else

// Non-CUDA backends cannot scan: the stub must report failure so a caller never
// mistakes it for a genuinely empty ring.
TEST_F(PdV2DeviceChecksumTest, NonCudaScanReportsFailure) {
  const std::vector<uint8_t> bytes = Pattern(64, /*seed=*/1);
  size_t nz = 7, first = 9;
  EXPECT_FALSE(DeviceScanNonZero(bytes.data(), bytes.size(), &nz, &first));
}

// Non-CUDA backends compile the probe out to a no-op returning 0; the call sites
// must still link and see "nothing to compare".
TEST_F(PdV2DeviceChecksumTest, NonCudaBackendIsNoOp) {
  const std::vector<uint8_t> bytes = Pattern(64, /*seed=*/1);
  EXPECT_EQ(DeviceChecksumFNV(bytes.data(), bytes.size()), 0u);
}

#endif  // ENABLE_CUDA

}  // namespace pd_v2
}  // namespace ksana_llm
