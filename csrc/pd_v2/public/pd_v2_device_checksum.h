/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef ENABLE_CUDA
#  include <cuda_runtime.h>

#  include <vector>
#endif

namespace ksana_llm {
namespace pd_v2 {

// pd_v2 KV-migration byte-equality probe. Copies `len` bytes from a DEVICE
// pointer to host and folds them with FNV-1a into a 64-bit digest. Used to
// verify that what a Prefill node RDMA-wrote into a decode pool slot/block
// (source buffer, write side) byte-matches what the decode executor later
// reads back (target buffer, read side): equal digests for the same (req,
// pool) ⇒ the migration transferred the exact bytes.
//
// DEBUG/verification ONLY — the D2H copy is synchronous and blocks the calling
// thread. Both call sites gate it behind the env var KLLM_PD_KVCHK=1 (see
// PdKvChecksumEnabled) so it never runs on a normal serving path.
//
// CUDA-only body: one read side lives in csrc/models/deepseek_v4/, whose *.cpp
// files are GLOB'd into the backend-agnostic `models` library for EVERY backend
// (csrc/models/CMakeLists.txt), so an unconditional cuda_runtime.h here breaks
// the Kunlun / Ascend builds. Mirrors the #ifdef ENABLE_CUDA convention used by
// every other CUDA dependency in that directory.
#ifdef ENABLE_CUDA
inline uint64_t DeviceChecksumFNV(const void* dev_ptr, size_t len) {
  if (dev_ptr == nullptr || len == 0) {
    return 0;
  }
  // The caller need not be the thread that owns this allocation: the pd_v2
  // write-side probe runs on the dispatcher thread, while a per-rank executor
  // buffer on cuda:R is otherwise touched only from cuda:R's executor thread.
  // A plain cudaMemcpy of a cuda:R VA from a cuda:0 context fails (and on some
  // drivers faults the device MMU: Xid 31 on a copy engine). Resolve the owning
  // device, copy under it, then restore the caller's device -- the same
  // contract the vendored Mooncake cross-device patch relies on (see
  // mooncake/k8a_cross_device_copy_test.cpp).
  int prev_dev = -1;
  const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  cudaPointerAttributes attr{};
  bool switched = false;
  if (cudaPointerGetAttributes(&attr, dev_ptr) == cudaSuccess && attr.type == cudaMemoryTypeDevice &&
      attr.device >= 0 && attr.device != prev_dev) {
    if (cudaSetDevice(attr.device) == cudaSuccess) {
      switched = true;
    }
  }
  thread_local std::vector<uint8_t> host_buf;
  if (host_buf.size() < len) {
    host_buf.resize(len);
  }
  // A synchronous D2H copy is ordered only against the calling thread's stream.
  // The bytes this probe verifies are produced by other threads' kernels (the
  // compressor write happens on the executor stream; prefill reads the slot from
  // the dispatcher thread), so without a device-wide fence the copy can return the
  // pre-kernel contents (all zeros). Debug-only probe, so the stall is acceptable.
  if (cudaDeviceSynchronize() != cudaSuccess) {
    if (switched && have_prev) {
      cudaSetDevice(prev_dev);
    }
    cudaGetLastError();
    return 0xFFFFFFFFFFFFFFFFULL;
  }
  cudaError_t err = cudaMemcpy(host_buf.data(), dev_ptr, len, cudaMemcpyDeviceToHost);
  if (switched && have_prev) {
    cudaSetDevice(prev_dev);
  }
  if (err != cudaSuccess) {
    // Signal the copy failure with a sentinel rather than a plausible digest.
    return 0xFFFFFFFFFFFFFFFFULL;
  }
  // Standard FNV-1a/64: offset basis 0xcbf29ce484222325, prime 0x100000001b3.
  uint64_t hash = 14695981039346656037ULL;
  const uint8_t* p = host_buf.data();
  for (size_t i = 0; i < len; ++i) {
    hash ^= static_cast<uint64_t>(p[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}
#else
// Non-CUDA backends: the probe is a no-op. 0 matches the CUDA path's early
// return for a null pointer or len == 0 (NOT the FNV digest of zero bytes, which
// would be the offset basis), so a reader sees "nothing to compare" rather than
// a fabricated digest. 0 is not reserved, though: a real non-empty buffer can in
// principle hash to 0, so callers must not treat 0 alone as "skip comparison".
inline uint64_t DeviceChecksumFNV(const void* /*dev_ptr*/, size_t /*len*/) { return 0; }
#endif

// pd_v2 C2-ring placement probe (DEBUG only). Copies the whole ring to host and
// reports how many bytes are non-zero plus the offset of the first one. A ring
// that reads all-zero at the slot the kernel was told to write means the write
// never landed in THIS allocation -- either a second model instance registered
// its own ring with the connector (RegisterC4StatePool keeps only the last), or
// the kernel addressed a different region. Distinguishes those from a genuine
// all-zero state.
#ifdef ENABLE_CUDA
inline bool DeviceScanNonZero(const void* dev_ptr, size_t len, size_t* out_nz, size_t* out_first) {
  if (dev_ptr == nullptr || len == 0) return false;
  int prev_dev = -1;
  const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  cudaPointerAttributes attr{};
  bool switched = false;
  if (cudaPointerGetAttributes(&attr, dev_ptr) == cudaSuccess && attr.type == cudaMemoryTypeDevice &&
      attr.device >= 0 && attr.device != prev_dev) {
    if (cudaSetDevice(attr.device) == cudaSuccess) switched = true;
  }
  thread_local std::vector<uint8_t> host_buf;
  if (host_buf.size() < len) host_buf.resize(len);
  bool ok = true;
  if (cudaDeviceSynchronize() != cudaSuccess) {
    ok = false;
    cudaGetLastError();
  } else if (cudaMemcpy(host_buf.data(), dev_ptr, len, cudaMemcpyDeviceToHost) != cudaSuccess) {
    ok = false;
  }
  if (switched && have_prev) cudaSetDevice(prev_dev);
  if (!ok) return false;
  size_t nz = 0, first = len;
  for (size_t i = 0; i < len; ++i) {
    if (host_buf[i] != 0) {
      ++nz;
      if (first == len) first = i;
    }
  }
  if (out_nz) *out_nz = nz;
  if (out_first) *out_first = first;
  return true;
}
#else
// Non-CUDA backends (Kunlun / Ascend): no device buffer to scan, so report
// "could not scan" through the bool. This mirrors DeviceChecksumFNV's stub above
// -- loud (false) rather than a fabricated "zero bytes" result, which would look
// exactly like the bug the probe is meant to find.
inline bool DeviceScanNonZero(const void* /*dev_ptr*/, size_t /*len*/, size_t* /*out_nz*/, size_t* /*out_first*/) {
  return false;
}
#endif

// True only when the operator opted into the KV-migration checksum probe via
// KLLM_PD_KVCHK=1. Read once and cached — cheap to call per request/step.
inline bool PdKvChecksumEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("KLLM_PD_KVCHK");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return enabled;
}

}  // namespace pd_v2
}  // namespace ksana_llm
