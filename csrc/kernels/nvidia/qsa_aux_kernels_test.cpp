/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Golden test for the QSA native-CUDA glue kernels (qsa_aux_kernels.cu) and
// QsaFastTopk.
//
// The C++ side is the *producer*: every case generates its inputs from a
// reproducible RNG, runs the kernel, and writes both the inputs and the kernel
// output as raw little-endian binaries plus a small meta line under
// $QSA_GOLDEN_DIR (default /tmp/qsa_golden). It asserts nothing numerically --
// the oracle lives in the companion python script, which recomputes each case
// with torch and compares:
//
//   python3 tools/qsa_golden_check.py
//
// Splitting it this way keeps the reference implementation in the language the
// port came from and needs no pybind plumbing.
//
// The RNG is a 32-bit LCG so the python side can reproduce the exact same
// stream if a case ever needs to regenerate an input instead of reading the
// dumped one.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <limits>
#include <string>
#include <vector>

#include "kernels/nvidia/qsa_aux_kernels.h"
#include "kernels/nvidia/qsa_kernel_wrapper.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

// 32-bit LCG (Numerical Recipes constants). Deterministic and trivial to
// mirror in numpy.
class QsaTestRng {
 public:
  explicit QsaTestRng(uint32_t seed) : state_(seed) {}

  uint32_t Next() {
    state_ = state_ * 1664525u + 1013904223u;
    return state_;
  }

  // Uniform in [-0.5, 0.5).
  float NextFloat() { return static_cast<float>(Next() >> 8) * (1.0f / 16777216.0f) - 0.5f; }

  int NextInt(int lo, int hi) {  // inclusive
    return lo + static_cast<int>(Next() % static_cast<uint32_t>(hi - lo + 1));
  }

 private:
  uint32_t state_;
};

// bf16 as the top 16 bits of the fp32 pattern (truncation). Reproducible in
// numpy with `(f32.view(np.uint32) >> 16).astype(np.uint16)`.
uint16_t ToBf16Truncated(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  return static_cast<uint16_t>(bits >> 16);
}

std::string GoldenDir() {
  const char* dir = std::getenv("QSA_GOLDEN_DIR");
  return dir != nullptr ? std::string(dir) : std::string("/tmp/qsa_golden");
}

void WriteRaw(const std::string& name, const void* data, size_t bytes) {
  const std::string path = GoldenDir() + "/" + name;
  std::filesystem::create_directories(std::filesystem::path(path).parent_path());
  FILE* f = std::fopen(path.c_str(), "wb");
  ASSERT_NE(f, nullptr) << "cannot open " << path;
  if (bytes > 0) {
    ASSERT_EQ(std::fwrite(data, 1, bytes, f), bytes) << "short write to " << path;
  }
  std::fclose(f);
}

// Small whitespace-separated shapes/counts file the python side parses.
void WriteText(const std::string& name, const std::string& text) {
  WriteRaw(name, text.data(), text.size());
}

void WriteI32(const std::string& name, const std::vector<int32_t>& v) {
  WriteRaw(name, v.data(), v.size() * sizeof(int32_t));
}

void WriteU16(const std::string& name, const std::vector<uint16_t>& v) {
  WriteRaw(name, v.data(), v.size() * sizeof(uint16_t));
}

void WriteF32(const std::string& name, const std::vector<float>& v) {
  WriteRaw(name, v.data(), v.size() * sizeof(float));
}

void WriteI64(const std::string& name, const std::vector<int64_t>& v) {
  WriteRaw(name, v.data(), v.size() * sizeof(int64_t));
}

// Owns a device allocation for the duration of one case.
template <typename T>
class DevBuf {
 public:
  explicit DevBuf(size_t count) : count_(count) {
    const size_t bytes = count == 0 ? 16 : count * sizeof(T);
    KLLM_CHECK_WITH_INFO(cudaMalloc(&ptr_, bytes) == cudaSuccess, "QSA test: cudaMalloc failed");
    KLLM_CHECK_WITH_INFO(cudaMemset(ptr_, 0, bytes) == cudaSuccess, "QSA test: cudaMemset failed");
  }
  ~DevBuf() { cudaFree(ptr_); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  void Upload(const std::vector<T>& host) {
    KLLM_CHECK_WITH_INFO(host.size() <= count_, "QSA test: upload larger than the allocation");
    if (!host.empty()) {
      KLLM_CHECK_WITH_INFO(cudaMemcpy(ptr_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice) ==
                               cudaSuccess,
                           "QSA test: cudaMemcpy H2D failed");
    }
  }

  std::vector<T> Download() const {
    std::vector<T> host(count_);
    if (count_ > 0) {
      KLLM_CHECK_WITH_INFO(cudaMemcpy(host.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess,
                           "QSA test: cudaMemcpy D2H failed");
    }
    return host;
  }

  T* ptr() const { return ptr_; }
  size_t count() const { return count_; }

 private:
  T* ptr_ = nullptr;
  size_t count_ = 0;
};

// One device stream per case; the kernels are all async.
class QsaTestStream {
 public:
  QsaTestStream() {
    // The runtime initialises lazily, so surface the real error string rather
    // than a bare destination-less failure.
    cudaError_t rc = cudaStreamCreate(&stream_);
    const std::string detail = std::string("stream create failed: ") + cudaGetErrorString(rc);
    KLLM_CHECK_WITH_INFO(rc == cudaSuccess, detail);
  }
  ~QsaTestStream() { cudaStreamDestroy(stream_); }
  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

// ---------------------------------------------------------------------------
// Case 1: QsaStoreKvCache
// ---------------------------------------------------------------------------
// dst[slots[row]] = src[row], skipped when slots[row] < 0.
TEST(QsaAuxKernels, StoreKvCache) {
  QsaTestRng rng(0x51A00001u);
  const int rows = 37;
  const int kv_heads = 2;
  const int head_dim = 128;
  const int row_bytes = kv_heads * head_dim * 2;  // bf16
  const int cache_slots = 512;

  QsaTestStream stream;
  std::vector<uint16_t> k(static_cast<size_t>(rows) * kv_heads * head_dim);
  std::vector<uint16_t> v(k.size());
  for (size_t i = 0; i < k.size(); ++i) {
    k[i] = ToBf16Truncated(rng.NextFloat());
    v[i] = ToBf16Truncated(rng.NextFloat());
  }
  // Every 5th row is padding, so the negative-slot path is exercised too.
  std::vector<int32_t> slots(rows);
  for (int r = 0; r < rows; ++r) {
    slots[r] = (r % 5 == 4) ? -1 : rng.NextInt(0, cache_slots - 1);
  }

  DevBuf<uint16_t> dk(k.size()), dv(v.size());
  DevBuf<int32_t> ds(rows);
  DevBuf<uint16_t> dkc(static_cast<size_t>(cache_slots) * kv_heads * head_dim);
  DevBuf<uint16_t> dvc(dkc.count());
  dk.Upload(k);
  dv.Upload(v);
  ds.Upload(slots);

  QsaStoreKvCache(dk.ptr(), dv.ptr(), ds.ptr(), dkc.ptr(), dvc.ptr(), rows, row_bytes, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteU16("store_kv.k.bin", k);
  WriteU16("store_kv.v.bin", v);
  WriteI32("store_kv.slots.bin", slots);
  WriteU16("store_kv.k_cache.bin", dkc.Download());
  WriteU16("store_kv.v_cache.bin", dvc.Download());
  WriteText("store_kv.meta.txt", std::to_string(rows) + " " + std::to_string(kv_heads) + " " +
                                     std::to_string(head_dim) + " " + std::to_string(cache_slots) + "\n");
}

// Aligned row length that is not a power of two: the vector count (17) is
// exercised without an exact 16-byte multiple of a smaller unit.
TEST(QsaAuxKernels, StoreKvCacheOddRowBytes) {
  QsaTestRng rng(0x51A00011u);
  const int rows = 9;
  const int row_bytes = 272;  // 16 * 17
  const int cache_slots = 32;

  QsaTestStream stream;
  std::vector<uint8_t> k(static_cast<size_t>(rows) * row_bytes);
  std::vector<uint8_t> v(k.size());
  for (size_t i = 0; i < k.size(); ++i) {
    k[i] = static_cast<uint8_t>(rng.Next() & 0xFFu);
    v[i] = static_cast<uint8_t>(rng.Next() & 0xFFu);
  }
  std::vector<int32_t> slots(rows);
  for (int r = 0; r < rows; ++r) {
    slots[r] = rng.NextInt(0, cache_slots - 1);
  }

  DevBuf<uint8_t> dk(k.size()), dv(v.size());
  DevBuf<int32_t> ds(rows);
  DevBuf<uint8_t> dkc(static_cast<size_t>(cache_slots) * row_bytes);
  DevBuf<uint8_t> dvc(dkc.count());
  dk.Upload(k);
  dv.Upload(v);
  ds.Upload(slots);

  QsaStoreKvCache(dk.ptr(), dv.ptr(), ds.ptr(), dkc.ptr(), dvc.ptr(), rows, row_bytes, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteRaw("store_odd.k.bin", k.data(), k.size());
  WriteRaw("store_odd.v.bin", v.data(), v.size());
  WriteI32("store_odd.slots.bin", slots);
  WriteRaw("store_odd.k_cache.bin", dkc.Download().data(), dkc.count());
  WriteRaw("store_odd.v_cache.bin", dvc.Download().data(), dvc.count());
  WriteText("store_odd.meta.txt",
            std::to_string(rows) + " " + std::to_string(row_bytes) + " " + std::to_string(cache_slots) + "\n");
}

// Row length that is not a 16-byte multiple: rows past the first land off the
// 16-byte boundary, so the kernel must take its byte-copy fallback. This is the
// case that faulted with `misaligned address` before the alignment guard.
TEST(QsaAuxKernels, StoreKvCacheUnalignedRowBytes) {
  QsaTestRng rng(0x51A00012u);
  const int rows = 9;
  const int row_bytes = 258;  // 16 * 16 + 2
  const int cache_slots = 32;

  QsaTestStream stream;
  std::vector<uint8_t> k(static_cast<size_t>(rows) * row_bytes);
  std::vector<uint8_t> v(k.size());
  for (size_t i = 0; i < k.size(); ++i) {
    k[i] = static_cast<uint8_t>(rng.Next() & 0xFFu);
    v[i] = static_cast<uint8_t>(rng.Next() & 0xFFu);
  }
  std::vector<int32_t> slots(rows);
  for (int r = 0; r < rows; ++r) {
    slots[r] = rng.NextInt(0, cache_slots - 1);
  }

  DevBuf<uint8_t> dk(k.size()), dv(v.size());
  DevBuf<int32_t> ds(rows);
  DevBuf<uint8_t> dkc(static_cast<size_t>(cache_slots) * row_bytes);
  DevBuf<uint8_t> dvc(dkc.count());
  dk.Upload(k);
  dv.Upload(v);
  ds.Upload(slots);

  QsaStoreKvCache(dk.ptr(), dv.ptr(), ds.ptr(), dkc.ptr(), dvc.ptr(), rows, row_bytes, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteRaw("store_unaligned.k.bin", k.data(), k.size());
  WriteRaw("store_unaligned.v.bin", v.data(), v.size());
  WriteI32("store_unaligned.slots.bin", slots);
  WriteRaw("store_unaligned.k_cache.bin", dkc.Download().data(), dkc.count());
  WriteRaw("store_unaligned.v_cache.bin", dvc.Download().data(), dvc.count());
  WriteText("store_unaligned.meta.txt",
            std::to_string(rows) + " " + std::to_string(row_bytes) + " " + std::to_string(cache_slots) + "\n");
}

// ---------------------------------------------------------------------------
// Case 2: QsaExpandBlockTable
// ---------------------------------------------------------------------------
TEST(QsaAuxKernels, ExpandBlockTable) {
  QsaTestRng rng(0x51A00002u);
  const int rows = 5;
  const int max_blocks = 6;
  const int block_token_num = 64;
  // Blocks are block_size / row_bytes rows apart, which is NOT block_token_num
  // (a block holds every full-attention layer's K and V planes). A stride
  // equal to block_token_num aliases V of one block with K of the next.
  const int block_stride_rows = 512;
  const int cols_per_row = 300;  // deliberately not a multiple of block_token_num
  const int req_stride = 320;

  std::vector<int32_t> block_table(static_cast<size_t>(rows) * max_blocks, -1);
  for (int r = 0; r < rows; ++r) {
    const int n = rng.NextInt(1, max_blocks);
    for (int b = 0; b < n; ++b) {
      block_table[r * max_blocks + b] = rng.NextInt(0, 63);
    }
  }

  QsaTestStream stream;
  DevBuf<int32_t> dt(block_table.size());
  DevBuf<int32_t> dmap(static_cast<size_t>(rows) * req_stride);
  dt.Upload(block_table);

  QsaExpandBlockTable(dt.ptr(), dmap.ptr(), rows, max_blocks, block_token_num, block_stride_rows, cols_per_row,
                      req_stride, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteI32("expand.blocks.bin", block_table);
  WriteI32("expand.map.bin", dmap.Download());
  WriteText("expand.meta.txt", std::to_string(rows) + " " + std::to_string(max_blocks) + " " +
                                  std::to_string(block_token_num) + " " + std::to_string(block_stride_rows) + " " +
                                  std::to_string(cols_per_row) + " " + std::to_string(req_stride) + "\n");
}

// ---------------------------------------------------------------------------
// Case 3: QsaGatherBlockRows
// ---------------------------------------------------------------------------
TEST(QsaAuxKernels, GatherBlockRows) {
  QsaTestRng rng(0x51A00003u);
  const int num_reqs = 7;
  const int max_blocks = 9;
  const int rows = 11;
  const int stride = 12;
  const int32_t page_offset = 1;

  std::vector<int32_t> block_table(static_cast<size_t>(num_reqs) * max_blocks, -1);
  for (int r = 0; r < num_reqs; ++r) {
    const int n = rng.NextInt(0, max_blocks);
    for (int b = 0; b < n; ++b) {
      block_table[r * max_blocks + b] = rng.NextInt(0, 40);
    }
  }
  // One row is unattributed (negative request) to cover the fill-with-0 path.
  std::vector<int32_t> req_of_row(rows);
  for (int r = 0; r < rows; ++r) {
    req_of_row[r] = (r == 3 || r == 8) ? -1 : rng.NextInt(0, num_reqs - 1);
  }

  QsaTestStream stream;
  DevBuf<int32_t> dt(block_table.size());
  DevBuf<int32_t> dr(rows);
  DevBuf<int32_t> dout(static_cast<size_t>(rows) * stride);
  dt.Upload(block_table);
  dr.Upload(req_of_row);

  QsaGatherBlockRows(dt.ptr(), dr.ptr(), dout.ptr(), rows, max_blocks, stride, page_offset, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteI32("gbrows.blocks.bin", block_table);
  WriteI32("gbrows.req_of_row.bin", req_of_row);
  WriteI32("gbrows.out.bin", dout.Download());
  WriteText("gbrows.meta.txt", std::to_string(num_reqs) + " " + std::to_string(max_blocks) + " " +
                                  std::to_string(rows) + " " + std::to_string(stride) + " " +
                                  std::to_string(page_offset) + "\n");
}

// ---------------------------------------------------------------------------
// Case 4: QsaGatherCompressedK
// ---------------------------------------------------------------------------
TEST(QsaAuxKernels, GatherCompressedK) {
  QsaTestRng rng(0x51A00004u);
  const int num_reqs = 4;
  const int max_blocks = 6;
  const int block_token_num = 64;
  const int ratio = 4;
  const int comp_page = block_token_num / ratio;  // 16
  const int num_blocks = 32;
  const int32_t page_offset = 1;
  const int head_dim = 128;
  const int slots = (num_blocks + 1) * comp_page;

  std::vector<int32_t> block_table(static_cast<size_t>(num_reqs) * max_blocks, -1);
  for (int r = 0; r < num_reqs; ++r) {
    const int n = rng.NextInt(0, max_blocks);
    for (int b = 0; b < n; ++b) {
      block_table[r * max_blocks + b] = rng.NextInt(0, num_blocks - 1);
    }
  }
  std::vector<int32_t> req_indices(num_reqs);
  std::vector<int32_t> cu_c(num_reqs + 1, 0);
  for (int r = 0; r < num_reqs; ++r) {
    req_indices[r] = r;
    cu_c[r + 1] = cu_c[r] + rng.NextInt(0, max_blocks * comp_page);
  }
  const int total_keys = cu_c[num_reqs];

  std::vector<uint16_t> comp_k(static_cast<size_t>(slots) * head_dim);
  for (size_t i = 0; i < comp_k.size(); ++i) {
    comp_k[i] = ToBf16Truncated(rng.NextFloat());
  }

  QsaTestStream stream;
  DevBuf<uint16_t> dck(comp_k.size());
  DevBuf<int32_t> dt(block_table.size());
  DevBuf<int32_t> dri(num_reqs);
  DevBuf<int32_t> dcu(cu_c.size());
  DevBuf<uint16_t> dout(static_cast<size_t>(total_keys) * head_dim);
  dck.Upload(comp_k);
  dt.Upload(block_table);
  dri.Upload(req_indices);
  dcu.Upload(cu_c);

  QsaGatherCompressedK(dck.ptr(), dt.ptr(), dri.ptr(), dcu.ptr(), dout.ptr(), num_reqs,
                       static_cast<size_t>(head_dim) * sizeof(uint16_t), max_blocks, comp_page, page_offset,
                       stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteU16("gcompk.comp_k.bin", comp_k);
  WriteI32("gcompk.blocks.bin", block_table);
  WriteI32("gcompk.req_indices.bin", req_indices);
  WriteI32("gcompk.cu_c.bin", cu_c);
  WriteU16("gcompk.out.bin", dout.Download());
  WriteText("gcompk.meta.txt", std::to_string(num_reqs) + " " + std::to_string(max_blocks) + " " +
                                  std::to_string(comp_page) + " " + std::to_string(head_dim) + " " +
                                  std::to_string(slots) + " " + std::to_string(page_offset) + "\n");
}

// ---------------------------------------------------------------------------
// Case 5: QsaScatterRows
// ---------------------------------------------------------------------------
TEST(QsaAuxKernels, ScatterRows) {
  QsaTestRng rng(0x51A00005u);
  const int pool_rows = 64;
  const int n = 21;
  const int head_dim = 128;
  const int row_bytes = head_dim * 2;

  std::vector<uint16_t> pool(static_cast<size_t>(pool_rows) * head_dim);
  for (size_t i = 0; i < pool.size(); ++i) {
    pool[i] = ToBf16Truncated(rng.NextFloat());
  }
  // Disjoint source/destination regions, as in production (chunk staging ->
  // per-request ring): overlapping rows would make the one-CTA-per-row
  // gather-scatter racy and the golden comparison nondeterministic.
  std::vector<int32_t> src_rows(n), dst_rows(n);
  for (int i = 0; i < n; ++i) {
    src_rows[i] = i;
    dst_rows[i] = pool_rows / 2 + i;
  }

  QsaTestStream stream;
  DevBuf<uint16_t> dp(pool.size());
  DevBuf<int32_t> ds(n), dd(n);
  dp.Upload(pool);
  ds.Upload(src_rows);
  dd.Upload(dst_rows);

  QsaScatterRows(dp.ptr(), ds.ptr(), dd.ptr(), dp.ptr(), n, row_bytes, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteU16("scatter.pool.bin", pool);
  WriteI32("scatter.src.bin", src_rows);
  WriteI32("scatter.dst.bin", dst_rows);
  WriteU16("scatter.out.bin", dp.Download());
  WriteText("scatter.meta.txt", std::to_string(pool_rows) + " " + std::to_string(n) + " " +
                                   std::to_string(head_dim) + "\n");
}

// Production shape for the RoPE-coordinate ring: rows are int64[3] (24 bytes),
// so only every other row is 16-byte aligned. Exercises the byte-copy fallback
// that qsa_attention.cpp relies on when publishing ring rows.
TEST(QsaAuxKernels, ScatterRowsRopeRing) {
  QsaTestRng rng(0x51A00013u);
  const int pool_rows = 40;
  const int n = 12;
  const int row_elems = 3;  // [pos, axis0, axis1]-style per-slot RoPE coords
  const int row_bytes = row_elems * static_cast<int>(sizeof(int64_t));  // 24

  std::vector<int64_t> pool(static_cast<size_t>(pool_rows) * row_elems);
  for (size_t i = 0; i < pool.size(); ++i) {
    pool[i] = static_cast<int64_t>(rng.NextInt(-100000, 100000));
  }
  // Disjoint regions: chunk staging lives below pool_rows/2, ring slots above.
  std::vector<int32_t> src_rows(n), dst_rows(n);
  for (int i = 0; i < n; ++i) {
    src_rows[i] = i;
    dst_rows[i] = pool_rows / 2 + i;
  }

  QsaTestStream stream;
  DevBuf<int64_t> dp(pool.size());
  DevBuf<int32_t> ds(n), dd(n);
  dp.Upload(pool);
  ds.Upload(src_rows);
  dd.Upload(dst_rows);

  QsaScatterRows(dp.ptr(), ds.ptr(), dd.ptr(), dp.ptr(), n, row_bytes, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteRaw("scatter_rope.pool.bin", pool.data(), pool.size() * sizeof(int64_t));
  WriteI32("scatter_rope.src.bin", src_rows);
  WriteI32("scatter_rope.dst.bin", dst_rows);
  const std::vector<int64_t> out = dp.Download();
  WriteRaw("scatter_rope.out.bin", out.data(), out.size() * sizeof(int64_t));
  WriteText("scatter_rope.meta.txt",
            std::to_string(pool_rows) + " " + std::to_string(n) + " " + std::to_string(row_bytes) + "\n");
}

// ---------------------------------------------------------------------------
// Case 6: QsaBuildRowMeta
// ---------------------------------------------------------------------------
TEST(QsaAuxKernels, BuildRowMeta) {
  QsaTestRng rng(0x51A00006u);
  const int ratio = 4;
  const int ring_slots = 400;
  const int num_reqs = 3;
  const std::vector<int64_t> seq_len = {1, 6, 13};
  std::vector<int32_t> slot_indices(num_reqs);
  for (int r = 0; r < num_reqs; ++r) {
    slot_indices[r] = rng.NextInt(1, 99);
  }
  std::vector<int32_t> req_row_start(num_reqs + 1, 0);
  for (int r = 0; r < num_reqs; ++r) {
    req_row_start[r + 1] = req_row_start[r];
  }
  // Request r owns seq_len[r] token rows in the extended case: chunk == seq_len.
  for (int r = 0; r < num_reqs; ++r) {
    req_row_start[r + 1] += static_cast<int32_t>(seq_len[r]);
  }
  const int rows = req_row_start[num_reqs];

  std::vector<int32_t> req_of_row(rows), req_seq_len(num_reqs, 0);
  for (int r = 0; r < num_reqs; ++r) {
    req_seq_len[r] = static_cast<int32_t>(seq_len[r]);
    for (int i = req_row_start[r]; i < req_row_start[r + 1]; ++i) {
      req_of_row[i] = r;
    }
  }
  // Zeroed tails make the unused entries an identity copy (0 -> 0).
  std::vector<int32_t> tail_src(num_reqs * ratio, 0), tail_dst(num_reqs * ratio, 0), tail_count(num_reqs, 0);

  QsaTestStream stream;
  DevBuf<int32_t> d_req(rows), d_slot(num_reqs), d_len(num_reqs), d_start(num_reqs + 1);
  DevBuf<int32_t> d_ts(tail_src.size()), d_td(tail_dst.size()), d_tc(num_reqs);
  DevBuf<int64_t> d_loc(rows);
  d_req.Upload(req_of_row);
  d_slot.Upload(slot_indices);
  d_len.Upload(req_seq_len);
  d_start.Upload(req_row_start);

  QsaBuildRowMeta(d_req.ptr(), d_slot.ptr(), d_len.ptr(), d_start.ptr(), d_loc.ptr(), d_ts.ptr(), d_td.ptr(),
                  d_tc.ptr(), rows, num_reqs, ratio, ring_slots, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteI32("rowmeta.req_of_row.bin", req_of_row);
  WriteI32("rowmeta.slot_indices.bin", slot_indices);
  WriteI32("rowmeta.seq_len.bin", req_seq_len);
  WriteI32("rowmeta.row_start.bin", req_row_start);
  WriteI64("rowmeta.cache_loc.bin", d_loc.Download());
  WriteI32("rowmeta.tail_src.bin", d_ts.Download());
  WriteI32("rowmeta.tail_dst.bin", d_td.Download());
  WriteI32("rowmeta.tail_count.bin", d_tc.Download());
  WriteText("rowmeta.meta.txt", std::to_string(rows) + " " + std::to_string(num_reqs) + " " +
                                   std::to_string(ratio) + " " + std::to_string(ring_slots) + "\n");
}

// ---------------------------------------------------------------------------
// Case 7: QsaBuildGroupPlan
// ---------------------------------------------------------------------------
TEST(QsaAuxKernels, BuildGroupPlan) {
  QsaTestRng rng(0x51A00007u);
  const int ratio = 4;
  const int block_token_num = 64;
  const int comp_page = block_token_num / ratio;
  const int32_t page_offset = 1;
  const int ring_slots = 400;
  const int num_prefill = 2;
  const int num_reqs = 4;
  const int max_blocks = 8;
  // [prefill prefix, prefill seq, decode prefix, decode seq]; the decode
  // entries are len-1 so prefix + 1 == seq, as every decode request is.
  const std::vector<int32_t> prefix_len = {0, 5, 7, 12};
  const std::vector<int32_t> seq_len = {16, 14, 8, 13};

  std::vector<int32_t> slot_indices(num_reqs);
  for (int r = 0; r < num_reqs; ++r) {
    slot_indices[r] = rng.NextInt(1, 99);
  }
  std::vector<int32_t> req_row_start(num_reqs + 1, 0);
  for (int r = 0; r < num_reqs; ++r) {
    req_row_start[r + 1] = req_row_start[r] + (r < num_prefill ? (seq_len[r] - prefix_len[r]) : 1);
  }
  std::vector<int32_t> block_table(static_cast<size_t>(num_reqs) * max_blocks, -1);
  for (int r = 0; r < num_reqs; ++r) {
    const int n = rng.NextInt(1, max_blocks);
    for (int b = 0; b < n; ++b) {
      block_table[r * max_blocks + b] = rng.NextInt(0, 31);
    }
  }
  std::vector<int32_t> req_group_start(num_reqs + 1, 0);
  int groups = 0;
  for (int r = 0; r < num_reqs; ++r) {
    req_group_start[r] = groups;
    const int end = seq_len[r] / ratio;
    const int start = (r < num_prefill) ? prefix_len[r] / ratio : end - ((seq_len[r] % ratio) == 0 ? 1 : 0);
    groups += std::max(end - std::max(start, 0), 0);
  }
  req_group_start[num_reqs] = groups;

  QsaTestStream stream;
  DevBuf<int32_t> d_pre(num_reqs), d_len(num_reqs), d_start(num_reqs + 1), d_slot(num_reqs);
  DevBuf<int32_t> d_blocks(block_table.size()), d_gs(num_reqs + 1);
  DevBuf<int32_t> d_locs(static_cast<size_t>(groups) * ratio), d_wl(groups);
  d_pre.Upload(prefix_len);
  d_len.Upload(seq_len);
  d_start.Upload(req_row_start);
  d_slot.Upload(slot_indices);
  d_blocks.Upload(block_table);
  d_gs.Upload(req_group_start);

  QsaBuildGroupPlan(d_pre.ptr(), d_len.ptr(), d_start.ptr(), d_slot.ptr(), d_blocks.ptr(), d_gs.ptr(), d_locs.ptr(),
                    d_wl.ptr(), num_reqs, num_prefill, ratio, ring_slots, max_blocks, block_token_num, comp_page,
                    page_offset, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteI32("gplan.prefix_len.bin", prefix_len);
  WriteI32("gplan.seq_len.bin", seq_len);
  WriteI32("gplan.row_start.bin", req_row_start);
  WriteI32("gplan.slot_indices.bin", slot_indices);
  WriteI32("gplan.blocks.bin", block_table);
  WriteI32("gplan.group_start.bin", req_group_start);
  WriteI32("gplan.group_locs.bin", d_locs.Download());
  WriteI32("gplan.write_locs.bin", d_wl.Download());
  WriteText("gplan.meta.txt", std::to_string(num_reqs) + " " + std::to_string(num_prefill) + " " +
                                 std::to_string(ratio) + " " + std::to_string(ring_slots) + " " +
                                 std::to_string(max_blocks) + " " + std::to_string(block_token_num) + " " +
                                 std::to_string(comp_page) + " " + std::to_string(page_offset) + " " +
                                 std::to_string(groups) + "\n");
}

// ---------------------------------------------------------------------------
// Case 8: QsaGatherContextKv
// ---------------------------------------------------------------------------
TEST(QsaAuxKernels, GatherContextKv) {
  QsaTestRng rng(0x51A00008u);
  const int num_reqs = 3;
  const int req_stride = 64;
  const int kv_heads = 2;
  const int head_dim = 128;
  const int cache_slots = 512;
  const int num_prefill = num_reqs;
  const std::vector<int32_t> ctx_len = {5, 11, 3};

  std::vector<int32_t> req_to_token(static_cast<size_t>(num_reqs) * req_stride, -1);
  for (int r = 0; r < num_reqs; ++r) {
    for (int p = 0; p < req_stride; ++p) {
      // A hole in the middle of request 1's context.
      req_to_token[r * req_stride + p] = (r == 1 && p == 4) ? -1 : rng.NextInt(0, cache_slots - 1);
    }
  }
  std::vector<int32_t> req_indices(num_reqs), cu_k(num_reqs + 1, 0);
  for (int r = 0; r < num_reqs; ++r) {
    req_indices[r] = r;
    cu_k[r + 1] = cu_k[r] + ctx_len[r];
  }
  const int total = cu_k[num_reqs];

  std::vector<uint16_t> k_cache(static_cast<size_t>(cache_slots) * kv_heads * head_dim);
  std::vector<uint16_t> v_cache(k_cache.size());
  for (size_t i = 0; i < k_cache.size(); ++i) {
    k_cache[i] = ToBf16Truncated(rng.NextFloat());
    v_cache[i] = ToBf16Truncated(rng.NextFloat());
  }

  QsaTestStream stream;
  DevBuf<uint16_t> dkc(k_cache.size()), dvc(v_cache.size());
  DevBuf<int32_t> dmap(req_to_token.size()), dri(num_reqs), dcu(cu_k.size());
  DevBuf<uint16_t> dok(static_cast<size_t>(total) * kv_heads * head_dim);
  DevBuf<uint16_t> dov(dok.count());
  dkc.Upload(k_cache);
  dvc.Upload(v_cache);
  dmap.Upload(req_to_token);
  dri.Upload(req_indices);
  dcu.Upload(cu_k);

  QsaGatherContextKv(dkc.ptr(), dvc.ptr(), dmap.ptr(), dri.ptr(), dcu.ptr(), dok.ptr(), dov.ptr(), num_prefill,
                     static_cast<size_t>(kv_heads) * head_dim * sizeof(uint16_t), req_stride, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteU16("gctxk.k_cache.bin", k_cache);
  WriteU16("gctxk.v_cache.bin", v_cache);
  WriteI32("gctxk.req_to_token.bin", req_to_token);
  WriteI32("gctxk.req_indices.bin", req_indices);
  WriteI32("gctxk.cu_k.bin", cu_k);
  WriteU16("gctxk.out_k.bin", dok.Download());
  WriteU16("gctxk.out_v.bin", dov.Download());
  WriteText("gctxk.meta.txt", std::to_string(num_reqs) + " " + std::to_string(req_stride) + " " +
                                 std::to_string(kv_heads) + " " + std::to_string(head_dim) + " " +
                                 std::to_string(cache_slots) + "\n");
}

// ---------------------------------------------------------------------------
// Case 9: QsaFillF32
// ---------------------------------------------------------------------------
TEST(QsaAuxKernels, FillF32) {
  const int n = 1013;
  const float value = -std::numeric_limits<float>::infinity();

  QsaTestStream stream;
  DevBuf<float> d(n);
  QsaFillF32(d.ptr(), value, n, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteF32("fill.out.bin", d.Download());
  WriteText("fill.meta.txt", std::to_string(n) + "\n");
}

// ---------------------------------------------------------------------------
// Case 10: QsaFastTopk
// ---------------------------------------------------------------------------
// Per row: the top-512 entries of logits[row, starts[row]:ends[row]), emitted
// as indices RELATIVE to starts[row], -1 padded, valid entries first.
//
// The out-of-window columns are masked to -inf first, as the QSA pipeline does
// (InvokeQsaMqaMask for prefill, QsaFillF32 for decode): the top-k runs on
// topk_v2, which searches [0, ends[row]) and therefore needs the mask to keep
// out-of-window scores out of the selection (the retired launch_topk512 took
// the window bounds directly).
TEST(QsaAuxKernels, FastTopk) {
  QsaTestRng rng(0x51A0000Au);
  const int rows = 6;
  const int stride = 2048;  // padded logits row (not the window length)
  const size_t topk = 512;
  // Windows: shorter than topk, exactly topk, longer than topk, empty.
  const std::vector<int32_t> starts = {0, 100, 7, 1500, 200, 0};
  const std::vector<int32_t> ends = {64, 612, 519, 2048, 200, 0};

  std::vector<float> logits(static_cast<size_t>(rows) * stride);
  for (size_t i = 0; i < logits.size(); ++i) {
    logits[i] = rng.NextFloat();
  }
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < stride; ++col) {
      if (col < starts[row] || col >= ends[row]) {
        logits[static_cast<size_t>(row) * stride + col] = -std::numeric_limits<float>::infinity();
      }
    }
  }

  QsaTestStream stream;
  DevBuf<float> dl(logits.size());
  DevBuf<int32_t> ds(rows), de(rows);
  DevBuf<int32_t> dout(rows * topk);
  DevBuf<int32_t> dmeta((rows + 1) * 2);  // topk_v2 plan scratch
  dl.Upload(logits);
  ds.Upload(starts);
  de.Upload(ends);

  QsaFastTopk(dl.ptr(), stride, ds.ptr(), de.ptr(), dout.ptr(), dmeta.ptr(), rows, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");

  WriteF32("topk.logits.bin", logits);
  WriteI32("topk.starts.bin", starts);
  WriteI32("topk.ends.bin", ends);
  WriteI32("topk.out.bin", dout.Download());
  WriteText("topk.meta.txt", std::to_string(rows) + " " + std::to_string(stride) + " " + std::to_string(topk) + "\n");
}

// ---------------------------------------------------------------------------
// Case 11: QsaTopkCompact row bound and canonical order
// ---------------------------------------------------------------------------
// Rows past `rows` belong to someone else (or lie past the end of the buffer,
// as the decode rows at the top of a full step did) and must come back
// untouched; the compacted row must be ascending with the -1 padding after the
// valid entries, so the sparse-attention fold order is canonical. Checked
// directly here: both points are the contract, so no python oracle.
TEST(QsaAuxKernels, TopkCompactStopsAtRows) {
  const int rows = 5;
  const int guard_rows = 128;
  const int k = 8;
  const int32_t guard_value = -7;  // < every start, so a stray compaction turns it into -1
  const std::vector<int32_t> row_values = {3, 9, -1, 5, 1, 4, 12, -1};

  std::vector<int32_t> starts(rows + guard_rows, 0);
  std::vector<int32_t> indices(static_cast<size_t>(rows + guard_rows) * k, guard_value);
  for (int row = 0; row < rows; ++row) {
    starts[row] = row;
    std::copy(row_values.begin(), row_values.end(), indices.begin() + static_cast<size_t>(row) * k);
  }

  QsaTestStream stream;
  DevBuf<int32_t> ds(starts.size());
  DevBuf<int32_t> di(indices.size());
  ds.Upload(starts);
  di.Upload(indices);
  QsaTopkCompact(di.ptr(), ds.ptr(), rows, k, stream.get());
  KLLM_CHECK_WITH_INFO(cudaStreamSynchronize(stream.get()) == cudaSuccess, "sync failed");
  const std::vector<int32_t> out = di.Download();

  for (int row = 0; row < rows; ++row) {
    std::vector<int32_t> expected;
    for (const int32_t index : row_values) {
      if (index >= starts[row]) {
        expected.push_back(index - starts[row]);
      }
    }
    std::sort(expected.begin(), expected.end());
    expected.resize(k, -1);
    for (int i = 0; i < k; ++i) {
      EXPECT_EQ(out[static_cast<size_t>(row) * k + i], expected[i]) << "row " << row << " slot " << i;
    }
  }
  for (size_t i = static_cast<size_t>(rows) * k; i < out.size(); ++i) {
    ASSERT_EQ(out[i], guard_value) << "compaction wrote past rows at element " << i;
  }
}

}  // namespace
}  // namespace ksana_llm
