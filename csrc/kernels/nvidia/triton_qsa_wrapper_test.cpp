/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Golden producer for the QSA AOT triton / tilelang wrappers
// (TritonQsaWrapper::InvokeQsa*). Same producer/oracle split as
// qsa_aux_kernels_test.cpp: this binary runs each wrapper once on
// deterministic inputs and dumps inputs + outputs under $QSA_GOLDEN_DIR;
// tools/qsa_triton_golden_check.py re-runs the in-tree triton / tilelang
// sources (JIT) on the dumped inputs and compares.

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

#include "kernels/nvidia/qsa_kernel_wrapper.h"
#include "kernels/nvidia/triton_qsa_wrapper.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

class QsaTestRng {
 public:
  explicit QsaTestRng(uint32_t seed) : state_(seed) {}
  uint32_t Next() {
    state_ = state_ * 1664525u + 1013904223u;
    return state_;
  }
  // Uniform in [-0.5, 0.5), bf16-exact.
  float NextFloat() { return static_cast<float>(Next() >> 8) * (1.0f / 16777216.0f) - 0.5f; }
  int32_t NextInt(int32_t lo, int32_t hi) {
    return lo + static_cast<int32_t>(Next() % static_cast<uint32_t>(hi - lo + 1));
  }

 private:
  uint32_t state_;
};

uint16_t ToBf16Truncated(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>(u >> 16);
}

std::string GoldenDir() {
  const char* env = std::getenv("QSA_GOLDEN_DIR");
  return env != nullptr ? env : "/tmp/qsa_golden";
}

// The TileLang MQA kernels are only generated for sm_90 builds (see
// qwen4_exp_qsa_triton/CMakeLists.txt), so the MQA wrapper tests cannot run on
// older GPUs (e.g. the A10 CI machines, sm_86).
bool MqaKernelsUnsupported() {
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    return false;
  }
  return prop.major < 9;
}

void WriteRaw(const std::string& name, const void* data, size_t bytes) {
  const std::string path = GoldenDir() + "/" + name;
  std::filesystem::create_directories(std::filesystem::path(path).parent_path());
  FILE* f = fopen(path.c_str(), "wb");
  ASSERT_NE(f, nullptr) << path;
  ASSERT_EQ(fwrite(data, 1, bytes, f), bytes) << path;
  fclose(f);
}

void WriteText(const std::string& name, const std::string& text) {
  WriteRaw(name, text.data(), text.size());
}

void WriteF32(const std::string& name, const std::vector<float>& v) {
  WriteRaw(name, v.data(), v.size() * sizeof(float));
}

void WriteI32(const std::string& name, const std::vector<int32_t>& v) {
  WriteRaw(name, v.data(), v.size() * sizeof(int32_t));
}

void WriteU16(const std::string& name, const std::vector<uint16_t>& v) {
  WriteRaw(name, v.data(), v.size() * sizeof(uint16_t));
}

class DevBuf {
 public:
  explicit DevBuf(size_t bytes) {
    KLLM_CHECK_WITH_INFO(cudaMalloc(&ptr_, bytes) == cudaSuccess, "cudaMalloc failed");
    KLLM_CHECK_WITH_INFO(cudaMemset(ptr_, 0, bytes) == cudaSuccess, "cudaMemset failed");
  }
  ~DevBuf() { cudaFree(ptr_); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  void Upload(const void* host, size_t bytes) {
    KLLM_CHECK_WITH_INFO(cudaMemcpy(ptr_, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess, "upload failed");
  }
  std::vector<uint8_t> Download(size_t bytes) const {
    std::vector<uint8_t> host(bytes);
    KLLM_CHECK_WITH_INFO(cudaMemcpy(host.data(), ptr_, bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                         "download failed");
    return host;
  }
  void* ptr() const { return ptr_; }

 private:
  void* ptr_{nullptr};
};

class QsaTestStream {
 public:
  QsaTestStream() {
    const cudaError_t rc = cudaStreamCreate(&stream_);
    KLLM_CHECK_WITH_INFO(rc == cudaSuccess,
                         std::string("stream create failed: ") + cudaGetErrorString(rc));
  }
  ~QsaTestStream() { cudaStreamDestroy(stream_); }
  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_{};
};

// Deterministic bf16 fill, pattern [n] over an element grid of `cols` columns.
std::vector<uint16_t> RandBf16(QsaTestRng& rng, size_t n) {
  std::vector<uint16_t> v(n);
  for (auto& x : v) {
    x = ToBf16Truncated(rng.NextFloat());
  }
  return v;
}

// ---------------------------------------------------------------------------
// TileLang MQA prefill: ReLU'd head-summed scores over packed compressed keys.
// Wrapper contract (triton_qsa_wrapper.h): rows padded to a block_q multiple,
// 64-outward-rounded windows, logits buffer of padded column count.
// ---------------------------------------------------------------------------
TEST(TritonQsaWrapperTest, MqaPrefill) {
  if (MqaKernelsUnsupported()) {
    GTEST_SKIP() << "TileLang MQA kernels are generated for sm_90 only";
  }
  QsaTestRng rng(0x51B00001u);
  const int rows = 64;  // multiple of block_q = 128 / 4 heads = 32
  const int keys = 1024;
  const int heads = 4;
  const int head_dim = 128;

  // 64-outward-rounded windows within [0, keys].
  std::vector<int32_t> starts(rows), ends(rows);
  for (int r = 0; r < rows; ++r) {
    const int s = rng.NextInt(0, keys / 64 - 1) * 64;
    int e = s + rng.NextInt(1, keys / 64 - s / 64) * 64;
    e = std::min(e, keys);
    starts[r] = s;
    ends[r] = e;
  }

  const std::vector<uint16_t> q = RandBf16(rng, static_cast<size_t>(rows) * heads * head_dim);
  const std::vector<uint16_t> k = RandBf16(rng, static_cast<size_t>(keys) * head_dim);

  QsaTestStream stream;
  DevBuf dq(q.size() * 2), dk(k.size() * 2), dlogits(static_cast<size_t>(rows) * keys * 4);
  DevBuf ds(rows * 4), de(rows * 4);
  dq.Upload(q.data(), q.size() * 2);
  dk.Upload(k.data(), k.size() * 2);
  ds.Upload(starts.data(), starts.size() * 4);
  de.Upload(ends.data(), ends.size() * 4);

  Singleton<TritonQsaWrapper>::GetInstance()->InvokeQsaMqaPrefill(dq.ptr(), dk.ptr(), dlogits.ptr(), ds.ptr(), de.ptr(),
                                                                  rows, keys, heads, head_dim, stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess) << cudaGetErrorString(cudaGetLastError());

  WriteU16("mqa_prefill.q.bin", q);
  WriteU16("mqa_prefill.k.bin", k);
  WriteI32("mqa_prefill.starts.bin", starts);
  WriteI32("mqa_prefill.ends.bin", ends);
  const auto lraw = dlogits.Download(static_cast<size_t>(rows) * keys * 4);
  WriteF32("mqa_prefill.logits.bin", std::vector<float>(reinterpret_cast<const float*>(lraw.data()),
                                                        reinterpret_cast<const float*>(lraw.data()) +
                                                            static_cast<size_t>(rows) * keys));
  WriteText("mqa_prefill.meta.txt",
            std::to_string(rows) + " " + std::to_string(keys) + " " + std::to_string(heads) + " " +
                std::to_string(head_dim) + "\n");
}

// ---------------------------------------------------------------------------
// TileLang MQA mask: -inf outside each row's true window.
// ---------------------------------------------------------------------------
TEST(TritonQsaWrapperTest, MqaMask) {
  if (MqaKernelsUnsupported()) {
    GTEST_SKIP() << "TileLang MQA kernels are generated for sm_90 only";
  }
  QsaTestRng rng(0x51B00002u);
  const int rows = 32;
  const int keys = 8192;  // >= block_k 4096 per the buffer contract

  std::vector<float> logits(static_cast<size_t>(rows) * keys);
  for (auto& v : logits) {
    v = rng.NextFloat();
  }
  std::vector<int32_t> starts(rows), ends(rows);
  for (int r = 0; r < rows; ++r) {
    starts[r] = rng.NextInt(0, keys - 2);
    ends[r] = std::min(starts[r] + rng.NextInt(1, keys - 1 - starts[r]), keys);
  }

  QsaTestStream stream;
  DevBuf dlogits(logits.size() * 4), ds(rows * 4), de(rows * 4);
  dlogits.Upload(logits.data(), logits.size() * 4);
  ds.Upload(starts.data(), starts.size() * 4);
  de.Upload(ends.data(), ends.size() * 4);

  Singleton<TritonQsaWrapper>::GetInstance()->InvokeQsaMqaMask(dlogits.ptr(), ds.ptr(), de.ptr(), rows, keys,
                                                               stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess) << cudaGetErrorString(cudaGetLastError());

  WriteF32("mqa_mask.logits_in.bin", logits);
  WriteI32("mqa_mask.starts.bin", starts);
  WriteI32("mqa_mask.ends.bin", ends);
  const auto raw = dlogits.Download(rows * keys * 4);
  WriteF32("mqa_mask.logits_out.bin", std::vector<float>(reinterpret_cast<const float*>(raw.data()),
                                                         reinterpret_cast<const float*>(raw.data()) + rows * keys));
  WriteText("mqa_mask.meta.txt", std::to_string(rows) + " " + std::to_string(keys) + "\n");
}

// ---------------------------------------------------------------------------
// TileLang MQA paged decode: scaled ReLU head sum per compressed page column.
// ---------------------------------------------------------------------------
TEST(TritonQsaWrapperTest, MqaDecode) {
  if (MqaKernelsUnsupported()) {
    GTEST_SKIP() << "TileLang MQA kernels are generated for sm_90 only";
  }
  QsaTestRng rng(0x51B00003u);
  const int batch = 4;
  const int heads = 8;  // decode pads to a multiple of 8
  const int head_dim = 128;
  const int page_size = 16;  // Qwen4-Exp: 64 / compress_ratio 4
  const int pages = 32;
  const int max_pages = 8;
  const int max_model_len = 256;

  const std::vector<uint16_t> q = RandBf16(rng, static_cast<size_t>(batch) * heads * head_dim);
  const std::vector<uint16_t> k_cache = RandBf16(rng, static_cast<size_t>(pages) * page_size * head_dim);
  std::vector<int32_t> page_table(static_cast<size_t>(batch) * max_pages);
  std::vector<int32_t> context_lens(batch);
  for (int b = 0; b < batch; ++b) {
    for (int p = 0; p < max_pages; ++p) {
      page_table[static_cast<size_t>(b) * max_pages + p] = rng.NextInt(0, pages - 1);
    }
    context_lens[b] = rng.NextInt(1, max_pages * page_size);
  }

  QsaTestStream stream;
  DevBuf dq(q.size() * 2), dkc(k_cache.size() * 2), dpt(page_table.size() * 4), dcl(batch * 4);
  DevBuf dlogits(static_cast<size_t>(batch) * max_model_len * 4);
  dq.Upload(q.data(), q.size() * 2);
  dkc.Upload(k_cache.data(), k_cache.size() * 2);
  dpt.Upload(page_table.data(), page_table.size() * 4);
  dcl.Upload(context_lens.data(), context_lens.size() * 4);
  // Pre-fill with -inf: untouched columns must stay -inf.
  {
    std::vector<float> neg(static_cast<size_t>(batch) * max_model_len, -std::numeric_limits<float>::infinity());
    dlogits.Upload(neg.data(), neg.size() * 4);
  }

  Singleton<TritonQsaWrapper>::GetInstance()->InvokeQsaMqaDecode(dq.ptr(), dkc.ptr(), dpt.ptr(), dcl.ptr(),
                                                                 dlogits.ptr(), batch, pages, max_pages, max_model_len,
                                                                 heads, head_dim, page_size, stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess) << cudaGetErrorString(cudaGetLastError());

  WriteU16("mqa_decode.q.bin", q);
  WriteU16("mqa_decode.k_cache.bin", k_cache);
  WriteI32("mqa_decode.page_table.bin", page_table);
  WriteI32("mqa_decode.context_lens.bin", context_lens);
  const auto raw = dlogits.Download(static_cast<size_t>(batch) * max_model_len * 4);
  WriteF32("mqa_decode.logits.bin", std::vector<float>(reinterpret_cast<const float*>(raw.data()),
                                                       reinterpret_cast<const float*>(raw.data()) +
                                                           static_cast<size_t>(batch) * max_model_len));
  WriteText("mqa_decode.meta.txt", std::to_string(batch) + " " + std::to_string(pages) + " " +
                                      std::to_string(max_pages) + " " + std::to_string(max_model_len) + " " +
                                      std::to_string(heads) + " " + std::to_string(head_dim) + " " +
                                      std::to_string(page_size) + "\n");
}

// ---------------------------------------------------------------------------
// Triton expand: compressed-block top-k indices -> logical token indices.
// ---------------------------------------------------------------------------
TEST(TritonQsaWrapperTest, ExpandBlockIndices) {
  QsaTestRng rng(0x51B00004u);
  const int rows = 4;
  const int block_topk = 512;
  const int token_topk = 2048;
  const int final_topk = 2051;
  const int ratio = 4;

  // Valid blocks first, then -1 padding; lengths and query positions drive
  // the logical expansion.
  std::vector<int32_t> blocks(static_cast<size_t>(rows) * block_topk);
  std::vector<int32_t> qpos(rows), seqlens(rows);
  for (int r = 0; r < rows; ++r) {
    const int valid = rng.NextInt(1, 300);
    for (int i = 0; i < block_topk; ++i) {
      blocks[static_cast<size_t>(r) * block_topk + i] = i < valid ? rng.NextInt(0, 1000) : -1;
    }
    seqlens[r] = rng.NextInt(64, 4096);
    qpos[r] = seqlens[r] - 1;  // decode-style query position
  }

  QsaTestStream stream;
  DevBuf db(blocks.size() * 4), dp(rows * 4), ds(rows * 4), dout(static_cast<size_t>(rows) * final_topk * 4);
  db.Upload(blocks.data(), blocks.size() * 4);
  dp.Upload(qpos.data(), qpos.size() * 4);
  ds.Upload(seqlens.data(), seqlens.size() * 4);

  Singleton<TritonQsaWrapper>::GetInstance()->InvokeQsaExpandBlockIndices(db.ptr(), dp.ptr(), ds.ptr(), dout.ptr(),
                                                                          rows, stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess) << cudaGetErrorString(cudaGetLastError());

  WriteI32("expand.blocks.bin", blocks);
  WriteI32("expand.qpos.bin", qpos);
  WriteI32("expand.seqlens.bin", seqlens);
  const auto raw = dout.Download(static_cast<size_t>(rows) * final_topk * 4);
  WriteI32("expand.out.bin", std::vector<int32_t>(reinterpret_cast<const int32_t*>(raw.data()),
                                                  reinterpret_cast<const int32_t*>(raw.data()) +
                                                      static_cast<size_t>(rows) * final_topk));
  WriteText("expand.meta.txt", std::to_string(rows) + " " + std::to_string(block_topk) + " " +
                                   std::to_string(final_topk) + " " + std::to_string(ratio) + "\n");
}

// ---------------------------------------------------------------------------
// Triton decode FA2 packing triple: valid counts, prefix sum, KV gather.
// ---------------------------------------------------------------------------
TEST(TritonQsaWrapperTest, Fa2Packing) {
  QsaTestRng rng(0x51B00005u);
  const int batch = 3;
  const int final_topk = 2051;
  const int kv_heads = 2;
  const int head_dim = 256;
  const int req_stride = 4096;
  const int cache_slots = 1024;

  std::vector<int32_t> seq_lens(batch), req_indices(batch), cu_k(batch + 1);
  for (int b = 0; b < batch; ++b) {
    seq_lens[b] = rng.NextInt(64, 2048);
    req_indices[b] = b;  // trivial identity mapping
  }
  std::vector<int32_t> indices(static_cast<size_t>(batch) * final_topk);
  for (int b = 0; b < batch; ++b) {
    // Valid logical positions first (< seq_lens[b]), then -1 pad. Positions
    // may repeat (block expansion) and need not be sorted.
    const int valid = rng.NextInt(1, final_topk);
    for (int i = 0; i < final_topk; ++i) {
      indices[static_cast<size_t>(b) * final_topk + i] =
          i < valid ? rng.NextInt(0, seq_lens[b] - 1) : -1;
    }
  }
  // req_to_token: logical position -> cache slot.
  std::vector<int32_t> req_to_token(static_cast<size_t>(batch) * req_stride, -1);
  for (int b = 0; b < batch; ++b) {
    for (int p = 0; p < seq_lens[b]; ++p) {
      req_to_token[static_cast<size_t>(b) * req_stride + p] = rng.NextInt(0, cache_slots - 1);
    }
  }
  const std::vector<uint16_t> k_cache = RandBf16(rng, static_cast<size_t>(cache_slots) * kv_heads * head_dim);
  const std::vector<uint16_t> v_cache = RandBf16(rng, static_cast<size_t>(cache_slots) * kv_heads * head_dim);

  QsaTestStream stream;
  DevBuf dsl(batch * 4), dri(batch * 4), didx(indices.size() * 4), dcu(batch * 4), dcuk((batch + 1) * 4);
  DevBuf dr2t(req_to_token.size() * 4), dkc(k_cache.size() * 2), dvc(v_cache.size() * 2);
  // Packed K/V hold up to batch * final_topk gathered rows.
  const size_t packed_elems = static_cast<size_t>(batch) * final_topk * kv_heads * head_dim;
  DevBuf dok(packed_elems * 2), dov(packed_elems * 2);
  dsl.Upload(seq_lens.data(), seq_lens.size() * 4);
  dri.Upload(req_indices.data(), req_indices.size() * 4);
  didx.Upload(indices.data(), indices.size() * 4);
  dr2t.Upload(req_to_token.data(), req_to_token.size() * 4);
  dkc.Upload(k_cache.data(), k_cache.size() * 2);
  dvc.Upload(v_cache.data(), v_cache.size() * 2);

  auto wrapper = Singleton<TritonQsaWrapper>::GetInstance();
  wrapper->InvokeQsaFa2ValidCounts(dsl.ptr(), didx.ptr(), dcu.ptr(), batch, stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess)
      << "valid_counts: " << cudaGetErrorString(cudaGetLastError());
  const auto counts_raw = dcu.Download(batch * 4);
  WriteI32("fa2.counts.bin", std::vector<int32_t>(reinterpret_cast<const int32_t*>(counts_raw.data()),
                                                  reinterpret_cast<const int32_t*>(counts_raw.data()) + batch));

  wrapper->InvokeQsaFa2PrefixSum(dcu.ptr(), dcuk.ptr(), batch, stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess)
      << "prefix_sum: " << cudaGetErrorString(cudaGetLastError());
  const auto curaw = dcuk.Download((batch + 1) * 4);
  WriteI32("fa2.cu_k.bin", std::vector<int32_t>(reinterpret_cast<const int32_t*>(curaw.data()),
                                                reinterpret_cast<const int32_t*>(curaw.data()) + batch + 1));

  wrapper->InvokeQsaCompactKv(dkc.ptr(), dvc.ptr(), dr2t.ptr(), dri.ptr(), didx.ptr(), dsl.ptr(), dcuk.ptr(), dok.ptr(),
                             dov.ptr(), batch, kv_heads, req_stride, stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess)
      << "compact_kv: " << cudaGetErrorString(cudaGetLastError());

  WriteI32("fa2.seq_lens.bin", seq_lens);
  WriteI32("fa2.indices.bin", indices);
  WriteI32("fa2.req_to_token.bin", req_to_token);
  WriteU16("fa2.k_cache.bin", k_cache);
  WriteU16("fa2.v_cache.bin", v_cache);
  const auto okraw = dok.Download(packed_elems * 2);
  WriteU16("fa2.packed_k.bin", std::vector<uint16_t>(reinterpret_cast<const uint16_t*>(okraw.data()),
                                                     reinterpret_cast<const uint16_t*>(okraw.data()) +
                                                         packed_elems));
  const auto ovraw = dov.Download(packed_elems * 2);
  WriteU16("fa2.packed_v.bin", std::vector<uint16_t>(reinterpret_cast<const uint16_t*>(ovraw.data()),
                                                     reinterpret_cast<const uint16_t*>(ovraw.data()) +
                                                         packed_elems));
  WriteText("fa2.meta.txt", std::to_string(batch) + " " + std::to_string(final_topk) + " " +
                                std::to_string(kv_heads) + " " + std::to_string(head_dim) + "\n");
}

// ---------------------------------------------------------------------------
// Triton sparse GQA prefill (no prefix): softmax(Q_sel K^T / scale) V over
// each query token's selected packed rows. Qwen4-Exp head geometry: 24 q
// heads, 2 kv heads, head_dim 256 (group 12 -> BLOCK_M 16).
// ---------------------------------------------------------------------------
TEST(TritonQsaWrapperTest, SparseGqaPrefill) {
  QsaTestRng rng(0x51B00006u);
  const int batch = 2;
  const int total_q = 64;
  const int kv_rows = 64;  // packed rows: request r owns [cu[r], cu[r+1])
  const int q_heads = 24;
  const int kv_heads = 2;
  const int head_dim = 256;
  const int final_topk = 2051;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  std::vector<int32_t> cu_seqlens = {0, 40, total_q};
  const int max_query_len = 40;

  const std::vector<uint16_t> q = RandBf16(rng, static_cast<size_t>(total_q) * q_heads * head_dim);
  const std::vector<uint16_t> k = RandBf16(rng, static_cast<size_t>(kv_rows) * kv_heads * head_dim);
  const std::vector<uint16_t> v = RandBf16(rng, static_cast<size_t>(kv_rows) * kv_heads * head_dim);
  // Indices are request-local (the kernel offsets them by cu_seqlens[r]);
  // the causal rule row_topk = min(topk, rel+1) reads only the first rel+1
  // slots, so valid entries must sit in [0, len_r).
  std::vector<int32_t> indices(static_cast<size_t>(total_q) * final_topk);
  for (int r = 0; r < batch; ++r) {
    const int len = cu_seqlens[r + 1] - cu_seqlens[r];
    for (int t = cu_seqlens[r]; t < cu_seqlens[r + 1]; ++t) {
      const int valid = rng.NextInt(1, len);
      for (int i = 0; i < final_topk; ++i) {
        indices[static_cast<size_t>(t) * final_topk + i] = i < valid ? rng.NextInt(0, len - 1) : -1;
      }
    }
  }

  QsaTestStream stream;
  DevBuf dq(q.size() * 2), dk(k.size() * 2), dv(v.size() * 2);
  DevBuf didx(indices.size() * 4), dcu(cu_seqlens.size() * 4), dout(q.size() * 2);
  dq.Upload(q.data(), q.size() * 2);
  dk.Upload(k.data(), k.size() * 2);
  dv.Upload(v.data(), v.size() * 2);
  didx.Upload(indices.data(), indices.size() * 4);
  dcu.Upload(cu_seqlens.data(), cu_seqlens.size() * 4);

  Singleton<TritonQsaWrapper>::GetInstance()->InvokeQsaSparseGqaPrefill(
      dq.ptr(), dk.ptr(), dv.ptr(), dout.ptr(), didx.ptr(), dcu.ptr(), scale, total_q, max_query_len, batch, q_heads,
      kv_heads, stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess) << cudaGetErrorString(cudaGetLastError());

  WriteU16("sgqa.q.bin", q);
  WriteU16("sgqa.k.bin", k);
  WriteU16("sgqa.v.bin", v);
  WriteI32("sgqa.indices.bin", indices);
  WriteI32("sgqa.cu.bin", cu_seqlens);
  const auto raw = dout.Download(q.size() * 2);
  WriteU16("sgqa.out.bin", std::vector<uint16_t>(reinterpret_cast<const uint16_t*>(raw.data()),
                                                 reinterpret_cast<const uint16_t*>(raw.data()) + q.size()));
  WriteText("sgqa.meta.txt", std::to_string(total_q) + " " + std::to_string(kv_rows) + " " +
                                 std::to_string(q_heads) + " " + std::to_string(kv_heads) + " " +
                                 std::to_string(head_dim) + " " + std::to_string(max_query_len) + "\n");
}

// ---------------------------------------------------------------------------
// Triton sparse GQA chunked prefill (cached prefix): K/V are the full-context
// packed rows, windowed per request by cu_k / kv_lens.
// ---------------------------------------------------------------------------
TEST(TritonQsaWrapperTest, SparseGqaChunkPrefill) {
  QsaTestRng rng(0x51B00007u);
  const int batch = 2;
  const int total_q = 8;
  const int kv_rows = 128;  // full-context packed rows
  const int q_heads = 24;
  const int kv_heads = 2;
  const int head_dim = 256;
  const int final_topk = 2051;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  std::vector<int32_t> cu_q = {0, 5, total_q};
  std::vector<int32_t> cu_k = {0, 77, kv_rows};
  std::vector<int32_t> kv_lens = {77, kv_rows - 77};
  const int max_query_len = 5;

  const std::vector<uint16_t> q = RandBf16(rng, static_cast<size_t>(total_q) * q_heads * head_dim);
  const std::vector<uint16_t> k = RandBf16(rng, static_cast<size_t>(kv_rows) * kv_heads * head_dim);
  const std::vector<uint16_t> v = RandBf16(rng, static_cast<size_t>(kv_rows) * kv_heads * head_dim);
  // Indices are request-local within [0, kv_len): the kernel bases K/V at
  // cu_k[batch] and treats an index as an offset from there.
  std::vector<int32_t> indices(static_cast<size_t>(total_q) * final_topk);
  for (int t = 0; t < total_q; ++t) {
    const int req = t < cu_q[1] ? 0 : 1;
    const int len = kv_lens[req];
    const int valid = rng.NextInt(1, len);
    for (int i = 0; i < final_topk; ++i) {
      indices[static_cast<size_t>(t) * final_topk + i] = i < valid ? rng.NextInt(0, len - 1) : -1;
    }
  }

  QsaTestStream stream;
  DevBuf dq(q.size() * 2), dk(k.size() * 2), dv(v.size() * 2);
  DevBuf didx(indices.size() * 4), dcuq(cu_q.size() * 4), dcuk(cu_k.size() * 4), dkl(kv_lens.size() * 4);
  DevBuf dout(q.size() * 2);
  dq.Upload(q.data(), q.size() * 2);
  dk.Upload(k.data(), k.size() * 2);
  dv.Upload(v.data(), v.size() * 2);
  didx.Upload(indices.data(), indices.size() * 4);
  dcuq.Upload(cu_q.data(), cu_q.size() * 4);
  dcuk.Upload(cu_k.data(), cu_k.size() * 4);
  dkl.Upload(kv_lens.data(), kv_lens.size() * 4);

  Singleton<TritonQsaWrapper>::GetInstance()->InvokeQsaSparseGqaChunkPrefill(
      dq.ptr(), dk.ptr(), dv.ptr(), dout.ptr(), didx.ptr(), dcuq.ptr(), dcuk.ptr(), dkl.ptr(), scale, total_q,
      max_query_len, batch, q_heads, kv_heads, stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess) << cudaGetErrorString(cudaGetLastError());

  WriteU16("sgqac.q.bin", q);
  WriteU16("sgqac.k.bin", k);
  WriteU16("sgqac.v.bin", v);
  WriteI32("sgqac.indices.bin", indices);
  WriteI32("sgqac.cu_q.bin", cu_q);
  WriteI32("sgqac.cu_k.bin", cu_k);
  WriteI32("sgqac.kv_lens.bin", kv_lens);
  const auto raw = dout.Download(q.size() * 2);
  WriteU16("sgqac.out.bin", std::vector<uint16_t>(reinterpret_cast<const uint16_t*>(raw.data()),
                                                  reinterpret_cast<const uint16_t*>(raw.data()) + q.size()));
  WriteText("sgqac.meta.txt", std::to_string(total_q) + " " + std::to_string(kv_rows) + " " +
                                  std::to_string(q_heads) + " " + std::to_string(kv_heads) + " " +
                                  std::to_string(head_dim) + " " + std::to_string(max_query_len) + "\n");
}

}  // namespace
}  // namespace ksana_llm
