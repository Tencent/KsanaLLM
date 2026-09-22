/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "test.h"

#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/kpool_kernel_wrapper.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

// Geometry mirrors kpool_*_creator.sh (PS=4, TS=5, SPP=64, PGS=64, HD=128).
// Every invocation below must match the AOT cubin ABI (param count/order);
// a drift is what this test catches. Data is left zeroed: these are launch
// and ABI tests, like kda_kernel_wrapper_test.cpp.
constexpr int kPoolSize = 4;
constexpr int kTailSize = 5;
constexpr int kSlotsPerPage = 64;
constexpr int kHeadDim = 128;
// Page pitch in elements: slots_per_page * (head_dim fp8 + 1 fp32 scale).
constexpr int kBufNumelPerPage = kSlotsPerPage * (kHeadDim + 4);
constexpr size_t kBf16Bytes = 2;
constexpr size_t kFp32Bytes = 4;
constexpr size_t kInt32Bytes = 4;

std::string KernelsDir() { return Singleton<TritonWrapper>::GetInstance()->GetKernelsDir(); }

// Artifacts live in per-job subdirectories (kpool_decode_update/,
// kpool_assemble_scatter/, ...); search them all like ResolveKernelArtifact.
bool HasArtifact(const std::string& stem) {
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(KernelsDir(), ec)) {
    if (entry.is_directory() && std::filesystem::is_regular_file(entry.path() / (stem + ".cubin")) &&
        std::filesystem::is_regular_file(entry.path() / (stem + ".json"))) {
      return true;
    }
  }
  return false;
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t bytes) : bytes_(bytes) {
    CUDA_CHECK(cudaMalloc(&data_, bytes_));
    CUDA_CHECK(cudaMemset(data_, 0, bytes_));
  }

  ~DeviceBuffer() {
    if (data_ != nullptr) cudaFree(data_);
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  template <typename T>
  T* As() const {
    return static_cast<T*>(data_);
  }

  template <typename T>
  void Upload(const std::vector<T>& host) {
    ASSERT_LE(host.size() * sizeof(T), bytes_);
    CUDA_CHECK(cudaMemcpy(data_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }

  void* data() const { return data_; }

  template <typename T>
  std::vector<T> Download() const {
    std::vector<T> result(bytes_ / sizeof(T));
    CUDA_CHECK(cudaMemcpy(result.data(), data_, bytes_, cudaMemcpyDeviceToHost));
    return result;
  }

 private:
  void* data_{nullptr};
  size_t bytes_{0};
};

KpoolGeometry MakeGeometry() { return {kPoolSize, kTailSize, kHeadDim, kSlotsPerPage, kBufNumelPerPage}; }

}  // namespace

class KpoolKernelWrapperTest : public testing::Test {
 protected:
  void SetUp() override {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    int device = 0;
    int major = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9) {
      GTEST_SKIP() << "kpool AOT cubins target SM90; skipping on compute capability " << major;
    }
    const bool has_all =
        HasArtifact("_kpool_decode_update_and_maybe_write_cache_kernel_PS_4_TS_5_SPP_64_PGS_64_HD_128_PT_0_RS_1") &&
        HasArtifact("_kpool_assemble_softmax_rotate_write_cache_kernel_PS_4_TS_5_SPP_64_HD_128_PT_0_RS_1_HWM_0") &&
        HasArtifact("_scatter_kpool_tail_updates_kernel_PS_4_TS_5_HD_128");
    ASSERT_TRUE(has_all) << "Required kpool AOT artifacts not found under " << KernelsDir();
  }

  void TearDown() override {
    if (stream_ != nullptr) {
      cudaStreamSynchronize(stream_);
      cudaStreamDestroy(stream_);
    }
  }

  void ExpectLaunchOk(const std::function<void()>& launch) {
    launch();
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  }

  cudaStream_t stream_{nullptr};
};

// Decode update with two requests. Request 0 (seq_len=4) has the pool closing
// (slot == POOL_SIZE-1) and exercises the FP8 quant + cache-write branch;
// request 1 (seq_len=1) only writes its tail slot.
TEST_F(KpoolKernelWrapperTest, DecodeUpdateLaunches) {
  constexpr int kBatch = 2;
  constexpr int kReqPoolSize = 2;
  constexpr int kBlockTableCols = 2;

  DeviceBuffer buf(static_cast<size_t>(kBatch) * kBufNumelPerPage);
  DeviceBuffer tail_k(static_cast<size_t>(kReqPoolSize) * kTailSize * kHeadDim * kBf16Bytes);
  DeviceBuffer tail_score(static_cast<size_t>(kReqPoolSize) * kTailSize * kHeadDim * kBf16Bytes);
  DeviceBuffer key(static_cast<size_t>(kBatch) * kHeadDim * kBf16Bytes);
  DeviceBuffer slot_score(static_cast<size_t>(kBatch) * kHeadDim * kBf16Bytes);
  DeviceBuffer ape(static_cast<size_t>(kPoolSize) * kHeadDim * kFp32Bytes);
  DeviceBuffer block_tables(static_cast<size_t>(kBatch) * kBlockTableCols * kInt32Bytes);
  DeviceBuffer req_pool_indices(kBatch * kInt32Bytes);
  DeviceBuffer seq_lens(kBatch * kInt32Bytes);
  block_tables.Upload<int32_t>({{1, 0}});
  req_pool_indices.Upload<int32_t>({{0, 1}});
  seq_lens.Upload<int32_t>({{kPoolSize, 1}});

  KpoolDecodeUpdateParams params;
  params.buf = buf.data();
  params.tail = {tail_k.data(), tail_score.data(), kTailSize * kHeadDim, kHeadDim};
  params.key = key.As<__nv_bfloat16>();
  params.slot_score = slot_score.As<__nv_bfloat16>();
  params.ape = ape.As<float>();
  params.block_tables = block_tables.As<int32_t>();
  params.req_pool_indices = req_pool_indices.As<int32_t>();
  params.seq_lens = seq_lens.As<int32_t>();
  params.block_tables_stride0 = kBlockTableCols;
  params.block_tables_stride1 = 1;
  params.req_pool_size = kReqPoolSize;
  params.block_table_cols = kBlockTableCols;
  params.batch = kBatch;
  params.pool = MakeGeometry();

  ExpectLaunchOk([&] { InvokeKpoolDecodeUpdate(params, stream_); });
}

// Empty batch: the wrapper must return without touching TritonWrapper (and
// without throwing on missing artifacts of other geometries).
TEST_F(KpoolKernelWrapperTest, DecodeUpdateEmptyBatchIsNoop) {
  KpoolDecodeUpdateParams params;
  params.batch = 0;
  params.pool = MakeGeometry();
  ExpectLaunchOk([&] { InvokeKpoolDecodeUpdate(params, stream_); });
}

// Assemble + tail-scatter for one pool spanning tail slots and chunk rows:
// row 0 completes its pool (n_from_tail=2, two fresh chunk tokens), row 1
// scatters 2 residual chunk tokens into its tail ring.
TEST_F(KpoolKernelWrapperTest, AssembleScatterLaunches) {
  constexpr int kChunkTokens = 4;
  constexpr int kReqPoolSize = 2;
  constexpr int kNPools = 1;
  constexpr int kNRows = 1;

  DeviceBuffer buf(static_cast<size_t>(kNPools) * kBufNumelPerPage);
  DeviceBuffer chunk_k(static_cast<size_t>(kChunkTokens) * kHeadDim * kBf16Bytes);
  DeviceBuffer chunk_score(static_cast<size_t>(kChunkTokens) * kHeadDim * kBf16Bytes);
  DeviceBuffer tail_k(static_cast<size_t>(kReqPoolSize) * kTailSize * kHeadDim * kBf16Bytes);
  DeviceBuffer tail_score(static_cast<size_t>(kReqPoolSize) * kTailSize * kHeadDim * kBf16Bytes);
  DeviceBuffer ape(static_cast<size_t>(kPoolSize) * kHeadDim * kFp32Bytes);
  DeviceBuffer req_pool_idx(kNPools * kInt32Bytes);
  DeviceBuffer n_from_tail(kNPools * kInt32Bytes);
  DeviceBuffer chunk_src_start(kNPools * kInt32Bytes);
  DeviceBuffer tail_logical_base(kNPools * kInt32Bytes);
  DeviceBuffer loc(kNPools * kInt32Bytes);
  req_pool_idx.Upload<int32_t>({{0}});
  n_from_tail.Upload<int32_t>({{2}});
  chunk_src_start.Upload<int32_t>({{0}});
  tail_logical_base.Upload<int32_t>({{0}});
  loc.Upload<int32_t>({{0}});  // page 0, slot 0; buf contains exactly one page.

  KpoolAssembleScatterParams assemble;
  assemble.buf = buf.data();
  assemble.chunk = {chunk_k.data(), chunk_score.data()};
  assemble.tail = {tail_k.data(), tail_score.data(), kTailSize * kHeadDim, kHeadDim};
  assemble.ape = ape.As<float>();
  assemble.req_pool_idx = req_pool_idx.As<int32_t>();
  assemble.n_from_tail = n_from_tail.As<int32_t>();
  assemble.chunk_src_start = chunk_src_start.As<int32_t>();
  assemble.tail_logical_base = tail_logical_base.As<int32_t>();
  assemble.loc = loc.As<int32_t>();
  assemble.write_mask = nullptr;  // HWM=0 artifact
  assemble.n_pools = kNPools;
  assemble.pool = MakeGeometry();
  ExpectLaunchOk([&] { InvokeKpoolAssembleScatter(assemble, stream_); });

  DeviceBuffer dst_logical_start(kNRows * kInt32Bytes);
  DeviceBuffer n_write(kNRows * kInt32Bytes);
  dst_logical_start.Upload<int32_t>({{0}});
  n_write.Upload<int32_t>({{2}});

  KpoolScatterTailUpdatesParams scatter;
  scatter.chunk = {chunk_k.data(), chunk_score.data()};
  scatter.tail = {tail_k.data(), tail_score.data(), kTailSize * kHeadDim, kHeadDim};
  scatter.req_pool_idx = req_pool_idx.As<int32_t>();
  scatter.dst_logical_start = dst_logical_start.As<int32_t>();
  scatter.chunk_src_start = chunk_src_start.As<int32_t>();
  scatter.n_write = n_write.As<int32_t>();
  scatter.n_rows = kNRows;
  scatter.pool = MakeGeometry();
  ExpectLaunchOk([&] { InvokeScatterKpoolTailUpdates(scatter, stream_); });
}

// Empty plans: both wrappers must return without launching.
TEST_F(KpoolKernelWrapperTest, AssembleScatterEmptyPlansAreNoop) {
  KpoolWriteTailParams fused;
  fused.batch = 0;
  ExpectLaunchOk([&] { InvokeKpoolWriteTailAndMaybeCompress(fused, stream_); });

  KpoolAssembleScatterParams assemble;
  assemble.n_pools = 0;
  assemble.pool = MakeGeometry();
  ExpectLaunchOk([&] { InvokeKpoolAssembleScatter(assemble, stream_); });

  KpoolScatterTailUpdatesParams scatter;
  scatter.n_rows = 0;
  scatter.pool = MakeGeometry();
  ExpectLaunchOk([&] { InvokeScatterKpoolTailUpdates(scatter, stream_); });
}

// End-to-end decode values: request 0 closes its pool with all-zero scores,
// so the pooled K is 0 and the written FP8 scale must be the kernel's floor
// absmax (1e-4 / 448) rounded up to a power of two (ROUND_SCALE): 2^-22.
// Checks the cache write landed at the expected slot.
TEST_F(KpoolKernelWrapperTest, DecodeUpdateWritesCacheScaleFloor) {
  constexpr int kBatch = 1;
  constexpr int kReqPoolSize = 1;
  constexpr int kBlockTableCols = 1;

  DeviceBuffer buf(static_cast<size_t>(kBatch) * kBufNumelPerPage);
  DeviceBuffer tail_k(static_cast<size_t>(kReqPoolSize) * kTailSize * kHeadDim * kBf16Bytes);
  DeviceBuffer tail_score(static_cast<size_t>(kReqPoolSize) * kTailSize * kHeadDim * kBf16Bytes);
  DeviceBuffer key(static_cast<size_t>(kBatch) * kHeadDim * kBf16Bytes);
  DeviceBuffer slot_score(static_cast<size_t>(kBatch) * kHeadDim * kBf16Bytes);
  DeviceBuffer ape(static_cast<size_t>(kPoolSize) * kHeadDim * kFp32Bytes);
  DeviceBuffer block_tables(static_cast<size_t>(kBatch) * kBlockTableCols * kInt32Bytes);
  DeviceBuffer req_pool_indices(kBatch * kInt32Bytes);
  DeviceBuffer seq_lens(kBatch * kInt32Bytes);
  block_tables.Upload<int32_t>({{0}});
  req_pool_indices.Upload<int32_t>({{0}});
  seq_lens.Upload<int32_t>({{kPoolSize}});

  KpoolDecodeUpdateParams params;
  params.buf = buf.data();
  params.tail = {tail_k.data(), tail_score.data(), kTailSize * kHeadDim, kHeadDim};
  params.key = key.As<__nv_bfloat16>();
  params.slot_score = slot_score.As<__nv_bfloat16>();
  params.ape = ape.As<float>();
  params.block_tables = block_tables.As<int32_t>();
  params.req_pool_indices = req_pool_indices.As<int32_t>();
  params.seq_lens = seq_lens.As<int32_t>();
  params.block_tables_stride0 = kBlockTableCols;
  params.block_tables_stride1 = 1;
  params.req_pool_size = kReqPoolSize;
  params.block_table_cols = kBlockTableCols;
  params.batch = kBatch;
  params.pool = MakeGeometry();

  InvokeKpoolDecodeUpdate(params, stream_);
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

  // Scale region: page 0, slots_per_page fp32 scales after the fp8 K region.
  // Zero scores + zero ape => uniform softmax => pooled K = 0 => absmax floored
  // at 1e-4, scale = exp2(ceil(log2(1e-4 / 448))) = 2^-22.
  const float* scales = static_cast<const float*>(buf.data()) + kSlotsPerPage * kHeadDim / 4;
  std::vector<float> host_scale(1);
  CUDA_CHECK(cudaMemcpy(host_scale.data(), scales, sizeof(float), cudaMemcpyDeviceToHost));
  EXPECT_FLOAT_EQ(host_scale[0], 0x1p-22f);
}

TEST_F(KpoolKernelWrapperTest, Frozen84CasesMatchFp64OracleAndRawTailExactly) {
  constexpr int batch = 4;
  constexpr int dim = 128;
  constexpr int pitch = 64 * (dim + 4) + 256;  // runtime page pitch includes other layer storage
  const std::vector<int32_t> blocks{9, 2, 7, 4, 5, 6, 3, 8};
  const std::vector<int32_t> slots{0, 1, 2, 3};
  auto pattern = [](size_t count, int shift, int modulus, float divisor) {
    std::vector<__nv_bfloat16> result(count);
    for (size_t i = 0; i < count; ++i)
      result[i] = __float2bfloat16((static_cast<int>((i * 17 + shift) % modulus) - modulus / 2) / divisor);
    return result;
  };
  auto upload_ints = [](const std::vector<int32_t>& values) {
    auto buffer = std::make_unique<DeviceBuffer>(std::max<size_t>(values.size(), 1) * sizeof(int32_t));
    buffer->Upload(values);
    return buffer;
  };
  for (int p = 1; p <= 6; ++p) {
    const int ring = 3 + p;
    const auto suffix = "PS_4_TS_" + std::to_string(ring);
    ASSERT_TRUE(
        HasArtifact("_kpool_decode_update_and_maybe_write_cache_kernel_" + suffix + "_SPP_64_PGS_64_HD_128_PT_0_RS_1"));
    ASSERT_TRUE(
        HasArtifact("_kpool_assemble_softmax_rotate_write_cache_kernel_" + suffix + "_SPP_64_HD_128_PT_0_RS_1_HWM_0"));
    ASSERT_TRUE(HasArtifact("_scatter_kpool_tail_updates_kernel_" + suffix + "_HD_128"));
    for (int e = 1; e <= p; ++e) {
      for (const auto* variant : {"zero", "uniform", "pattern", "dominant"}) {
        SCOPED_TRACE("P=" + std::to_string(p) + " E=" + std::to_string(e) + " variant=" + variant);
        auto tail = pattern(batch * ring * dim, 11, 127, 16);
        auto tail_scores = pattern(batch * ring * dim, 7, 37, 16);
        auto chunk = pattern(batch * e * dim, 19, 127, 16);
        auto scores = pattern(batch * e * dim, 5, 37, 16);
        const auto ape_bf16 = pattern(4 * dim, 3, 29, 32);
        std::vector<float> ape(4 * dim);
        for (size_t i = 0; i < ape.size(); ++i) ape[i] = __bfloat162float(ape_bf16[i]);
        const std::string mode(variant);
        if (mode == "zero") {
          std::fill(tail.begin(), tail.end(), __float2bfloat16(0));
          std::fill(chunk.begin(), chunk.end(), __float2bfloat16(0));
        }
        if (mode == "zero" || mode == "uniform") {
          std::fill(tail_scores.begin(), tail_scores.end(), __float2bfloat16(0));
          std::fill(scores.begin(), scores.end(), __float2bfloat16(0));
          std::fill(ape.begin(), ape.end(), 0);
        }
        if (mode == "dominant") {
          for (auto& value : tail_scores) value = __float2bfloat16(__bfloat162float(value) * 32);
          for (auto& value : scores) value = __float2bfloat16(__bfloat162float(value) * 32);
        }
        DeviceBuffer decode_cache(10 * pitch), assemble_cache(10 * pitch);
        const std::vector<uint8_t> sentinel(10 * pitch, 165);
        decode_cache.Upload(sentinel);
        assemble_cache.Upload(sentinel);
        DeviceBuffer decode_tail(tail.size() * 2), decode_score(tail.size() * 2);
        DeviceBuffer assemble_tail(tail.size() * 2), assemble_score(tail.size() * 2);
        decode_tail.Upload(tail);
        assemble_tail.Upload(tail);
        decode_score.Upload(tail_scores);
        assemble_score.Upload(tail_scores);
        DeviceBuffer chunk_device(chunk.size() * 2), score_device(scores.size() * 2), ape_device(ape.size() * 4);
        chunk_device.Upload(chunk);
        score_device.Upload(scores);
        ape_device.Upload(ape);
        auto block_device = upload_ints(blocks);
        auto slot_device = upload_ints(slots);
        const KpoolGeometry geometry{4, ring, dim, 64, pitch};
        for (int token = 0; token < e; ++token) {
          std::vector<__nv_bfloat16> key(batch * dim), score(batch * dim);
          std::vector<int32_t> seq(batch);
          for (int req = 0; req < batch; ++req) {
            std::copy_n(chunk.begin() + (req * e + token) * dim, dim, key.begin() + req * dim);
            std::copy_n(scores.begin() + (req * e + token) * dim, dim, score.begin() + req * dim);
            seq[req] = 252 + req + token + 1;
          }
          DeviceBuffer key_device(key.size() * 2), current_score(score.size() * 2);
          key_device.Upload(key);
          current_score.Upload(score);
          auto seq_device = upload_ints(seq);
          KpoolDecodeUpdateParams params;
          params.buf = decode_cache.data();
          params.tail = {decode_tail.data(), decode_score.data(), ring * dim, dim};
          params.key = key_device.data();
          params.slot_score = current_score.data();
          params.ape = ape_device.data();
          params.block_tables = block_device->data();
          params.req_pool_indices = slot_device->data();
          params.seq_lens = seq_device->data();
          params.block_tables_stride0 = 2;
          params.block_table_cols = 2;
          params.req_pool_size = batch;
          params.batch = batch;
          params.pool = geometry;
          ExpectLaunchOk([&] { InvokeKpoolDecodeUpdate(params, stream_); });
        }
        std::vector<int32_t> reqs, n_tail, srcs, bases, locs, tail_reqs, tail_dst, tail_src, tail_n;
        auto expected_cache = sentinel;
        auto expected_tail = tail;
        auto expected_score = tail_scores;
        for (int req = 0; req < batch; ++req) {
          const int prefix = 252 + req;
          for (int token = 0; token < e; ++token) {
            std::copy_n(chunk.begin() + (req * e + token) * dim, dim,
                        expected_tail.begin() + (req * ring + (prefix + token) % ring) * dim);
            std::copy_n(scores.begin() + (req * e + token) * dim, dim,
                        expected_score.begin() + (req * ring + (prefix + token) % ring) * dim);
          }
          const int first = prefix % 4;
          for (int pool = prefix / 4; pool < (prefix + e) / 4; ++pool) {
            const int historical = pool == prefix / 4 ? first : 0;
            const int source = req * e + std::max(pool * 4 - prefix, 0);
            const int loc = blocks[req * 2 + pool / 64] * 64 + pool % 64;
            reqs.push_back(req);
            n_tail.push_back(historical);
            srcs.push_back(source);
            bases.push_back(pool * 4);
            locs.push_back(loc);
            std::vector<float> pooled(dim);
            float absmax = 1e-4f;
            for (int channel = 0; channel < dim; ++channel) {
              double keys[4], logits[4];
              double max_logit = -INFINITY;
              for (int offset = 0; offset < 4; ++offset) {
                const bool history = offset < historical;
                const size_t index = history ? (req * ring + (pool * 4 + offset) % ring) * dim + channel
                                             : (source + offset - historical) * dim + channel;
                keys[offset] = __bfloat162float(history ? tail[index] : chunk[index]);
                logits[offset] = __bfloat162float(history ? tail_scores[index] : scores[index]) +
                                 static_cast<double>(ape[offset * dim + channel]);
                max_logit = std::max(max_logit, logits[offset]);
              }
              double numerator = 0, denominator = 0;
              for (int offset = 0; offset < 4; ++offset) {
                const double probability = std::exp(logits[offset] - max_logit);
                numerator += probability * keys[offset];
                denominator += probability;
              }
              pooled[channel] = __bfloat162float(__float2bfloat16(static_cast<float>(numerator / denominator)));
              absmax = std::max(absmax, std::abs(pooled[channel]));
            }
            const float scale = std::exp2(std::ceil(std::log2(absmax / 448.0f)));
            const int page = loc / 64, slot = loc % 64;
            for (int channel = 0; channel < dim; ++channel) {
              const __nv_fp8_e4m3 value(std::max(-448.0f, std::min(448.0f, pooled[channel] / scale)));
              expected_cache[page * pitch + slot * dim + channel] = value.__x;
            }
            std::memcpy(expected_cache.data() + page * pitch + 64 * dim + slot * 4, &scale, sizeof(scale));
          }
          for (int offset = 0; offset < e; offset += 4) {
            tail_reqs.push_back(req);
            tail_dst.push_back(prefix + offset);
            tail_src.push_back(req * e + offset);
            tail_n.push_back(std::min(4, e - offset));
          }
        }
        auto req_device = upload_ints(reqs), n_tail_device = upload_ints(n_tail), src_device = upload_ints(srcs);
        auto bases_device = upload_ints(bases), loc_device = upload_ints(locs);
        KpoolAssembleScatterParams assemble;
        assemble.buf = assemble_cache.data();
        assemble.chunk = {chunk_device.data(), score_device.data()};
        assemble.tail = {assemble_tail.data(), assemble_score.data(), ring * dim, dim};
        assemble.ape = ape_device.data();
        assemble.req_pool_idx = req_device->data();
        assemble.n_from_tail = n_tail_device->data();
        assemble.chunk_src_start = src_device->data();
        assemble.tail_logical_base = bases_device->data();
        assemble.loc = loc_device->data();
        assemble.n_pools = reqs.size();
        assemble.pool = geometry;
        ExpectLaunchOk([&] { InvokeKpoolAssembleScatter(assemble, stream_); });
        auto tail_req_device = upload_ints(tail_reqs), tail_dst_device = upload_ints(tail_dst);
        auto tail_src_device = upload_ints(tail_src), tail_n_device = upload_ints(tail_n);
        KpoolScatterTailUpdatesParams scatter;
        scatter.chunk = assemble.chunk;
        scatter.tail = assemble.tail;
        scatter.pool = geometry;
        scatter.req_pool_idx = tail_req_device->data();
        scatter.dst_logical_start = tail_dst_device->data();
        scatter.chunk_src_start = tail_src_device->data();
        scatter.n_write = tail_n_device->data();
        scatter.n_rows = tail_reqs.size();
        ExpectLaunchOk([&] { InvokeScatterKpoolTailUpdates(scatter, stream_); });
        EXPECT_EQ(decode_cache.Download<uint8_t>(), expected_cache);
        EXPECT_EQ(assemble_cache.Download<uint8_t>(), expected_cache);
        std::vector<uint8_t> expected_tail_bytes(expected_tail.size() * 2),
            expected_score_bytes(expected_score.size() * 2);
        std::memcpy(expected_tail_bytes.data(), expected_tail.data(), expected_tail_bytes.size());
        std::memcpy(expected_score_bytes.data(), expected_score.data(), expected_score_bytes.size());
        EXPECT_EQ(decode_tail.Download<uint8_t>(), expected_tail_bytes);
        EXPECT_EQ(assemble_tail.Download<uint8_t>(), expected_tail_bytes);
        EXPECT_EQ(decode_score.Download<uint8_t>(), expected_score_bytes);
        EXPECT_EQ(assemble_score.Download<uint8_t>(), expected_score_bytes);
        if (e > 1) {
          ASSERT_TRUE(HasArtifact("_kpool_write_tail_and_maybe_compress_kernel_N_" + std::to_string(e) + "_" + suffix +
                                  "_SPP_64_HD_128_RS_1"));
          // Each request owns a whole multi-layer block; use a nonzero layer
          // offset and permuted request slots to expose packed-stride assumptions.
          const int tail_stride = ring * dim * 4;
          const int layer_offset = ring * dim;
          const std::vector<int32_t> fused_slots{2, 0, 3, 1};
          std::vector<__nv_bfloat16> padded_tail(batch * tail_stride, __float2bfloat16(37));
          auto padded_score = padded_tail;
          auto expected_padded_tail = padded_tail;
          auto expected_padded_score = padded_tail;
          const int width = (p + 3) / 4;
          std::vector<int32_t> starts(batch), destinations(batch * width, -1);
          for (int b = 0; b < batch; ++b) {
            const int offset = fused_slots[b] * tail_stride + layer_offset;
            std::copy_n(tail.begin() + b * ring * dim, ring * dim, padded_tail.begin() + offset);
            std::copy_n(tail_scores.begin() + b * ring * dim, ring * dim, padded_score.begin() + offset);
            std::copy_n(expected_tail.begin() + b * ring * dim, ring * dim, expected_padded_tail.begin() + offset);
            std::copy_n(expected_score.begin() + b * ring * dim, ring * dim, expected_padded_score.begin() + offset);
            starts[b] = 252 + b;
            for (int pool = starts[b] / 4; pool < (starts[b] + e) / 4; ++pool) {
              destinations[b * width + pool - starts[b] / 4] = blocks[b * 2 + pool / 64] * 64 + pool % 64;
            }
          }
          DeviceBuffer fused_cache(sentinel.size()), fused_tail(padded_tail.size() * 2),
              fused_score(padded_score.size() * 2);
          fused_cache.Upload(sentinel);
          fused_tail.Upload(padded_tail);
          fused_score.Upload(padded_score);
          auto fused_req_device = upload_ints(fused_slots), start_device = upload_ints(starts),
               destinations_device = upload_ints(destinations);
          KpoolWriteTailParams fused;
          fused.buf = fused_cache.data();
          fused.chunk = assemble.chunk;
          fused.tail = {fused_tail.As<__nv_bfloat16>() + layer_offset, fused_score.As<__nv_bfloat16>() + layer_offset,
                        tail_stride, dim};
          fused.ape = ape_device.data();
          fused.req_pool_indices = fused_req_device->data();
          fused.write_start = start_device->data();
          fused.write_loc = destinations_device->data();
          fused.write_loc_stride = width;
          fused.batch = batch;
          fused.num_tokens = e;
          fused.pool = geometry;
          ExpectLaunchOk([&] { InvokeKpoolWriteTailAndMaybeCompress(fused, stream_); });
          EXPECT_EQ(fused_cache.Download<uint8_t>(), expected_cache);
          std::vector<uint8_t> padded_tail_bytes(padded_tail.size() * 2), padded_score_bytes(padded_score.size() * 2);
          std::memcpy(padded_tail_bytes.data(), expected_padded_tail.data(), padded_tail_bytes.size());
          std::memcpy(padded_score_bytes.data(), expected_padded_score.data(), padded_score_bytes.size());
          EXPECT_EQ(fused_tail.Download<uint8_t>(), padded_tail_bytes);
          EXPECT_EQ(fused_score.Download<uint8_t>(), padded_score_bytes);
        }
      }
    }
  }
}

// A later round must rebuild a pool from accepted raw candidates even when
// that pool was already compressed using a subsequently rejected suffix.
TEST_F(KpoolKernelWrapperTest, FusedRejectReplayMatchesSequentialDecodeForEveryAcceptance) {
  constexpr int prefix = 255;  // first pool closes on another cache-page boundary
  constexpr int dim = 128;
  constexpr int pitch = 64 * (dim + 4);
  const std::vector<int32_t> blocks{2, 0};
  auto values = [](int start, int count, int tag) {
    std::vector<__nv_bfloat16> result(count * dim);
    for (int t = 0; t < count; ++t)
      for (int d = 0; d < dim; ++d)
        result[t * dim + d] = __float2bfloat16(((start + t + tag) * 7 + d % 13) % 31 / 8.0f - 2);
    return result;
  };
  for (int p = 2; p <= 6; ++p) {
    const int ring = 3 + p;
    const int width = (p + 3) / 4;
    ASSERT_TRUE(HasArtifact("_kpool_write_tail_and_maybe_compress_kernel_N_" + std::to_string(p) + "_PS_4_TS_" +
                            std::to_string(ring) + "_SPP_64_HD_128_RS_1"));
    for (int accepted = 1; accepted <= p; ++accepted) {
      SCOPED_TRACE("P=" + std::to_string(p) + " accepted=" + std::to_string(accepted));
      DeviceBuffer fused_cache(3 * pitch), reference_cache(3 * pitch);
      DeviceBuffer fused_tail(ring * dim * 2), fused_score(ring * dim * 2);
      DeviceBuffer reference_tail(ring * dim * 2), reference_score(ring * dim * 2);
      std::vector<__nv_bfloat16> tail(ring * dim), scores(ring * dim);
      const auto history = values(prefix - 3, 3, 0), history_score = values(prefix - 3, 3, 9);
      for (int t = 0; t < 3; ++t) {
        std::copy_n(history.begin() + t * dim, dim, tail.begin() + (prefix - 3 + t) % ring * dim);
        std::copy_n(history_score.begin() + t * dim, dim, scores.begin() + (prefix - 3 + t) % ring * dim);
      }
      fused_tail.Upload(tail);
      reference_tail.Upload(tail);
      fused_score.Upload(scores);
      reference_score.Upload(scores);
      const auto ape_bf16 = values(0, 4, 2);
      std::vector<float> ape(4 * dim);
      for (size_t i = 0; i < ape.size(); ++i) ape[i] = __bfloat162float(ape_bf16[i]);
      DeviceBuffer ape_device(ape.size() * 4), block_device(2 * 4), req_device(4);
      ape_device.Upload(ape);
      block_device.Upload(blocks);
      const KpoolGeometry geometry{4, ring, dim, 64, pitch};
      auto run_fused = [&](int start, int tag) {
        DeviceBuffer key(p * dim * 2), score(p * dim * 2), start_device(4), loc_device(width * 4);
        key.Upload(values(start, p, tag));
        score.Upload(values(start, p, tag + 9));
        start_device.Upload<int32_t>({start});
        std::vector<int32_t> loc(width, -1);
        for (int pool = start / 4; pool < (start + p) / 4; ++pool)
          loc[pool - start / 4] = blocks[pool / 64] * 64 + pool % 64;
        loc_device.Upload(loc);
        KpoolWriteTailParams params;
        params.buf = fused_cache.data();
        params.chunk = {key.data(), score.data()};
        params.tail = {fused_tail.data(), fused_score.data(), ring * dim, dim};
        params.ape = ape_device.data();
        params.req_pool_indices = req_device.data();
        params.write_start = start_device.data();
        params.write_loc = loc_device.data();
        params.write_loc_stride = width;
        params.batch = 1;
        params.num_tokens = p;
        params.pool = geometry;
        ExpectLaunchOk([&] { InvokeKpoolWriteTailAndMaybeCompress(params, stream_); });
      };
      run_fused(prefix, 0);
      run_fused(prefix + accepted, 17);
      for (int pos = prefix; pos < prefix + accepted + p; ++pos) {
        const int tag = pos < prefix + accepted ? 0 : 17;
        DeviceBuffer key(dim * 2), score(dim * 2), seq_device(4);
        key.Upload(values(pos, 1, tag));
        score.Upload(values(pos, 1, tag + 9));
        seq_device.Upload<int32_t>({pos + 1});
        KpoolDecodeUpdateParams params;
        params.buf = reference_cache.data();
        params.tail = {reference_tail.data(), reference_score.data(), ring * dim, dim};
        params.key = key.data();
        params.slot_score = score.data();
        params.ape = ape_device.data();
        params.block_tables = block_device.data();
        params.req_pool_indices = req_device.data();
        params.seq_lens = seq_device.data();
        params.block_tables_stride0 = 2;
        params.block_table_cols = 2;
        params.req_pool_size = params.batch = 1;
        params.pool = geometry;
        ExpectLaunchOk([&] { InvokeKpoolDecodeUpdate(params, stream_); });
      }
      EXPECT_EQ(fused_cache.Download<uint8_t>(), reference_cache.Download<uint8_t>());
      EXPECT_EQ(fused_tail.Download<uint8_t>(), reference_tail.Download<uint8_t>());
      EXPECT_EQ(fused_score.Download<uint8_t>(), reference_score.Download<uint8_t>());
    }
  }
}

}  // namespace ksana_llm
