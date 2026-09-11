/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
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
    if (!has_all) {
      GTEST_SKIP() << "kpool AOT artifacts not found under " << KernelsDir();
    }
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
  DeviceBuffer tail_score(static_cast<size_t>(kReqPoolSize) * kTailSize * kHeadDim * kFp32Bytes);
  DeviceBuffer key(static_cast<size_t>(kBatch) * kHeadDim * kBf16Bytes);
  DeviceBuffer slot_score(static_cast<size_t>(kBatch) * kHeadDim * kFp32Bytes);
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
  params.slot_score = slot_score.As<float>();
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
  DeviceBuffer chunk_score(static_cast<size_t>(kChunkTokens) * kHeadDim * kFp32Bytes);
  DeviceBuffer tail_k(static_cast<size_t>(kReqPoolSize) * kTailSize * kHeadDim * kBf16Bytes);
  DeviceBuffer tail_score(static_cast<size_t>(kReqPoolSize) * kTailSize * kHeadDim * kFp32Bytes);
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
  loc.Upload<int32_t>({{kSlotsPerPage}});  // page 0, slot 0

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
  DeviceBuffer tail_score(static_cast<size_t>(kReqPoolSize) * kTailSize * kHeadDim * kFp32Bytes);
  DeviceBuffer key(static_cast<size_t>(kBatch) * kHeadDim * kBf16Bytes);
  DeviceBuffer slot_score(static_cast<size_t>(kBatch) * kHeadDim * kFp32Bytes);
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
  params.slot_score = slot_score.As<float>();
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

}  // namespace ksana_llm
