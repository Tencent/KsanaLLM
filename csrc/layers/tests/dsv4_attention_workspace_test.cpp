/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_fp8.h>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <type_traits>

#include "csrc/kernels/nvidia/others/flashinfer/main/v2/sparse_mla_sm120/llm_sm120_dense_mla.h"
#if defined(HAS_SM120) || defined(HAS_SM120A)
#  include "csrc/kernels/nvidia/dsv4_sparse_idx/dsv4_sparse_idx.h"
#endif
#include "layers/dsv4_attention_workspace.h"
#include "layers/flash_dsv4_attention_layer.h"
#include "layers/layer_test_base.h"
#include "layers/paged_dsv4_attention_layer.h"

namespace ksana_llm {

TEST(Dsv4AttentionCapacityTest, CompressionAndDraftWidths) {
  for (const uint32_t ratio : {0u, 1u, 2u, 4u}) {
    const auto capacity = Dsv4AttentionCapacity::Create(12288, 1048576, 128, 0, 512, ratio);
    EXPECT_EQ(capacity.DecodeTokens(), 64u);
    EXPECT_EQ(capacity.swa_topk, 128u);
    EXPECT_EQ(capacity.extra_topk, ratio == 0 ? 0u : 512u);
    EXPECT_EQ(capacity.ScratchBytes(), 12288u * (128u + (ratio == 0 ? 1u : 2u)) * sizeof(int32_t));
  }
  EXPECT_EQ(Dsv4AttentionCapacity::Create(32, 1048576, 128, 5, 512, 0).swa_topk, 192u);
  EXPECT_EQ(Dsv4AttentionCapacity::Create(32, 1048576, 128, 65, 512, 0).swa_topk, 256u);
  EXPECT_EQ(Dsv4AttentionCapacity::Create(32, 1048576, 128, 0, 512, 0).DecodeTokens(), 32u);
}

TEST(Dsv4AttentionCapacityTest, LongContextAndRuntimeBounds) {
  for (const auto& [seq_len, expected] : std::vector<std::pair<size_t, size_t>>{
           {127, 64}, {131072, 1024}, {131200, 1088}, {262144, 2048}, {1048576, 8192}}) {
    const auto capacity = Dsv4AttentionCapacity::Create(64, seq_len, 128, 0, 512, 128);
    EXPECT_EQ(capacity.extra_topk, expected);
    EXPECT_TRUE(capacity.Contains(64, 128, expected));
    EXPECT_FALSE(capacity.Contains(65, 128, expected));
    EXPECT_FALSE(capacity.Contains(64, 192, expected));
    EXPECT_FALSE(capacity.Contains(64, 128, expected + 64));
    EXPECT_EQ(capacity.ExtraLengthsOffset(), capacity.SwaLengthsOffset() + 64 * sizeof(int32_t));
  }
}

TEST(Dsv4AttentionCapacityTest, RejectsInvalidInitialization) {
  EXPECT_THROW(Dsv4AttentionCapacity::Create(0, 1024, 128, 0, 512, 4), std::invalid_argument);
  EXPECT_THROW(Dsv4AttentionCapacity::Create(64, 1024, 128, 0, 513, 4), std::invalid_argument);
  EXPECT_THROW(Dsv4AttentionCapacity::Create(64, 1024, 128, 0, 512, 3), std::invalid_argument);
  EXPECT_THROW(Dsv4AttentionCapacity::Create(64, 1024, std::numeric_limits<size_t>::max(), 128, 512, 4),
               std::invalid_argument);
}

#if (defined(HAS_SM120) || defined(HAS_SM120A))
TEST(Dsv4SparseIndexTest, StableCompactionAcrossChunksAndEmptyRows) {
  std::mt19937 random(5311);
  for (int width : {1, 4, 31, 32, 33, 64, 127, 128, 192, 8192}) {
    constexpr int rows = 32;
    std::vector<int32_t> input(rows * width, -1), expected;
    std::vector<int32_t> lengths(rows);
    for (int row = 0; row < rows; ++row) {
      std::vector<int32_t> valid;
      for (int i = 0; i < width; ++i) {
        const bool present = row == 1 || (row > 1 && random() % 3 != 0);
        if (present) valid.push_back(input[row * width + i] = row * width + i + 10);
      }
      lengths[row] = valid.size();
      valid.resize(width, -1);
      expected.insert(expected.end(), valid.begin(), valid.end());
    }
    Tensor indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {input.size() + 64});
    Tensor counts(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {rows + 64});
    ASSERT_EQ(cudaMemset(indices.GetPtr<void>(), 0xCD, indices.GetTotalBytes()), cudaSuccess);
    ASSERT_EQ(cudaMemset(counts.GetPtr<void>(), 0xCD, counts.GetTotalBytes()), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(indices.GetPtr<void>(), input.data(), input.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    llm_kernels::nvidia::ConvertSwaIndicesToPrefixValid(indices.GetPtr<int32_t>(), rows, width,
                                                        counts.GetPtr<int32_t>(), nullptr);
    std::vector<int32_t> actual(input.size() + 64), actual_lengths(rows + 64);
    ASSERT_EQ(cudaMemcpy(actual.data(), indices.GetPtr<void>(), indices.GetTotalBytes(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(actual_lengths.data(), counts.GetPtr<void>(), counts.GetTotalBytes(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), actual.begin())) << "width=" << width;
    EXPECT_TRUE(std::equal(lengths.begin(), lengths.end(), actual_lengths.begin())) << "width=" << width;
    for (size_t i = input.size(); i < actual.size(); ++i) EXPECT_EQ(actual[i], static_cast<int32_t>(0xCDCDCDCD));
    for (size_t i = rows; i < actual_lengths.size(); ++i)
      EXPECT_EQ(actual_lengths[i], static_cast<int32_t>(0xCDCDCDCD));
  }
}

TEST(Dsv4AttentionDensePlannerTest, ReservesEverySpanTransition) {
  using namespace llm_kernels::nvidia;
  for (const int heads : {8, 16}) {
    for (const int width : {128, 192, 256, 257, 640, 8320}) {
      for (const int limit : {1, 64, 65, 80, 96, 97, 128, 129, 152, 192, 193, 257, 8192}) {
        const size_t reserved = Sm120DenseMlaMaxWorkspaceBytes(limit, heads, width);
        for (int tokens = 1; tokens <= std::min(limit, 257); ++tokens)
          EXPECT_LE(Sm120DenseMlaWorkspaceBytes(tokens, heads, width), reserved);
      }
    }
  }
  EXPECT_EQ(Sm120DenseMlaNumSplits(96, 192), 3);
  EXPECT_EQ(Sm120DenseMlaNumSplits(97, 192), 2);
  EXPECT_EQ(Sm120DenseMlaNumSplits(129, 192), 1);
  EXPECT_EQ(Sm120DenseMlaNumSplits(96, 640), 5);
  EXPECT_EQ(Sm120DenseMlaNumSplits(97, 640), 3);
  EXPECT_EQ(Sm120DenseMlaNumSplits(193, 640), 1);
}

class Dsv4AttentionWorkspaceTest : public LayerTest {
 protected:
  void SetUp() override {
    LayerTest::SetUp();
    int major = 0;
    int minor = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, context_->device->GetDeviceId()),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, context_->device->GetDeviceId()),
              cudaSuccess);
    if (major != 12 || minor != 0) GTEST_SKIP() << "SM120 adapter regression requires an SM120 device";
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.max_step_token_num = 257;
    runtime_config.max_seq_len = 1048576;
    runtime_config.attn_backend_config.block_token_num = 256;
    cos_sin_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, 64});
    std::vector<bfloat16> cos_sin(64, static_cast<bfloat16>(0));
    std::fill(cos_sin.begin(), cos_sin.begin() + 32, static_cast<bfloat16>(1));
    ASSERT_EQ(cudaMemcpy(cos_sin_.GetPtr<void>(), cos_sin.data(), cos_sin_.GetTotalBytes(), cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  template <typename LayerT>
  void InitLayer(LayerT& layer, int heads, uint32_t ratio, DataType dtype = TYPE_FP8_DS_MLA) {
    cache_token_bytes_ = dtype == TYPE_FP8_E4M3 ? 512 : 584;
    capacity_ = Dsv4AttentionCapacity::Create(runtime_config.max_step_token_num, runtime_config.max_seq_len, 128, 0,
                                              512, ratio);
    runtime_config.attn_backend_config.block_size = cache_token_bytes_ * (256 / (ratio == 0 ? 1 : ratio));
    std::vector<std::any> parameters{QuantMode::QUANT_NONE,
                                     float{1e-6},
                                     true,
                                     int{0},
                                     int{1},
                                     int{1},
                                     heads,
                                     int{1},
                                     uint32_t{512},
                                     int{heads * 512},
                                     size_t{1},
                                     dtype,
                                     float{1},
                                     float{1},
                                     uint32_t{64},
                                     float{10000},
                                     uint32_t{64},
                                     uint32_t{448},
                                     uint32_t{1536},
                                     uint32_t{0},
                                     uint32_t{512},
                                     false,
                                     PositionEncoding::ROPE,
                                     cos_sin_.GetPtr<void>(),
                                     RoPEScalingFactor{.use_deepseek_rope = true},
                                     size_t{1},
                                     size_t{0},
                                     float{1.0f / std::sqrt(512.0f)},
                                     size_t{0},
                                     heads == 16,
                                     static_cast<const int*>(nullptr),
                                     false,
                                     capacity_,
                                     ratio};
    ASSERT_TRUE(layer.Init(parameters, runtime_config, context_, 0).OK());
    ASSERT_TRUE(layer.SetWorkspaceBuffer(workspace_mgr_.GetWorkspace(layer.GetWorkspaceSize() + 256)).OK());
  }

  template <typename LayerT>
  void CheckFirstForwardCaptureAndGrowth(LayerT& layer, int heads) {
    const size_t max_tokens = runtime_config.max_step_token_num;
    Tensor q(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_tokens, static_cast<size_t>(heads * 512)});
    Tensor kv(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_tokens, 512});
    Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, q.shape);
    Tensor positions(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_tokens});
    Tensor out_loc(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tokens});
    Tensor swa_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tokens, capacity_.swa_topk});
    Tensor extra_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tokens, capacity_.extra_topk});
    const size_t cache_blocks = (max_tokens + 255) / 256;
    Tensor cache(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {cache_token_bytes_ * 256 * cache_blocks});
    Tensor extra_cache(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                       {static_cast<size_t>(runtime_config.attn_backend_config.block_size)});
    Tensor cache_ptrs(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
    Tensor extra_cache_ptrs(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
    Tensor scheduler(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 1, 1});
    Tensor splits(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
    Tensor sink(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(heads)});
    std::vector<bfloat16> host_q(q.GetElementNumber());
    std::vector<bfloat16> host_kv(kv.GetElementNumber());
    for (size_t i = 0; i < host_q.size(); ++i) {
      host_q[i] = static_cast<bfloat16>((static_cast<int>(i % 23) - 11) * 0.03f);
    }
    for (size_t i = 0; i < host_kv.size(); ++i) {
      host_kv[i] = static_cast<bfloat16>((static_cast<int>(i % 17) - 8) * 0.05f);
    }
    std::vector<int64_t> host_positions(max_tokens, 0);
    std::vector<int32_t> host_loc(max_tokens);
    std::iota(host_loc.begin(), host_loc.end(), 0);
    std::vector<int32_t> host_swa(swa_indices.GetElementNumber(), -1);
    std::vector<int32_t> host_extra(extra_indices.GetElementNumber(), -1);
    for (size_t row = 0; row < max_tokens; ++row) {
      host_swa[(row + 1) * capacity_.swa_topk - 1] = static_cast<int32_t>(row);
      host_extra[row * capacity_.extra_topk] = 0;
    }
    ASSERT_EQ(cudaMemcpy(q.GetPtr<void>(), host_q.data(), q.GetTotalBytes(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(kv.GetPtr<void>(), host_kv.data(), kv.GetTotalBytes(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(positions.GetPtr<void>(), host_positions.data(), positions.GetTotalBytes(), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_loc.GetPtr<void>(), host_loc.data(), out_loc.GetTotalBytes(), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(swa_indices.GetPtr<void>(), host_swa.data(), swa_indices.GetTotalBytes(), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(extra_indices.GetPtr<void>(), host_extra.data(), extra_indices.GetTotalBytes(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(cache.GetPtr<void>(), 0, cache.GetTotalBytes()), cudaSuccess);
    ASSERT_EQ(cudaMemset(extra_cache.GetPtr<void>(), 0, extra_cache.GetTotalBytes()), cudaSuccess);
    ASSERT_EQ(cudaMemset(sink.GetPtr<void>(), 0, sink.GetTotalBytes()), cudaSuccess);
    cache_ptrs.GetPtr<int64_t>()[0] = cache_blocks;
    cache_ptrs.GetPtr<int64_t>()[1] = cache_token_bytes_ * 256;
    cache_ptrs.GetPtr<void*>()[2] = cache.GetPtr<void>();
    extra_cache_ptrs.GetPtr<int64_t>()[0] = 1;
    extra_cache_ptrs.GetPtr<void*>()[1] = extra_cache.GetPtr<void>();
    auto stream = context_->device->GetPrimaryComputeStream().Get();
    auto& workspace = workspace_mgr_.GetWorkspace(layer.GetWorkspaceSize() + 256);
    auto* workspace_guard = workspace->template GetPtr<uint8_t>() + layer.GetWorkspaceSize();
    ASSERT_EQ(cudaMemset(workspace_guard, 0xCD, 256), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (const size_t tokens : {size_t{1}, size_t{64}, size_t{65}, size_t{96}, size_t{97}, size_t{128}, size_t{129},
                                size_t{152}, size_t{192}, size_t{193}, size_t{257}, size_t{1}}) {
      auto q_view = q.GetView({tokens, static_cast<size_t>(heads * 512)});
      auto kv_view = kv.GetView({tokens, 512});
      auto out_view = output.GetView(q_view.shape);
      auto swa_view = swa_indices.GetView({tokens, capacity_.swa_topk});
      auto extra_view = extra_indices.GetView({tokens, capacity_.extra_topk});
      Dsv4AttentionInputs inputs{};
      inputs.q = &q_view;
      inputs.kv = &kv_view;
      inputs.rotary_embedding_pos = &positions;
      inputs.raw_out_loc = &out_loc;
      inputs.swa_indices = &swa_view;
      inputs.extra_indices = &extra_view;
      inputs.layer_swa_kv_cache = &cache_ptrs;
      inputs.layer_extra_kv_cache = &extra_cache_ptrs;
      inputs.tile_scheduler_metadata = &scheduler;
      inputs.num_splits = &splits;
      inputs.attn_sink = &sink;
      // The FIRST Forward and every new token high-water mark run inside
      // capture. Synchronous cudaMalloc/cudaFree invalidate this capture.
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
      const Status status = layer.Forward(inputs, &out_view);
      cudaGraph_t graph = nullptr;
      const cudaError_t capture_result = cudaStreamEndCapture(stream, &graph);
      ASSERT_TRUE(status.OK()) << status.ToString();
      ASSERT_EQ(capture_result, cudaSuccess);
      ASSERT_NE(graph, nullptr);
      cudaGraphExec_t executable = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(executable, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      std::vector<bfloat16> host_output(out_view.GetElementNumber());
      ASSERT_EQ(
          cudaMemcpy(host_output.data(), out_view.GetPtr<void>(), out_view.GetTotalBytes(), cudaMemcpyDeviceToHost),
          cudaSuccess);
      for (const auto value : host_output) EXPECT_TRUE(std::isfinite(static_cast<float>(value)));
      float max_abs = 0.0f;
      for (const auto value : host_output) max_abs = std::max(max_abs, std::fabs(static_cast<float>(value)));
      EXPECT_GT(max_abs, 0.0f);
      if constexpr (std::is_same_v<LayerT, FlashDsv4AttentionLayer>) {
        // PCP writes all KV rows, then attends a proper subset. Compare with
        // the same rows of the fused call, across decode/prefill cutoffs.
        const size_t cols = layer.GetExpandedQueryHeadCount() * 512;
        const DataType q_dtype = cache_token_bytes_ == 512 ? TYPE_FP8_E4M3 : TYPE_BF16;
        Tensor expanded(MemoryLocation::LOCATION_DEVICE, q_dtype, {tokens, cols});
        ASSERT_EQ(cudaMemcpyAsync(q.GetPtr<void>(), host_q.data(), q.GetTotalBytes(), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_TRUE(layer.ForwardWriteOnly(inputs, &expanded).OK());
        const size_t offset = tokens / 2;
        const size_t local_tokens = tokens - offset;
        Tensor local_q = expanded.GetView({local_tokens, cols}, offset * cols);
        Tensor local_swa = swa_view.GetView({local_tokens, capacity_.swa_topk}, offset * capacity_.swa_topk);
        Tensor local_extra = extra_view.GetView({local_tokens, capacity_.extra_topk}, offset * capacity_.extra_topk);
        Tensor local_positions = positions.GetView({local_tokens}, offset);
        Tensor local_output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                            {local_tokens, static_cast<size_t>(heads * 512)});
        Dsv4AttentionInputs attend = inputs;
        attend.q = nullptr;
        attend.kv = nullptr;
        attend.raw_out_loc = nullptr;
        attend.swa_indices = &local_swa;
        attend.extra_indices = &local_extra;
        attend.rotary_embedding_pos = &local_positions;
        ASSERT_TRUE(layer.ForwardAttendOnly(attend, local_q, &local_output).OK());
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::vector<bfloat16> actual(local_output.GetElementNumber());
        ASSERT_EQ(cudaMemcpy(actual.data(), local_output.GetPtr<void>(), local_output.GetTotalBytes(),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        const size_t first = offset * heads * 512;
        for (size_t i = 0; i < actual.size(); ++i) {
          EXPECT_NEAR(static_cast<float>(actual[i]), static_cast<float>(host_output[first + i]), 0.002f);
        }
      }
      std::vector<uint8_t> guard(256);
      ASSERT_EQ(cudaMemcpy(guard.data(), workspace_guard, guard.size(), cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(guard, std::vector<uint8_t>(256, 0xCD));
      ASSERT_EQ(cudaGraphExecDestroy(executable), cudaSuccess);
      ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
  }

  template <typename LayerT>
  void CheckRejectsBeforeAccess(LayerT& layer) {
    // No data allocation and no remaining inputs: reaching pointer access or
    // launch would fail. Capacity errors must be returned first.
    Tensor q;
    Tensor indices;
    Tensor extra;
    q.shape = {runtime_config.max_step_token_num + 1, 4096};
    indices.shape = {runtime_config.max_step_token_num + 1, capacity_.swa_topk};
    Dsv4AttentionInputs inputs{};
    inputs.q = &q;
    inputs.swa_indices = &indices;
    EXPECT_EQ(layer.Forward(inputs, nullptr).GetCode(), RET_EXCEED_CAPACITY);
    q.shape[0] = 1;
    indices.shape = {1, capacity_.swa_topk + 64};
    EXPECT_EQ(layer.Forward(inputs, nullptr).GetCode(), RET_EXCEED_CAPACITY);
    indices.shape[1] = capacity_.swa_topk;
    extra.shape = {1, capacity_.extra_topk + 64};
    inputs.layer_extra_kv_cache = &extra;
    inputs.extra_indices = &extra;
    EXPECT_EQ(layer.Forward(inputs, nullptr).GetCode(),
              capacity_.extra_topk == 0 ? RET_INVALID_ARGUMENT : RET_EXCEED_CAPACITY);
    // Reject zero-width extra rows before touching any unallocated input.
    auto workspace = workspace_mgr_.GetWorkspace(layer.GetWorkspaceSize() + 256);
    auto* guard = workspace->template GetPtr<uint8_t>() + layer.GetWorkspaceSize();
    ASSERT_EQ(cudaMemset(guard, 0xCD, 256), cudaSuccess);
    extra.shape = {1, 0};
    EXPECT_EQ(layer.Forward(inputs, nullptr).GetCode(), RET_INVALID_ARGUMENT);
    if (capacity_.extra_topk == 0) {
      extra.shape[1] = 1;
      EXPECT_EQ(layer.Forward(inputs, nullptr).GetCode(), RET_INVALID_ARGUMENT);
    }
    std::vector<uint8_t> actual(256);
    ASSERT_EQ(cudaMemcpy(actual.data(), guard, actual.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(actual, std::vector<uint8_t>(256, 0xCD));
  }

  size_t cache_token_bytes_ = 584;
  Tensor cos_sin_;
  Dsv4AttentionCapacity capacity_;
  LayerWorkspaceManager workspace_mgr_{0};
};

TEST_F(Dsv4AttentionWorkspaceTest, ZeroExtraCapacityRejectsBeforeGpuAccess) {
  PagedDsv4AttentionLayer paged;
  InitLayer(paged, 8, 0);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(paged);
  FlashDsv4AttentionLayer flash;
  InitLayer(flash, 8, 0);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(flash);
}

TEST_F(Dsv4AttentionWorkspaceTest, FlashLongC128EightHeadsFirstCaptureAndGrowth) {
  FlashDsv4AttentionLayer layer;
  InitLayer(layer, 8, 128);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(layer);
  CheckFirstForwardCaptureAndGrowth(layer, 8);
}

TEST_F(Dsv4AttentionWorkspaceTest, PagedC4SixteenHeadsFirstCaptureAndGrowth) {
  PagedDsv4AttentionLayer layer;
  InitLayer(layer, 16, 4);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(layer);
  CheckFirstForwardCaptureAndGrowth(layer, 16);
}

TEST_F(Dsv4AttentionWorkspaceTest, PagedC1EightHeadsFirstCaptureAndGrowth) {
  PagedDsv4AttentionLayer layer;
  InitLayer(layer, 8, 1);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(layer);
  CheckFirstForwardCaptureAndGrowth(layer, 8);
}

TEST_F(Dsv4AttentionWorkspaceTest, FlashC2EightHeadsFirstCaptureAndGrowth) {
  FlashDsv4AttentionLayer layer;
  InitLayer(layer, 8, 2);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(layer);
  CheckFirstForwardCaptureAndGrowth(layer, 8);
}

TEST_F(Dsv4AttentionWorkspaceTest, DenseFlashC128Heads8FirstCaptureAndGrowth) {
  FlashDsv4AttentionLayer layer;
  InitLayer(layer, 8, 128, TYPE_FP8_E4M3);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(layer);
  CheckFirstForwardCaptureAndGrowth(layer, 8);
}

TEST_F(Dsv4AttentionWorkspaceTest, DensePagedC4Heads16FirstCaptureAndGrowth) {
  PagedDsv4AttentionLayer layer;
  InitLayer(layer, 16, 4, TYPE_FP8_E4M3);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(layer);
  CheckFirstForwardCaptureAndGrowth(layer, 16);
}

TEST_F(Dsv4AttentionWorkspaceTest, DensePagedC1Heads8FirstCaptureAndGrowth) {
  PagedDsv4AttentionLayer layer;
  InitLayer(layer, 8, 1, TYPE_FP8_E4M3);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(layer);
  CheckFirstForwardCaptureAndGrowth(layer, 8);
}

TEST_F(Dsv4AttentionWorkspaceTest, DenseFlashC2Heads8FirstCaptureAndGrowth) {
  FlashDsv4AttentionLayer layer;
  InitLayer(layer, 8, 2, TYPE_FP8_E4M3);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(layer);
  CheckFirstForwardCaptureAndGrowth(layer, 8);
}

TEST_F(Dsv4AttentionWorkspaceTest, DenseFlashC128Heads16FirstCaptureAndGrowth) {
  FlashDsv4AttentionLayer layer;
  InitLayer(layer, 16, 128, TYPE_FP8_E4M3);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(layer);
  CheckFirstForwardCaptureAndGrowth(layer, 16);
}

TEST_F(Dsv4AttentionWorkspaceTest, DensePagedC4Heads8FirstCaptureAndGrowth) {
  PagedDsv4AttentionLayer layer;
  InitLayer(layer, 8, 4, TYPE_FP8_E4M3);
  ASSERT_FALSE(HasFatalFailure());
  CheckRejectsBeforeAccess(layer);
  CheckFirstForwardCaptureAndGrowth(layer, 8);
}
#endif

}  // namespace ksana_llm
