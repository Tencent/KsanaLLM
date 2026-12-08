/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef ENABLE_CUDA
#  include "3rdparty/LLM_kernels/csrc/kernels/nvidia/gather/gather.h"
#  include "device/nvidia/cuda_utils.h"
#  include "kernels/nvidia/triton_args.h"
#  include "kernels/nvidia/triton_wrapper.h"
#  include "utils/singleton.h"
#endif
#include "device/device_context.h"
#include "layers/assemble_tokens_hidden_layer.h"
#include "layers/gather_first_dim_layer.h"
#include "layers/layer_workspace_manager.h"
#include "layers/layernorm_layer.h"
#include "layers/mhc_layer.h"
#include "models/base/model_input.h"
#include "models/deepseek_v41/deepseek_v41_tail_workspace.h"
#include "test.h"
#include "utils/logger.h"
#ifdef ENABLE_KUNLUN
#  include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#  include "configure/global_context.h"
#endif

#ifdef ENABLE_KUNLUN
#  include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#endif

using namespace ksana_llm;

namespace {

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
bfloat16 ToBf16(float value) {
#  ifdef ENABLE_KUNLUN
  return kunlun_host::Fp32ToBf16Rounded(value);
#  else
  return static_cast<bfloat16>(value);
#  endif
}

float FromBf16(bfloat16 value) {
#  ifdef ENABLE_KUNLUN
  return kunlun_host::HalfToFp32<bfloat16>(value);
#  else
  return static_cast<float>(value);
#  endif
}

std::shared_ptr<Context> MakeContext() {
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
  context->device = std::make_shared<DeviceContext>(1);
  return context;
}

struct ScopedStream {
  Stream stream;
  Stream* compute = nullptr;
  ~ScopedStream() {
    StreamSynchronize(stream);
    if (compute) StreamSynchronize(*compute);
    stream.Destroy();
  }
};

template <typename T>
Tensor Upload(const std::vector<T>& host, DataType dtype, const std::vector<size_t>& shape, Stream& stream) {
  Tensor tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
  MemcpyAsync(tensor.GetPtr<void>(), host.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  StreamSynchronize(stream);
  return tensor;
}

template <typename T>
std::vector<T> Download(const Tensor& tensor, Stream& stream) {
  std::vector<T> host(tensor.GetElementNumber());
  MemcpyAsync(host.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
  StreamSynchronize(stream);
  return host;
}

#endif

template <typename T = int64_t>
std::vector<T> RowRange(T begin, T end) {
  std::vector<T> rows(end - begin);
  std::iota(rows.begin(), rows.end(), begin);
  return rows;
}

ForwardRequest MakePrefillRequest(size_t len, size_t cached = 0, size_t prefix = 0, uint32_t group = 0) {
  ForwardRequest req;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(len, 0);
  req.kv_cached_token_num = cached;
  req.prefix_cache_len = prefix;
  req.attn_dp_group_id = group;
  return req;
}

ForwardRequest MakeDecodeRequest(size_t cached, size_t tokens, uint32_t group = 0) {
  auto req = MakePrefillRequest(cached + tokens, cached, 0, group);
  std::iota(req.forwarding_tokens->begin(), req.forwarding_tokens->end(), 1);
  return req;
}

void ExpectEmptyLayout(const LateLayerTailLayout& layout) {
  EXPECT_TRUE(layout.token_indices.empty());
  EXPECT_TRUE(layout.tail_lens.empty());
  EXPECT_TRUE(layout.query_starts.empty());
  EXPECT_EQ(layout.total_tail_tokens, 0u);
  // A partially built layout must not leave a stale extend width behind: Build sizes the whole tail
  // row space off it, so a nonzero value here would outlive the rows it describes.
  EXPECT_EQ(layout.total_extend_tokens, 0u);
}

#ifdef ENABLE_CUDA
Tensor HostIntTensor(std::initializer_list<int32_t> values) {
  Tensor tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {values.size()});
  std::copy(values.begin(), values.end(), tensor.GetPtr<int32_t>());
  return tensor;
}

bool CanRunMhcAotKernel(const std::string& kernel_name, const std::unordered_map<std::string, std::string>& keys,
                        std::string& skip_reason) {
  int device = 0;
  int major = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  if (major < 9) {
    skip_reason = "mHC AOT cubins target SM90+; skipping on compute capability " + std::to_string(major);
    return false;
  }
  const auto wrapper = Singleton<TritonWrapper>::GetInstance();
  if (!wrapper->FindTritonKernel(kernel_name, keys).has_value()) {
    skip_reason = "mHC AOT kernel " + kernel_name + " not found under " + wrapper->GetKernelsDir();
    return false;
  }
  return true;
}
#endif

}  // namespace

class DeepSeekV41LateLayerTailTest : public testing::Test {
 protected:
  void SetUp() override { InitLoguru(); }
};

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceSharesOnlyAuditedStreamTopology) {
  RuntimeConfig runtime{};
  PipelineConfig pipeline{};
  runtime.enable_decoder_swa_bounded_replay = true;
#if defined(ENABLE_CUDA) && !defined(HAS_SM120) && !defined(HAS_SM120A)
  EXPECT_TRUE(CanShareV41TailWorkspace(runtime, pipeline));
#else
  EXPECT_FALSE(CanShareV41TailWorkspace(runtime, pipeline));
#endif
  const auto expect_private = [&](const RuntimeConfig& changed) {
    EXPECT_FALSE(CanShareV41TailWorkspace(changed, pipeline));
  };
  for (size_t ParallelismBasicConfig::*field :
       {&ParallelismBasicConfig::attn_cp_size, &ParallelismBasicConfig::attn_data_parallel_size,
        &ParallelismBasicConfig::expert_world_size}) {
    auto changed = runtime;
    changed.parallel_basic_config.*field = 2;
    expect_private(changed);
  }
  for (bool RuntimeConfig::*flag :
       {&RuntimeConfig::enable_cuda_graph, &RuntimeConfig::enable_shared_expert_moe_dispatch_overlap,
        &RuntimeConfig::enable_shared_expert_moe_overlap}) {
    auto changed = runtime;
    changed.*flag = true;
    expect_private(changed);
  }
  for (const auto mode : {MoeAllToAllMode::DEEPEP_NORMAL, MoeAllToAllMode::DEEPEP_LOW_LATENCY}) {
    auto changed = runtime;
    changed.moe_all_to_all_mode = mode;
    expect_private(changed);
  }
  auto changed = runtime;
  changed.max_pp_batch_num = 2;
  expect_private(changed);
  changed = runtime;
  changed.enable_decoder_swa_bounded_replay = false;
  expect_private(changed);
  pipeline.world_size = 2;
  EXPECT_FALSE(CanShareV41TailWorkspace(runtime, pipeline));
}

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceRejectsOverflowingByteGeometry) {
  EXPECT_EQ(V41TailWorkspaceBytes(9216, 40960), 377487360u);
  EXPECT_EQ(V41TailWorkspaceBytes(0, std::numeric_limits<size_t>::max()), 0u);
  EXPECT_EQ(V41TailWorkspaceBytes(std::numeric_limits<size_t>::max(), 0), 0u);
  EXPECT_EQ(V41TailWorkspaceBytes(std::numeric_limits<size_t>::max(), 1), std::numeric_limits<size_t>::max());
  EXPECT_THROW(V41TailWorkspaceBytes(std::numeric_limits<size_t>::max(), 2), std::runtime_error);
}

// Synthetic device addresses exercise host guards without allocating or submitting GPU work.
TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceKeepsLogicalLimitsInsideLargerParent) {
  auto parent = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{256},
                                         reinterpret_cast<void*>(0x100000));
  V41TailWorkspace workspace;
  workspace.Init(8, 16, parent);
  Tensor rows(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 4}, reinterpret_cast<void*>(0x200000));
  EXPECT_EQ(workspace.ValidateGather(rows, 8, 8).compact_bytes, 128u);
  EXPECT_EQ(workspace.ValidateGather(rows, 8, 0).compact_bytes, 0u);
  EXPECT_THROW(workspace.ValidateGather(rows, 8, 9), std::runtime_error);
  rows.shape = {9, 4};
  EXPECT_THROW(workspace.ValidateGather(rows, 9, 1), std::runtime_error);
  rows.shape = {8, 5};
  EXPECT_THROW(workspace.ValidateGather(rows, 8, 1), std::runtime_error);
  EXPECT_THROW(workspace.ValidateGather(rows, 8, 8), std::runtime_error);
  rows.shape = {8, std::numeric_limits<size_t>::max()};
  EXPECT_THROW(workspace.ValidateGather(rows, 8, 1), std::runtime_error);
  rows.shape = {8, 4};
  parent->shape = {127};
  EXPECT_THROW(workspace.ValidateGather(rows, 8, 1), std::runtime_error);
  parent->shape = {256};
  EXPECT_EQ(workspace.ValidateGather(rows, 8, 8).compact_bytes, 128u);
  parent->dtype = TYPE_FP32;
  EXPECT_THROW(workspace.GetTensor(), std::runtime_error);
  parent->dtype = TYPE_UINT8;
  EXPECT_NO_THROW(workspace.ValidateGather(rows, 8, 8));
}

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceRejectsInvalidInitializationAndPreservesBinding) {
  V41TailWorkspace workspace;
  EXPECT_THROW(workspace.GetTensor(), std::runtime_error);
  EXPECT_THROW(workspace.Init(8, 16, nullptr), std::runtime_error);
  auto parent = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{127},
                                         reinterpret_cast<void*>(0x100000));
  EXPECT_THROW(workspace.Init(8, 16, parent), std::runtime_error);
  parent->shape = {128};
  EXPECT_THROW(workspace.Init(0, 16, parent), std::runtime_error);
  EXPECT_NO_THROW(workspace.Init(8, 16, parent));
  EXPECT_THROW(workspace.Init(8, 16, parent), std::runtime_error);
  EXPECT_EQ(&workspace.GetTensor(), parent.get());
}

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceRejectsPartialOverlapAndWrappedAddresses) {
  const auto* low = reinterpret_cast<void*>(0x1000);
  const auto* adjacent = reinterpret_cast<void*>(0x1040);
  const auto* inside = reinterpret_cast<void*>(0x1020);
  EXPECT_NO_THROW(V41TailWorkspace::CheckDisjoint(low, 64, adjacent, 64));
  EXPECT_NO_THROW(V41TailWorkspace::CheckDisjoint(adjacent, 64, low, 64));
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(low, 64, inside, 64), std::runtime_error);
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(inside, 64, low, 64), std::runtime_error);
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(low, 64, low, 1), std::runtime_error);
  EXPECT_NO_THROW(V41TailWorkspace::CheckDisjoint(nullptr, 0, low, 64));
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(nullptr, 1, low, 64), std::runtime_error);
  const auto* near_max = reinterpret_cast<void*>(std::numeric_limits<uintptr_t>::max() - 3);
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(near_max, 8, low, 64), std::runtime_error);
  EXPECT_THROW(V41TailWorkspace::CheckDisjoint(low, 64, near_max, 8), std::runtime_error);
}

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceChecksEntireRestoreDestination) {
  auto parent = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{64},
                                         reinterpret_cast<void*>(0x1020));
  V41TailWorkspace workspace;
  workspace.Init(8, 8, parent);
  Tensor rows(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, 2}, reinterpret_cast<void*>(0x2000));
  Tensor full(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 2}, reinterpret_cast<void*>(0x1000));
  EXPECT_THROW(workspace.ValidateRestore(rows, full, 8, 1), std::runtime_error);
  full = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 2}, reinterpret_cast<void*>(0x0fe0));
  EXPECT_NO_THROW(workspace.ValidateRestore(rows, full, 8, 1));
  rows = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, 2}, reinterpret_cast<void*>(0x1024));
  EXPECT_THROW(workspace.ValidateRestore(rows, full, 8, 1), std::runtime_error);
  EXPECT_EQ(full.shape, (std::vector<size_t>{8, 2}));
}

TEST_F(DeepSeekV41LateLayerTailTest, TailWorkspaceFollowsOwnerBackingReplacement) {
  auto parent = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{128},
                                         reinterpret_cast<void*>(0x100000));
  V41TailWorkspace workspace;
  workspace.Init(8, 16, parent);
  *parent = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {256}, reinterpret_cast<void*>(0x300000));
  EXPECT_EQ(workspace.GetTensor().GetPtr<void>(), reinterpret_cast<void*>(0x300000));
  Tensor old_region(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 4}, reinterpret_cast<void*>(0x100000));
  EXPECT_NO_THROW(workspace.ValidateGather(old_region, 8, 8));
  Tensor new_region(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 4}, reinterpret_cast<void*>(0x300040));
  EXPECT_THROW(workspace.ValidateGather(new_region, 8, 8), std::runtime_error);
}

TEST_F(DeepSeekV41LateLayerTailTest, LayoutPreservesWindowBoundariesAndCachedQueryPositions) {
  struct Case {
    size_t length, cached, prefix, window;
    int64_t row_begin, row_end;
    int32_t query_start, swa_floor;
  };
  for (const auto& c : std::vector<Case>{
           {5, 0, 0, 128, 0, 5, 0, 0},
           {300, 0, 0, 128, 172, 300, 172, 172},
           {300, 250, 0, 128, 0, 50, 250, 0},
           {400, 0, 100, 128, 172, 300, 272, 272},
           {513, 0, 512, 128, 0, 1, 512, 0},
           {529, 0, 512, 128, 0, 17, 512, 0},
           {576, 0, 512, 128, 0, 64, 512, 0},
           {639, 0, 512, 128, 0, 127, 512, 0},
           {640, 0, 512, 128, 0, 128, 512, 0},
           {768, 0, 512, 128, 128, 256, 640, 640},
           {5, 0, 0, std::numeric_limits<size_t>::max(), 0, 5, 0, 0},
           {5, 0, 0, 1, 4, 5, 4, 4},
       }) {
    SCOPED_TRACE(testing::Message() << "length=" << c.length << " cached=" << c.cached << " prefix=" << c.prefix
                                    << " window=" << c.window);
    const auto req = MakePrefillRequest(c.length, c.cached, c.prefix);
    LateLayerTailLayout layout;
    ASSERT_TRUE(BuildLateLayerTailLayout(std::vector<const ForwardRequest*>{&req}, c.window, layout).OK());
    EXPECT_EQ(layout.token_indices, RowRange(c.row_begin, c.row_end));
    EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{static_cast<int32_t>(c.row_end - c.row_begin)}));
    EXPECT_EQ(layout.query_starts, (std::vector<int32_t>{c.query_start}));
    EXPECT_EQ(layout.total_tail_tokens, static_cast<size_t>(c.row_end - c.row_begin));
    EXPECT_EQ(layout.SwaFloor(0, req), c.swa_floor);
  }
}

TEST_F(DeepSeekV41LateLayerTailTest, BatchedLayoutUsesPackedExtendRows) {
  for (bool cached : {false, true}) {
    SCOPED_TRACE(cached);
    const std::vector<ForwardRequest> reqs =
        cached ? std::vector<ForwardRequest>{MakePrefillRequest(300, 250), MakePrefillRequest(400, 0, 100)}
               : std::vector<ForwardRequest>{MakePrefillRequest(5), MakePrefillRequest(300)};
    LateLayerTailLayout layout;
    ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
    auto expected = RowRange<int64_t>(0, cached ? 50 : 5);
    const auto second = RowRange<int64_t>(cached ? 222 : 177, cached ? 350 : 305);
    expected.insert(expected.end(), second.begin(), second.end());
    EXPECT_EQ(layout.token_indices, expected);
    EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{cached ? 50 : 5, 128}));
    EXPECT_EQ(layout.query_starts, (std::vector<int32_t>{cached ? 250 : 0, cached ? 272 : 172}));
    EXPECT_EQ(layout.total_tail_tokens, expected.size());
  }
}

TEST_F(DeepSeekV41LateLayerTailTest, EachPrefillChunkKeepsItsOwnUnpaddedTail) {
  for (const auto& lengths : {std::pair<size_t, size_t>{256, 0}, {512, 256}, {529, 512}}) {
    SCOPED_TRACE(lengths.first);
    auto req = MakePrefillRequest(lengths.first, lengths.second);
    const bool last_chunk = lengths.first == 529;
    std::vector<ForwardRequest*> reqs{&req};
    LateLayerTailLayout layout;
    ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
    EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{last_chunk ? 17 : 128}));
    EXPECT_EQ(layout.query_starts,
              (std::vector<int32_t>{last_chunk ? 512 : static_cast<int32_t>(lengths.first - 128)}));
  }
}

TEST_F(DeepSeekV41LateLayerTailTest, RebuildReplacesPreviousRowsAndAcceptsEmptyBatch) {
  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout({MakePrefillRequest(300)}, 128, layout).OK());
  ASSERT_EQ(layout.total_tail_tokens, 128u);
  ASSERT_TRUE(BuildLateLayerTailLayout({MakePrefillRequest(3)}, 128, layout).OK());
  EXPECT_EQ(layout.token_indices, RowRange<int64_t>(0, 3));
  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{3}));
  EXPECT_EQ(layout.query_starts, (std::vector<int32_t>{0}));
  EXPECT_EQ(layout.total_tail_tokens, 3u);
  ASSERT_TRUE(BuildLateLayerTailLayout(std::vector<ForwardRequest>{}, 128, layout).OK());
  ExpectEmptyLayout(layout);
}

TEST_F(DeepSeekV41LateLayerTailTest, InvalidInputsClearPreviousAndPartiallyBuiltLayout) {
  auto valid = MakePrefillRequest(5);
  ForwardRequest missing_tokens;
  for (int invalid_case : {0, 1, 2}) {
    SCOPED_TRACE(invalid_case);
    LateLayerTailLayout layout;
    ASSERT_TRUE(BuildLateLayerTailLayout(std::vector<ForwardRequest*>{&valid}, 128, layout).OK());
    const std::vector<ForwardRequest*> reqs{&valid, invalid_case == 1 ? nullptr : &missing_tokens};
    EXPECT_FALSE(BuildLateLayerTailLayout(reqs, invalid_case == 0 ? 0 : 128, layout).OK());
    ExpectEmptyLayout(layout);
  }
}

TEST_F(DeepSeekV41LateLayerTailTest, TailChunksRetainSourceCoordinatesAndRejectInvalidRows) {
  LateLayerTailLayout layout;
  layout.token_indices = {3, 4, 8, 9};
  layout.total_tail_tokens = layout.token_indices.size();
  LateLayerTailChunks chunks;
  ASSERT_TRUE(BuildLateLayerTailChunks(layout, {0, 0, 3, 5, 8, 10}, chunks).OK());
  EXPECT_EQ(chunks.token_starts, (std::vector<int32_t>{0, 2, 4}));
  EXPECT_EQ(chunks.source_chunks, (std::vector<size_t>{2, 4}));
  for (const auto& rows : {std::vector<int64_t>{4, 3}, {10}}) {
    SCOPED_TRACE(testing::PrintToString(rows));
    layout.token_indices = rows;
    layout.total_tail_tokens = rows.size();
    EXPECT_FALSE(BuildLateLayerTailChunks(layout, {0, 10}, chunks).OK());
  }
}

#ifdef ENABLE_CUDA
TEST_F(DeepSeekV41LateLayerTailTest, TailIndexerPreservesFullCompressedHistoryAndChunkCoordinates) {
  IndexerAttentionMeta full;
  full.total_dp_input_ids_len = 6;
  full.cu_seq_len_end_host = {101, 102, 103, 21, 22, 23};
  full.cu_seq_len_k_start_host = {0, 0, 0, 103, 103, 103};
  full.cu_seq_len_k_end_host = {101, 102, 103, 124, 125, 126};
  full.batch_indices_host = {0, 0, 0, 1, 1, 1};
  full.cu_seq_len_blocks_host = {13, 13, 13, 3, 3, 3};
  full.compressed_seq_len_offset_host = {0, 103, 126};
  full.compressed_seq_len_offset_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {3});
  full.max_compressed_seq_len = 103;
  IndexerSharedAttentionMeta full_shared;
  full_shared.chunk_token_starts_host = HostIntTensor({0, 0, 6});
  full_shared.chunk_kv_token_ranges_host = HostIntTensor({0, 0, 0, 126});
  full_shared.chunk_max_compressed_kv_lens_host = HostIntTensor({0, 103});
  LateLayerTailLayout layout;
  layout.token_indices = {1, 2, 5};
  layout.total_tail_tokens = 3;
  IndexerAttentionMeta tail;
  IndexerSharedAttentionMeta tail_shared;
  tail_shared.chunk_token_starts_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {4});
  tail_shared.chunk_kv_token_ranges_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {6});
  tail_shared.chunk_max_compressed_kv_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {3});
  ASSERT_TRUE(BuildV41TailIndexerHost(full, full_shared, layout, tail, tail_shared).OK());
  EXPECT_EQ(tail.total_dp_input_ids_len, 3u);
  EXPECT_EQ(tail.cu_seq_len_end_host, (std::vector<int>{102, 103, 23}));
  EXPECT_EQ(tail.cu_seq_len_k_start_host, (std::vector<int>{0, 0, 103}));
  EXPECT_EQ(tail.cu_seq_len_k_end_host, (std::vector<int>{102, 103, 126}));
  EXPECT_EQ(tail.batch_indices_host, (std::vector<int>{0, 0, 1}));
  EXPECT_EQ(tail.cu_seq_len_blocks_host, (std::vector<int>{13, 13, 3}));
  EXPECT_EQ(tail.compressed_seq_len_offset_host, full.compressed_seq_len_offset_host);
  EXPECT_EQ(tail.compressed_seq_len_offset_tensor.GetPtr<void>(), full.compressed_seq_len_offset_tensor.GetPtr<void>());
  EXPECT_EQ(tail.max_compressed_seq_len, full.max_compressed_seq_len);
  ASSERT_EQ(tail_shared.chunk_token_starts_host.shape[0], 2u);
  EXPECT_EQ(tail_shared.chunk_token_starts_host.GetPtr<int32_t>()[1], 3);
  EXPECT_EQ(tail_shared.chunk_kv_token_ranges_host.GetPtr<int32_t>()[1], 126);
  EXPECT_EQ(full_shared.chunk_token_starts_host.GetPtr<int32_t>()[2], 6);
  full.cu_seq_len_k_end_host[5] = 127;
  tail_shared.chunk_token_starts_host.shape = {4};
  tail_shared.chunk_kv_token_ranges_host.shape = {6};
  tail_shared.chunk_max_compressed_kv_lens_host.shape = {3};
  EXPECT_FALSE(BuildV41TailIndexerHost(full, full_shared, layout, tail, tail_shared).OK());
}
#endif

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
TEST_F(DeepSeekV41LateLayerTailTest, ShortBatchSkipsTailBeforePreparingBackendMetadata) {
  DeviceContext device(1);
  DeepSeekV41TailAttentionMetadata tail;
  tail.shared = std::make_unique<DeepSeekV41SharedAttentionMeta>();
  tail.flash = std::make_unique<DeepSeekV41FlashAttentionMeta>();
  EventCreateWithFlags(&tail.ready_event, EVENT_DISABLE_TIMING);
  Stream& stream = device.GetH2DStream();
  for (size_t extend : {size_t{1}, size_t{64}, size_t{128}}) {
    SCOPED_TRACE(extend);
    auto req = MakePrefillRequest(512 + extend, 512);
    DeepSeekV41FlashAttentionMeta full;
    full.dp_reqs = {&req};
    full.total_dp_input_ids_len = extend;
    ASSERT_TRUE(tail.Build(full, *tail.shared, RuntimeConfig{}, stream).OK());
    EXPECT_FALSE(tail.prepared);
    EXPECT_TRUE(tail.input_ids_host.empty());
  }
}
#endif

TEST_F(DeepSeekV41LateLayerTailTest, TailCapacityCoversMixedRowsAndRespectsStepBudget) {
  RuntimeConfig runtime{};
  runtime.max_batch_size = 4;
  runtime.max_step_token_num = 8192;
  EXPECT_LE(3 * 128 + GetDecodeTokenNumThreshold(), DeepSeekV41TailAttentionMetadata::TokenCapacity(runtime));
  EXPECT_LT(DeepSeekV41TailAttentionMetadata::TokenCapacity(runtime), runtime.max_step_token_num);
  runtime.max_step_token_num = 64;
  EXPECT_EQ(DeepSeekV41TailAttentionMetadata::TokenCapacity(runtime), 64u);
}

// PCP: the tail row space is the GLOBAL packed extend, independent of the zigzag split.
//
// Under context parallelism ModelInput::PrepareCpFlashSlots narrows
// FlashAttentionMeta::total_dp_input_ids_len to this rank's zigzag-local share, but the late layers
// leave the CP path entirely (DeepSeekV41DecoderLayer::Forward's cp_active_this_step) and every rank
// runs the whole tail against the identical all-gathered trunk. So the layout must keep describing
// every request's full tail -- it is built from the requests, which no CP split touches.
TEST_F(DeepSeekV41LateLayerTailTest, TailRowSpaceIsGlobalAndIndependentOfTheCpSplit) {
  std::vector<ForwardRequest> reqs{MakePrefillRequest(300), MakePrefillRequest(40)};

  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  // 128 rows of the 300-token request plus all 40 of the short one: the global count, not a half of
  // it, whatever cp_size the step ran with.
  EXPECT_EQ(layout.tail_lens, (std::vector<int32_t>{128, 40}));
  EXPECT_EQ(layout.total_tail_tokens, 168u);
  EXPECT_EQ(layout.token_indices.front(), 172);
  EXPECT_EQ(layout.token_indices.back(), 339);

  // Every tail row indexes inside the GLOBAL flash row space (340 = 300 + 40), not a zigzag-local
  // half of it (cp_size 2 would leave 170 in full_flash.total_dp_input_ids_len). This width is what
  // DeepSeekV41TailAttentionMetadata::Build reads instead of that narrowed field, and what
  // BuildLocalMetadata lays the mixed row space out against -- see the Build-level CP tests below.
  EXPECT_EQ(layout.total_extend_tokens, 340u);
  for (const int64_t row : layout.token_indices) {
    EXPECT_GE(row, 0);
    EXPECT_LT(static_cast<size_t>(row), layout.total_extend_tokens);
  }
}

#ifdef ENABLE_KUNLUN
// PCP: Build no longer rejects attn_cp_size > 1, and it sizes the tail from the requests rather than
// from the zigzag-narrowed flash field.
//
// The late layers run outside CP (DeepSeekV41DecoderLayer::Forward drops its CP branch while the tail
// view is active), so every CP rank must produce the SAME tail metadata off the identical trunk.
// This builds one batch twice -- once with the flash meta carrying the global new-token count
// (cp_size 1) and once with it narrowed to a zigzag-local share, which is what
// ModelInput::PrepareCpFlashSlots leaves behind under cp_size 2 -- and requires the two to agree row
// for row. Before this change the second build was rejected outright.
TEST_F(DeepSeekV41LateLayerTailTest, CpTailBuildMatchesTheNonCpBuildRowForRow) {
  constexpr int kBlockTokens = 64;
  constexpr int kPoolBlocks = 8;
  constexpr size_t kExtend = 300;

  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(1, 1, 4, nullptr);
  context->device = std::make_shared<DeviceContext>(1);

  RuntimeConfig runtime{};
  runtime.inter_data_type = TYPE_FP32;
  runtime.max_step_token_num = 512;
  runtime.max_batch_size = 2;
  runtime.max_seq_len = 100 + kExtend;
  runtime.parallel_basic_config.attn_data_parallel_size = 1;
  runtime.enable_non_contiguous_swa_mode = false;
  runtime.attn_backend_config.block_token_num = kBlockTokens;
  runtime.attn_backend_config.block_size = 128 * 512 * sizeof(uint16_t);
  runtime.attn_backend_config.kv_cache_dtype = TYPE_BF16;

  DsaConfig dsa;
  dsa.index_topk = 4;
  Dsv41AttnConfig v41;
  v41.candidate_source_layer_id = 20;
  v41.candidate_topk_blocks = 3;
  Dsv4AttnConfig v4;
  v4.sliding_window = 128;
  v4.compress_ratios = {0, 0};
  BaseModelConfig model;
  model.num_layer = 2;
  model.size_per_head = 512;
  model.vocab_size = 1000;
  model.dsa = &dsa;
  model.dsv41_attn = &v41;
  model.dsv4_attn = &v4;

  class TailCacheLayout : public BaseModelCacheLayout {
   public:
    TailCacheLayout(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config) {
      PipelineConfig pipeline;
      pipeline.lower_layer_idx = 0;
      pipeline.upper_layer_idx = 1;
      RegisterBlockCacheLayout("SWA-cache",
                               std::make_shared<DeepSeekV41SwaCacheLayout>(model_config, pipeline, runtime_config));
    }
  };

  Tensor swa_pool(LOCATION_DEVICE, TYPE_BF16, {kPoolBlocks, 128, 512});

  // Builds the tail for one (cp_size, flash row count) pair. Everything else is identical, so any
  // difference in the result comes from the narrowed field alone.
  auto build_once = [&](size_t cp_size, size_t flash_rows, DeepSeekV41TailAttentionMetadata& tail, Stream& h2d) {
    runtime.parallel_basic_config.attn_cp_size = cp_size;
    DeepSeekV41SharedAttentionMeta full_shared;
    TailCacheLayout layout(model, runtime);
    full_shared.shared_mqa_v41.Init(runtime, model, /*layer_num_on_node=*/2, /*layer_start_on_node=*/0, layout);
    full_shared.shared_indexer.Init(runtime, model, /*layer_num_on_node=*/2, /*max_table_block_num=*/kPoolBlocks,
                                    /*rank=*/0);
    full_shared.layer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {5});
    full_shared.dsa.layer_indexer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {5});
    TailCacheLayout tail_layout(model, runtime);
    tail.Init(runtime, model, full_shared, /*rank=*/0, /*layer_num_on_node=*/2, /*layer_start_on_node=*/0,
              /*max_table_block_num=*/kPoolBlocks, &tail_layout);

    ForwardRequest req = MakePrefillRequest(100 + kExtend);
    req.kv_cached_token_num = 100;
    req.swa_kv_cache_blocks = {0, 1, 2, 3, 4, 5, 6};
    req.swa_kv_cache_block_idx_offsets = {0, 1, 2, 3, 4, 5, 6};
    req.swa_block_base_addr = swa_pool.GetPtr<void>();
    req.swa_pool_block_num = kPoolBlocks;

    DeepSeekV41FlashAttentionMeta full;
    full.dp_reqs = {&req};
    // The only difference between the two builds: under CP this field holds this rank's share.
    full.total_dp_input_ids_len = flash_rows;
    full.block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 7});
    return tail.Build(full, full_shared, runtime, h2d, nullptr);
  };

  Stream h2d_plain;
  Stream h2d_cp;
  struct StreamGuard {
    Stream& first;
    Stream& second;
    ~StreamGuard() {
      StreamSynchronize(first);
      StreamSynchronize(second);
      first.Destroy();
      second.Destroy();
    }
  } streams{h2d_plain, h2d_cp};

  DeepSeekV41TailAttentionMetadata plain;
  const Status plain_built = build_once(/*cp_size=*/1, /*flash_rows=*/kExtend, plain, h2d_plain);
  if (!plain_built.OK()) StreamSynchronize(h2d_plain);
  ASSERT_TRUE(plain_built.OK()) << plain_built.ToString();

  // cp_size 2 zigzag-splits 300 new tokens into 150 per rank; that is what the flash meta carries.
  DeepSeekV41TailAttentionMetadata cp;
  const Status cp_built = build_once(/*cp_size=*/2, /*flash_rows=*/kExtend / 2, cp, h2d_cp);
  if (!cp_built.OK()) StreamSynchronize(h2d_cp);
  ASSERT_TRUE(cp_built.OK()) << cp_built.ToString();

  EXPECT_TRUE(cp.prepared);
  // The tail still covers the request's global row space, not the 150-row local share.
  EXPECT_EQ(cp.full_tokens, kExtend);
  EXPECT_EQ(cp.full_tokens, plain.full_tokens);
  EXPECT_EQ(cp.layout.total_tail_tokens, plain.layout.total_tail_tokens);
  EXPECT_EQ(cp.layout.token_indices, plain.layout.token_indices);
  EXPECT_EQ(cp.layout.tail_lens, plain.layout.tail_lens);
  EXPECT_EQ(cp.layout.query_starts, plain.layout.query_starts);
  // The mixed row space (tail rows + decode rows) and its width must agree rank for rank.
  EXPECT_EQ(cp.token_indices_host, plain.token_indices_host);
  EXPECT_EQ(cp.local_full_tokens, plain.local_full_tokens);
  EXPECT_EQ(cp.total_prefix_tokens, plain.total_prefix_tokens);
  EXPECT_EQ(cp.input_ids_host, plain.input_ids_host);
  EXPECT_EQ(cp.logits_indices_host, plain.logits_indices_host);

  // A flash field larger than the requests' global new-token count is inconsistent on every path:
  // outside CP the two must be equal, and under CP the field is this rank's zigzag-local share -- a
  // subset of the global count, so it can never exceed it. Both must fail loudly (e.g. a regression
  // that zigzag-splits the full forwarding_tokens length instead of the new-token count) instead of
  // letting every rank run the same wrong tail silently.
  DeepSeekV41TailAttentionMetadata inflated_plain;
  const Status inflated_plain_built =
      build_once(/*cp_size=*/1, /*flash_rows=*/kExtend + 1, inflated_plain, h2d_plain);
  if (!inflated_plain_built.OK()) StreamSynchronize(h2d_plain);
  ASSERT_FALSE(inflated_plain_built.OK());

  DeepSeekV41TailAttentionMetadata inflated_cp;
  const Status inflated_cp_built = build_once(/*cp_size=*/2, /*flash_rows=*/kExtend + 1, inflated_cp, h2d_cp);
  if (!inflated_cp_built.OK()) StreamSynchronize(h2d_cp);
  ASSERT_FALSE(inflated_cp_built.OK());
  EXPECT_NE(inflated_cp_built.ToString().find("CP share"), std::string::npos);
}
#endif

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
// Direct coverage for the two consistency guards of DeepSeekV41TailAttentionMetadata::Build --
// under CP the flash field carries this rank's zigzag-local share and may fall short of the
// requests' global new-token count but never exceed it; outside CP the flash field and the requests
// must agree exactly -- and for the mixed row space (flash tail rows plus decode bucket rows) that
// is laid out off that same global count. Every other input is a valid batch, so each failure is
// attributable to the guard under test.
namespace {

constexpr size_t kGuardPrefix = 100;  // cached prefix of the flash request
constexpr size_t kGuardExtend = 300;  // its new tokens: above the window, so the tail keeps 128 rows
constexpr size_t kGuardTailRows = MqaV41SharedAttentionMeta::kSwaSize;
constexpr size_t kGuardDecodeTokens = 3;  // 2 + 1 rows from two paged decode buckets
constexpr size_t kGuardMixedRows = kGuardTailRows + kGuardDecodeTokens;
constexpr size_t kGuardCapacity = 512;  // roomy capacity for the guards that do not constrain it

struct GuardModelConfigs {
  DsaConfig dsa;
  Dsv41AttnConfig v41;
  Dsv4AttnConfig v4;
  BaseModelConfig model;

  GuardModelConfigs() {
    dsa.index_topk = 4;
    v41.candidate_source_layer_id = 20;
    v41.candidate_topk_blocks = 3;
    v4.sliding_window = 128;
    v4.compress_ratios = {0, 0};
    model.num_layer = 2;
    model.size_per_head = 512;
    model.vocab_size = 1000;
    model.dsa = &dsa;
    model.dsv41_attn = &v41;
    model.dsv4_attn = &v4;
  }
};

RuntimeConfig MakeGuardRuntime(size_t cp_size, size_t max_step_tokens) {
  RuntimeConfig runtime{};
  runtime.inter_data_type = TYPE_FP32;
  runtime.max_step_token_num = max_step_tokens;
  runtime.max_batch_size = 4;
  // Dsv4IndexerMeta sizes its logits chunk from max_seq_len, which must be the longest real sequence.
  runtime.max_seq_len = kGuardPrefix + kGuardExtend;
  runtime.parallel_basic_config.attn_data_parallel_size = 1;
  runtime.parallel_basic_config.attn_cp_size = cp_size;
  runtime.enable_non_contiguous_swa_mode = false;
  runtime.attn_backend_config.block_token_num = 64;
  runtime.attn_backend_config.block_size = 128 * 512 * sizeof(uint16_t);
  runtime.attn_backend_config.kv_cache_dtype = TYPE_BF16;
  return runtime;
}

// A decode request whose new tokens sit in SWA pool block 1 under a 64-token block size.
ForwardRequest MakeGuardDecodeRequest(size_t decode_len) {
  ForwardRequest req = MakePrefillRequest(64 + decode_len);
  req.kv_cached_token_num = 64;
  return req;
}

#ifdef ENABLE_KUNLUN
constexpr int kGuardPoolBlocks = 8;

class GuardCacheLayout : public BaseModelCacheLayout {
 public:
  GuardCacheLayout(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config) {
    PipelineConfig pipeline;
    pipeline.lower_layer_idx = 0;
    pipeline.upper_layer_idx = 1;
    RegisterBlockCacheLayout("SWA-cache",
                             std::make_shared<DeepSeekV41SwaCacheLayout>(model_config, pipeline, runtime_config));
  }
};
#endif

// Runs one full tail Build with every guard-relevant input explicit: `flash_rows` is what
// full_flash.total_dp_input_ids_len carries, `max_step_tokens` becomes the tail's independent
// token capacity, and `with_decode` appends two paged buckets.
class TailGuardHarness {
 public:
#ifdef ENABLE_KUNLUN
  TailGuardHarness() {
    context = std::make_shared<Context>();
    context->global = std::make_shared<GlobalContext>(1, 1, 4, nullptr);
    context->device = std::make_shared<DeviceContext>(1);
    swa_pool = Tensor(LOCATION_DEVICE, TYPE_BF16, {kGuardPoolBlocks, 128, 512});
  }
#endif

  Status Build(size_t cp_size, size_t flash_rows, size_t max_step_tokens, bool with_decode,
               DeepSeekV41TailAttentionMetadata& tail, Stream& h2d) {
    RuntimeConfig runtime = MakeGuardRuntime(cp_size, max_step_tokens);
    ForwardRequest req = MakePrefillRequest(kGuardPrefix + kGuardExtend);
    req.kv_cached_token_num = kGuardPrefix;
    // Declared beside the flash request so they outlive the pages that point at them: Build runs
    // after the pages are assembled, and the buckets' dp_reqs must stay valid until it returns.
    ForwardRequest decode_two = MakeGuardDecodeRequest(2);
    ForwardRequest decode_one = MakeGuardDecodeRequest(1);

    DeepSeekV41SharedAttentionMeta full_shared;
    DeepSeekV41FlashAttentionMeta full;
    full.dp_reqs = {&req};
    // The field under test: the requests themselves sum to kGuardExtend new tokens.
    full.total_dp_input_ids_len = flash_rows;
    full.block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 7});

#ifdef ENABLE_KUNLUN
    req.swa_kv_cache_blocks = {0, 1, 2, 3, 4, 5, 6};
    req.swa_kv_cache_block_idx_offsets = {0, 1, 2, 3, 4, 5, 6};
    req.swa_block_base_addr = swa_pool.GetPtr<void>();
    req.swa_pool_block_num = kGuardPoolBlocks;

    GuardCacheLayout full_layout(configs.model, runtime);
    full_shared.shared_mqa_v41.Init(runtime, configs.model, /*layer_num_on_node=*/2,
                                    /*layer_start_on_node=*/0, full_layout);
    full_shared.shared_indexer.Init(runtime, configs.model, /*layer_num_on_node=*/2,
                                    /*max_table_block_num=*/kGuardPoolBlocks, /*rank=*/0);
    full_shared.layer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {5});
    full_shared.dsa.layer_indexer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {5});
    GuardCacheLayout tail_layout(configs.model, runtime);
    tail.Init(runtime, configs.model, full_shared, /*rank=*/0, /*layer_num_on_node=*/2,
              /*layer_start_on_node=*/0, /*max_table_block_num=*/kGuardPoolBlocks, &tail_layout);
#else
    req.swa_kv_cache_blocks = {7, 8};
    req.swa_kv_cache_block_idx_offsets = {0, 1};
    full_shared.mla.tile_scheduler_metadatas.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                                          std::vector<size_t>{1, 32, 1});
    full_shared.mqa_v41.c1_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
    full_shared.mqa_v41.c2_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
    full_shared.mqa_v41.block_token_num = 256;
    full_shared.layer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
    full_shared.dsa.layer_indexer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
    tail.Init(runtime, configs.model, full_shared);
    // Host traces of the source layers' indexer metadata, as the standard builders leave them.
    for (int ratio : {1, 2}) {
      auto& indexer = ratio == 1 ? full.c1_indexer : full.c2_indexer;
      auto& shared = ratio == 1 ? full_shared.c1_indexer : full_shared.c2_indexer;
      indexer.total_dp_input_ids_len = kGuardExtend;
      indexer.max_compressed_seq_len = (kGuardPrefix + kGuardExtend) / ratio;
      indexer.compressed_seq_len_offset_host = {0, indexer.max_compressed_seq_len};
      indexer.compressed_seq_len_offset_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {2});
      for (size_t t = 0; t < kGuardExtend; ++t) {
        const int visible = static_cast<int>((kGuardPrefix + t + 1) / ratio);
        indexer.cu_seq_len_end_host.push_back(visible);
        indexer.cu_seq_len_k_start_host.push_back(0);
        indexer.cu_seq_len_k_end_host.push_back(visible);
        indexer.batch_indices_host.push_back(0);
        indexer.cu_seq_len_blocks_host.push_back((visible + 7) / 8);
      }
      shared.chunk_token_starts_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2});
      shared.chunk_kv_token_ranges_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2});
      shared.chunk_max_compressed_kv_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
      shared.chunk_token_starts_host.GetPtr<int32_t>()[0] = 0;
      shared.chunk_token_starts_host.GetPtr<int32_t>()[1] = static_cast<int32_t>(kGuardExtend);
      shared.chunk_kv_token_ranges_host.GetPtr<int32_t>()[0] = 0;
      shared.chunk_kv_token_ranges_host.GetPtr<int32_t>()[1] = indexer.max_compressed_seq_len;
      shared.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>()[0] = indexer.max_compressed_seq_len;
      shared.compress_ratio = ratio;
    }
#endif

    std::vector<std::unique_ptr<PagedAttentionMeta>> pages;
    if (with_decode) {
#ifdef ENABLE_KUNLUN
      for (ForwardRequest* decode : {&decode_two, &decode_one}) {
        decode->swa_kv_cache_blocks = {0, 1};
        decode->swa_kv_cache_block_idx_offsets = {0, 1};
        decode->swa_block_base_addr = swa_pool.GetPtr<void>();
        decode->swa_pool_block_num = kGuardPoolBlocks;
      }
#endif
      auto two = std::make_unique<DeepSeekV41PagedAttentionMeta>();
      two->q_seq_len = 2;
      two->total_dp_input_ids_len = 2;
      two->dp_reqs = {&decode_two};
#ifndef ENABLE_KUNLUN
      two->mqa_v41.raw_out_loc_host = {31, 32};
#endif
      pages.push_back(std::move(two));
      auto one = std::make_unique<DeepSeekV41PagedAttentionMeta>();
      one->q_seq_len = 1;
      one->total_dp_input_ids_len = 1;
      one->dp_reqs = {&decode_one};
#ifndef ENABLE_KUNLUN
      one->mqa_v41.raw_out_loc_host = {51};
#endif
      pages.push_back(std::move(one));
    }
    return tail.Build(full, full_shared, runtime, h2d, with_decode ? &pages : nullptr);
  }

 private:
  GuardModelConfigs configs;
#ifdef ENABLE_KUNLUN
  std::shared_ptr<Context> context;
  Tensor swa_pool;
#endif
};

}  // namespace

// The CP guard: full_flash.total_dp_input_ids_len is this rank's zigzag-local share under CP, so
// it may fall short of the requests' global new-token count but must never exceed it.
TEST_F(DeepSeekV41LateLayerTailTest, TailBuildCpShareMustNotExceedTheRequestRowSpace) {
  TailGuardHarness harness;
  Stream h2d;
  struct StreamGuard {
    Stream& stream;
    ~StreamGuard() {
      StreamSynchronize(stream);
      stream.Destroy();
    }
  } stream_guard{h2d};

  // A proper zigzag-local share (cp_size 2 halves the 300 new tokens) and the degenerate equal
  // case both stay within the global row space and build the whole tail.
  DeepSeekV41TailAttentionMetadata half_share;
  Status built = harness.Build(/*cp_size=*/2, kGuardExtend / 2, kGuardCapacity, /*with_decode=*/false, half_share, h2d);
  if (!built.OK()) StreamSynchronize(h2d);
  ASSERT_TRUE(built.OK()) << built.ToString();
  EXPECT_TRUE(half_share.prepared);
  EXPECT_EQ(half_share.full_tokens, kGuardExtend);
  EXPECT_EQ(half_share.layout.total_tail_tokens, kGuardTailRows);

  DeepSeekV41TailAttentionMetadata full_share;
  built = harness.Build(/*cp_size=*/2, kGuardExtend, kGuardCapacity, /*with_decode=*/false, full_share, h2d);
  if (!built.OK()) StreamSynchronize(h2d);
  ASSERT_TRUE(built.OK()) << built.ToString();
  EXPECT_TRUE(full_share.prepared);
  EXPECT_EQ(full_share.layout.total_tail_tokens, kGuardTailRows);

  // One row above the requests' global count is inconsistent on every rank and must fail loudly.
  DeepSeekV41TailAttentionMetadata inflated;
  const Status inflated_built =
      harness.Build(/*cp_size=*/2, kGuardExtend + 1, kGuardCapacity, /*with_decode=*/false, inflated, h2d);
  if (!inflated_built.OK()) StreamSynchronize(h2d);
  ASSERT_FALSE(inflated_built.OK());
  EXPECT_NE(inflated_built.ToString().find("CP share"), std::string::npos);
  EXPECT_FALSE(inflated.prepared);
}

// The non-CP guard: without the zigzag split the flash field and the requests must agree exactly,
// in both directions.
TEST_F(DeepSeekV41LateLayerTailTest, TailBuildFlashCountMustMatchTheRequestsOutsideCp) {
  TailGuardHarness harness;
  Stream h2d;
  struct StreamGuard {
    Stream& stream;
    ~StreamGuard() {
      StreamSynchronize(stream);
      stream.Destroy();
    }
  } stream_guard{h2d};

  DeepSeekV41TailAttentionMetadata tail;
  const Status built = harness.Build(/*cp_size=*/1, kGuardExtend, kGuardCapacity, /*with_decode=*/false, tail, h2d);
  if (!built.OK()) StreamSynchronize(h2d);
  ASSERT_TRUE(built.OK()) << built.ToString();
  EXPECT_TRUE(tail.prepared);
  EXPECT_EQ(tail.full_tokens, kGuardExtend);
  EXPECT_EQ(tail.layout.total_tail_tokens, kGuardTailRows);

  for (size_t rows : {kGuardExtend + 1, kGuardExtend - 1}) {
    DeepSeekV41TailAttentionMetadata mismatched;
    const Status mismatch =
        harness.Build(/*cp_size=*/1, rows, kGuardCapacity, /*with_decode=*/false, mismatched, h2d);
    if (!mismatch.OK()) StreamSynchronize(h2d);
    ASSERT_FALSE(mismatch.OK());
    EXPECT_NE(mismatch.ToString().find("disagree about this batch"), std::string::npos);
    EXPECT_FALSE(mismatched.prepared);
  }
}

// The decode rows are appended to the mixed row space at the GLOBAL flash row count, which is the
// one number PCP narrows. Reading the zigzag-narrowed field here would start the decode rows inside
// the prefill row space and alias real tail rows, so this builds the same batch with the field
// holding the global count (cp_size 1) and this rank's local share (cp_size 2) and requires the two
// mixed layouts to be identical.
TEST_F(DeepSeekV41LateLayerTailTest, MixedTailRowsFollowTheGlobalFlashRowSpaceWithDecodeBuckets) {
  TailGuardHarness harness;
  Stream h2d;
  struct StreamGuard {
    Stream& stream;
    ~StreamGuard() {
      StreamSynchronize(stream);
      stream.Destroy();
    }
  } stream_guard{h2d};

  DeepSeekV41TailAttentionMetadata plain;
  const Status built = harness.Build(/*cp_size=*/1, kGuardExtend, kGuardCapacity, /*with_decode=*/true, plain, h2d);
  if (!built.OK()) StreamSynchronize(h2d);
  ASSERT_TRUE(built.OK()) << built.ToString();
  EXPECT_TRUE(plain.prepared);
  EXPECT_EQ(plain.full_tokens, kGuardExtend + kGuardDecodeTokens);
  EXPECT_EQ(plain.local_full_tokens, kGuardExtend + kGuardDecodeTokens);
  ASSERT_EQ(plain.token_indices_host.size(), kGuardMixedRows);
  // The 128 flash tail rows stay inside the global prefill row space...
  for (size_t r = 0; r < kGuardTailRows; ++r) {
    EXPECT_LT(static_cast<size_t>(plain.token_indices_host[r]), kGuardExtend) << "tail row " << r;
  }
  // ...and the 3 decode rows follow it contiguously, never overlapping those rows.
  for (size_t d = 0; d < kGuardDecodeTokens; ++d) {
    EXPECT_EQ(static_cast<size_t>(plain.token_indices_host[kGuardTailRows + d]), kGuardExtend + d);
  }

  // cp_size 2 with the flash field narrowed to this rank's half: the mixed layout must not move.
  DeepSeekV41TailAttentionMetadata cp;
  const Status cp_built =
      harness.Build(/*cp_size=*/2, kGuardExtend / 2, kGuardCapacity, /*with_decode=*/true, cp, h2d);
  if (!cp_built.OK()) StreamSynchronize(h2d);
  ASSERT_TRUE(cp_built.OK()) << cp_built.ToString();
  EXPECT_TRUE(cp.prepared);
  EXPECT_EQ(cp.full_tokens, plain.full_tokens);
  EXPECT_EQ(cp.local_full_tokens, plain.local_full_tokens);
  EXPECT_EQ(cp.token_indices_host, plain.token_indices_host);
}
#endif

#ifdef ENABLE_CUDA
TEST_F(DeepSeekV41LateLayerTailTest, TailMetadataReusesStorageAndMigratesSourceRows) {
  RuntimeConfig runtime{};
  runtime.inter_data_type = TYPE_BF16;
  runtime.max_step_token_num = 512;
  runtime.max_batch_size = 2;
  runtime.parallel_basic_config.attn_data_parallel_size = 1;
  runtime.enable_non_contiguous_swa_mode = false;
  DsaConfig dsa;
  dsa.index_topk = 4;
  Dsv41AttnConfig attention;
  attention.candidate_source_layer_id = 20;
  attention.candidate_topk_blocks = 3;
  BaseModelConfig model;
  model.vocab_size = 1000;
  model.dsa = &dsa;
  model.dsv41_attn = &attention;
  DeepSeekV41SharedAttentionMeta full_shared;
  full_shared.mla.tile_scheduler_metadatas.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                                        std::vector<size_t>{1, 32, 1});
  full_shared.mqa_v41.c1_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
  full_shared.mqa_v41.c2_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
  full_shared.mqa_v41.block_token_num = 256;
#  if defined(HAS_SM120) || defined(HAS_SM120A)
  full_shared.mqa_v41.reuse_sm120_swa_metadata = true;
#  endif
  full_shared.layer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
  full_shared.dsa.layer_indexer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
  DeepSeekV41TailAttentionMetadata tail;
  tail.Init(runtime, model, full_shared);
  void* indices_backing = tail.token_indices.GetPtr<void>();
  void* rotary_backing = tail.shared->rotary_embedding_pos.GetPtr<void>();
  void* topk_backing = tail.tail_topk_indices.GetPtr<void>();
  auto context = MakeContext();
  GatherFirstDimLayer gather;
  ASSERT_TRUE(gather.Init({}, runtime, context, 0).OK());
  Stream& compute = context->device->GetPrimaryComputeStream();
  ScopedStream transfers;
  transfers.compute = &compute;
  Stream& h2d = transfers.stream;
  for (size_t extend : {size_t{300}, size_t{5}, size_t{350}}) {
    SCOPED_TRACE(extend);
    auto req = MakePrefillRequest(100 + extend, 0, 100);
    req.swa_kv_cache_blocks = {7, 8};
    req.swa_kv_cache_block_idx_offsets = {0, 1};
    DeepSeekV41FlashAttentionMeta full;
    full.dp_reqs = {&req};
    full.total_dp_input_ids_len = extend;
    full.block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 2});
    for (int ratio : {1, 2}) {
      auto& indexer = ratio == 1 ? full.c1_indexer : full.c2_indexer;
      auto& shared = ratio == 1 ? full_shared.c1_indexer : full_shared.c2_indexer;
      indexer.total_dp_input_ids_len = extend;
      indexer.max_compressed_seq_len = (100 + extend) / ratio;
      indexer.compressed_seq_len_offset_host = {0, indexer.max_compressed_seq_len};
      indexer.compressed_seq_len_offset_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {2});
      for (size_t t = 0; t < extend; ++t) {
        const int visible = (101 + t) / ratio;
        indexer.cu_seq_len_end_host.push_back(visible);
        indexer.cu_seq_len_k_start_host.push_back(0);
        indexer.cu_seq_len_k_end_host.push_back(visible);
        indexer.batch_indices_host.push_back(0);
        indexer.cu_seq_len_blocks_host.push_back((visible + 7) / 8);
      }
      shared.chunk_token_starts_host = HostIntTensor({0, static_cast<int32_t>(extend)});
      shared.chunk_kv_token_ranges_host = HostIntTensor({0, static_cast<int32_t>(indexer.max_compressed_seq_len)});
      shared.chunk_max_compressed_kv_lens_host = HostIntTensor({static_cast<int32_t>(indexer.max_compressed_seq_len)});
      shared.compress_ratio = ratio;
    }
    auto decode_two = MakeDecodeRequest(604, 2);
    auto decode_one = MakeDecodeRequest(599, 1);
    std::vector<std::unique_ptr<PagedAttentionMeta>> pages;
    if (extend != 5) {
      for (const auto& entry :
           {std::pair<ForwardRequest*, std::vector<int32_t>>{&decode_two, {31, 32}}, {&decode_one, {51}}}) {
        auto page = std::make_unique<DeepSeekV41PagedAttentionMeta>();
        page->q_seq_len = page->total_dp_input_ids_len = entry.second.size();
        page->dp_reqs = {entry.first};
        page->mqa_v41.raw_out_loc_host = entry.second;
        pages.push_back(std::move(page));
      }
    }
    const size_t decoded = pages.empty() ? 0 : 3;
    const Status built = tail.Build(full, full_shared, runtime, h2d, &pages);
    if (!built.OK()) StreamSynchronize(h2d);
    ASSERT_TRUE(built.OK()) << built.ToString();
    if (extend <= 128) {
      EXPECT_FALSE(tail.prepared);
      continue;
    }
    ASSERT_TRUE(tail.prepared);
    EXPECT_EQ(tail.logits_indices_host, (std::vector<uint64_t>{127, 129, 130}));
    EXPECT_EQ(tail.token_indices.GetPtr<void>(), indices_backing);
    EXPECT_EQ(tail.shared->rotary_embedding_pos.GetPtr<void>(), rotary_backing);
    EXPECT_EQ(tail.tail_topk_indices.GetPtr<void>(), topk_backing);
    auto& tail_flash = static_cast<DeepSeekV41FlashAttentionMeta&>(*tail.flash);
    EXPECT_EQ(tail_flash.block_table.GetPtr<void>(), full.block_table.GetPtr<void>());
    EXPECT_EQ(tail.shared->layer_kv_cache_ptr.GetPtr<void>(), full_shared.layer_kv_cache_ptr.GetPtr<void>());
    EXPECT_EQ(tail_flash.c1_indexer.compressed_seq_len_offset_tensor.GetPtr<void>(),
              full.c1_indexer.compressed_seq_len_offset_tensor.GetPtr<void>());
    EXPECT_EQ(tail.shared->c2_indexer.cu_seq_len_end_tensor.GetPtr<void>(false), nullptr);
    EXPECT_EQ(tail.full_tokens, extend + decoded);
    EXPECT_EQ(tail.shared->c1_indexer.dp_decode_tokens, decoded);
    EXPECT_EQ(tail.input_ids.shape[0], tail.layout.total_tail_tokens + decoded);
    EXPECT_EQ(tail_flash.rotary_embedding_pos.shape[0], tail.layout.total_tail_tokens);
    if (decoded) {
      ASSERT_GE(tail.raw_out_loc_host.size(), tail.layout.total_tail_tokens + decoded);
      EXPECT_EQ((std::vector<int32_t>(tail.raw_out_loc_host.end() - decoded, tail.raw_out_loc_host.end())),
                (std::vector<int32_t>{31, 32, 51}));
    }
#  if defined(HAS_SM120) || defined(HAS_SM120A)
    StreamSynchronize(h2d);
    EXPECT_EQ(tail_flash.mqa_v41.sm120_swa_indices_tensor.GetPtr<void>(),
              tail_flash.mqa_v41.swa_block_indices_tensor.GetPtr<void>());
    EXPECT_EQ(Download<int32_t>(tail_flash.mqa_v41.sm120_swa_lengths_tensor, compute), RowRange<int32_t>(1, 129));
#  endif
    const auto source_topk = RowRange<int32_t>(0, (extend + decoded) * 4);
    const auto source_candidates = RowRange<int32_t>(1000, 1000 + (extend + decoded) * 3);
    Tensor full_topk = Upload(source_topk, TYPE_INT32, {extend + decoded, 4}, compute);
    full_shared.dsa.hierarchical_candidate_blocks =
        Upload(source_candidates, TYPE_INT32, {extend + decoded, 3}, compute);
    StreamWaitEvent(compute, tail.ready_event);
    const Status migrated = tail.GatherSourceRows(full_topk, full_shared, gather);
    StreamSynchronize(compute);
    ASSERT_TRUE(migrated.OK()) << migrated.ToString();
    const auto result_topk = Download<int32_t>(tail.tail_topk_indices, compute);
    const auto result_candidates = Download<int32_t>(tail.shared->dsa.hierarchical_candidate_blocks, compute);
    ASSERT_EQ(result_topk.size(), tail.token_indices_host.size() * 4);
    ASSERT_EQ(result_candidates.size(), tail.token_indices_host.size() * 3);
    for (size_t row = 0; row < tail.token_indices_host.size(); ++row) {
      for (size_t column = 0; column < 4; ++column) {
        EXPECT_EQ(result_topk[row * 4 + column], source_topk[tail.token_indices_host[row] * 4 + column]);
      }
      for (size_t column = 0; column < 3; ++column) {
        EXPECT_EQ(result_candidates[row * 3 + column], source_candidates[tail.token_indices_host[row] * 3 + column]);
      }
    }
    EXPECT_EQ(full.c1_indexer.total_dp_input_ids_len, extend);
  }
  tail.Reset();
  EXPECT_FALSE(tail.prepared);
  Tensor stale_topk(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 4});
  EXPECT_FALSE(tail.GatherSourceRows(stale_topk, full_shared, gather).OK());
}

#endif

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
TEST_F(DeepSeekV41LateLayerTailTest, SourceAttentionPostThenTailFfnPrePreservesRows) {
  constexpr size_t kRows = 307, kHidden = 5120, kHc = 4;
#  ifdef ENABLE_CUDA
  std::string skip_reason;
  if (!CanRunMhcAotKernel("mhc_apply_pre_with_norm_kernel",
                          {{"hidden_size", ConvertToString(kHidden)},
                           {"norm_eps", ConvertToString(1e-6f)},
                           {"mhc_mult", ConvertToString(kHc)}},
                          skip_reason)) {
    GTEST_SKIP() << skip_reason;
  }
#  endif
  RuntimeConfig runtime{};
  runtime.inter_data_type = TYPE_BF16;
  runtime.max_step_token_num = kRows;
  auto context = MakeContext();
  Stream& stream = context->device->GetPrimaryComputeStream();
  std::vector<bfloat16> residual(kRows * kHc * kHidden), attention(kRows * kHidden);
  std::vector<float> pre(kRows * kHc), post(kRows * kHc), comb(kRows * kHc * kHc);
  for (size_t i = 0; i < residual.size(); ++i) residual[i] = ToBf16(0.05f * (static_cast<int>((i * 7) % 23) - 11));
  for (size_t i = 0; i < attention.size(); ++i) attention[i] = ToBf16(0.03f * (static_cast<int>((i * 11) % 19) - 9));
  for (size_t i = 0; i < pre.size(); ++i) {
    pre[i] = 0.1f * (1 + (i * 3) % 9);
    post[i] = 0.2f * (1 + (i * 5) % 7);
  }
  for (size_t i = 0; i < comb.size(); ++i) comb[i] = (i / kHc) % kHc == i % kHc ? 0.7f : 0.1f;
  Tensor full = Upload(residual, TYPE_BF16, {kRows, kHc * kHidden}, stream);
  Tensor split = Upload(residual, TYPE_BF16, {kRows, kHc * kHidden}, stream);
  Tensor attn = Upload(attention, TYPE_BF16, {kRows, kHidden}, stream);
  Tensor full_pre = Upload(pre, TYPE_FP32, {kRows, kHc}, stream);
  Tensor full_post = Upload(post, TYPE_FP32, {kRows, kHc}, stream);
  Tensor full_comb = Upload(comb, TYPE_FP32, {kRows, kHc * kHc}, stream);
  Tensor weight = Upload(std::vector<bfloat16>(kHidden, ToBf16(1.0f)), TYPE_BF16, {kHidden}, stream);
  // A long prompt's tail, a short prompt and two decode rows stay in packed order.
  std::vector<int32_t> selected(135);
  std::iota(selected.begin(), selected.begin() + 128, 172);
  std::iota(selected.begin() + 128, selected.end(), 300);
  Tensor rows = Upload(selected, TYPE_INT32, {selected.size()}, stream);
  MhcLayer mhc;
  ASSERT_TRUE(mhc.Init({1e-6f, uint32_t{kHc}, uint32_t{20}, 1e-6f, uint32_t{kHidden}}, runtime, context, 0).OK());
  Tensor full_ffn(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kRows, kHidden});
#  ifdef ENABLE_KUNLUN
  ASSERT_TRUE(
      mhc.ForwardPostApplyWithNormShift(&attn, &full_pre, &full_post, &full_comb, &weight, &full, &full_ffn).OK());
#  else
  ASSERT_TRUE(mhc.ForwardPost(&attn, &full_post, &full_comb, &full).OK());
  ASSERT_TRUE(mhc.ForwardApplyWithNormShift(&full, &full_pre, &weight, &full_ffn).OK());
#  endif
  ASSERT_TRUE(mhc.ForwardPost(&attn, &full_post, &full_comb, &split).OK());
  GatherFirstDimLayer gather;
  ASSERT_TRUE(gather.Init({}, runtime, context, 0).OK());
  Tensor compact(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {selected.size(), kHc * kHidden});
  Tensor compact_pre(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {selected.size(), kHc});
  Tensor compact_ffn(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {selected.size(), kHidden});
  Tensor expected(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {selected.size(), kHidden});
  ASSERT_TRUE(gather.Forward(&split, &rows, &compact).OK());
  ASSERT_TRUE(gather.Forward(&full_pre, &rows, &compact_pre).OK());
  ASSERT_TRUE(mhc.ForwardApplyWithNormShift(&compact, &compact_pre, &weight, &compact_ffn).OK());
  ASSERT_TRUE(gather.Forward(&full_ffn, &rows, &expected).OK());
  const auto actual_host = Download<bfloat16>(compact_ffn, stream);
  const auto expected_host = Download<bfloat16>(expected, stream);
  double error = 0, reference = 0;
  for (size_t i = 0; i < actual_host.size(); ++i) {
    const double value = FromBf16(expected_host[i]), difference = FromBf16(actual_host[i]) - value;
    error += difference * difference;
    reference += value * value;
  }
  ASSERT_GT(reference, 0);
  EXPECT_LT(error, 3e-3 * 3e-3 * reference);
}

TEST_F(DeepSeekV41LateLayerTailTest, CompactHeadPreservesSampledRowsWithMatchingShiftCoefficients) {
  constexpr size_t kRows = 12, kHidden = 4096, kHc = 4;
#  ifdef ENABLE_CUDA
  std::string skip_reason;
  if (!CanRunMhcAotKernel("mhc_apply_pre_kernel",
                          {{"hidden_size", ConvertToString(kHidden)}, {"mhc_mult", ConvertToString(kHc)}},
                          skip_reason)) {
    GTEST_SKIP() << skip_reason;
  }
#  endif
  RuntimeConfig runtime{};
  runtime.inter_data_type = TYPE_BF16;
  runtime.max_step_token_num = kRows;
  auto context = MakeContext();
  Stream& stream = context->device->GetPrimaryComputeStream();
  std::vector<bfloat16> hidden(kRows * kHc * kHidden);
  std::vector<float> pre(kRows * kHc);
  for (size_t i = 0; i < hidden.size(); ++i) {
    hidden[i] = ToBf16(0.05f * (static_cast<int>((i * 7) % 23) - 11));
  }
  for (size_t i = 0; i < pre.size(); ++i) pre[i] = 0.1f * (1 + (i * 3) % 9);
  Tensor full = Upload(hidden, TYPE_BF16, {kRows, kHc * kHidden}, stream);
  Tensor full_pre = Upload(pre, TYPE_FP32, {kRows, kHc}, stream);
  // Two prompt tails followed by all decode rows; select several logits per request.
  Tensor rows = Upload(std::vector<int32_t>{2, 3, 7, 8, 9, 10, 11}, TYPE_INT32, {7}, stream);
  Tensor full_logits = Upload(std::vector<uint64_t>{3, 8, 9, 10, 11}, TYPE_UINT64, {5}, stream);
  Tensor compact(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {7, kHc * kHidden});
  Tensor compact_pre(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {7, kHc});
  GatherFirstDimLayer gather;
  ASSERT_TRUE(gather.Init({}, runtime, context, 0).OK());
  ASSERT_TRUE(gather.Forward(&full, &rows, &compact).OK());
  ASSERT_TRUE(gather.Forward(&full_pre, &rows, &compact_pre).OK());
  MhcLayer shift;
  ASSERT_TRUE(shift.Init({1e-6f, uint32_t{kHc}, uint32_t{20}, 1e-6f, uint32_t{kHidden}}, runtime, context, 0).OK());
  LayernormLayer norm;
  ASSERT_TRUE(norm.Init({1e-6f}, runtime, context, 0).OK());
  Tensor weight = Upload(std::vector<bfloat16>(kHidden, ToBf16(1.0f)), TYPE_BF16, {kHidden}, stream);
  AssembleTokensHiddenLayer assemble;
  ASSERT_TRUE(assemble.Init({}, runtime, context, 0).OK());
  auto head_rows = [&](const Tensor& residual, const Tensor& coefficients, const Tensor& logits) {
    Tensor folded(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {residual.shape[0], kHidden});
    EXPECT_TRUE(shift.ForwardApplyShift(&residual, &coefficients, &folded).OK());
    EXPECT_TRUE(norm.Forward(&folded, &weight, &folded).OK());
    Tensor selected(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {5, kHidden});
    EXPECT_TRUE(assemble.Forward(&folded, &logits, &selected).OK());
    return Download<uint16_t>(selected, stream);
  };
  const auto expected = head_rows(full, full_pre, full_logits);
  Tensor compact_logits = Upload(std::vector<uint64_t>{1, 3, 4, 5, 6}, TYPE_UINT64, {5}, stream);
  EXPECT_EQ(head_rows(compact, compact_pre, compact_logits), expected);
}

TEST_F(DeepSeekV41LateLayerTailTest, UnsupportedReadersSkipTailAcrossPrefillAndDecodeGroups) {
  RuntimeConfig runtime{};
  BaseModelConfig model;
  DeepSeekV41AttentionMetaCreator creator({model, runtime, 0, 0, 0, GetDecodeTokenNumThreshold(), false, 0});
  DeepSeekV41SharedAttentionMeta shared;
  // Rejection must happen before Build(), which requires initialized backend buffers.
  shared.late_layer_tail = std::make_unique<DeepSeekV41TailAttentionMetadata>();
  DeepSeekV41FlashAttentionMeta flash;
  Event event;
  const std::vector<std::string> kv_types;
  const std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> kv_offsets;
  AttentionBuilderConfig config{model,    runtime,    false, false, 0,       0,     0,
                                kv_types, kv_offsets, 0,     0,     nullptr, event, event};
  for (bool decode : {false, true}) {
    for (bool custom_logits : {false, true}) {
      SCOPED_TRACE(testing::Message() << "decode=" << decode << " custom_logits=" << custom_logits);
      std::vector<ForwardRequest> reqs{MakePrefillRequest(300),
                                       decode ? MakeDecodeRequest(64, 1, 1) : MakePrefillRequest(300, 0, 0, 1)};
      if (custom_logits) {
        reqs.back().logits_custom_length = 2;
      } else {
        auto targets = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
        targets->emplace("transformer", TargetDescribe{});
        reqs.back().request_target = targets;
      }
      flash.dp_reqs = {&reqs.front()};
      ASSERT_NO_THROW(creator.PrepareLateLayerTailMetadata(flash, shared, config, {}, reqs));
      EXPECT_FALSE(shared.late_layer_tail->prepared);
    }
  }
}

// The trunk spans all DP groups even when the local group has no flash rows.
class DeepSeekV41GlobalTailTest : public DeepSeekV41LateLayerTailTest {
 protected:
  void SetUp() override {
    DeepSeekV41LateLayerTailTest::SetUp();
    full_shared.late_layer_tail = std::make_unique<DeepSeekV41TailAttentionMetadata>();
    auto& tail = *full_shared.late_layer_tail;
    runtime.max_step_token_num = 512;
    runtime.max_batch_size = 4;
    runtime.parallel_basic_config.tensor_parallel_size = 4;
    runtime.parallel_basic_config.attn_data_parallel_size = 4;
    runtime.parallel_basic_config.attn_tensor_parallel_size = 1;
    runtime.enable_non_contiguous_swa_mode = false;
    dsa.index_topk = 4;
    model.vocab_size = 1000;
    model.dsa = &dsa;
    model.dsv41_attn = &attention;
#  ifdef ENABLE_CUDA
    full_shared.mla.tile_scheduler_metadatas.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                                          std::vector<size_t>{1, 32, 1});
    full_shared.mqa_v41.c1_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
    full_shared.mqa_v41.c2_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
    full_shared.mqa_v41.block_token_num = 256;
    tail.Init(runtime, model, full_shared);
#  else
    // Only global row buffers are needed; avoid constructing Kunlun attention layers.
    tail.token_capacity = DeepSeekV41TailAttentionMetadata::TokenCapacity(runtime);
    tail.shared = std::make_unique<DeepSeekV41SharedAttentionMeta>();
    tail.flash = std::make_unique<DeepSeekV41FlashAttentionMeta>();
    tail.trunk_token_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {tail.token_capacity});
    tail.input_ids = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {tail.token_capacity});
    tail.token_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {tail.token_capacity});
    tail.tail_topk_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {tail.token_capacity, dsa.index_topk});
    EventCreateWithFlags(&tail.ready_event, EVENT_DISABLE_TIMING);
#  endif
  }

  RuntimeConfig runtime{};
  DsaConfig dsa;
  Dsv41AttnConfig attention;
  BaseModelConfig model;
  DeepSeekV41SharedAttentionMeta full_shared;
  DeepSeekV41FlashAttentionMeta empty_flash;
  ScopedStream transfers;
};

TEST_F(DeepSeekV41GlobalTailTest, EmptyLocalGroupPublishesGlobalRowsAndPadsEmptyGroups) {
  auto& tail = *full_shared.late_layer_tail;
  const std::vector<ForwardRequest> reqs{MakePrefillRequest(5), MakePrefillRequest(6, 0, 0, 1)};
  const Status status = tail.Build(empty_flash, full_shared, runtime, transfers.stream, nullptr, &reqs);
  ASSERT_TRUE(status.OK()) << status.ToString();
  EXPECT_TRUE(tail.prepared);
  EXPECT_EQ(tail.local_full_tokens, 0u);
  EXPECT_EQ(tail.full_tokens, 11u);
  EXPECT_EQ(tail.trunk_tail_tokens, 11u);
  EXPECT_EQ(tail.trunk_group_offsets, (std::vector<int32_t>{0, 5, 11, 11}));
  EXPECT_EQ(tail.input_ids.shape[0], 11u);
  EXPECT_EQ(Download<int32_t>(tail.trunk_token_indices, transfers.stream), RowRange<int32_t>(0, 11));
}

TEST_F(DeepSeekV41GlobalTailTest, MixedPrefillAndDecodePreservesTrunkAndLogitsRows) {
  auto& tail = *full_shared.late_layer_tail;
  // Group 0 keeps [72, 202); group 1 keeps [202, 208), including every decode row.
  std::vector<ForwardRequest> reqs{MakePrefillRequest(200), MakeDecodeRequest(32, 1), MakeDecodeRequest(48, 1),
                                   MakePrefillRequest(5, 0, 0, 1), MakeDecodeRequest(64, 1, 1)};
  for (size_t index : {1u, 2u, 4u}) ASSERT_EQ(reqs[index].GetType(), ForwardRequestType::kPage);
  ASSERT_TRUE(tail.Build(empty_flash, full_shared, runtime, transfers.stream, nullptr, &reqs).OK());
  EXPECT_EQ(tail.full_tokens, 208u);
  EXPECT_EQ(tail.trunk_tail_tokens, 136u);
  EXPECT_EQ(tail.trunk_token_starts, (std::vector<int32_t>{72, 200, 201, 202, 207}));
  EXPECT_EQ(tail.trunk_tail_lens, (std::vector<int32_t>{128, 1, 1, 5, 1}));
  EXPECT_EQ(tail.trunk_group_offsets, (std::vector<int32_t>{0, 130, 136, 136}));
  EXPECT_EQ(Download<int32_t>(tail.trunk_token_indices, transfers.stream), RowRange<int32_t>(72, 208));
  for (auto& req : reqs) req.own_logits_row_num = 1;
  ASSERT_TRUE(tail.Build(empty_flash, full_shared, runtime, transfers.stream, nullptr, &reqs).OK());
  EXPECT_EQ(tail.logits_indices_host, (std::vector<uint64_t>{127, 128, 129, 134, 135}));
}

#  ifdef ENABLE_CUDA
TEST_F(DeepSeekV41LateLayerTailTest, SharedTailWorkspaceMatchesPrivateRowsAfterGrowthAndOverwrite) {
  constexpr size_t full_tokens = 12;
  constexpr size_t max_row_bytes = 4 * 5120 * sizeof(uint16_t);
  constexpr size_t logical_bytes = full_tokens * max_row_bytes;
  constexpr size_t guard_bytes = 256;
  int rank = -1;
  GetDevice(&rank);
  LayerWorkspaceManager manager(rank);
  V41TailWorkspace shared_workspace;
  shared_workspace.Init(full_tokens, max_row_bytes, manager.GetWorkspace(logical_bytes));
  const Tensor* const owner_object = &shared_workspace.GetTensor();
  const size_t original_bytes = shared_workspace.GetTensor().GetTotalBytes();
  const size_t requested_bytes = original_bytes + logical_bytes + guard_bytes;
  manager.GetWorkspace(requested_bytes);
  EXPECT_EQ(&shared_workspace.GetTensor(), owner_object);
  EXPECT_GE(shared_workspace.GetTensor().GetTotalBytes(), requested_bytes);
  EXPECT_GT(shared_workspace.GetTensor().GetTotalBytes(), original_bytes);
  V41TailWorkspace private_workspace;
  private_workspace.Init(
      full_tokens, max_row_bytes,
      std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{logical_bytes}));
  Tensor indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {full_tokens});
  Stream compute;
  struct StreamGuard {
    Stream& stream;
    ~StreamGuard() {
      StreamSynchronize(stream);
      stream.Destroy();
    }
  } stream_guard{compute};
  const std::vector<uint8_t> canary(guard_bytes, 0xd7);
  for (const auto& geometry :
       std::vector<std::pair<DataType, size_t>>{{TYPE_BF16, 4 * 5120}, {TYPE_BF16, 3 * 5120}, {TYPE_FP32, 4}}) {
    SCOPED_TRACE(geometry.second);
    const size_t row_bytes = geometry.second * GetTypeSize(geometry.first);
    Tensor shared_rows(MemoryLocation::LOCATION_DEVICE, geometry.first, {full_tokens, geometry.second});
    Tensor private_rows(MemoryLocation::LOCATION_DEVICE, geometry.first, {full_tokens, geometry.second});
    const Tensor shared_full = shared_rows;
    const Tensor private_full = private_rows;
    for (int step = 0; step < 4; ++step) {
      SCOPED_TRACE(step);
      DeepSeekV41TailAttentionMetadata tail;
      tail.full_tokens = full_tokens;
      if (step == 1) {
        for (int i = 0; i < 10; ++i) tail.layout.token_indices.push_back(i);
        tail.layout.tail_lens = {10};
      } else if (step != 2) {
        tail.layout.token_indices = {2, 3, 7, 8, 9};
        tail.layout.tail_lens = {2, 3};
      }
      tail.layout.total_tail_tokens = tail.layout.token_indices.size();
      tail.token_indices_host.assign(tail.layout.token_indices.begin(), tail.layout.token_indices.end());
      tail.token_indices_host.insert(tail.token_indices_host.end(), {10, 11});
      const size_t compact_tokens = tail.token_indices_host.size();
      tail.trunk_tail_tokens = compact_tokens;
      tail.trunk_tail_lens = tail.layout.tail_lens;
      tail.trunk_tail_lens.push_back(2);
      tail.trunk_token_starts = step == 1 ? std::vector<int32_t>{0, 10}
                                          : (step == 2 ? std::vector<int32_t>{10} : std::vector<int32_t>{2, 7, 10});
      const std::vector<int> row_indices(tail.token_indices_host.begin(), tail.token_indices_host.end());
      std::vector<uint8_t> input(full_tokens * row_bytes);
      for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<uint8_t>((i * 17 + step * 31) % 251 + 1);
      std::vector<uint8_t> expected(input.size(), 0);
      for (int row : row_indices) {
        std::copy_n(input.begin() + row * row_bytes, row_bytes, expected.begin() + row * row_bytes);
      }
      MemcpyAsync(indices.GetPtr<void>(), row_indices.data(), row_indices.size() * sizeof(int), MEMCPY_HOST_TO_DEVICE,
                  compute);
      MemcpyAsync(shared_workspace.GetTensor().GetPtr<uint8_t>() + logical_bytes, canary.data(), guard_bytes,
                  MEMCPY_HOST_TO_DEVICE, compute);
      for (auto pair :
           {std::make_pair(&shared_rows, &shared_workspace), std::make_pair(&private_rows, &private_workspace)}) {
        Tensor& rows = *pair.first;
        V41TailWorkspace& workspace = *pair.second;
        MemcpyAsync(rows.GetPtr<void>(), input.data(), input.size(), MEMCPY_HOST_TO_DEVICE, compute);
        const auto usage = workspace.ValidateGather(rows, full_tokens, compact_tokens);
        CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::GatherFirstDim(rows.GetPtr<void>(), indices.GetPtr<int>(),
                                                                  compact_tokens, usage.row_bytes,
                                                                  workspace.GetTensor().GetPtr<void>(), compute.Get()));
        MemcpyAsync(rows.GetPtr<void>(), workspace.GetTensor().GetPtr<void>(), usage.compact_bytes,
                    MEMCPY_DEVICE_TO_DEVICE, compute);
        rows.shape[0] = compact_tokens;
        // Intervening layers may replace every scratch byte after copy-back has consumed it.
        MemsetAsync(workspace.GetTensor().GetPtr<void>(), 0xa5, logical_bytes, compute);
        const Tensor& full = pair.first == &shared_rows ? shared_full : private_full;
        workspace.ValidateRestore(rows, full, full_tokens, compact_tokens);
        tail.RestoreRows(rows, full, workspace.GetTensor(), compute);
      }
      std::vector<uint8_t> shared_result(input.size()), private_result(input.size()), guard(guard_bytes);
      MemcpyAsync(shared_result.data(), shared_rows.GetPtr<void>(), shared_result.size(), MEMCPY_DEVICE_TO_HOST,
                  compute);
      MemcpyAsync(private_result.data(), private_rows.GetPtr<void>(), private_result.size(), MEMCPY_DEVICE_TO_HOST,
                  compute);
      MemcpyAsync(guard.data(), shared_workspace.GetTensor().GetPtr<uint8_t>() + logical_bytes, guard_bytes,
                  MEMCPY_DEVICE_TO_HOST, compute);
      StreamSynchronize(compute);
      EXPECT_EQ(shared_result, expected);
      EXPECT_EQ(private_result, expected);
      EXPECT_EQ(guard, canary);
      EXPECT_EQ(shared_rows.GetPtr<void>(), shared_full.GetPtr<void>());
      EXPECT_EQ(shared_rows.shape, shared_full.shape);
    }
  }
}

TEST_F(DeepSeekV41LateLayerTailTest, RestoreRowsPreservesOwningBufferAndPackedOutputPositions) {
  DeepSeekV41TailAttentionMetadata tail;
  tail.layout.token_indices = {2, 3, 7, 8, 9};
  tail.layout.tail_lens = {2, 3};
  tail.layout.total_tail_tokens = 5;
  tail.trunk_token_starts = {2, 7, 10};
  tail.trunk_tail_lens = {2, 3, 2};
  tail.trunk_tail_tokens = 7;
  tail.full_tokens = 12;
  Tensor rows(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {12, 2});
  Tensor workspace(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {7 * 2 * sizeof(float)});
  Tensor full = rows;
  void* original = rows.GetPtr<void>();
  Stream compute;
  struct StreamGuard {
    Stream& stream;
    ~StreamGuard() {
      StreamSynchronize(stream);
      stream.Destroy();
    }
  } stream_guard{compute};
  for (int step = 0; step < 2; ++step) {
    rows.shape = {7, 2};
    std::vector<float> compact(14);
    for (size_t i = 0; i < compact.size(); ++i) compact[i] = static_cast<float>(step * 100 + i + 1);
    MemcpyAsync(rows.GetPtr<void>(), compact.data(), compact.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE, compute);
    tail.RestoreRows(rows, full, workspace, compute);
    std::vector<float> restored(24);
    MemcpyAsync(restored.data(), rows.GetPtr<void>(), restored.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST, compute);
    StreamSynchronize(compute);
    EXPECT_EQ(rows.GetPtr<void>(), original);
    EXPECT_EQ(rows.shape, (std::vector<size_t>{12, 2}));
    std::vector<float> expected(24, 0);
    std::copy(compact.begin() + 10, compact.end(), expected.begin() + 20);
    for (size_t t = 0; t < tail.layout.token_indices.size(); ++t) {
      for (size_t column = 0; column < 2; ++column) {
        expected[tail.layout.token_indices[t] * 2 + column] = compact[t * 2 + column];
      }
    }
    EXPECT_EQ(restored, expected);
  }
}
#  endif

TEST_F(DeepSeekV41GlobalTailTest, CreatorAdmitsWindowAndShortChunkLogitsAtTheirBoundaries) {
  auto& tail = *full_shared.late_layer_tail;
  DeepSeekV41AttentionMetaCreator creator({model, runtime, 0, 0, 0, GetDecodeTokenNumThreshold(), false, 0});
  Event event;
  const std::vector<std::string> kv_types;
  const std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> kv_offsets;
  AttentionBuilderConfig config{model,      runtime, false, false,         0,     0,    0, kv_types,
                                kv_offsets, 0,       0,     MakeContext(), event, event};
  struct Case {
    size_t cached, logits;
    bool admitted;
  };
  for (const auto& c : {Case{0, 128, true}, {0, 129, false}, {290, 10, true}, {290, 11, false}}) {
    SCOPED_TRACE(testing::Message() << "cached=" << c.cached << " logits=" << c.logits);
    tail.Reset();
    auto req = MakePrefillRequest(300, c.cached, 0, 1);
    req.force_flash_attention = true;
    req.own_logits_row_num = req.sampling_token_num = c.logits;
    const std::vector<ForwardRequest> reqs{MakePrefillRequest(5), req};
    if (c.admitted) {
      ASSERT_NO_THROW(creator.PrepareLateLayerTailMetadata(empty_flash, full_shared, config, {}, reqs));
    } else {
      EXPECT_THROW(creator.PrepareLateLayerTailMetadata(empty_flash, full_shared, config, {}, reqs),
                   std::runtime_error);
    }
    StreamSynchronize(config.context->device->GetH2DStream());
    EXPECT_EQ(tail.prepared, c.admitted);
    if (c.admitted) {
      EXPECT_EQ(tail.logits_indices_host.size(), 1 + c.logits);
    }
  }
}

TEST_F(DeepSeekV41GlobalTailTest, InvalidGlobalLayoutsResetPreparedState) {
  auto& tail = *full_shared.late_layer_tail;
  const std::vector<ForwardRequest> valid{MakePrefillRequest(5), MakePrefillRequest(6, 0, 0, 1)};
  struct Case {
    const char* name;
    std::vector<ForwardRequest> reqs;
  };
  for (const auto& c : std::vector<Case>{
           {"out of order groups", {MakePrefillRequest(5, 0, 0, 1), MakePrefillRequest(6)}},
           {"tail exceeds capacity",
            {MakePrefillRequest(200), MakePrefillRequest(200, 0, 0, 1), MakePrefillRequest(200, 0, 0, 2),
             MakePrefillRequest(200, 0, 0, 3), MakePrefillRequest(200, 0, 0, 3)}},
           {"decode before prefill", {MakeDecodeRequest(16, 1), MakePrefillRequest(5)}},
       }) {
    SCOPED_TRACE(c.name);
    ASSERT_TRUE(tail.Build(empty_flash, full_shared, runtime, transfers.stream, nullptr, &valid).OK());
    ASSERT_TRUE(tail.prepared);
    StreamSynchronize(transfers.stream);
    EXPECT_FALSE(tail.Build(empty_flash, full_shared, runtime, transfers.stream, nullptr, &c.reqs).OK());
    EXPECT_FALSE(tail.prepared);
  }
}

TEST_F(DeepSeekV41GlobalTailTest, CrossDpRejectsMissingAllReqs) {
  auto& tail = *full_shared.late_layer_tail;
  const std::vector<ForwardRequest> valid{MakePrefillRequest(5), MakePrefillRequest(6, 0, 0, 1)};
  ASSERT_TRUE(tail.Build(empty_flash, full_shared, runtime, transfers.stream, nullptr, &valid).OK());
  ASSERT_TRUE(tail.prepared);
  StreamSynchronize(transfers.stream);
  const Status status = tail.Build(empty_flash, full_shared, runtime, transfers.stream);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_FALSE(tail.prepared);
}

#endif

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
TEST_F(DeepSeekV41LateLayerTailTest, ClampsMmPrefixImageTokensInTailInputIds) {
  RuntimeConfig runtime{};
  runtime.max_step_token_num = 512;
  runtime.max_batch_size = 4;
  runtime.max_seq_len = 2048;
  runtime.parallel_basic_config.tensor_parallel_size = 1;
  runtime.parallel_basic_config.attn_data_parallel_size = 1;
  runtime.parallel_basic_config.attn_tensor_parallel_size = 1;
  runtime.enable_non_contiguous_swa_mode = false;
  runtime.enable_decoder_swa_bounded_replay = true;
  runtime.attn_backend_config.block_token_num = 16;
  runtime.attn_backend_config.block_size = 16 * 512 * sizeof(uint16_t);
  runtime.attn_backend_config.kv_cache_dtype = TYPE_BF16;

  DsaConfig dsa;
  dsa.index_topk = 4;
  Dsv4AttnConfig v4_attn;
  v4_attn.sliding_window = static_cast<int>(MqaV41SharedAttentionMeta::kSwaSize);
  v4_attn.compress_ratios = {1, 2};
  Dsv41AttnConfig attention;
  BaseModelConfig model;
  model.num_layer = 2;
  model.size_per_head = 512;
  model.vocab_size = 129280;
  model.mm_prefix_image_token_id = 129264;
  model.dsa = &dsa;
  model.dsv4_attn = &v4_attn;
  model.dsv41_attn = &attention;

  DeepSeekV41SharedAttentionMeta full_shared;
  full_shared.layer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {5});
  full_shared.layer_kv_cache_ptr.GetPtr<int64_t>()[0] = 32;
  full_shared.dsa.layer_indexer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {5});
  full_shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<int64_t>()[0] = 32;
#  ifdef ENABLE_KUNLUN
  PipelineConfig pipeline;
  pipeline.lower_layer_idx = 0;
  pipeline.upper_layer_idx = 1;
  struct TailCacheLayout : BaseModelCacheLayout {
    explicit TailCacheLayout(std::shared_ptr<BaseBlockCacheLayout> swa_layout) {
      RegisterBlockCacheLayout("SWA-cache", std::move(swa_layout));
    }
  };
  auto swa_layout = std::make_shared<DeepSeekV41SwaCacheLayout>(model, pipeline, runtime);
  TailCacheLayout cache_layout(swa_layout);
  Tensor swa_pool(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {32, swa_layout->GetBlockCacheSize()});
#  else
  full_shared.mla.tile_scheduler_metadatas.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                                        std::vector<size_t>{1, 32, 1});
  full_shared.mqa_v41.c1_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
  full_shared.mqa_v41.c2_tile_scheduler_metadatas = full_shared.mla.tile_scheduler_metadatas;
  full_shared.mqa_v41.block_token_num = 16;
#  endif

  DeepSeekV41TailAttentionMetadata tail;
#  ifdef ENABLE_KUNLUN
  tail.Init(runtime, model, full_shared, 0, 2, 0, 128, &cache_layout);
#  else
  tail.Init(runtime, model, full_shared);
#  endif

  Stream h2d;
  struct StreamGuard {
    Stream& stream;
    ~StreamGuard() {
      StreamSynchronize(stream);
      stream.Destroy();
    }
  } stream_guard{h2d};

  static_assert(MqaV41SharedAttentionMeta::kSwaSize == 128, "Tail test offsets assume kSwaSize == 128");
  constexpr size_t kSeqLen = 300;
  constexpr size_t kTailStart = kSeqLen - MqaV41SharedAttentionMeta::kSwaSize;  // 172
  const int mm_before_tail = kMmPrefixPadShift | 0x1111;
  const int mm_at_tail_start = kMmPrefixPadShift | 0x2222;
  const int mm_in_tail = kMmPrefixPadShift | 0x3333;
  const int mm_at_tail_end = kMmPrefixPadShift | 0x4444;
  const int oov_non_mm = 200000;

  auto req = MakePrefillRequest(kSeqLen);
  for (size_t i = 0; i < kSeqLen; ++i) {
    (*req.forwarding_tokens)[i] = static_cast<int>(100 + i);
  }
  (*req.forwarding_tokens)[50] = mm_before_tail;
  (*req.forwarding_tokens)[kTailStart] = mm_at_tail_start;
  (*req.forwarding_tokens)[250] = mm_in_tail;
  (*req.forwarding_tokens)[260] = oov_non_mm;
  (*req.forwarding_tokens)[kSeqLen - 1] = mm_at_tail_end;
#  ifdef ENABLE_KUNLUN
  req.swa_block_base_addr = swa_pool.GetPtr<void>();
  req.swa_pool_block_num = 32;
#  endif
  for (int b = 0; b < 19; ++b) {
    req.swa_kv_cache_blocks.push_back(b + 1);
    req.swa_kv_cache_block_idx_offsets.push_back(b);
    req.atb_kv_cache_base_blk_ids.push_back(b + 1);
  }

  DeepSeekV41FlashAttentionMeta full;
  full.dp_reqs = {&req};
  full.total_dp_input_ids_len = kSeqLen;
  full.block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 19});
#  ifndef ENABLE_KUNLUN
  for (int ratio : {1, 2}) {
    auto& indexer = ratio == 1 ? full.c1_indexer : full.c2_indexer;
    auto& shared = ratio == 1 ? full_shared.c1_indexer : full_shared.c2_indexer;
    indexer.total_dp_input_ids_len = kSeqLen;
    indexer.max_compressed_seq_len = kSeqLen / ratio;
    indexer.compressed_seq_len_offset_host = {0, indexer.max_compressed_seq_len};
    indexer.compressed_seq_len_offset_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {2});
    for (size_t t = 0; t < kSeqLen; ++t) {
      const int visible = (t + 1) / ratio;
      indexer.cu_seq_len_end_host.push_back(visible);
      indexer.cu_seq_len_k_start_host.push_back(0);
      indexer.cu_seq_len_k_end_host.push_back(visible);
      indexer.batch_indices_host.push_back(0);
      indexer.cu_seq_len_blocks_host.push_back((visible + 7) / 8);
    }
    shared.chunk_token_starts_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2});
    shared.chunk_kv_token_ranges_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2});
    shared.chunk_max_compressed_kv_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
    shared.chunk_token_starts_host.GetPtr<int32_t>()[0] = 0;
    shared.chunk_token_starts_host.GetPtr<int32_t>()[1] = kSeqLen;
    shared.chunk_kv_token_ranges_host.GetPtr<int32_t>()[0] = 0;
    shared.chunk_kv_token_ranges_host.GetPtr<int32_t>()[1] = indexer.max_compressed_seq_len;
    shared.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>()[0] = indexer.max_compressed_seq_len;
    shared.compress_ratio = ratio;
  }
#  endif

  const Status built = tail.Build(full, full_shared, runtime, h2d);
  ASSERT_TRUE(built.OK()) << built.ToString();
  ASSERT_EQ(tail.input_ids.shape, (std::vector<size_t>{MqaV41SharedAttentionMeta::kSwaSize}));

  std::vector<int32_t> device_ids(MqaV41SharedAttentionMeta::kSwaSize, -1);
  MemcpyAsync(device_ids.data(), tail.input_ids.GetPtr<void>(), tail.input_ids.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
              h2d);
  StreamSynchronize(h2d);

  EXPECT_EQ(device_ids[0], model.mm_prefix_image_token_id);
  EXPECT_EQ(device_ids[1], static_cast<int32_t>(100 + kTailStart + 1));
  EXPECT_EQ(device_ids[250 - kTailStart], model.mm_prefix_image_token_id);
  EXPECT_EQ(device_ids[260 - kTailStart], static_cast<int32_t>(model.vocab_size - 1));
  EXPECT_EQ(device_ids[kSeqLen - 1 - kTailStart], model.mm_prefix_image_token_id);
  EXPECT_EQ(tail.input_ids_host, device_ids);

  // Prefix cache matching relies on original hash-encoded IDs remaining untouched in forwarding_tokens.
  EXPECT_EQ((*req.forwarding_tokens)[50], mm_before_tail);
  EXPECT_EQ((*req.forwarding_tokens)[kTailStart], mm_at_tail_start);
  EXPECT_EQ((*req.forwarding_tokens)[250], mm_in_tail);
  EXPECT_EQ((*req.forwarding_tokens)[260], oov_non_mm);
  EXPECT_EQ((*req.forwarding_tokens)[kSeqLen - 1], mm_at_tail_end);

  // Also verify the decode-only-DP-group trunk path under attention DP.
  RuntimeConfig adp_runtime = runtime;
  adp_runtime.parallel_basic_config.tensor_parallel_size = 4;
  adp_runtime.parallel_basic_config.attn_data_parallel_size = 4;
  adp_runtime.parallel_basic_config.attn_tensor_parallel_size = 1;
  DeepSeekV41TailAttentionMetadata adp_tail;
#  ifdef ENABLE_KUNLUN
  adp_tail.Init(adp_runtime, model, full_shared, 0, 2, 0, 3, &cache_layout);
#  else
  adp_tail.Init(adp_runtime, model, full_shared);
#  endif
  std::vector<ForwardRequest> all_reqs{req};
  all_reqs[0].attn_dp_group_id = 0;
  DeepSeekV41FlashAttentionMeta empty_flash;
  const Status adp_built = adp_tail.Build(empty_flash, full_shared, adp_runtime, h2d, nullptr, &all_reqs);
  ASSERT_TRUE(adp_built.OK()) << adp_built.ToString();
  std::vector<int32_t> adp_device_ids(MqaV41SharedAttentionMeta::kSwaSize, -1);
  MemcpyAsync(adp_device_ids.data(), adp_tail.input_ids.GetPtr<void>(), adp_tail.input_ids.GetTotalBytes(),
              MEMCPY_DEVICE_TO_HOST, h2d);
  StreamSynchronize(h2d);
  EXPECT_EQ(adp_device_ids, device_ids);

  // When mm_prefix_image_token_id == -1 (text-only), OOV prefix pad tokens clamp to vocab_size - 1.
  BaseModelConfig text_model;
  text_model.num_layer = model.num_layer;
  text_model.size_per_head = model.size_per_head;
  text_model.vocab_size = model.vocab_size;
  text_model.mm_prefix_image_token_id = -1;
  text_model.dsa = model.dsa;
  text_model.dsv4_attn = model.dsv4_attn;
  text_model.dsv41_attn = model.dsv41_attn;
  DeepSeekV41TailAttentionMetadata text_tail;
#  ifdef ENABLE_KUNLUN
  text_tail.Init(runtime, text_model, full_shared, 0, 2, 0, 128, &cache_layout);
#  else
  text_tail.Init(runtime, text_model, full_shared);
#  endif
  const Status text_built = text_tail.Build(full, full_shared, runtime, h2d);
  ASSERT_TRUE(text_built.OK()) << text_built.ToString();
  std::vector<int32_t> text_device_ids(MqaV41SharedAttentionMeta::kSwaSize, -1);
  MemcpyAsync(text_device_ids.data(), text_tail.input_ids.GetPtr<void>(), text_tail.input_ids.GetTotalBytes(),
              MEMCPY_DEVICE_TO_HOST, h2d);
  StreamSynchronize(h2d);
  const int32_t last_vocab_id = static_cast<int32_t>(text_model.vocab_size - 1);
  EXPECT_EQ(text_device_ids[0], last_vocab_id);
  EXPECT_EQ(text_device_ids[1], static_cast<int32_t>(100 + kTailStart + 1));
  EXPECT_EQ(text_device_ids[250 - kTailStart], last_vocab_id);
  EXPECT_EQ(text_device_ids[260 - kTailStart], last_vocab_id);
  EXPECT_EQ(text_device_ids[kSeqLen - 1 - kTailStart], last_vocab_id);
}
#endif
