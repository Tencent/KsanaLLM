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
#include "models/deepseek_v41/deepseek_v41_tail_workspace.h"
#include "test.h"
#include "utils/logger.h"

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

TEST_F(DeepSeekV41LateLayerTailTest, TailCapacityCoversMixedRowsAndRespectsStepBudget) {
  RuntimeConfig runtime;
  runtime.max_batch_size = 4;
  runtime.max_step_token_num = 8192;
  EXPECT_LE(3 * 128 + GetDecodeTokenNumThreshold(), DeepSeekV41TailAttentionMetadata::TokenCapacity(runtime));
  EXPECT_LT(DeepSeekV41TailAttentionMetadata::TokenCapacity(runtime), runtime.max_step_token_num);
  runtime.max_step_token_num = 64;
  EXPECT_EQ(DeepSeekV41TailAttentionMetadata::TokenCapacity(runtime), 64u);
}

#ifdef ENABLE_CUDA
TEST_F(DeepSeekV41LateLayerTailTest, TailMetadataReusesStorageAndMigratesSourceRows) {
  RuntimeConfig runtime;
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
  RuntimeConfig runtime;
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
  RuntimeConfig runtime;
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
  RuntimeConfig runtime;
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

  RuntimeConfig runtime;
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
