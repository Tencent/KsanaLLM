/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta_builder.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "device/device_utils.h"
#include "device/nvidia/nccl_utils.h"
#ifdef ENABLE_CUDA
#  include "kernels/nvidia/kda_kernel_wrapper.h"
#else
constexpr int kKdaChunkSize = 64;
#endif
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta.h"
#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta_creator.h"
#include "test.h"
#include "utils/singleton.h"

namespace ksana_llm {

// Call the real private methods through a test subclass and verify host
// vectors + device tensor shapes. kKdaChunkSize = 64.
class TestKimiK3FlashBuilder : public KimiK3FlashAttentionMetaBuilder {
 public:
  using KimiK3FlashAttentionMetaBuilder::KimiK3FlashAttentionMetaBuilder;
  using KimiK3FlashAttentionMetaBuilder::PrepareChunkKDA;
  using KimiK3FlashAttentionMetaBuilder::PrepareConv1D;
  using KimiK3FlashAttentionMetaBuilder::PrepareStateIndices;
};

class TestKimiK3PagedBuilder : public KimiK3PagedAttentionMetaBuilder {
 public:
  using KimiK3PagedAttentionMetaBuilder::KimiK3PagedAttentionMetaBuilder;
  using KimiK3PagedAttentionMetaBuilder::PrepareStateIndices;
};

namespace {

// Pre-allocate the shared KDA backing tensors the same way
// KimiK3SharedAttentionMeta::Init does, for tests that exercise individual
// builder steps without standing up the full cache layout.
KimiK3SharedAttentionMeta MakeKimiK3SharedMeta(const RuntimeConfig& runtime_config) {
  KimiK3SharedAttentionMeta kimi_shared;
  const size_t max_batch_size = runtime_config.max_batch_size;
  const size_t max_num_chunks = ((runtime_config.max_seq_len + kKdaChunkSize - 1) / kKdaChunkSize) * max_batch_size;
  kimi_shared.state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kimi_shared.has_initial_state_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BOOL, {max_batch_size});
  kimi_shared.chunk_offsets_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1});
  kimi_shared.chunk_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_num_chunks, 2});
  kimi_shared.state_indices_tensor.shape = {0};
  kimi_shared.has_initial_state_tensor.shape = {0};
  kimi_shared.chunk_offsets_tensor.shape = {0};
  kimi_shared.chunk_indices_tensor.shape = {0};
  return kimi_shared;
}

void PrepareKdaMtpTestBacking(KimiK3SharedAttentionMeta& shared, size_t state_versions) {
  const auto device = MemoryLocation::LOCATION_DEVICE;
  shared.rotary_embedding_pos = Tensor(device, TYPE_INT64, {128});
  shared.rotary_embedding_mask = Tensor(device, TYPE_INT64, {128});
  shared.decode_rotary_mask_ones_device = Tensor(device, TYPE_INT64, {128});
  shared.input_length = Tensor(device, TYPE_INT32, {8});
  shared.kv_cache_offset = Tensor(device, TYPE_INT32, {16});
  shared.dp_dst_flexible_kv_cache_tensor.shape = {0};
  shared.state_indices_tensor = Tensor(device, TYPE_INT32, {8});
  shared.has_initial_state_tensor = Tensor(device, TYPE_BOOL, {8});
  shared.chunk_offsets_tensor = Tensor(device, TYPE_INT32, {16});
  shared.chunk_indices_tensor = Tensor(device, TYPE_INT32, {16, 2});
  shared.state_group_indices_tensor = Tensor(device, TYPE_INT32, {8});
  shared.commit_dst_indices_tensor = Tensor(device, TYPE_INT32, {8});
  shared.verify_cu_seqlens_tensor = Tensor(device, TYPE_UINT64, {16});
  shared.mamba_state_buffer = Tensor(device, TYPE_BYTES, {8, state_versions, 32});
  shared.layer_mamba_kv_cache_ptr_initialized = true;
  for (auto* tensor : {&shared.rotary_embedding_pos, &shared.rotary_embedding_mask, &shared.input_length,
                       &shared.kv_cache_offset, &shared.state_indices_tensor, &shared.has_initial_state_tensor,
                       &shared.chunk_offsets_tensor, &shared.chunk_indices_tensor, &shared.state_group_indices_tensor,
                       &shared.commit_dst_indices_tensor, &shared.verify_cu_seqlens_tensor}) {
    tensor->shape = {0};
  }
}

std::vector<uint8_t> SnapshotKdaMtpTestState(const KimiK3SharedAttentionMeta& shared) {
  std::vector<uint8_t> bytes(shared.mamba_state_buffer.GetTotalBytes());
  Memcpy(bytes.data(), shared.mamba_state_buffer.GetPtr<void>(), bytes.size(), MEMCPY_DEVICE_TO_HOST);
  return bytes;
}

}  // namespace

// Minimal fakes of the cache-layout interfaces so
// KimiK3SharedAttentionMeta::Init can be exercised without standing up the full
// cache_manager. GetKvCacheLayerOffsets returns per-layer conv (k==v) and
// recurrent (k==v) offsets by default; flip the mismatch flags to drive the
// k!=v throw branches in Init.
class FakeBlockCacheLayout : public BaseBlockCacheLayout {
 public:
  size_t GetBlockCacheSize() override { return block_cache_size; }

  KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
    if (kv_cache_type == "conv") {
      const size_t base = 1000u + static_cast<size_t>(layer_index);
      return {base, conv_mismatch ? base + 1 : base};
    }
    const size_t base = 2000u + static_cast<size_t>(layer_index);
    return {base, recurrent_mismatch ? base + 1 : base};
  }

  size_t block_cache_size = 16;
  bool conv_mismatch = false;
  bool recurrent_mismatch = false;
};

class FakeModelCacheLayout : public BaseModelCacheLayout {
 public:
  explicit FakeModelCacheLayout(std::shared_ptr<FakeBlockCacheLayout> block) {
    RegisterBlockCacheLayout("mamba-state", std::move(block));
  }
};

class KimiK3AttentionMetaBuilderTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    const auto& env = Singleton<Environment>::GetInstance();
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(nccl_uid);
    EventCreateWithFlags(&kvcache_offset_event_, EVENT_DISABLE_TIMING);
    EventCreateWithFlags(&rotary_embedding_event_, EVENT_DISABLE_TIMING);
    runtime_config_.max_batch_size = 8;
    runtime_config_.max_seq_len = 4096;  // MakeKimiK3SharedMeta sizing input.
  }

  AttentionBuilderConfig MakeConfig() {
    return AttentionBuilderConfig{model_config_,
                                  runtime_config_,
                                  /*enable_blocked_multi_token_forwarding_kv=*/false,
                                  /*use_flashinfer_for_decode=*/false,
                                  /*rank=*/0,
                                  /*layer_num_on_node=*/0,
                                  /*block_size=*/0,
                                  kv_cache_types_,
                                  kv_cache_layer_offsets_,
                                  /*attn_dp_group_id=*/0,
                                  /*attn_dp_rank_id=*/0,
                                  context_,
                                  kvcache_offset_event_,
                                  rotary_embedding_event_};
  }

  // Build a ForwardRequest with the given extend/prefix lengths and mamba block id.
  // GetInputIdsLength() == extend_len.
  static ForwardRequest MakeReq(int extend_len, int prefix_len, int block_id, int64_t req_id = 0) {
    ForwardRequest req;
    req.req_id = req_id;
    req.forwarding_tokens = std::make_shared<std::vector<int>>(extend_len + prefix_len, 0);
    req.kv_cached_token_num = prefix_len;
    req.prefix_cache_len = prefix_len;
    req.mamba_kv_cache_block_id = block_id;
    return req;
  }

  void TearDown() override {
    EventDestroy(kvcache_offset_event_);
    EventDestroy(rotary_embedding_event_);
  }

  BaseModelConfig model_config_;
  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_;
  std::vector<std::string> kv_cache_types_;
  std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> kv_cache_layer_offsets_;
  Event kvcache_offset_event_;
  Event rotary_embedding_event_;
  std::vector<ForwardRequest> reqs_;
};

TEST_F(KimiK3AttentionMetaBuilderTest, FullFlashBuildDraftPreservesFreshTargetStateAndMainStillResets) {
  for (size_t versions : {2u, 3u, 6u}) {
    SCOPED_TRACE(versions);
    CompressorSlotResource slots;
    slots.Init(runtime_config_);
    slots.Alloc(7);
    reqs_ = {MakeReq(5, 0, 0, 7)};
    KimiK3SharedAttentionMeta shared;
    PrepareKdaMtpTestBacking(shared, versions);
    shared.slot_resource_ = &slots;
    MemsetAsync(shared.mamba_state_buffer.GetPtr<void>(), 0x5a, shared.mamba_state_buffer.GetTotalBytes(),
                context_->device->GetPrimaryComputeStream());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto before = SnapshotKdaMtpTestState(shared);
    auto config = MakeConfig();
    config.run_mode = RunMode::kNextN;
    KimiK3FlashAttentionMeta draft;
    draft.use_cache = false;
    draft.dp_reqs = {&reqs_[0]};
    KimiK3FlashAttentionMetaBuilder builder(config);
    builder.Build(draft, shared, 0);
    StreamSynchronize(context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    EXPECT_EQ(SnapshotKdaMtpTestState(shared), before);
    EXPECT_TRUE(draft.state_indices_host.empty());
    EXPECT_TRUE(draft.chunk_indices_host.empty());
    EXPECT_FALSE(draft.rotary_embedding_pos.shape.empty());

    config.run_mode = RunMode::kMain;
    KimiK3FlashAttentionMeta main;
    main.use_cache = false;
    main.dp_reqs = {&reqs_[0]};
    builder.Build(main, shared, 0);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    StreamSynchronize(context_->device->GetH2DStream());
    auto after = SnapshotKdaMtpTestState(shared);
    const size_t begin = slots.Get(7) * versions * 32;
    std::vector<uint8_t> expected = before;
    std::fill(expected.begin() + begin, expected.begin() + begin + versions * 32, 0);
    EXPECT_EQ(after, expected);
    EXPECT_EQ(main.has_initial_state_host, (std::vector<uint8_t>{0}));
  }
}

TEST_F(KimiK3AttentionMetaBuilderTest, FullPagedDraftSkipsKdaButMainKeepsOneOrPConstraint) {
  CompressorSlotResource slots;
  slots.Init(runtime_config_);
  slots.Alloc(7);
  reqs_ = {MakeReq(2, 8, 0, 7)};
  reqs_[0].infer_stage = InferStage::kDecode;
  KimiK3SharedAttentionMeta shared;
  PrepareKdaMtpTestBacking(shared, 6);
  shared.slot_resource_ = &slots;
  auto config = MakeConfig();
  config.run_mode = RunMode::kNextN;
  KimiK3PagedAttentionMeta meta;
  meta.dp_reqs = {&reqs_[0]};
  meta.q_seq_len = 2;
  KimiK3PagedAttentionMetaBuilder builder(config);
  EXPECT_NO_THROW(builder.Build(meta, shared));
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_TRUE(meta.state_indices_host.empty());
  config.run_mode = RunMode::kMain;
  EXPECT_THROW(builder.Build(meta, shared), std::runtime_error);
}

// ── Flash PrepareStateIndices ───────────────────────────────────────────────

TEST_F(KimiK3AttentionMetaBuilderTest, Flash_PrepareStateIndices_Basic) {
  reqs_ = {MakeReq(5, 0, 3, 0), MakeReq(3, 8, 7, 1), MakeReq(10, 2, 11, 2)};

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  slot_resource.Alloc(1);
  slot_resource.Alloc(2);

  KimiK3SharedAttentionMeta kimi_shared;
  kimi_shared.state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8});
  kimi_shared.state_indices_tensor.shape[0] = 0;  // Reset cursor (normally done by BuildAttentionMetas).
  kimi_shared.mamba_state_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {1, 1, 1});
  kimi_shared.slot_resource_ = &slot_resource;

  KimiK3FlashAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestKimiK3FlashBuilder builder(config);
  builder.PrepareStateIndices(meta, kimi_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  ASSERT_EQ(meta.state_indices_host.size(), 3u);
  EXPECT_EQ(meta.state_indices_host[0], slot_resource.Get(0) * 1);
  EXPECT_EQ(meta.state_indices_host[1], slot_resource.Get(1) * 1);
  EXPECT_EQ(meta.state_indices_host[2], slot_resource.Get(2) * 1);
  EXPECT_EQ(meta.state_indices_tensor.shape, (std::vector<size_t>{3}));
}

TEST_F(KimiK3AttentionMetaBuilderTest, Flash_PrepareStateIndices_NullSlotResourceThrows) {
  reqs_ = {MakeReq(5, 0, -1, 0)};

  KimiK3SharedAttentionMeta kimi_shared;
  kimi_shared.state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {4});
  kimi_shared.state_indices_tensor.shape[0] = 0;  // Reset cursor (normally done by BuildAttentionMetas).
  // slot_resource_ left null.

  KimiK3FlashAttentionMeta meta;
  meta.dp_reqs.push_back(&reqs_[0]);

  auto config = MakeConfig();
  TestKimiK3FlashBuilder builder(config);
  EXPECT_THROW(builder.PrepareStateIndices(meta, kimi_shared), std::runtime_error);
}

// state_indices_host[i] = slot_id * decode_token_num (shape[1]). Use shape[1]=4
// so the multiplier is actually exercised (Basic uses 1).
TEST_F(KimiK3AttentionMetaBuilderTest, Flash_PrepareStateIndices_DecodeTokenNumMultiplier) {
  reqs_ = {MakeReq(5, 0, 3, 0), MakeReq(3, 8, 7, 1)};

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  slot_resource.Alloc(1);

  constexpr int32_t kDecodeTokenNum = 4;
  KimiK3SharedAttentionMeta kimi_shared;
  kimi_shared.state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8});
  kimi_shared.state_indices_tensor.shape[0] = 0;  // Reset cursor (normally done by BuildAttentionMetas).
  kimi_shared.mamba_state_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {8, kDecodeTokenNum, 16});
  kimi_shared.slot_resource_ = &slot_resource;

  KimiK3FlashAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestKimiK3FlashBuilder builder(config);
  builder.PrepareStateIndices(meta, kimi_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  ASSERT_EQ(meta.state_indices_host.size(), 2u);
  EXPECT_EQ(meta.state_indices_host[0], slot_resource.Get(0) * kDecodeTokenNum);
  EXPECT_EQ(meta.state_indices_host[1], slot_resource.Get(1) * kDecodeTokenNum);
  EXPECT_EQ(meta.state_indices_tensor.shape, (std::vector<size_t>{2}));
}

// ── Flash PrepareConv1D ──────────────────────────────────────────────────────

TEST_F(KimiK3AttentionMetaBuilderTest, Flash_PrepareConv1D_Mixed) {
  // req0: extend=5, prefix=0 → 0; req1: extend=3, prefix=8 → 1; req2: extend=10, prefix=2 → 1.
  reqs_ = {MakeReq(5, 0, 0, 0), MakeReq(3, 8, 0, 1), MakeReq(10, 2, 0, 2)};

  auto kimi_shared = MakeKimiK3SharedMeta(runtime_config_);

  KimiK3FlashAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestKimiK3FlashBuilder builder(config);
  builder.PrepareConv1D(meta, kimi_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  EXPECT_EQ(meta.max_extend_len_host, 10);
  ASSERT_EQ(meta.has_initial_state_host.size(), 3u);
  EXPECT_EQ(meta.has_initial_state_host[0], 0);
  EXPECT_EQ(meta.has_initial_state_host[1], 1);
  EXPECT_EQ(meta.has_initial_state_host[2], 1);
  EXPECT_EQ(meta.has_initial_state_tensor.shape, (std::vector<size_t>{3}));
}

// ── Flash PrepareChunkKDA ────────────────────────────────────────────────────

TEST_F(KimiK3AttentionMetaBuilderTest, Flash_PrepareChunkKDA_MultiReq) {
  // req0: 64 → 1 chunk, req1: 100 → 2 chunks (ceil), req2: 30 → 1 chunk. total = 4.
  reqs_ = {MakeReq(64, 0, 0, 0), MakeReq(100, 0, 0, 1), MakeReq(30, 0, 0, 2)};

  auto kimi_shared = MakeKimiK3SharedMeta(runtime_config_);
  KimiK3FlashAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestKimiK3FlashBuilder builder(config);
  builder.PrepareChunkKDA(meta, kimi_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  EXPECT_EQ(meta.chunk_offsets_host, (std::vector<int32_t>{0, 1, 3, 4}));
  EXPECT_EQ(meta.chunk_indices_host, (std::vector<int32_t>{0, 0, 1, 0, 1, 1, 2, 0}));
  EXPECT_EQ(meta.num_chunks_host, 4);
  EXPECT_EQ(meta.chunk_offsets_tensor.shape, (std::vector<size_t>{4}));
  EXPECT_EQ(meta.chunk_indices_tensor.shape, (std::vector<size_t>{4, 2}));
}

TEST_F(KimiK3AttentionMetaBuilderTest, Flash_PrepareChunkKDA_ZeroExtend) {
  // req0: 0 → 0 chunks, req1: 64 → 1 chunk, req2: 0 → 0 chunks. total = 1.
  // Only req1 contributes chunk_indices.
  reqs_ = {MakeReq(0, 0, 0, 0), MakeReq(64, 0, 0, 1), MakeReq(0, 0, 0, 2)};

  auto kimi_shared = MakeKimiK3SharedMeta(runtime_config_);
  KimiK3FlashAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestKimiK3FlashBuilder builder(config);
  builder.PrepareChunkKDA(meta, kimi_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  EXPECT_EQ(meta.chunk_offsets_host, (std::vector<int32_t>{0, 0, 1, 1}));
  EXPECT_EQ(meta.chunk_indices_host, (std::vector<int32_t>{1, 0}));
  EXPECT_EQ(meta.num_chunks_host, 1);
}

TEST_F(KimiK3AttentionMetaBuilderTest, Flash_PrepareChunkKDA_EmptyBatch) {
  auto kimi_shared = MakeKimiK3SharedMeta(runtime_config_);
  KimiK3FlashAttentionMeta meta;

  auto config = MakeConfig();
  TestKimiK3FlashBuilder builder(config);
  builder.PrepareChunkKDA(meta, kimi_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  EXPECT_EQ(meta.chunk_offsets_host, (std::vector<int32_t>{0}));
  EXPECT_TRUE(meta.chunk_indices_host.empty());
  EXPECT_EQ(meta.num_chunks_host, 0);
}

// ── Paged PrepareStateIndices ────────────────────────────────────────────────

TEST_F(KimiK3AttentionMetaBuilderTest, Paged_PrepareStateIndices_Basic) {
  reqs_ = {MakeReq(1, 5, 3, 0), MakeReq(1, 9, 7, 1), MakeReq(1, 3, 11, 2)};

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  slot_resource.Alloc(1);
  slot_resource.Alloc(2);

  KimiK3SharedAttentionMeta kimi_shared;
  kimi_shared.state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8});
  kimi_shared.state_indices_tensor.shape[0] = 0;  // Reset cursor (normally done by BuildAttentionMetas).
  kimi_shared.mamba_state_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {8, 1, 1});
  kimi_shared.slot_resource_ = &slot_resource;

  KimiK3PagedAttentionMeta meta;
  meta.q_seq_len = 1;
  meta.total_dp_input_ids_len = reqs_.size();
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestKimiK3PagedBuilder builder(config);
  builder.PrepareStateIndices(meta, kimi_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  ASSERT_EQ(meta.state_indices_host.size(), 3u);
  EXPECT_EQ(meta.state_indices_host[0], slot_resource.Get(0) * 1);
  EXPECT_EQ(meta.state_indices_host[1], slot_resource.Get(1) * 1);
  EXPECT_EQ(meta.state_indices_host[2], slot_resource.Get(2) * 1);
  EXPECT_EQ(meta.state_indices_tensor.shape, (std::vector<size_t>{3}));
}

TEST_F(KimiK3AttentionMetaBuilderTest, Paged_VerifyUsesPhysicalGroupPitch) {
  reqs_ = {MakeReq(3, 5, 3, 0), MakeReq(3, 9, 7, 1)};
  for (auto& req : reqs_) req.infer_stage = InferStage::kDecode;
  reqs_[0].num_accepted_tokens = 1;
  reqs_[1].num_accepted_tokens = 3;

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  slot_resource.Alloc(1);

  constexpr size_t kPhysicalGroupSize = 5;
  KimiK3SharedAttentionMeta kimi_shared;
  kimi_shared.state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8});
  kimi_shared.state_indices_tensor.shape[0] = 0;
  kimi_shared.state_group_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8});
  kimi_shared.state_group_indices_tensor.shape[0] = 0;
  kimi_shared.verify_cu_seqlens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {16});
  kimi_shared.verify_cu_seqlens_tensor.shape[0] = 0;
  kimi_shared.mamba_state_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {8, kPhysicalGroupSize, 16});
  kimi_shared.slot_resource_ = &slot_resource;

  KimiK3PagedAttentionMeta meta;
  meta.q_seq_len = kPhysicalGroupSize;
  meta.total_dp_input_ids_len = reqs_.size() * kPhysicalGroupSize;
  for (auto& req : reqs_) {
    meta.dp_reqs.push_back(&req);
  }

  auto config = MakeConfig();
  TestKimiK3PagedBuilder builder(config);
  builder.PrepareStateIndices(meta, kimi_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  EXPECT_EQ(meta.state_indices_host,
            (std::vector<int32_t>{static_cast<int32_t>(slot_resource.Get(0) * kPhysicalGroupSize),
                                  static_cast<int32_t>(slot_resource.Get(1) * kPhysicalGroupSize + 2)}));
  EXPECT_EQ(meta.state_group_indices_host, (std::vector<int32_t>{slot_resource.Get(0), slot_resource.Get(1)}));
  EXPECT_EQ(meta.cu_seqlens_host, (std::vector<uint64_t>{0, 5, 10}));
  // A verification defers its commit until the accept count is known, so it plans none here.
  EXPECT_TRUE(meta.commit_dst_indices_host.empty());
  EXPECT_EQ(meta.commit_dst_indices_tensor.shape, (std::vector<size_t>{0}));
}

// ── Paged chain: context tails ──────────────────────────────────────────────

namespace {

// An 8-slot KDA pool with `group_size` lines per slot, sized for the chain metadata.
KimiK3SharedAttentionMeta MakePagedChainShared(size_t group_size, CompressorSlotResource* slot_resource) {
  KimiK3SharedAttentionMeta shared;
  shared.state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8});
  shared.state_indices_tensor.shape[0] = 0;
  shared.state_group_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8});
  shared.state_group_indices_tensor.shape[0] = 0;
  shared.commit_dst_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8});
  shared.commit_dst_indices_tensor.shape[0] = 0;
  shared.verify_cu_seqlens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {16});
  shared.verify_cu_seqlens_tensor.shape[0] = 0;
  shared.mamba_state_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {8, group_size, 16});
  shared.slot_resource_ = slot_resource;
  return shared;
}

}  // namespace

TEST_F(KimiK3AttentionMetaBuilderTest, PagedCommitChecksCapacityBeforeUploadingAnyViews) {
  CompressorSlotResource slots;
  slots.Init(runtime_config_);
  slots.Alloc(7);
  reqs_ = {MakeReq(3, 9, 6, 7)};
  reqs_[0].infer_stage = InferStage::kContext;
  auto shared = MakePagedChainShared(6, &slots);
  auto config = MakeConfig();
  TestKimiK3PagedBuilder builder(config);
  KimiK3PagedAttentionMeta meta;
  meta.q_seq_len = 3;
  meta.dp_reqs = {&reqs_[0]};
  shared.commit_dst_indices_tensor.shape[0] = runtime_config_.max_batch_size - 1;
  builder.PrepareStateIndices(meta, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(shared.commit_dst_indices_tensor.shape[0], runtime_config_.max_batch_size);
  const size_t state_cursor = shared.state_indices_tensor.shape[0];
  const size_t group_cursor = shared.state_group_indices_tensor.shape[0];
  const size_t seq_cursor = shared.verify_cu_seqlens_tensor.shape[0];
  try {
    builder.PrepareStateIndices(meta, shared);
    FAIL() << "Expected context commit capacity check";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("context commit capacity exceeded"), std::string::npos);
  }
  EXPECT_EQ(shared.state_indices_tensor.shape[0], state_cursor);
  EXPECT_EQ(shared.state_group_indices_tensor.shape[0], group_cursor);
  EXPECT_EQ(shared.verify_cu_seqlens_tensor.shape[0], seq_cursor);
}

// Every token of a context tail is final, so it reads its group's canonical line rather than a
// checkpoint, and tells the chain kernels to commit the final state onto that line.
TEST_F(KimiK3AttentionMetaBuilderTest, Paged_ContextTailReadsLineZeroAndPlansCommit) {
  constexpr size_t kGroupSize = 6;
  for (const size_t tail_tokens : {size_t{2}, size_t{3}, kGroupSize}) {
    reqs_ = {MakeReq(static_cast<int>(tail_tokens), 8, 3, 0)};
    // Stale speculative bookkeeping must not shift a context row's read.
    reqs_[0].num_accepted_tokens = 3;

    CompressorSlotResource slot_resource;
    slot_resource.Init(runtime_config_);
    slot_resource.Alloc(0);
    KimiK3SharedAttentionMeta kimi_shared = MakePagedChainShared(kGroupSize, &slot_resource);

    KimiK3PagedAttentionMeta meta;
    meta.q_seq_len = tail_tokens;
    meta.total_dp_input_ids_len = tail_tokens;
    meta.dp_reqs.push_back(&reqs_[0]);

    auto config = MakeConfig();
    TestKimiK3PagedBuilder builder(config);
    builder.PrepareStateIndices(meta, kimi_shared);
    StreamSynchronize(context_->device->GetH2DStream());

    const int32_t base = static_cast<int32_t>(slot_resource.Get(0) * kGroupSize);
    EXPECT_EQ(meta.state_indices_host, (std::vector<int32_t>{base}));
    // Checkpoints stay on while the kernels also write the canonical line.
    EXPECT_EQ(meta.state_group_indices_host, (std::vector<int32_t>{slot_resource.Get(0)}));
    EXPECT_EQ(meta.commit_dst_indices_host, (std::vector<int32_t>{base}));
    int32_t uploaded = -1;
    Memcpy(&uploaded, meta.commit_dst_indices_tensor.GetPtr<void>(), sizeof(uploaded), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(uploaded, base);
  }
}

// A one-token tail runs packed decode, which updates the canonical line in place.
TEST_F(KimiK3AttentionMetaBuilderTest, Paged_SingleTokenContextTailNeedsNoCommit) {
  constexpr size_t kGroupSize = 6;
  reqs_ = {MakeReq(1, 8, 3, 0)};

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  KimiK3SharedAttentionMeta kimi_shared = MakePagedChainShared(kGroupSize, &slot_resource);

  KimiK3PagedAttentionMeta meta;
  meta.q_seq_len = 1;
  meta.total_dp_input_ids_len = 1;
  meta.dp_reqs.push_back(&reqs_[0]);

  auto config = MakeConfig();
  TestKimiK3PagedBuilder builder(config);
  builder.PrepareStateIndices(meta, kimi_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  EXPECT_EQ(meta.state_indices_host, (std::vector<int32_t>{static_cast<int32_t>(slot_resource.Get(0) * kGroupSize)}));
  EXPECT_TRUE(meta.commit_dst_indices_host.empty());
  EXPECT_EQ(meta.commit_dst_indices_tensor.shape, (std::vector<size_t>{0}));
}

// Only q_seq_len == state_group_size can mix the two kinds, because a verification always spans the
// full group. The commit plan must name the context row and leave the verification's checkpoints be.
TEST_F(KimiK3AttentionMetaBuilderTest, Paged_MixedBucketCommitsOnlyTheContextRow) {
  constexpr size_t kGroupSize = 3;
  reqs_ = {MakeReq(kGroupSize, 8, 3, 0), MakeReq(kGroupSize, 12, 7, 1)};
  reqs_[1].infer_stage = InferStage::kDecode;
  reqs_[1].num_accepted_tokens = 2;

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  slot_resource.Alloc(1);
  KimiK3SharedAttentionMeta kimi_shared = MakePagedChainShared(kGroupSize, &slot_resource);

  KimiK3PagedAttentionMeta meta;
  meta.q_seq_len = kGroupSize;
  meta.total_dp_input_ids_len = reqs_.size() * kGroupSize;
  for (auto& req : reqs_) {
    meta.dp_reqs.push_back(&req);
  }

  auto config = MakeConfig();
  TestKimiK3PagedBuilder builder(config);
  builder.PrepareStateIndices(meta, kimi_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  const int32_t context_base = static_cast<int32_t>(slot_resource.Get(0) * kGroupSize);
  const int32_t verify_base = static_cast<int32_t>(slot_resource.Get(1) * kGroupSize);
  EXPECT_EQ(meta.state_indices_host, (std::vector<int32_t>{context_base, verify_base + 1}));
  EXPECT_EQ(meta.state_group_indices_host, (std::vector<int32_t>{slot_resource.Get(0), slot_resource.Get(1)}));
  EXPECT_EQ(meta.commit_dst_indices_host, (std::vector<int32_t>{context_base, -1}));
  std::vector<int32_t> uploaded(2);
  Memcpy(uploaded.data(), meta.commit_dst_indices_tensor.GetPtr<void>(), 2 * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(uploaded, meta.commit_dst_indices_host);
}

TEST_F(KimiK3AttentionMetaBuilderTest, Paged_CommitViewsStayDistinctAndClearOnReuse) {
  constexpr size_t kGroupSize = 6;
  reqs_ = {MakeReq(6, 12, 6, 0), MakeReq(6, 12, 6, 1), MakeReq(3, 12, 9, 2)};
  reqs_[0].infer_stage = InferStage::kDecode;
  reqs_[0].num_accepted_tokens = 2;

  CompressorSlotResource slots;
  slots.Init(runtime_config_);
  for (int id = 0; id < 3; ++id) slots.Alloc(id);
  auto shared = MakePagedChainShared(kGroupSize, &slots);
  auto config = MakeConfig();
  TestKimiK3PagedBuilder builder(config);

  KimiK3PagedAttentionMeta mixed;
  mixed.q_seq_len = kGroupSize;
  mixed.dp_reqs = {&reqs_[0], &reqs_[1]};
  builder.PrepareStateIndices(mixed, shared);
  Tensor mixed_view = mixed.commit_dst_indices_tensor;

  KimiK3PagedAttentionMeta tail;
  tail.q_seq_len = 3;
  tail.dp_reqs = {&reqs_[2]};
  builder.PrepareStateIndices(tail, shared);
  EXPECT_EQ(tail.commit_dst_indices_tensor.GetPtr<int32_t>(), mixed_view.GetPtr<int32_t>() + 2);
  StreamSynchronize(context_->device->GetH2DStream());

  std::vector<int32_t> uploaded(3);
  Memcpy(uploaded.data(), shared.commit_dst_indices_tensor.GetPtr<void>(), uploaded.size() * sizeof(int32_t),
         MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(uploaded, (std::vector<int32_t>{-1, slots.Get(1) * static_cast<int32_t>(kGroupSize),
                                            slots.Get(2) * static_cast<int32_t>(kGroupSize)}));

  // Reusing the same meta for a pure verification must discard its old commit view.
  reqs_[1].infer_stage = InferStage::kDecode;
  reqs_[1].num_accepted_tokens = 1;
  builder.PrepareStateIndices(mixed, shared);
  EXPECT_TRUE(mixed.commit_dst_indices_host.empty());
  EXPECT_EQ(mixed.commit_dst_indices_tensor.shape, (std::vector<size_t>{0}));
  EXPECT_EQ(shared.commit_dst_indices_tensor.shape, (std::vector<size_t>{3}));
  StreamSynchronize(context_->device->GetH2DStream());

  AttentionMetaCreator::Config creator_config{model_config_, runtime_config_, 0, 0, 0, kGroupSize, false, 0};
  KimiK3AttentionMetaCreator creator(creator_config);
  creator.BuildAttentionMetas({}, 0, shared);
  EXPECT_EQ(shared.commit_dst_indices_tensor.shape, (std::vector<size_t>{0}));
  reqs_[0].infer_stage = InferStage::kContext;
  builder.PrepareStateIndices(mixed, shared);
  EXPECT_EQ(mixed.commit_dst_indices_tensor.GetPtr<int32_t>(), mixed_view.GetPtr<int32_t>());
  EXPECT_EQ(shared.commit_dst_indices_tensor.shape, (std::vector<size_t>{2}));
  StreamSynchronize(context_->device->GetH2DStream());
}

// Relaxing the length contract for context tails must not relax it for speculative rows: a length
// strictly between 1 and the group size cannot address a checkpoint chain.
TEST_F(KimiK3AttentionMetaBuilderTest, Paged_SpeculativeRowKeepsOneOrGroupSizeContract) {
  constexpr size_t kGroupSize = 6;
  reqs_ = {MakeReq(2, 8, 3, 0)};

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  KimiK3SharedAttentionMeta kimi_shared = MakePagedChainShared(kGroupSize, &slot_resource);

  KimiK3PagedAttentionMeta meta;
  meta.q_seq_len = 2;
  meta.total_dp_input_ids_len = 2;
  meta.dp_reqs.push_back(&reqs_[0]);

  auto config = MakeConfig();
  TestKimiK3PagedBuilder builder(config);
  EXPECT_NO_THROW(builder.PrepareStateIndices(meta, kimi_shared));

  reqs_[0].infer_stage = InferStage::kDecode;
  EXPECT_THROW(builder.PrepareStateIndices(meta, kimi_shared), std::runtime_error);
}

// The accept count indexes a checkpoint line, so it must stay inside the group.
TEST_F(KimiK3AttentionMetaBuilderTest, Paged_SpeculativeRowRejectsOutOfRangeAcceptCount) {
  constexpr size_t kGroupSize = 3;
  reqs_ = {MakeReq(kGroupSize, 8, 3, 0)};
  reqs_[0].infer_stage = InferStage::kDecode;

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  KimiK3SharedAttentionMeta kimi_shared = MakePagedChainShared(kGroupSize, &slot_resource);

  KimiK3PagedAttentionMeta meta;
  meta.q_seq_len = kGroupSize;
  meta.total_dp_input_ids_len = kGroupSize;
  meta.dp_reqs.push_back(&reqs_[0]);

  auto config = MakeConfig();
  TestKimiK3PagedBuilder builder(config);
  for (const int accepted : {0, static_cast<int>(kGroupSize) + 1}) {
    reqs_[0].num_accepted_tokens = accepted;
    EXPECT_THROW(builder.PrepareStateIndices(meta, kimi_shared), std::runtime_error);
  }
}

// A bucket cannot be longer than a state group; the paged classification threshold is that group.
TEST_F(KimiK3AttentionMetaBuilderTest, Paged_RejectsBucketLongerThanStateGroup) {
  constexpr size_t kGroupSize = 3;
  reqs_ = {MakeReq(4, 8, 3, 0)};

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  KimiK3SharedAttentionMeta kimi_shared = MakePagedChainShared(kGroupSize, &slot_resource);

  KimiK3PagedAttentionMeta meta;
  meta.q_seq_len = kGroupSize + 1;
  meta.total_dp_input_ids_len = kGroupSize + 1;
  meta.dp_reqs.push_back(&reqs_[0]);

  auto config = MakeConfig();
  TestKimiK3PagedBuilder builder(config);
  EXPECT_THROW(builder.PrepareStateIndices(meta, kimi_shared), std::runtime_error);
}

// ── KimiK3SharedAttentionMeta::Init ──────────────────────────────────────────
// Init allocates the slicing tensor + mamba pointer table + mamba_state_buffer,
// and seeds per-layer conv/recurrent offsets into the pointer table.

// Happy path: 2 layers, max_batch_size=8, max_pp_batch_num=2 -> slot_pool=16.
TEST_F(KimiK3AttentionMetaBuilderTest, SharedInit_PopulatesTensorsAndOffsets) {
  constexpr int kLayerNum = 2;
  auto block = std::make_shared<FakeBlockCacheLayout>();  // block_cache_size = 16
  auto model_layout = std::make_shared<FakeModelCacheLayout>(block);

  runtime_config_.max_batch_size = 8;
  runtime_config_.max_pp_batch_num = 2;  // slot_pool_capacity = max_batch_size * max_pp_batch_num = 16

  KimiK3SharedAttentionMeta kimi_shared;
  kimi_shared.Init(runtime_config_, kLayerNum, /*rank=*/0, model_layout);

  // state_indices_tensor: DEVICE INT32 [max_batch_size].
  EXPECT_EQ(kimi_shared.state_indices_tensor.shape, (std::vector<size_t>{8}));
  EXPECT_EQ(kimi_shared.state_indices_tensor.dtype, TYPE_INT32);
  EXPECT_EQ(kimi_shared.state_indices_tensor.location, MemoryLocation::LOCATION_DEVICE);
  EXPECT_EQ(kimi_shared.state_group_indices_tensor.shape, (std::vector<size_t>{8}));
  EXPECT_EQ(kimi_shared.commit_dst_indices_tensor.shape, (std::vector<size_t>{8}));
  EXPECT_EQ(kimi_shared.verify_cu_seqlens_tensor.shape, (std::vector<size_t>{16}));
  EXPECT_EQ(kimi_shared.layer_num_on_node, kLayerNum);

  EXPECT_EQ(kimi_shared.has_initial_state_tensor.shape, (std::vector<size_t>{8}));
  EXPECT_EQ(kimi_shared.has_initial_state_tensor.dtype, TYPE_BOOL);
  EXPECT_EQ(kimi_shared.chunk_offsets_tensor.shape, (std::vector<size_t>{9}));
  const size_t expected_chunks = ((runtime_config_.max_seq_len + kKdaChunkSize - 1) / kKdaChunkSize) * 8;
  EXPECT_EQ(kimi_shared.chunk_indices_tensor.shape, (std::vector<size_t>{expected_chunks, 2}));

  // layer_mamba_kv_cache_ptr_tensor: HOST INT64 [1 + 2 * layer_num_on_node].
  // Slot 0 is lazy (filled later by InitMambaBasePointersIfNeeded); slots 1..2N hold offsets.
  ASSERT_EQ(kimi_shared.layer_mamba_kv_cache_ptr_tensor.shape, (std::vector<size_t>{1u + 2u * kLayerNum}));
  EXPECT_EQ(kimi_shared.layer_mamba_kv_cache_ptr_tensor.dtype, TYPE_INT64);
  EXPECT_EQ(kimi_shared.layer_mamba_kv_cache_ptr_tensor.location, MemoryLocation::LOCATION_HOST);
  const int64_t* ptr = kimi_shared.layer_mamba_kv_cache_ptr_tensor.GetPtr<int64_t>();
  EXPECT_EQ(ptr[1], 1000);  // conv layer 0
  EXPECT_EQ(ptr[2], 2000);  // recurrent layer 0
  EXPECT_EQ(ptr[3], 1001);  // conv layer 1
  EXPECT_EQ(ptr[4], 2001);  // recurrent layer 1

  // mamba_state_buffer: DEVICE BYTES [slot_pool_capacity, decode_token_num, state_block_size].
  EXPECT_EQ(kimi_shared.mamba_state_buffer.shape,
            (std::vector<size_t>{16, GetDecodeTokenNumThreshold(), block->block_cache_size}));
  EXPECT_EQ(kimi_shared.mamba_state_buffer.dtype, TYPE_BYTES);
  EXPECT_EQ(kimi_shared.mamba_state_buffer.location, MemoryLocation::LOCATION_DEVICE);
}

// conv k_offset != v_offset -> Init must throw on the first layer's conv check.
TEST_F(KimiK3AttentionMetaBuilderTest, SharedInit_ConvOffsetMismatchThrows) {
  auto block = std::make_shared<FakeBlockCacheLayout>();
  block->conv_mismatch = true;
  auto model_layout = std::make_shared<FakeModelCacheLayout>(block);

  KimiK3SharedAttentionMeta kimi_shared;
  EXPECT_THROW(kimi_shared.Init(runtime_config_, /*layer_num_on_node=*/1, /*rank=*/0, model_layout),
               std::runtime_error);
}

// recurrent k_offset != v_offset (conv is valid) -> Init must throw on recurrent check.
TEST_F(KimiK3AttentionMetaBuilderTest, SharedInit_RecurrentOffsetMismatchThrows) {
  auto block = std::make_shared<FakeBlockCacheLayout>();
  block->recurrent_mismatch = true;
  auto model_layout = std::make_shared<FakeModelCacheLayout>(block);

  KimiK3SharedAttentionMeta kimi_shared;
  EXPECT_THROW(kimi_shared.Init(runtime_config_, /*layer_num_on_node=*/1, /*rank=*/0, model_layout),
               std::runtime_error);
}

}  // namespace ksana_llm
