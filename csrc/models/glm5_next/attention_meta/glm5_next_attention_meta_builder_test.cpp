/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/attention_meta/glm5_next_attention_meta_builder.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "device/device_utils.h"
#include "device/nvidia/nccl_utils.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/glm5_next/attention_meta/glm5_next_attention_meta.h"
#include "models/glm5_next/glm5_next_config.h"
#include "test.h"
#include "utils/singleton.h"

namespace ksana_llm {

// Call the real private methods through a test subclass and verify host
// vectors + device tensor shapes. index_kpool (pool size) = 4.
class TestGlm5NextFlashBuilder : public Glm5NextFlashAttentionMetaBuilder {
 public:
  using Glm5NextFlashAttentionMetaBuilder::Glm5NextFlashAttentionMetaBuilder;
  using Glm5NextFlashAttentionMetaBuilder::PrepareKpoolSeqLens;
  using Glm5NextFlashAttentionMetaBuilder::PrepareKpoolTailScatterPlan;
};

class TestGlm5NextPagedBuilder : public Glm5NextPagedAttentionMetaBuilder {
 public:
  using Glm5NextPagedAttentionMetaBuilder::Glm5NextPagedAttentionMetaBuilder;
  using Glm5NextPagedAttentionMetaBuilder::PrepareKpoolSeqLens;
  using Glm5NextPagedAttentionMetaBuilder::PrepareKpoolStateIndices;
};

namespace {

// Minimal fakes of the cache-layout interfaces so
// Glm5NextSharedAttentionMeta::Init can be exercised without standing up the
// full cache_manager. "conv"/"recurrent" serve the mamba-state layout,
// "k"/"score" the tail-cache layout. Flip a mismatch flag to drive the k!=v
// throw branches in Init.
class FakeBlockCacheLayout : public BaseBlockCacheLayout {
 public:
  size_t GetBlockCacheSize() override { return block_cache_size; }

  KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
    if (kv_cache_type == "conv") {
      const size_t base = 1000u + static_cast<size_t>(layer_index);
      return {base, base};
    }
    if (kv_cache_type == "recurrent") {
      const size_t base = 2000u + static_cast<size_t>(layer_index);
      return {base, base};
    }
    // tail-cache: "k" and "score".
    const size_t base = (kv_cache_type == "score" ? 4000u : 3000u) + static_cast<size_t>(layer_index);
    const bool mismatch = (kv_cache_type == "k" && k_mismatch) || (kv_cache_type == "score" && score_mismatch);
    return {base, mismatch ? base + 1 : base};
  }

  size_t block_cache_size = 16;
  bool k_mismatch = false;
  bool score_mismatch = false;
};

class FakeModelCacheLayout : public BaseModelCacheLayout {
 public:
  explicit FakeModelCacheLayout(std::shared_ptr<FakeBlockCacheLayout> tail) {
    RegisterBlockCacheLayout("mamba-state", std::make_shared<FakeBlockCacheLayout>());
    RegisterBlockCacheLayout("tail-cache", std::move(tail));
  }
};

// Pre-allocate the shared kpool backing tensors the same way
// Glm5NextSharedAttentionMeta::Init does, for tests that exercise individual
// builder steps without standing up the full cache layout.
Glm5NextSharedAttentionMeta MakeGlm5NextSharedMeta(const RuntimeConfig& runtime_config) {
  Glm5NextSharedAttentionMeta glm5_shared;
  const size_t max_batch_size = runtime_config.max_batch_size;
  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t max_plan_pools = max_token_num / runtime_config.attn_backend_config.block_token_num + max_batch_size;
  auto& kpool = glm5_shared.kpool;
  kpool.kpool_seq_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  kpool.kpool_state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.kpool_assemble_req_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.kpool_assemble_n_from_tail_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.kpool_assemble_chunk_src_start_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.kpool_assemble_tail_logical_base_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.kpool_assemble_write_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.kpool_tail_req_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.kpool_tail_dst_logical_start_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.kpool_tail_chunk_src_start_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.kpool_tail_n_write_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.kpool_seq_lens_tensor.shape = {0};
  kpool.kpool_state_indices_tensor.shape = {0};
  kpool.kpool_assemble_req_tensor.shape = {0};
  kpool.kpool_assemble_n_from_tail_tensor.shape = {0};
  kpool.kpool_assemble_chunk_src_start_tensor.shape = {0};
  kpool.kpool_assemble_tail_logical_base_tensor.shape = {0};
  kpool.kpool_assemble_write_loc_tensor.shape = {0};
  kpool.kpool_tail_req_tensor.shape = {0};
  kpool.kpool_tail_dst_logical_start_tensor.shape = {0};
  kpool.kpool_tail_chunk_src_start_tensor.shape = {0};
  kpool.kpool_tail_n_write_tensor.shape = {0};
  return glm5_shared;
}

}  // namespace

class Glm5NextAttentionMetaBuilderTest : public testing::Test {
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
    runtime_config_.max_seq_len = 4096;
    runtime_config_.max_step_token_num = 64;
    runtime_config_.attn_backend_config.block_token_num = 64;  // GLM kpool: token blocks hold 64 tokens.
    // kpool pool size = 4; shared meta Init reads the config from Environment.
    model_config_ = std::make_shared<Glm5NextConfig>();
    model_config_->dsa = &model_config_->dsa_config;
    model_config_->dsa_config.index_kpool = 4;
    env->SetBaseModelConfig(model_config_);
  }

  AttentionBuilderConfig MakeConfig() {
    return AttentionBuilderConfig{*model_config_,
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

  // Build a ForwardRequest with the given extend/prefix lengths.
  // GetInputIdsLength() == extend_len.
  // block_token_num = 64: token blocks [0,1,2,...], physical block i = 10 + i.
  static ForwardRequest MakeReq(int extend_len, int prefix_len, int64_t req_id = 0) {
    ForwardRequest req;
    req.req_id = req_id;
    req.forwarding_tokens = std::make_shared<std::vector<int>>(extend_len + prefix_len, 0);
    req.kv_cached_token_num = prefix_len;
    req.prefix_cache_len = prefix_len;
    req.atb_kv_cache_base_blk_ids.clear();
    const int total_len = extend_len + prefix_len;
    const size_t n_blocks = (total_len + 63) / 64;
    for (size_t b = 0; b < n_blocks; ++b) {
      req.atb_kv_cache_base_blk_ids.push_back(static_cast<int32_t>(10 + b));
    }
    return req;
  }

  void TearDown() override {
    EventDestroy(kvcache_offset_event_);
    EventDestroy(rotary_embedding_event_);
  }

  std::shared_ptr<Glm5NextConfig> model_config_;
  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_;
  std::vector<std::string> kv_cache_types_;
  std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> kv_cache_layer_offsets_;
  Event kvcache_offset_event_;
  Event rotary_embedding_event_;
  std::vector<ForwardRequest> reqs_;
};

// ── Flash PrepareKpoolTailScatterPlan ────────────────────────────────────────

// pool_size = 4. req0: prefix=2, extend=9 (seq=11) → 2 complete pools (first
// one seeded with 2 tail tokens) + 3-token tail; req1: prefix=4, extend=4
// (seq=8) → exact division, 1 pool, no tail; req2: prefix=6, extend=3 (seq=9)
// → 1 pool + 1-token tail.
TEST_F(Glm5NextAttentionMetaBuilderTest, Flash_PrepareKpoolTailScatterPlan_Mixed) {
  reqs_ = {MakeReq(9, 2, 0), MakeReq(4, 4, 1), MakeReq(3, 6, 2)};

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  slot_resource.Alloc(1);
  slot_resource.Alloc(2);
  Glm5NextSharedAttentionMeta glm5_shared = MakeGlm5NextSharedMeta(runtime_config_);
  glm5_shared.kpool_slot_resource_ = &slot_resource;

  Glm5NextFlashAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestGlm5NextFlashBuilder builder(config);
  builder.PrepareKpoolTailScatterPlan(meta, glm5_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  // kpool state slots, looked up per request and echoed as req idx into the plan.
  const int32_t slot0 = slot_resource.Get(0);
  const int32_t slot1 = slot_resource.Get(1);
  const int32_t slot2 = slot_resource.Get(2);

  // Assemble (writes) plan: one row per complete pool.
  EXPECT_EQ(meta.kpool.kpool_assemble_req_host, (std::vector<int32_t>{slot0, slot0, slot1, slot2}));
  EXPECT_EQ(meta.kpool.kpool_assemble_n_from_tail_host, (std::vector<int32_t>{2, 0, 0, 2}));
  EXPECT_EQ(meta.kpool.kpool_assemble_chunk_src_start_host, (std::vector<int32_t>{0, 2, 9, 13}));
  EXPECT_EQ(meta.kpool.kpool_assemble_tail_logical_base_host, (std::vector<int32_t>{0, 4, 4, 4}));
  EXPECT_EQ(meta.kpool.kpool_assemble_write_loc_host,
            (std::vector<int32_t>{10 * 64 + 0, 10 * 64 + 1, 10 * 64 + 1, 10 * 64 + 1}));

  // Tail (scatter) plan: only non-divisible remainders (req0 and req2).
  EXPECT_EQ(meta.kpool.kpool_tail_req_host, (std::vector<int32_t>{slot0, slot2}));
  EXPECT_EQ(meta.kpool.kpool_tail_dst_logical_start_host, (std::vector<int32_t>{8, 8}));
  EXPECT_EQ(meta.kpool.kpool_tail_chunk_src_start_host, (std::vector<int32_t>{6, 15}));
  EXPECT_EQ(meta.kpool.kpool_tail_n_write_host, (std::vector<int32_t>{3, 1}));

  EXPECT_EQ(meta.kpool.kpool_assemble_req_tensor.shape, (std::vector<size_t>{4}));
  EXPECT_EQ(meta.kpool.kpool_tail_req_tensor.shape, (std::vector<size_t>{2}));
}

// Long sequences crossing pooled-page boundaries: pool p must land in the
// p / 64-th block-table row (consecutive rows), NOT the (p / 64) * 4-th one.
// pool_size = 4, block ids = 10 + row. req0: prefix=254, extend=10 (seq=264)
// closes pools 63 (row 0, slot 63), 64 and 65 (row 1); req1: prefix=502,
// extend=16 (seq=518) closes pools 125..127 (row 1) and 128 (row 2) plus a
// 2-token tail. Pins the write_loc mapping shared with the decode-update
// write and the gather / paged-logits reads.
TEST_F(Glm5NextAttentionMetaBuilderTest, Flash_PrepareKpoolTailScatterPlan_LongSeqCrossesPoolPageBoundary) {
  reqs_ = {MakeReq(10, 254, 0), MakeReq(16, 502, 1)};

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  slot_resource.Alloc(1);
  Glm5NextSharedAttentionMeta glm5_shared = MakeGlm5NextSharedMeta(runtime_config_);
  glm5_shared.kpool_slot_resource_ = &slot_resource;

  Glm5NextFlashAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestGlm5NextFlashBuilder builder(config);
  builder.PrepareKpoolTailScatterPlan(meta, glm5_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  const int32_t slot0 = slot_resource.Get(0);
  const int32_t slot1 = slot_resource.Get(1);

  EXPECT_EQ(meta.kpool.kpool_assemble_req_host,
            (std::vector<int32_t>{slot0, slot0, slot0, slot1, slot1, slot1, slot1}));
  EXPECT_EQ(meta.kpool.kpool_assemble_n_from_tail_host, (std::vector<int32_t>{2, 0, 0, 2, 0, 0, 0}));
  EXPECT_EQ(meta.kpool.kpool_assemble_chunk_src_start_host, (std::vector<int32_t>{0, 2, 6, 10, 12, 16, 20}));
  EXPECT_EQ(meta.kpool.kpool_assemble_tail_logical_base_host,
            (std::vector<int32_t>{252, 256, 260, 500, 504, 508, 512}));

  // Pool 63 -> row 0 (block 10) slot 63; pools 64..127 -> row 1 (block 11);
  // pool 128 -> row 2 (block 12). An every-4th-row mapping would instead
  // route pool 64 to block 14 and pool 128 to block 18.
  EXPECT_EQ(meta.kpool.kpool_assemble_write_loc_host,
            (std::vector<int32_t>{10 * 64 + 63, 11 * 64 + 0, 11 * 64 + 1, 11 * 64 + 61, 11 * 64 + 62, 11 * 64 + 63,
                                  12 * 64 + 0}));

  EXPECT_EQ(meta.kpool.kpool_tail_req_host, (std::vector<int32_t>{slot1}));
  EXPECT_EQ(meta.kpool.kpool_tail_dst_logical_start_host, (std::vector<int32_t>{516}));
  EXPECT_EQ(meta.kpool.kpool_tail_chunk_src_start_host, (std::vector<int32_t>{24}));
  EXPECT_EQ(meta.kpool.kpool_tail_n_write_host, (std::vector<int32_t>{2}));

  EXPECT_EQ(meta.kpool.kpool_assemble_req_tensor.shape, (std::vector<size_t>{7}));
  EXPECT_EQ(meta.kpool.kpool_tail_req_tensor.shape, (std::vector<size_t>{1}));
}

// Zero-length extends: no complete pools and no tail rows. The plan tensors
// must still be well-formed views of their buffers (shape {0}, non-null ptr)
// instead of default-constructed ones.
TEST_F(Glm5NextAttentionMetaBuilderTest, Flash_PrepareKpoolTailScatterPlan_Empty) {
  reqs_ = {MakeReq(0, 4, 0), MakeReq(0, 8, 1)};

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  slot_resource.Alloc(1);
  Glm5NextSharedAttentionMeta glm5_shared = MakeGlm5NextSharedMeta(runtime_config_);
  glm5_shared.kpool_slot_resource_ = &slot_resource;

  Glm5NextFlashAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestGlm5NextFlashBuilder builder(config);
  builder.PrepareKpoolTailScatterPlan(meta, glm5_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  EXPECT_TRUE(meta.kpool.kpool_assemble_req_host.empty());
  EXPECT_TRUE(meta.kpool.kpool_tail_n_write_host.empty());
  EXPECT_EQ(meta.kpool.kpool_assemble_req_tensor.shape, (std::vector<size_t>{0}));
  EXPECT_EQ(meta.kpool.kpool_assemble_req_tensor.GetElementNumber(), 0u);
  EXPECT_NE(meta.kpool.kpool_assemble_req_tensor.GetPtr<void>(), nullptr);
  EXPECT_EQ(meta.kpool.kpool_tail_n_write_tensor.shape, (std::vector<size_t>{0}));
  EXPECT_EQ(meta.kpool.kpool_tail_n_write_tensor.GetElementNumber(), 0u);
  EXPECT_NE(meta.kpool.kpool_tail_n_write_tensor.GetPtr<void>(), nullptr);
}

// ── Flash PrepareKpoolSeqLens ────────────────────────────────────────────────

// Per token: prefix_len + 1 .. prefix_len + extend_len.
TEST_F(Glm5NextAttentionMetaBuilderTest, Flash_PrepareKpoolSeqLens_Mixed) {
  reqs_ = {MakeReq(5, 0, 0), MakeReq(3, 8, 1)};

  Glm5NextSharedAttentionMeta glm5_shared = MakeGlm5NextSharedMeta(runtime_config_);

  Glm5NextFlashAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestGlm5NextFlashBuilder builder(config);
  builder.PrepareKpoolSeqLens(meta, glm5_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  EXPECT_EQ(meta.kpool.kpool_seq_lens_host, (std::vector<int32_t>{1, 2, 3, 4, 5, 9, 10, 11}));
  EXPECT_EQ(meta.kpool.kpool_seq_lens_tensor.shape, (std::vector<size_t>{8}));
}

// ── Paged PrepareKpool ───────────────────────────────────────────────────────

TEST_F(Glm5NextAttentionMetaBuilderTest, Paged_PrepareKpool_StateIndicesAndSeqLens) {
  reqs_ = {MakeReq(1, 5, 0), MakeReq(1, 9, 1)};

  CompressorSlotResource slot_resource;
  slot_resource.Init(runtime_config_);
  slot_resource.Alloc(0);
  slot_resource.Alloc(1);

  Glm5NextSharedAttentionMeta glm5_shared = MakeGlm5NextSharedMeta(runtime_config_);
  glm5_shared.kpool_slot_resource_ = &slot_resource;

  Glm5NextPagedAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestGlm5NextPagedBuilder builder(config);
  builder.PrepareKpoolStateIndices(meta, glm5_shared);
  builder.PrepareKpoolSeqLens(meta, glm5_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  ASSERT_EQ(meta.kpool.kpool_state_indices_host.size(), 2u);
  EXPECT_EQ(meta.kpool.kpool_state_indices_host[0], slot_resource.Get(0));
  EXPECT_EQ(meta.kpool.kpool_state_indices_host[1], slot_resource.Get(1));
  EXPECT_EQ(meta.kpool.kpool_state_indices_tensor.shape, (std::vector<size_t>{2}));
  EXPECT_EQ(meta.kpool.kpool_seq_lens_host, (std::vector<int32_t>{6, 10}));
  EXPECT_EQ(meta.kpool.kpool_seq_lens_tensor.shape, (std::vector<size_t>{2}));
}

// ── Glm5NextSharedAttentionMeta::Init ────────────────────────────────────────
// Init allocates the kpool seq-len slicing tensor + kpool pointer table +
// dsa_kpool_state_buffer, and seeds per-layer k/score offsets into the table.

// Happy path: 2 layers, max_batch_size=8, max_pp_batch_num=2 -> slot_pool=16.
TEST_F(Glm5NextAttentionMetaBuilderTest, SharedInit_PopulatesKpoolTensorsAndOffsets) {
  constexpr int kLayerNum = 2;
  auto layout = std::make_shared<FakeModelCacheLayout>(std::make_shared<FakeBlockCacheLayout>());

  runtime_config_.max_pp_batch_num = 2;  // slot_pool_capacity = max_batch_size * max_pp_batch_num = 16

  Glm5NextSharedAttentionMeta glm5_shared;
  glm5_shared.Init(runtime_config_, kLayerNum, /*rank=*/0, layout);

  // kpool_seq_lens_tensor: DEVICE INT32 [max_step_token_num].
  EXPECT_EQ(glm5_shared.kpool.kpool_seq_lens_tensor.shape, (std::vector<size_t>{64}));
  EXPECT_EQ(glm5_shared.kpool.kpool_seq_lens_tensor.dtype, TYPE_INT32);
  EXPECT_EQ(glm5_shared.kpool.kpool_seq_lens_tensor.location, MemoryLocation::LOCATION_DEVICE);

  // kpool_state_indices_tensor: DEVICE INT32 [max_batch_size].
  EXPECT_EQ(glm5_shared.kpool.kpool_state_indices_tensor.shape, (std::vector<size_t>{8}));

  // kpool plan tensors (formerly per-step allocations in the creator):
  // assemble [max_plan_pools] = 64 / 4 + 8 = 24, tail [max_batch_size] = 8.
  EXPECT_EQ(glm5_shared.kpool.kpool_assemble_req_tensor.shape, (std::vector<size_t>{24}));
  EXPECT_EQ(glm5_shared.kpool.kpool_assemble_write_loc_tensor.shape, (std::vector<size_t>{24}));
  EXPECT_EQ(glm5_shared.kpool.kpool_tail_req_tensor.shape, (std::vector<size_t>{8}));
  EXPECT_EQ(glm5_shared.kpool.kpool_tail_n_write_tensor.shape, (std::vector<size_t>{8}));

  // layer_kpool_state_ptr_tensor: HOST INT64 [1 + 2 * layer_num_on_node].
  // Slot 0 is lazy (filled later by InitKpoolBasePointersIfNeeded); slots 1..2N hold offsets.
  ASSERT_EQ(glm5_shared.kpool.layer_kpool_state_ptr_tensor.shape, (std::vector<size_t>{1u + 2u * kLayerNum}));
  EXPECT_EQ(glm5_shared.kpool.layer_kpool_state_ptr_tensor.dtype, TYPE_INT64);
  EXPECT_EQ(glm5_shared.kpool.layer_kpool_state_ptr_tensor.location, MemoryLocation::LOCATION_HOST);
  const int64_t* ptr = glm5_shared.kpool.layer_kpool_state_ptr_tensor.GetPtr<int64_t>();
  EXPECT_EQ(ptr[1], 3000);  // k layer 0
  EXPECT_EQ(ptr[2], 4000);  // score layer 0
  EXPECT_EQ(ptr[3], 3001);  // k layer 1
  EXPECT_EQ(ptr[4], 4001);  // score layer 1

  // dsa_kpool_state_buffer: DEVICE BYTES [slot_pool_capacity, state_block_size].
  EXPECT_EQ(glm5_shared.kpool.dsa_kpool_state_buffer.shape, (std::vector<size_t>{16, 16}));
  EXPECT_EQ(glm5_shared.kpool.dsa_kpool_state_buffer.dtype, TYPE_BYTES);
  EXPECT_EQ(glm5_shared.kpool.dsa_kpool_state_buffer.location, MemoryLocation::LOCATION_DEVICE);
}

// tail-cache k_offset != v_offset -> Init must throw on the first layer's k check.
TEST_F(Glm5NextAttentionMetaBuilderTest, SharedInit_KOffsetMismatchThrows) {
  auto tail = std::make_shared<FakeBlockCacheLayout>();
  tail->k_mismatch = true;
  auto layout = std::make_shared<FakeModelCacheLayout>(tail);

  Glm5NextSharedAttentionMeta glm5_shared;
  EXPECT_THROW(glm5_shared.Init(runtime_config_, /*layer_num_on_node=*/1, /*rank=*/0, layout), std::runtime_error);
}

// tail-cache score_offset != v_offset (k is valid) -> Init must throw on the score check.
TEST_F(Glm5NextAttentionMetaBuilderTest, SharedInit_ScoreOffsetMismatchThrows) {
  auto tail = std::make_shared<FakeBlockCacheLayout>();
  tail->score_mismatch = true;
  auto layout = std::make_shared<FakeModelCacheLayout>(tail);

  Glm5NextSharedAttentionMeta glm5_shared;
  EXPECT_THROW(glm5_shared.Init(runtime_config_, /*layer_num_on_node=*/1, /*rank=*/0, layout), std::runtime_error);
}

}  // namespace ksana_llm
