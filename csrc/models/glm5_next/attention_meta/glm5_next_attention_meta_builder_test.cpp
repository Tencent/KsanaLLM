/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/attention_meta/glm5_next_attention_meta_builder.h"

#include <gtest/gtest.h>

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
#include "layers/kpool_types.h"
#include "device/nvidia/nccl_utils.h"
#include "models/glm5_next/attention_meta/glm5_next_attention_meta.h"
#include "models/glm5_next/glm5_next_config.h"
#include "models/kimi_k3/attention_meta/kimi_k3_compressor_slot_resource.h"
#include "test.h"
#include "utils/singleton.h"

namespace ksana_llm {

// Call the real private methods through a test subclass and verify host
// vectors + device tensor shapes. index_kpool (pool size) = 4.
class TestGlm5NextFlashBuilder : public Glm5NextFlashAttentionMetaBuilder {
 public:
  using Glm5NextFlashAttentionMetaBuilder::Glm5NextFlashAttentionMetaBuilder;
  using Glm5NextFlashAttentionMetaBuilder::PrepareKpoolSeqLens;
};

class TestGlm5NextPagedBuilder : public Glm5NextPagedAttentionMetaBuilder {
 public:
  using Glm5NextPagedAttentionMetaBuilder::Glm5NextPagedAttentionMetaBuilder;
  using Glm5NextPagedAttentionMetaBuilder::PrepareKpoolSeqLens;
  using Glm5NextPagedAttentionMetaBuilder::PrepareKpoolStateIndices;
  using Glm5NextPagedAttentionMetaBuilder::PrepareKpoolWritePlan;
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
Glm5NextSharedAttentionMeta MakeGlm5NextSharedMeta(const RuntimeConfig& runtime_config, size_t max_decode_tokens = 1) {
  Glm5NextSharedAttentionMeta glm5_shared;
  const size_t max_batch_size = runtime_config.max_batch_size;
  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t max_plan_pools = max_token_num / 4 + max_batch_size;
  const size_t max_tail_rows = max_batch_size;
  const size_t max_closed_pools = (max_decode_tokens + 3) / 4;
  auto& kpool = glm5_shared.kpool;
  kpool.max_assemble_plan_rows = max_plan_pools;
  kpool.max_tail_plan_rows = max_tail_rows;
  kpool.dsa_kpool_state_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {max_batch_size, 32});
  kpool.kpool_seq_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  kpool.kpool_state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  // The per-step arrays PrepareKpoolSeqLens derives; Init sizes them the same way.
  kpool.kpool_visible_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  kpool.kpool_tail_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  kpool.kpool_visible_row_data_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num * 3 + 2});
  kpool.kpool_local_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  kpool.kpool_query_starts_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1});
  const size_t max_page_stride =
      (static_cast<size_t>(runtime_config.max_seq_len) + kKpoolPageSize - 1) / kKpoolPageSize;
  kpool.kpool_pages_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size * max_page_stride});
  kpool.kpool_qlod_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2 * max_batch_size});
  kpool.kpool_kvlod_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2 * max_batch_size});
  kpool.write_plan.req = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.write_plan.write_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.write_plan.write_loc = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size, max_closed_pools});
  kpool.assemble_plan.req = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.assemble_plan.n_from_tail = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.assemble_plan.chunk_src_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.assemble_plan.tail_logical_base = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.assemble_plan.write_loc = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.tail_scatter_plan.req = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tail_rows});
  kpool.tail_scatter_plan.dst_logical_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tail_rows});
  kpool.tail_scatter_plan.chunk_src_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tail_rows});
  kpool.tail_scatter_plan.n_write = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tail_rows});
  // Every builder step takes a view at offset shape[0] and then advances it, so a
  // fixture has to start each of those cursors at 0 exactly like
  // Glm5NextAttentionMetaCreator::BuildAttentionMetas does. Leaving one at its
  // allocation size makes the first GetView point one buffer past the end, which
  // shows up as a cudaErrorInvalidValue abort instead of a test assertion.
  // Copies this list: kpool_seq_lens, visible_lengths, tail_lengths,
  // visible_row_data, local_lengths, query_starts, pages, qlod, kvlod,
  // state_indices.
  kpool.kpool_seq_lens_tensor.shape = {0};
  kpool.kpool_visible_lengths_tensor.shape = {0};
  kpool.kpool_tail_lengths_tensor.shape = {0};
  kpool.kpool_visible_row_data_tensor.shape = {0};
  kpool.kpool_local_lengths_tensor.shape = {0};
  kpool.kpool_query_starts_tensor.shape = {0};
  kpool.kpool_pages_tensor.shape = {0};
  kpool.kpool_qlod_tensor.shape = {0};
  kpool.kpool_kvlod_tensor.shape = {0};
  kpool.kpool_state_indices_tensor.shape = {0};
  kpool.assemble_plan_rows = 0;
  kpool.tail_plan_rows = 0;
  return glm5_shared;
}

void PrepareKdaMtpTestBacking(Glm5NextSharedAttentionMeta& shared, size_t state_versions) {
  const auto device = MemoryLocation::LOCATION_DEVICE;
  shared.rotary_embedding_pos = Tensor(device, TYPE_INT64, {128});
  shared.rotary_embedding_mask = Tensor(device, TYPE_INT64, {128});
  shared.dcp_batch_indices = Tensor(device, TYPE_INT32, {128});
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
  for (auto* tensor : {&shared.rotary_embedding_pos, &shared.rotary_embedding_mask, &shared.dcp_batch_indices,
                       &shared.input_length, &shared.kv_cache_offset, &shared.state_indices_tensor,
                       &shared.has_initial_state_tensor, &shared.chunk_offsets_tensor, &shared.chunk_indices_tensor,
                       &shared.state_group_indices_tensor, &shared.commit_dst_indices_tensor,
                       &shared.verify_cu_seqlens_tensor}) {
    tensor->shape = {0};
  }
}

std::vector<uint8_t> SnapshotKdaMtpTestState(const Glm5NextSharedAttentionMeta& shared) {
  std::vector<uint8_t> bytes(shared.mamba_state_buffer.GetTotalBytes());
  Memcpy(bytes.data(), shared.mamba_state_buffer.GetPtr<void>(), bytes.size(), MEMCPY_DEVICE_TO_HOST);
  return bytes;
}

}  // namespace

TEST(Glm5NextPagedBuilderValidationTest, RejectsInvalidLengthsAndAcceptanceBeforeParentBuild) {
  Glm5NextConfig model;
  RuntimeConfig runtime;
  std::vector<std::string> kv_cache_types;
  std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> kv_cache_layer_offsets;
  Event event{};
  AttentionBuilderConfig config{model, runtime, false,   false, 0,    0, 0, kv_cache_types, kv_cache_layer_offsets,
                                0,     0,       nullptr, event, event};
  Glm5NextPagedAttentionMetaBuilder builder(config);
  Glm5NextSharedAttentionMeta shared;
  Glm5NextPagedAttentionMeta meta;
  meta.q_seq_len = 0;
  EXPECT_THROW(builder.Build(meta, shared), std::runtime_error);
  meta.q_seq_len = GetDecodeTokenNumThreshold() + 1;
  EXPECT_THROW(builder.Build(meta, shared), std::runtime_error);
  ForwardRequest req;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(2, 0);
  meta.dp_reqs = {&req};
  meta.q_seq_len = 1;
  EXPECT_THROW(builder.Build(meta, shared), std::runtime_error);
  req.forwarding_tokens->resize(1);
  req.num_accepted_tokens = 0;
  EXPECT_THROW(builder.Build(meta, shared), std::runtime_error);
  req.num_accepted_tokens = static_cast<int>(GetDecodeTokenNumThreshold()) + 1;
  EXPECT_THROW(builder.Build(meta, shared), std::runtime_error);
}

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
    // A physical DSA cache block holds every layer's region, so this layer's next
    // block starts block_size (813824) bytes later. The pooled cache rows are
    // bf16 [index_head_dim] wide, so the row stride is block_size / (128 * 2).
    runtime_config_.attn_backend_config.block_size = 813824;
    // kpool pool size = 4; shared meta Init reads the config from Environment.
    model_config_ = std::make_shared<Glm5NextConfig>();
    model_config_->dsa = &model_config_->dsa_config;
    model_config_->dsa_config.index_kpool = 4;
    model_config_->dsa_config.index_head_dim = 128;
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

TEST_F(Glm5NextAttentionMetaBuilderTest, FullDraftFlashBuildPreservesZeroPrefixBackboneState) {
  KimiK3CompressorSlotResource slots;
  slots.Init(runtime_config_);
  slots.Alloc(7);
  reqs_ = {MakeReq(5, 0, 7)};
  auto shared = MakeGlm5NextSharedMeta(runtime_config_);
  runtime_config_.parallel_basic_config.attn_tensor_parallel_size = 1;
  runtime_config_.max_chunked_kv_tokens = 64;
  shared.indexer.Init(runtime_config_, 0);
  for (auto* tensor : {&shared.indexer.cu_seq_len_end_tensor, &shared.indexer.cu_seq_len_k_start_tensor,
                       &shared.indexer.cu_seq_len_k_end_tensor, &shared.indexer.batch_indices_tensor,
                       &shared.indexer.compressed_seq_len_offset_tensor}) {
    tensor->shape = {0};
  }
  PrepareKdaMtpTestBacking(shared, 2);
  shared.slot_resource_ = &slots;
  shared.kpool_slot_resource_ = &slots;
  shared.kpool.dsa_kpool_state_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {8, 32});
  shared.kpool.layer_kpool_state_ptr_initialized = true;
  MemsetAsync(shared.mamba_state_buffer.GetPtr<void>(), 0x73, shared.mamba_state_buffer.GetTotalBytes(),
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  auto before = SnapshotKdaMtpTestState(shared);
  auto config = MakeConfig();
  config.run_mode = RunMode::kNextN;
  Glm5NextFlashAttentionMeta draft;
  draft.use_cache = false;
  draft.dp_reqs = {&reqs_[0]};
  Glm5NextFlashAttentionMetaBuilder builder(config);
  builder.Build(draft, shared, 0);
  StreamSynchronize(context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  EXPECT_EQ(SnapshotKdaMtpTestState(shared), before);
  EXPECT_TRUE(draft.state_indices_host.empty());
  EXPECT_EQ(draft.kpool.kpool_seq_lens_host, (std::vector<int32_t>{1, 2, 3, 4, 5}));
}

TEST_F(Glm5NextAttentionMetaBuilderTest, PagedWritePlanMatchesTokenOracleForEveryPAndE) {
  for (size_t p = 2; p <= 6; ++p) {
    for (size_t e = 2; e <= p; ++e) {
      for (int prefix : {0, 1, 2, 3, 252, 253, 254, 255}) {
        SCOPED_TRACE("P=" + std::to_string(p) + " E=" + std::to_string(e) + " L=" + std::to_string(prefix));
        KimiK3CompressorSlotResource slots;
        slots.Init(runtime_config_);
        slots.Alloc(99);
        slots.Alloc(7);
        slots.Alloc(11);
        reqs_ = {MakeReq(e, prefix, 7), MakeReq(e, prefix + 4, 11)};
        for (auto& req : reqs_) req.atb_kv_cache_base_blk_ids = {13, 4, 29, 7, 41};
        auto shared = MakeGlm5NextSharedMeta(runtime_config_, p);
        shared.kpool_slot_resource_ = &slots;
        Glm5NextPagedAttentionMeta meta;
        meta.q_seq_len = e;
        for (auto& req : reqs_) meta.dp_reqs.push_back(&req);
        TestGlm5NextPagedBuilder(MakeConfig()).PrepareKpoolWritePlan(meta, shared);
        StreamSynchronize(context_->device->GetH2DStream());
        const size_t width = (p + 3) / 4;
        std::vector<int32_t> expected_loc(2 * width, -1);
        for (size_t b = 0; b < reqs_.size(); ++b) {
          const auto& req = reqs_[b];
          const int l = req.kv_cached_token_num;
          size_t closed = 0;
          for (int position = l; position < l + static_cast<int>(e); ++position) {
            if ((position + 1) % 4 != 0) continue;
            const int pool_id = position / 4;
            // Independent of KpoolWriteLoc, and per backend: on Kunlun a physical
            // block holds block_token_num / pool_size pools and the next block
            // starts kIndexRowsPerBlock bf16 rows later; other backends keep the
            // slot encoding. Either way a wrong stride or a wrong pool-per-block
            // count fails here instead of agreeing with the helper it tests.
#if defined(ENABLE_KUNLUN)
            constexpr int kPoolsPerBlock = 64 / 4;
            constexpr int kIndexRowsPerBlock = 813824 / (128 * 2);
#else
            constexpr int kPoolsPerBlock = 64;
            constexpr int kIndexRowsPerBlock = 64;
#endif
            expected_loc[b * width + closed++] =
                req.atb_kv_cache_base_blk_ids[pool_id / kPoolsPerBlock] * kIndexRowsPerBlock +
                static_cast<int32_t>(pool_id % kPoolsPerBlock);
          }
        }
        EXPECT_EQ(meta.kpool.kpool_write_req_host, (std::vector<int32_t>{slots.Get(7), slots.Get(11)}));
        EXPECT_EQ(meta.kpool.kpool_write_start_host, (std::vector<int32_t>{prefix, prefix + 4}));
        EXPECT_EQ(meta.kpool.kpool_write_loc_host, expected_loc);
        EXPECT_EQ(meta.kpool.write_plan.write_loc.shape, (std::vector<size_t>{2, width}));
        EXPECT_EQ(shared.kpool.write_plan_rows, 2u);
        EXPECT_TRUE(meta.kpool.kpool_assemble_req_host.empty());
        EXPECT_TRUE(meta.kpool.kpool_tail_req_host.empty());
        EXPECT_EQ(shared.kpool.assemble_plan_rows, 0u);
        EXPECT_EQ(shared.kpool.tail_plan_rows, 0u);
        std::vector<int32_t> actual(expected_loc.size());
        Memcpy(actual.data(), meta.kpool.write_plan.write_loc.GetPtr<void>(), actual.size() * sizeof(int32_t),
               MEMCPY_DEVICE_TO_HOST);
        EXPECT_EQ(actual, expected_loc);
      }
    }
  }
}

TEST_F(Glm5NextAttentionMetaBuilderTest, MixedPlansPreserveEarlierBucketsAndCapacity) {
  KimiK3CompressorSlotResource slots;
  slots.Init(runtime_config_);
  reqs_ = {MakeReq(6, 3, 11), MakeReq(2, 0, 12)};
  for (const auto& req : reqs_) slots.Alloc(req.req_id);
  auto shared = MakeGlm5NextSharedMeta(runtime_config_, 6);
  shared.kpool_slot_resource_ = &slots;
  auto config = MakeConfig();
  TestGlm5NextPagedBuilder paged_builder(config);
  Glm5NextPagedAttentionMeta paged, no_pool_paged;
  paged.dp_reqs = {&reqs_[0]};
  paged.q_seq_len = 6;
  no_pool_paged.dp_reqs = {&reqs_[1]};
  no_pool_paged.q_seq_len = 2;
  paged_builder.PrepareKpoolWritePlan(paged, shared);
  paged_builder.PrepareKpoolWritePlan(no_pool_paged, shared);
  // Flush after building all buckets to catch overlapping views and host lifetimes.
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(shared.kpool.write_plan_rows, 2u);
  EXPECT_EQ(shared.kpool.write_plan.req.shape, (std::vector<size_t>{runtime_config_.max_batch_size}));
  EXPECT_EQ(shared.kpool.write_plan.write_loc.shape, (std::vector<size_t>{runtime_config_.max_batch_size, 2}));
  auto check = [](const Tensor& view, const Tensor& backing, size_t offset, const std::vector<int32_t>& expected) {
    EXPECT_EQ(view.GetPtr<int32_t>(), backing.GetPtr<int32_t>() + offset);
    std::vector<int32_t> actual(expected.size());
    if (!actual.empty()) {
      Memcpy(actual.data(), view.GetPtr<void>(), actual.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
    }
    EXPECT_EQ(actual, expected);
  };
  check(paged.kpool.write_plan.req, shared.kpool.write_plan.req, 0, {slots.Get(11)});
  check(no_pool_paged.kpool.write_plan.req, shared.kpool.write_plan.req, 1, {slots.Get(12)});
  check(paged.kpool.write_plan.write_start, shared.kpool.write_plan.write_start, 0, {3});
  check(no_pool_paged.kpool.write_plan.write_start, shared.kpool.write_plan.write_start, 1, {0});
  check(paged.kpool.write_plan.write_loc, shared.kpool.write_plan.write_loc, 0, paged.kpool.kpool_write_loc_host);
  check(no_pool_paged.kpool.write_plan.write_loc, shared.kpool.write_plan.write_loc, 2, {-1, -1});
}

TEST_F(Glm5NextAttentionMetaBuilderTest, PagedWritePlanRejectsAccumulatedCapacity) {
  KimiK3CompressorSlotResource slots;
  slots.Init(runtime_config_);
  slots.Alloc(7);
  reqs_ = {MakeReq(2, 2, 7)};
  auto config = MakeConfig();
  TestGlm5NextPagedBuilder builder(config);
  auto shared = MakeGlm5NextSharedMeta(runtime_config_, 6);
  shared.kpool_slot_resource_ = &slots;
  shared.kpool.write_plan.req.shape[0] = 1;
  Glm5NextPagedAttentionMeta first, overflow;
  first.dp_reqs = overflow.dp_reqs = {&reqs_[0]};
  first.q_seq_len = overflow.q_seq_len = 2;
  builder.PrepareKpoolWritePlan(first, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_THROW(builder.PrepareKpoolWritePlan(overflow, shared), std::runtime_error);
  EXPECT_EQ(shared.kpool.write_plan_rows, 1u);
}

TEST_F(Glm5NextAttentionMetaBuilderTest, PagedWritePlanRejectsInvalidSlotsCapacityAndBlockTable) {
  KimiK3CompressorSlotResource slots;
  slots.Init(runtime_config_);
  slots.Alloc(99);
  slots.Alloc(7);
  reqs_ = {MakeReq(2, 2, 7)};
  auto run = [&](size_t capacity, size_t slot_capacity, bool block_table) {
    auto shared = MakeGlm5NextSharedMeta(runtime_config_, 6);
    shared.kpool_slot_resource_ = &slots;
    shared.kpool.write_plan.req.shape[0] = capacity;
    shared.kpool.dsa_kpool_state_buffer.shape[0] = slot_capacity;
    reqs_[0].atb_kv_cache_base_blk_ids = block_table ? std::vector<int32_t>{13} : std::vector<int32_t>{};
    Glm5NextPagedAttentionMeta meta;
    meta.q_seq_len = 2;
    meta.dp_reqs = {&reqs_[0]};
    TestGlm5NextPagedBuilder(MakeConfig()).PrepareKpoolWritePlan(meta, shared);
    StreamSynchronize(context_->device->GetH2DStream());
  };
  const auto expect_error = [&](size_t capacity, size_t slot_capacity, bool block_table, const char* message) {
    try {
      run(capacity, slot_capacity, block_table);
      FAIL() << "Expected " << message;
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find(message), std::string::npos);
    }
  };
  expect_error(runtime_config_.max_batch_size, 1, true, "slot is out of range");
  expect_error(0, 8, true, "write plan capacity exceeded");
  expect_error(runtime_config_.max_batch_size, 8, false, "outside the block table");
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

  // The all-visible path reads one packed buffer built from the same lengths:
  // [lengths, {0, rows}, pool counts, tail remainders], pool size 4. Only the
  // Kunlun build packs it (the expand kernel it feeds is Kunlun-only), so the
  // other backends must not assert on it.
#if defined(ENABLE_KUNLUN)
  ASSERT_EQ(meta.kpool.kpool_visible_row_data_tensor.shape, (std::vector<size_t>{8 * 3 + 2}));
  std::vector<int32_t> packed(8 * 3 + 2, 0);
  Memcpy(packed.data(), meta.kpool.kpool_visible_row_data_tensor.GetPtr<void>(), packed.size() * sizeof(int32_t),
         MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(packed, (std::vector<int32_t>{1, 2, 3, 4, 5, 9, 10, 11, 0, 8, 0, 0, 0, 1, 1, 2, 2, 2, 1, 2, 3, 0, 1, 1, 2,
                                          3}));
#else
  EXPECT_EQ(meta.kpool.kpool_visible_row_data_tensor.GetPtr<void>(), nullptr);
#endif
}

// A request wider than the expand kernel's width never enters the all-visible
// path, so the builder must skip packing instead of tripping the packer's range
// check (which throws rather than returning).
TEST_F(Glm5NextAttentionMetaBuilderTest, Flash_PrepareKpoolSeqLens_SkipsRowsWiderThanTheExpandWidth) {
  reqs_ = {MakeReq(4, 2050, 0)};

  Glm5NextSharedAttentionMeta glm5_shared = MakeGlm5NextSharedMeta(runtime_config_);

  Glm5NextFlashAttentionMeta meta;
  for (auto& r : reqs_) {
    meta.dp_reqs.push_back(&r);
  }

  auto config = MakeConfig();
  TestGlm5NextFlashBuilder builder(config);
  builder.PrepareKpoolSeqLens(meta, glm5_shared);
  StreamSynchronize(context_->device->GetH2DStream());

  EXPECT_EQ(meta.kpool.kpool_visible_row_data_tensor.GetPtr<void>(), nullptr);
  EXPECT_TRUE(meta.kpool.kpool_visible_row_data_tensor.shape.empty() ||
              meta.kpool.kpool_visible_row_data_tensor.shape[0] == 0);
}

// ── Paged PrepareKpool ───────────────────────────────────────────────────────

TEST_F(Glm5NextAttentionMetaBuilderTest, Paged_PrepareKpool_StateIndicesAndSeqLens) {
  reqs_ = {MakeReq(1, 5, 0), MakeReq(1, 9, 1)};

  KimiK3CompressorSlotResource slot_resource;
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
  EXPECT_EQ(glm5_shared.kpool.assemble_plan.req.shape, (std::vector<size_t>{24}));
  EXPECT_EQ(glm5_shared.kpool.assemble_plan.write_loc.shape, (std::vector<size_t>{24}));
  EXPECT_EQ(glm5_shared.kpool.tail_scatter_plan.req.shape, (std::vector<size_t>{8}));
  EXPECT_EQ(glm5_shared.kpool.tail_scatter_plan.n_write.shape, (std::vector<size_t>{8}));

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

// The kpool address is physical_block * per_block_stride + pool_in_block; the
// caller supplies the unit of the per-block stride. The GLM Kunlun path passes
// the physical bf16 row stride (block_size / (index_head_dim * 2)), see
// WriteLocUsesPhysicalBlockRowStride in sparse_mla_indexer_test.cpp. This pins
// the formula itself, independent of any builder wiring.
TEST_F(Glm5NextAttentionMetaBuilderTest, KpoolWriteLocUsesTokenStride) {
  EXPECT_EQ(KpoolWriteLoc(0, 0, 64), 0);
  EXPECT_EQ(KpoolWriteLoc(1, 0, 64), 64);
  EXPECT_EQ(KpoolWriteLoc(13, 3, 64), 13 * 64 + 3);
  EXPECT_EQ(KpoolWriteLoc(4, 63, 64), 4 * 64 + 63);
  EXPECT_EQ(KpoolWriteLoc(7, 2, 64) - KpoolWriteLoc(6, 2, 64), 64);
  EXPECT_EQ(KpoolWriteLoc(2, 1, 64), 2 * 64 + 1);
}

}  // namespace ksana_llm
