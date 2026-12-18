/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/attention_meta/glm5_next_attention_meta_builder.h"

#include <gtest/gtest.h>
#ifdef ENABLE_KUNLUN
#  include <cuda_runtime.h>
#endif

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "device/device_utils.h"
#include "layers/kpool_types.h"
#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#endif
#ifdef ENABLE_KUNLUN
#  include "cache_manager/cache_layout/glm5_int8_kv.h"
#  include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#  include "layers/paged_sparse_mla_attention_layer.h"
#  include "modules/attention/multihead_latent_attention.h"
#endif
#include "models/glm5_next/attention_meta/glm5_next_attention_meta.h"
#include "models/glm5_next/attention_meta/glm5_next_attention_meta_creator.h"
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
#ifdef ENABLE_KUNLUN
  using Glm5NextPagedAttentionMetaBuilder::PrepareSparseMlaDecode;
  using Glm5NextPagedAttentionMetaBuilder::PrepareKpoolDecode;
#endif
};

namespace {

#ifdef ENABLE_KUNLUN
// The builder now drives a real paged-sparse MLA reader, which captures a graph in
// one case. Serving injects CUDART_DUMMY_REGISTER=1 unconditionally
// (csrc/configure/kunlun/env_setup.cpp); a standalone gtest binary must match it
// before the XPU runtime initializes or every cudaStreamBeginCapture returns 801.
const bool kCudartDummyRegisterReady = [] {
  setenv("CUDART_DUMMY_REGISTER", "1", /*overwrite=*/0);
  return true;
}();
#endif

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
#ifdef ENABLE_KUNLUN
  kpool.max_gather_plan_rows =
      max_plan_pools + max_batch_size * ((static_cast<size_t>(runtime_config.max_seq_len) + 3) / 4);
  kpool.gather_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kpool.max_gather_plan_rows});
#endif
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
#ifdef ENABLE_KUNLUN
  kpool.gather_plan_rows = 0;
#endif
  kpool.tail_plan_rows = 0;
  return glm5_shared;
}

void PrepareKdaMtpTestBacking(Glm5NextSharedAttentionMeta& shared, size_t state_versions) {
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
  for (auto* tensor : {&shared.rotary_embedding_pos, &shared.rotary_embedding_mask,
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
    context_->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_CUDA
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device->ext->InitNcclParam(nccl_uid);
#endif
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
    // PrepareKpoolSeqLens packs visible rows only within index_topk + pool - 1.
    // Match the GLM model rather than using the default zero-width fixture.
    model_config_->dsa_config.index_topk = 2048;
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

#ifdef ENABLE_KUNLUN
  AttentionCreationConfig MakeMlaBufferConfig() {
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.parallel_basic_config.attn_tensor_parallel_size = 4;
    model_config_->weight_data_type = TYPE_BF16;
    model_config_->head_num = 64;  // TP4: 16 local attention heads; stats keep the global upper bound.
    model_config_->mla = &model_config_->mla_config;
    model_config_->mla_config.kv_lora_rank = 512;
    model_config_->mla_config.qk_nope_head_dim = 512;
    model_config_->mla_config.qk_rope_head_dim = 0;
    model_config_->mla_config.q_lora_rank = 64;
    model_config_->mla_config.v_head_dim = 512;
    AttentionCreationConfig config{};
    config.layer_info.base_cfg = model_config_.get();
    config.layer_info.mla = model_config_->mla;
    config.layer_info.dsa = model_config_->dsa;
    config.layer_info.max_decode_tokens_per_req = 1;
    return config;
  }
#endif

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
  // AttentionMetaCreator::BuildAttentionMetas normally fills this in; a hand-built meta must do it too,
  // because PrepareFlashRotary sizes the rotary buffers from it when the cached prefix is compacted.
  draft.total_dp_input_ids_len = reqs_[0].GetInputIdsLength();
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

#ifdef ENABLE_KUNLUN
// No device allocations: exercise the actual creator reset independently of
// the fixture's stream and backing buffers.
TEST(Glm5NextAttentionMetaCreatorTest, ResetsGatherCursorOnEveryBuild) {
  Glm5NextConfig model;
  RuntimeConfig runtime;
  AttentionMetaCreator::Config config{model, runtime, 0, 0, 64, 1, false, 0};
  Glm5NextAttentionMetaCreator creator(config);
  Glm5NextSharedAttentionMeta shared;
  for (size_t cursor : {1u, 19u}) {
    shared.kpool.gather_plan_rows = cursor;
    const auto metas = creator.BuildAttentionMetas({}, 0, shared);
    EXPECT_EQ(shared.kpool.gather_plan_rows, 0u);
    EXPECT_TRUE(metas.flash_meta->dp_reqs.empty());
  }
}

TEST_F(Glm5NextAttentionMetaBuilderTest, FlashGatherPlanResetsCursorAndCoversPrefix) {
  KimiK3CompressorSlotResource slots;
  slots.Init(runtime_config_);
  reqs_ = {MakeReq(8, 60, 21), MakeReq(4, 4, 22)};
  reqs_[0].atb_kv_cache_base_blk_ids = {23, 7};
  reqs_[1].atb_kv_cache_base_blk_ids = {41};
  for (auto& req : reqs_) {
    req.force_flash_attention = true;
    req.attn_dp_group_id = 0;
    slots.Alloc(req.req_id);
  }
  auto shared = MakeGlm5NextSharedMeta(runtime_config_, 6);
  shared.kpool_slot_resource_ = &slots;
  AttentionMetaCreator::Config config{*model_config_, runtime_config_, 0, 2, 64, 1, false, 0};
  Glm5NextAttentionMetaCreator creator(config);
  TestGlm5NextFlashBuilder builder(MakeConfig());

  // Request 21 spans two nonadjacent blocks. Ranking includes its 15 prefix
  // pools, not just the two pools assembled now, followed by request 22's pools.
  constexpr int32_t row_stride = 813824 / (128 * sizeof(uint16_t));
  std::vector<int32_t> expected;
  for (int32_t pool = 0; pool < 16; ++pool) expected.push_back(23 * row_stride + pool);
  expected.push_back(7 * row_stride);
  expected.push_back(41 * row_stride);
  expected.push_back(41 * row_stride + 1);
  for (int step = 0; step < 2; ++step) {
    auto metas = creator.BuildAttentionMetas(reqs_, 0, shared);
    EXPECT_EQ(shared.kpool.gather_plan_rows, 0u) << "creator must reset the previous step's cursor";
    auto& flash = static_cast<Glm5NextFlashAttentionMeta&>(*metas.flash_meta);
    ASSERT_EQ(flash.dp_reqs.size(), reqs_.size());
    builder.PrepareKpoolPlan(flash, shared);
    EXPECT_EQ(flash.kpool.kpool_gather_pool_num, expected.size());
    EXPECT_EQ(shared.kpool.gather_plan_rows, expected.size());
    EXPECT_EQ(flash.kpool.kpool_assemble_req_host.size(), 3u) << "assemble keeps only this step's pools";
    EXPECT_EQ(flash.kpool.kpool_gather_loc_host, expected);
    EXPECT_EQ(flash.kpool.gather_loc_tensor.GetPtr<int32_t>(), shared.kpool.gather_loc_tensor.GetPtr<int32_t>());
    StreamSynchronize(context_->device->GetH2DStream());
    std::vector<int32_t> actual(expected.size());
    Memcpy(actual.data(), flash.kpool.gather_loc_tensor.GetPtr<void>(), actual.size() * sizeof(int32_t),
           MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(actual, expected);
  }
}

TEST_F(Glm5NextAttentionMetaBuilderTest, FlashGatherPlanRejectsCursorOverflow) {
  KimiK3CompressorSlotResource slots;
  slots.Init(runtime_config_);
  reqs_ = {MakeReq(4, 4, 22)};
  slots.Alloc(22);
  auto shared = MakeGlm5NextSharedMeta(runtime_config_, 6);
  shared.kpool_slot_resource_ = &slots;
  // Capacity fits one batch of two pools but not a second one at the next offset.
  shared.kpool.max_gather_plan_rows = 3;
  Glm5NextFlashAttentionMeta first, second;
  first.dp_reqs = second.dp_reqs = {&reqs_[0]};
  TestGlm5NextFlashBuilder builder(MakeConfig());
  builder.PrepareKpoolPlan(first, shared);
  EXPECT_EQ(shared.kpool.gather_plan_rows, 2u);
  EXPECT_THROW(builder.PrepareKpoolPlan(second, shared), std::runtime_error);
}
#endif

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
  // Dropping the packed row data must not drop the per-token lengths: the layer
  // falls back to them, so a step without row data still has to know how many
  // columns each token ranks over.
  ASSERT_FALSE(meta.kpool.kpool_local_lengths_tensor.shape.empty());
  const size_t rows = meta.kpool.kpool_local_lengths_tensor.shape[0];
  ASSERT_EQ(rows, meta.kpool.kpool_seq_lens_host.size());
  std::vector<int32_t> lengths(rows);
  // Platform-neutral read-back: this test also builds on CUDA, where the XPU
  // copy helpers do not exist.
  Memcpy(lengths.data(), meta.kpool.kpool_local_lengths_tensor.GetPtr<void>(), lengths.size() * sizeof(int32_t),
         MEMCPY_DEVICE_TO_HOST);
  // One entry per extend token: row i-1 of its request ranks exactly i columns.
  for (size_t i = 0; i < rows; ++i) {
    EXPECT_EQ(lengths[i], static_cast<int32_t>(i) + 1);
  }
}

#ifdef ENABLE_KUNLUN
TEST_F(Glm5NextAttentionMetaBuilderTest, MlaBufferFactoryAllocatesPhysicalEvenIndexRows) {
  const auto config = MakeMlaBufferConfig();
  BufferManager manager;
  manager.SetRank(0);
  MlaBuffers buffers{};
  ASSERT_TRUE(MultiHeadLatentAttention::CreateBuffers(&manager, config, runtime_config_, buffers).OK());
  ASSERT_NE(buffers.topk_indices_buffer, nullptr);
  {
    TensorBufferScope scope(buffers.topk_indices_buffer, "Kunlun kpool indices");
    const auto& indices = scope.GetTensors()[0];
    EXPECT_EQ(indices.shape, (std::vector<size_t>{64, 2052}));
    EXPECT_EQ(indices.GetTotalBytes(), 64u * 2052u * sizeof(int32_t));
    EXPECT_EQ(indices.dtype, TYPE_INT32);
    EXPECT_NE(indices.GetPtr<int32_t>(), nullptr);
  }
  // The non-pooled even budget must not gain an alignment lane.
  model_config_->dsa_config.index_kpool = 1;
  ASSERT_TRUE(MultiHeadLatentAttention::CreateBuffers(&manager, config, runtime_config_, buffers).OK());
  TensorBufferScope scope(buffers.topk_indices_buffer, "Kunlun non-pooled indices");
  EXPECT_EQ(scope.GetTensors()[0].shape, (std::vector<size_t>{64, 2048}));
  EXPECT_EQ(scope.GetTensors()[0].GetTotalBytes(), 64u * 2048u * sizeof(int32_t));
}

// Exercise the actual factory -> builder -> paged reader contract, not just the
// XFA wrapper with hand-picked packed rows. The graph captures at 4096 tokens
// and replays at 4099: both the token page and the 2048+3 selector tail change.
TEST_F(Glm5NextAttentionMetaBuilderTest, SparseDecodeReaderConsumesEvenRowsInEagerAndReplay) {
  constexpr int heads = 16, dim = 512, width = 2052, block_tokens = 64, max_seq = 4160;
  constexpr int block_elems = block_tokens * dim + 128;  // Poisoned inter-block gap: not packed KV rows.
  constexpr int pages = max_seq / block_tokens;
  const float scale = 1.f / std::sqrt(static_cast<float>(dim));
  runtime_config_.max_seq_len = max_seq;
  runtime_config_.attn_backend_config.block_size = block_elems * sizeof(uint16_t);
  const auto buffer_config = MakeMlaBufferConfig();
  BufferManager manager;
  manager.SetRank(0);
  MlaBuffers buffers{};
  ASSERT_TRUE(MultiHeadLatentAttention::CreateBuffers(&manager, buffer_config, runtime_config_, buffers).OK());
  TensorBufferScope scope(buffers.topk_indices_buffer, "sparse reader input");
  const Tensor& backing = scope.GetTensors()[0];
  ASSERT_EQ(backing.shape, (std::vector<size_t>{64, width}));
  ASSERT_EQ(backing.GetTotalBytes(), 64u * width * sizeof(int32_t));
  Glm5NextSharedAttentionMeta shared;
  auto builder_config = MakeConfig();
  TestGlm5NextPagedBuilder builder(builder_config);
  PagedSparseMlaAttentionLayer layer;
  const std::vector<std::any> parameters{
      QUANT_NONE, 1e-5f, false, 0, 1, max_seq, heads, 1, uint32_t{dim}, heads * dim, size_t{4}, TYPE_BF16,
      1.f, 1.f, uint32_t{0}, 10000.f, uint32_t{0}, uint32_t{dim}, uint32_t{64}, uint32_t{dim}, uint32_t{dim},
      false, NO_ROPE, static_cast<void*>(nullptr), RoPEScalingFactor{}, size_t{8}, size_t{0}, scale, size_t{0}};
  const Status init = layer.Init(parameters, runtime_config_, context_, 0);
  ASSERT_TRUE(init.OK()) << init.GetMessage();
  auto stream = reinterpret_cast<cudaStream_t>(context_->device->GetPrimaryComputeStream().Get());

  for (const int batch : {1, 2}) {
    SCOPED_TRACE("batch=" + std::to_string(batch));
    const size_t rows = static_cast<size_t>(batch);
    const int blocks = 1 + batch * pages;
    Tensor indices = backing.GetView({rows, width});
    Tensor query(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {rows, heads * dim});
    Tensor packed(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {rows, dim});
    Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {rows, heads * dim});
    Tensor cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(blocks), block_elems});
    Tensor cache_ptrs(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2});
    cache_ptrs.GetPtr<int64_t>()[0] = blocks;
    cache_ptrs.GetPtr<int64_t>()[1] = reinterpret_cast<int64_t>(cache.GetPtr<void>());
    Glm5NextPagedAttentionMeta meta;
    auto& m = meta.kpool.kunlun_sparse_decode;
    std::vector<uint16_t> host_cache(cache.GetElementNumber()), got(output.GetElementNumber());
    std::vector<int32_t> local(rows * width);
    int growth = 0;
    auto value = [&](int row) { return static_cast<float>((row == 0 ? 2 : 8) * (growth == 0 ? 1 : 2)); };
    auto prepare = [&](int next_growth) {
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      growth = next_growth;
      reqs_.clear();
      reqs_.reserve(rows);
      meta.dp_reqs.clear();
      std::fill(host_cache.begin(), host_cache.end(), 0x7fc1);
      std::fill(local.begin(), local.end(), -1);
      std::vector<uint16_t> q(rows * heads * dim), kv(rows * dim);
      for (int row = 0; row < batch; ++row) {
        const int length = 4096 + growth + row;  // Mixed request lengths exercise the second row's KV base.
        reqs_.push_back(MakeReq(1, length - 1, row));
        auto& req = reqs_.back();
        for (size_t page = 0; page < req.atb_kv_cache_base_blk_ids.size(); ++page) {
          req.atb_kv_cache_base_blk_ids[page] = 1 + row * pages + (growth == 0 ? page : pages - 1 - page);
        }
        meta.dp_reqs.push_back(&req);
        const uint16_t bits = kunlun_host::Fp32ToBf16Rounded(value(row));
        for (int token = 0; token < length; ++token) {
          const int block = req.atb_kv_cache_base_blk_ids[token / block_tokens];
          const size_t offset = static_cast<size_t>(block) * block_elems + (token % block_tokens) * dim;
          // Forward must write the new latent; pre-populating it would hide a bad store.
          std::fill_n(host_cache.begin() + offset, dim, token == length - 1 ? uint16_t{0x7fc1} : bits);
        }
        for (int head = 0; head < heads; ++head) {
          const float q_scalar = growth == 0 ? 0.f : static_cast<float>(head % 4) / 512.f;
          std::fill_n(q.begin() + (row * heads + head) * dim, dim, kunlun_host::Fp32ToBf16Rounded(q_scalar));
        }
        std::fill_n(kv.begin() + row * dim, dim, kunlun_host::Fp32ToBf16Rounded(2.f * value(row)));
        for (int col = 0; col < 2048; ++col) local[row * width + col] = col;
        for (int tail = 0; tail < length % 4; ++tail) {
          local[row * width + 2048 + tail] = length - length % 4 + tail;
        }
      }
      builder.PrepareSparseMlaDecode(meta, shared);
      StreamSynchronize(context_->device->GetH2DStream());
      ASSERT_EQ(m.global_indices.shape, (std::vector<size_t>{rows, width}));
      Memcpy(cache.GetPtr<void>(), host_cache.data(), cache.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      Memcpy(query.GetPtr<void>(), q.data(), query.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      Memcpy(packed.GetPtr<void>(), kv.data(), packed.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      Memcpy(indices.GetPtr<void>(), local.data(), indices.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      const std::vector<uint16_t> poisoned_sink(dim, 0x7fc1);
      Memcpy(m.dense_kv.GetPtr<void>(), poisoned_sink.data(), dim * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
      MemsetAsync(output.GetPtr<void>(), 0x7f, output.GetTotalBytes(), context_->device->GetPrimaryComputeStream());
    };
    PagedSparseMlaAttentionInputs inputs{};
    inputs.q_nope = &query;
    inputs.compressed_kv = &packed;
    inputs.indices = &indices;
    inputs.kv_seq_len = &m.seq_lens;
    inputs.block_table = &m.table;
    inputs.layer_kv_cache = &cache_ptrs;
    inputs.kunlun_decode_meta = &m;
    auto check = [&]() {
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      std::vector<float> stats(2 * rows * heads);
      std::vector<int32_t> mapped(rows * width), unchanged(rows * width);
      Memcpy(got.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
      Memcpy(stats.data(), m.stats.GetPtr<void>(), stats.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
      Memcpy(mapped.data(), m.global_indices.GetPtr<void>(), mapped.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
      Memcpy(unchanged.data(), indices.GetPtr<void>(), unchanged.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
      EXPECT_EQ(unchanged, local);
      int kv_offset = 0;
      for (int row = 0; row < batch; ++row) {
        SCOPED_TRACE("row=" + std::to_string(row));
        const int length = 4096 + growth + row;
        const int valid = 2048 + length % 4;
        const int special = length % 4 == 0 ? 0 : 1;
        for (int col = 0; col < width; ++col) {
          const int expected_id = local[row * width + col] < 0 ? 0 : kv_offset + local[row * width + col] + 1;
          EXPECT_EQ(mapped[row * width + col], expected_id);
        }
        EXPECT_EQ(unchanged[(row + 1) * width - 1], -1);
        for (int head = 0; head < heads; ++head) {
          const double q_scalar = growth == 0 ? 0. : static_cast<double>(head % 4) / 512.;
          const double ordinary = std::exp(q_scalar * value(row) * dim * scale);
          const double last = std::exp(q_scalar * 2. * value(row) * dim * scale);
          const double denominator = (valid - special) * ordinary + special * last + width - valid;
          const double numerator =
              (valid - special) * value(row) * ordinary + special * 2. * value(row) * last;
          const double expected = numerator / denominator;
          const float lse = stats[rows * heads + row * heads + head];
          ASSERT_TRUE(std::isfinite(lse));
          EXPECT_NEAR(lse, std::log(denominator), 3e-4);
          int exponent = 0;
          std::frexp(expected, &exponent);
          const double ulp = std::ldexp(1., exponent - 8);
          for (int col = 0; col < dim; ++col) {
            const float actual = kunlun_host::HalfToFp32<bfloat16>(got[(row * heads + head) * dim + col]);
            ASSERT_TRUE(std::isfinite(actual));
            EXPECT_LE(std::abs(static_cast<double>(actual) - expected), ulp);
          }
        }
        const int last_block = reqs_[row].atb_kv_cache_base_blk_ids[(length - 1) / block_tokens];
        const size_t offset = static_cast<size_t>(last_block) * block_elems + ((length - 1) % block_tokens) * dim;
        std::vector<uint16_t> stored(dim), gathered(dim);
        Memcpy(stored.data(), cache.GetPtr<uint16_t>() + offset, dim * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
        Memcpy(gathered.data(), m.dense_kv.GetPtr<uint16_t>() + (kv_offset + length) * dim,
               dim * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
        const std::vector<uint16_t> expected_last(dim, kunlun_host::Fp32ToBf16Rounded(2.f * value(row)));
        EXPECT_EQ(stored, expected_last);
        EXPECT_EQ(gathered, expected_last);
        kv_offset += length;
      }
      std::vector<uint16_t> sink(dim);
      Memcpy(sink.data(), m.dense_kv.GetPtr<void>(), dim * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
      EXPECT_EQ(sink, (std::vector<uint16_t>(dim, 0)));
    };

    prepare(0);
    ASSERT_FALSE(HasFatalFailure());
    const Status eager = layer.Forward(inputs, &output);
    ASSERT_TRUE(eager.OK()) << eager.GetMessage();
    check();
    ASSERT_FALSE(HasFatalFailure());
    const auto eager_output = got;
    auto* lod_address = m.lod_device.GetPtr<void>();
    auto* mapped_address = m.global_indices.GetPtr<void>();
    auto* dense_address = m.dense_kv.GetPtr<void>();
    struct GraphGuard {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      ~GraphGuard() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
      }
    } captured;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), cudaSuccess);
    const Status capture = layer.Forward(inputs, &output);
    const cudaError_t end = cudaStreamEndCapture(stream, &captured.graph);
    ASSERT_TRUE(capture.OK()) << capture.GetMessage();
    ASSERT_EQ(end, cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), cudaSuccess);
    for (const int next_growth : {0, 3, 0}) {
      SCOPED_TRACE("growth=" + std::to_string(next_growth));
      prepare(next_growth);
      ASSERT_FALSE(HasFatalFailure());
      EXPECT_EQ(m.lod_device.GetPtr<void>(), lod_address);
      EXPECT_EQ(m.global_indices.GetPtr<void>(), mapped_address);
      EXPECT_EQ(m.dense_kv.GetPtr<void>(), dense_address);
      ASSERT_EQ(cudaGraphLaunch(captured.exec, stream), cudaSuccess);
      check();
      ASSERT_FALSE(HasFatalFailure());
      const auto replay_output = got;
      // Reset the cache to the same poisoned raw input, not the state left by replay.
      Memcpy(cache.GetPtr<void>(), host_cache.data(), cache.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      const Status reference = layer.Forward(inputs, &output);
      ASSERT_TRUE(reference.OK()) << reference.GetMessage();
      check();
      ASSERT_FALSE(HasFatalFailure());
      EXPECT_EQ(got, replay_output);
      if (next_growth == 0) {
        EXPECT_EQ(got, eager_output);
      }
    }
  }
}

TEST_F(Glm5NextAttentionMetaBuilderTest, SparseDecodeLodTableAndWorkspaceAreStableAcrossStepsAndBuckets) {
  runtime_config_.max_seq_len = 128;
  model_config_->mla = &model_config_->mla_config;
  model_config_->mla_config.kv_lora_rank = 512;
  model_config_->head_num = 16;
  Glm5NextSharedAttentionMeta shared;
  auto config = MakeConfig();
  TestGlm5NextPagedBuilder builder(config);
  reqs_ = {MakeReq(1, 63, 11), MakeReq(1, 0, 12)};
  Glm5NextPagedAttentionMeta first;
  for (auto& req : reqs_) first.dp_reqs.push_back(&req);
  builder.PrepareSparseMlaDecode(first, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  auto& a = first.kpool.kunlun_sparse_decode;
  auto* lod_address = a.lod_device.GetPtr<void>();
  auto* table_address = a.table.GetPtr<void>();
  auto* dense_address = a.dense_kv.GetPtr<void>();
  auto* index_address = a.global_indices.GetPtr<void>();
  EXPECT_EQ(a.global_indices.shape, (std::vector<size_t>{2, 2052}));
  EXPECT_EQ(a.max_seq_len, 128u);
  EXPECT_EQ(a.dense_kv.shape, (std::vector<size_t>{257, 512}));
  EXPECT_EQ(a.table.shape, (std::vector<size_t>{2, 2}));
  std::vector<int32_t> lod(6), table(4);
  Memcpy(lod.data(), a.lod_device.GetPtr<void>(), lod.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(table.data(), a.table.GetPtr<void>(), table.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(lod, (std::vector<int32_t>{0, 1, 2, 0, 64, 65}));
  EXPECT_EQ(table, (std::vector<int32_t>{10, -1, 10, -1}));

  // The next step crosses a token page and replaces the physical page ids.
  reqs_ = {MakeReq(1, 64, 21), MakeReq(1, 1, 22)};
  reqs_[0].atb_kv_cache_base_blk_ids = {20, 5};
  reqs_[1].atb_kv_cache_base_blk_ids = {8};
  Glm5NextPagedAttentionMeta second;
  for (auto& req : reqs_) second.dp_reqs.push_back(&req);
  builder.PrepareSparseMlaDecode(second, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  auto& b = second.kpool.kunlun_sparse_decode;
  EXPECT_EQ(b.lod_device.GetPtr<void>(), lod_address);
  EXPECT_EQ(b.table.GetPtr<void>(), table_address);
  EXPECT_EQ(b.dense_kv.GetPtr<void>(), dense_address);
  EXPECT_EQ(b.global_indices.GetPtr<void>(), index_address);
  Memcpy(lod.data(), b.lod_device.GetPtr<void>(), lod.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(table.data(), b.table.GetPtr<void>(), table.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(lod, (std::vector<int32_t>{0, 1, 2, 0, 65, 67}));
  EXPECT_EQ(table, (std::vector<int32_t>{20, 5, 8, -1}));

  Glm5NextPagedAttentionMeta smaller;
  smaller.dp_reqs.push_back(&reqs_[0]);
  builder.PrepareSparseMlaDecode(smaller, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  // Scratch aliases across batch sizes; per-step input metadata must not.
  EXPECT_EQ(smaller.kpool.kunlun_sparse_decode.dense_kv.GetPtr<void>(), dense_address);
  EXPECT_NE(smaller.kpool.kunlun_sparse_decode.lod_device.GetPtr<void>(), lod_address);
  EXPECT_NE(smaller.kpool.kunlun_sparse_decode.table.GetPtr<void>(), table_address);
  EXPECT_EQ(shared.kpool.kunlun_sparse_decode_workspace.GetPtr<void>(), dense_address);
  EXPECT_EQ(shared.kpool.kunlun_sparse_decode_workspace.shape,
            (std::vector<size_t>{static_cast<size_t>(runtime_config_.max_batch_size) * 128 + 1, 512}));
  EXPECT_NE(smaller.kpool.kunlun_sparse_decode.global_indices.GetPtr<void>(false), nullptr);
  EXPECT_EQ(smaller.kpool.kunlun_sparse_decode.dense_kv.shape, (std::vector<size_t>{129, 512}));
  EXPECT_EQ(shared.kpool.kunlun_sparse_decode.at(2).dense_kv.GetPtr<void>(), dense_address);
  Glm5NextPagedAttentionMeta larger;
  larger.dp_reqs = {&reqs_[0], &reqs_[1], &reqs_[0]};
  builder.PrepareSparseMlaDecode(larger, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(larger.kpool.kunlun_sparse_decode.dense_kv.GetPtr<void>(), dense_address);
  EXPECT_EQ(larger.kpool.kunlun_sparse_decode.dense_kv.shape, (std::vector<size_t>{385, 512}));
  // Growing the set of buckets must never invalidate a graph captured at bs=2.
  EXPECT_EQ(shared.kpool.kunlun_sparse_decode.at(2).dense_kv.GetPtr<void>(), dense_address);
  EXPECT_EQ(shared.kpool.kunlun_sparse_decode.at(2).lod_device.GetPtr<void>(), lod_address);
  reqs_[0] = MakeReq(1, 128, 31);
  EXPECT_THROW(builder.PrepareSparseMlaDecode(smaller, shared), std::runtime_error);
}
#endif

#ifdef ENABLE_KUNLUN
TEST_F(Glm5NextAttentionMetaBuilderTest, KpoolDecodeMetadataAdaptsSlotsPagesAndRankingBoundaryInPlace) {
  runtime_config_.max_seq_len = 2112;
  model_config_->mla = &model_config_->mla_config;
  model_config_->mla_config.kv_lora_rank = 512;
  model_config_->head_num = 16;
  model_config_->dsa_config.index_n_heads = 16;
  auto shared = MakeGlm5NextSharedMeta(runtime_config_);
  auto config = MakeConfig();
  TestGlm5NextPagedBuilder builder(config);
  reqs_ = {MakeReq(1, 2050, 11), MakeReq(1, 2051, 12)};
  Glm5NextPagedAttentionMeta first;
  first.q_seq_len = 1;
  for (auto& req : reqs_) first.dp_reqs.push_back(&req);
  first.kpool.kpool_state_indices_host = {3, 0};
  builder.PrepareSparseMlaDecode(first, shared);
  builder.PrepareKpoolDecode(first, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  auto& m = first.kpool.kunlun_kpool_decode;
  EXPECT_EQ(m.table.shape, (std::vector<size_t>{8, 129}));
  EXPECT_EQ(m.gathered.shape, (std::vector<size_t>{2, 528, 128}));
  // Do not conflate the selector's 2051 packed output with XFA's even physical
  // input width: the published/mapped attention row is 2052.
  EXPECT_EQ(m.packed_indices.shape, (std::vector<size_t>{2, 2051}));
  EXPECT_EQ(first.kpool.kunlun_sparse_decode.global_indices.shape, (std::vector<size_t>{2, 2052}));
  std::vector<int64_t> params(6), loc(2 * 528);
  std::vector<int32_t> meta(10), table(8 * 129);
  Memcpy(params.data(), m.params.GetPtr<void>(), params.size() * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(meta.data(), m.meta.GetPtr<void>(), meta.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(table.data(), m.table.GetPtr<void>(), table.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(loc.data(), m.score_loc.GetPtr<void>(), loc.size() * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(params, (std::vector<int64_t>{3, 0, 2050, 2051, 1, 1}));
  EXPECT_EQ(meta, (std::vector<int32_t>{512, 513, 3, 0, 0, 1, 2, 0, 1, 514}));
  EXPECT_EQ(table[3 * 129], 10);
  EXPECT_EQ(table[3 * 129 + 4], 11);
  EXPECT_EQ(table[128], 42);  // state slot 0, token page 32
  EXPECT_EQ(loc[0], 0);  // visible row scores are unused
  EXPECT_EQ(loc[1], 10 * 3179);
  EXPECT_EQ(loc[1 + 512], 42 * 3179);
  for (size_t i = 514; i < loc.size(); ++i) {
    EXPECT_EQ(loc[i], 0) << "score_loc tail must be zero-initialized at index " << i;
  }
  auto* params_address = m.params.GetPtr<void>();
  auto* table_address = m.table.GetPtr<void>();
  auto* logits_address = m.logits.GetPtr<void>();
  Glm5NextPagedAttentionMeta second;
  second.q_seq_len = 1;
  for (auto& req : reqs_) second.dp_reqs.push_back(&req);
  second.kpool.kpool_state_indices_host = {0, 3};
  builder.PrepareSparseMlaDecode(second, shared);
  builder.PrepareKpoolDecode(second, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(second.kpool.kunlun_kpool_decode.params.GetPtr<void>(), params_address);
  EXPECT_EQ(second.kpool.kunlun_kpool_decode.table.GetPtr<void>(), table_address);
  EXPECT_EQ(second.kpool.kunlun_kpool_decode.logits.GetPtr<void>(), logits_address);
  Memcpy(params.data(), second.kpool.kunlun_kpool_decode.params.GetPtr<void>(), params.size() * sizeof(int64_t),
         MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(params[0], 0);
  EXPECT_EQ(params[1], 3);

  // Reuse slot 3 with a shorter request (10 tokens -> 1 page) and verify trailing block IDs are cleared.
  std::vector<ForwardRequest> short_reqs = {MakeReq(1, 2050, 11), MakeReq(1, 9, 13)};
  Glm5NextPagedAttentionMeta third;
  third.q_seq_len = 1;
  for (auto& req : short_reqs) third.dp_reqs.push_back(&req);
  third.kpool.kpool_state_indices_host = {0, 3};
  builder.PrepareSparseMlaDecode(third, shared);
  builder.PrepareKpoolDecode(third, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  Memcpy(table.data(), third.kpool.kunlun_kpool_decode.table.GetPtr<void>(), table.size() * sizeof(int32_t),
         MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(table[3 * 129], 10);
  EXPECT_EQ(table[3 * 129 + 4], 0);
  EXPECT_EQ(table[3 * 129 + 128], 0);
}

TEST_F(Glm5NextAttentionMetaBuilderTest, RankedVerifyKeepsCausalInputsIndependentAndAddressStable) {
  runtime_config_.max_seq_len = 8448;
  model_config_->dsa_config.index_n_heads = 16;
  auto shared = MakeGlm5NextSharedMeta(runtime_config_);
  auto config = MakeConfig();
  TestGlm5NextPagedBuilder builder(config);
  constexpr size_t q_len = 2;
  constexpr size_t batch = 4;
  // 2562 crosses 640 -> 641 pools at the second query, the capacity step that moved the
  // fallback scratch's logits region under a still-queued gather.
  const std::vector<int> prefixes{2562, 2050, 8192, 64};
  const std::vector<int32_t> slots{3, 0, 5, 1};
  reqs_.reserve(batch);
  for (size_t row = 0; row < batch; ++row) reqs_.push_back(MakeReq(q_len, prefixes[row], row));
  Glm5NextPagedAttentionMeta meta;
  meta.q_seq_len = q_len;
  for (size_t row = 0; row < batch; ++row) {
    meta.dp_reqs.push_back(&reqs_[row]);
    meta.kpool.kpool_write_req_host.push_back(slots[row]);
  }
  builder.PrepareKpoolDecode(meta, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  ASSERT_EQ(meta.kpool.kunlun_kpool_verify.size(), q_len);
  std::vector<void*> addresses;
  for (size_t t = 0; t < q_len; ++t) {
    const auto& step = meta.kpool.kunlun_kpool_verify[t];
    addresses.push_back(step.score_loc.GetPtr<void>());
    const auto* params = step.params_host.GetPtr<int64_t>();
    const auto* lengths = step.seq_lens_host.GetPtr<int32_t>();
    const auto* info = step.meta_host.GetPtr<int32_t>();
    for (size_t row = 0; row < batch; ++row) {
      const int len = prefixes[row] + t + 1;
      EXPECT_EQ(params[row], slots[row]);
      EXPECT_EQ(params[batch + row], len - 1);
      EXPECT_EQ(lengths[row], len);
      // kKpoolRatio is the pool compression the kpool writer uses (4 keys per pool row); keep it named here so a
      // change on the production side shows up as a diff instead of silently passing.
      constexpr int kKpoolRatio = 4;
      EXPECT_EQ(info[row], len / kKpoolRatio);
      EXPECT_EQ(info[batch + row], len % 4);
    }
    // Each query must own its plan: a shared or reused plan would alias the queued index buffer.
    if (t > 0) {
      EXPECT_NE(step.params.GetPtr<void>(), meta.kpool.kunlun_kpool_verify[t - 1].params.GetPtr<void>());
      EXPECT_NE(step.score_loc.GetPtr<void>(), addresses[t - 1]);
    }
  }
  // A later length update may change LoD and pool count, but never these addresses.
  for (auto& req : reqs_) req.forwarding_tokens->resize(req.forwarding_tokens->size() + 4);
  builder.PrepareKpoolDecode(meta, shared);
  StreamSynchronize(context_->device->GetH2DStream());
  for (size_t t = 0; t < q_len; ++t) {
    EXPECT_EQ(meta.kpool.kunlun_kpool_verify[t].score_loc.GetPtr<void>(), addresses[t]);
  }
}

// Every batch-size bucket gathers into one max-batch backing. Per-bucket
// allocations accumulated O(batch * max_pools) per bucket (about 16 GiB at
// bs=128, max_seq=32768), and adding a bucket could not move an address an
// already captured graph holds.
TEST_F(Glm5NextAttentionMetaBuilderTest, KpoolDecodeBucketsShareOneGatherBacking) {
  runtime_config_.max_seq_len = 2112;
  model_config_->mla = &model_config_->mla_config;
  model_config_->mla_config.kv_lora_rank = 512;
  model_config_->head_num = 16;
  model_config_->dsa_config.index_n_heads = 16;
  auto shared = MakeGlm5NextSharedMeta(runtime_config_);
  auto config = MakeConfig();
  TestGlm5NextPagedBuilder builder(config);

  void* backing = nullptr;
  Tensor first_view;
  std::vector<uint16_t> pattern;
  for (const int bucket : {1, 2, 3, 1}) {
    SCOPED_TRACE("bucket=" + std::to_string(bucket));
    std::vector<ForwardRequest> reqs;
    reqs.reserve(static_cast<size_t>(bucket));
    for (int row = 0; row < bucket; ++row) {
      reqs.push_back(MakeReq(1, 68 + 4 * row, 20 + row));
    }
    Glm5NextPagedAttentionMeta meta;
    meta.q_seq_len = 1;
    for (int row = 0; row < bucket; ++row) {
      meta.dp_reqs.push_back(&reqs[static_cast<size_t>(row)]);
      meta.kpool.kpool_state_indices_host.push_back(row);
    }
    builder.PrepareSparseMlaDecode(meta, shared);
    builder.PrepareKpoolDecode(meta, shared);
    StreamSynchronize(context_->device->GetH2DStream());

    const Tensor& gathered = meta.kpool.kunlun_kpool_decode.gathered;
    // The bucket keeps its own fixed shape; only the base address is shared.
    EXPECT_EQ(gathered.shape, (std::vector<size_t>{static_cast<size_t>(bucket), 528, 128}));
    ASSERT_NE(gathered.GetPtr<void>(false), nullptr);
    if (backing == nullptr) {
      backing = gathered.GetPtr<void>();
      first_view = gathered;
      // Write a recognizable pattern through the first view, then check that
      // building larger (and again smaller) buckets reuses this storage instead
      // of reallocating or clearing it.
      pattern.resize(4096);
      for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint16_t>(0x3f80 | (i % 8));
      Memcpy(first_view.GetPtr<void>(), pattern.data(), pattern.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
      StreamSynchronize(context_->device->GetH2DStream());
    } else {
      EXPECT_EQ(gathered.GetPtr<void>(), backing) << "a new bucket moved the captured gather address";
      std::vector<uint16_t> readback(pattern.size(), 0);
      Memcpy(readback.data(), first_view.GetPtr<void>(), readback.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
      EXPECT_EQ(readback, pattern) << "adding a bucket disturbed the shared gather backing";
    }
  }
}
#endif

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

#ifdef ENABLE_KUNLUN
// Real DsaKpoolTailCacheLayout aligns on tail_region_bytes, so Kunlun switches
// dsa_kpool_state_buffer to layer-major [slot_pool_capacity, tail_region_bytes, num_regions]
// so stride_req == tail_elems and pack/unpack copies become zero-copy.
TEST_F(Glm5NextAttentionMetaBuilderTest, SharedInit_LayerMajorTailLayoutOnRealDsaTailLayout) {
  constexpr int kLayerNum = 2;
  model_config_->weight_data_type = TYPE_BF16;
  const size_t tail_region_bytes =
      (static_cast<size_t>(model_config_->dsa->index_kpool) - 1 + GetDecodeTokenNumThreshold()) *
      model_config_->dsa->index_head_dim * GetTypeSize(model_config_->weight_data_type);
  const size_t per_layer = 2u * tail_region_bytes;
  class RealLikeTailLayout : public FakeBlockCacheLayout {
   public:
    explicit RealLikeTailLayout(size_t tail_bytes) : tail_bytes_(tail_bytes) {}
    size_t GetBlockCacheSize() override { return 4u * tail_bytes_; }
    KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
      const size_t base = static_cast<size_t>(layer_index) * 2u * tail_bytes_;
      const size_t off = (kv_cache_type == "k") ? base : base + tail_bytes_;
      return {off, off};
    }
   private:
    size_t tail_bytes_;
  };
  auto tail = std::make_shared<RealLikeTailLayout>(tail_region_bytes);
  auto layout = std::make_shared<FakeModelCacheLayout>(tail);
  runtime_config_.max_pp_batch_num = 2;  // slot_pool_capacity = 16

  Glm5NextSharedAttentionMeta glm5_shared;
  glm5_shared.Init(runtime_config_, kLayerNum, /*rank=*/0, layout);

  ASSERT_EQ(glm5_shared.kpool.dsa_kpool_state_buffer.shape,
            (std::vector<size_t>{16u, tail_region_bytes, 4u}));
  const int64_t* ptr = glm5_shared.kpool.layer_kpool_state_ptr_tensor.GetPtr<int64_t>();
  EXPECT_EQ(ptr[1], 0);
  EXPECT_EQ(ptr[2], static_cast<int64_t>(16u * tail_region_bytes));
  EXPECT_EQ(ptr[3], static_cast<int64_t>(16u * per_layer));
  EXPECT_EQ(ptr[4], static_cast<int64_t>(16u * (per_layer + tail_region_bytes)));
}

TEST_F(Glm5NextAttentionMetaBuilderTest, DraftInt8SidecarAllocatesNextnLayersOnly) {
  struct Int8KvGuard {
    explicit Int8KvGuard(bool enabled) : saved(Glm5Int8KvEnabled()) { Glm5Int8KvResolve(enabled); }
    ~Int8KvGuard() { Glm5Int8KvResolve(saved); }
    bool saved;
  } int8_kv_guard(true);

  const auto& env = Singleton<Environment>::GetInstance();
  CacheManagerConfig saved_cache_cfg;
  const bool had_cache_cfg = env->GetCacheManagerConfig(saved_cache_cfg).OK();
  CacheManagerConfig tmp_cache_cfg = had_cache_cfg ? saved_cache_cfg : CacheManagerConfig{};
  tmp_cache_cfg.kunlun_dummy_block_num = 1;
  env->SetCacheManagerConfig(tmp_cache_cfg);
  struct CacheCfgGuard {
    const Environment* env;
    CacheManagerConfig saved;
    bool restore;
    ~CacheCfgGuard() {
      if (restore) {
        const_cast<Environment*>(env)->SetCacheManagerConfig(saved);
      }
    }
  } cache_guard{env.get(), saved_cache_cfg, had_cache_cfg};

  model_config_->type = "glm5_next";
  model_config_->num_layer = 2;
  model_config_->num_nextn_predict_layers = 1;
  model_config_->mla = &model_config_->mla_config;
  model_config_->mla_config.kv_lora_rank = 512;
  model_config_->mla_config.qk_rope_head_dim = 0;
  runtime_config_.mtp_step_num = 1;
  runtime_config_.attn_backend_config.block_token_num = 64;

  // 3 local layers: layers 0,1 = backbone (both DSA), layer 2 = NextN (DSA).
  kv_cache_layer_offsets_["attention"] = {{1, 1}, {2, 2}, {3, 3}};
  runtime_config_.parallel_basic_config.attn_tensor_parallel_size = 1;
  runtime_config_.max_chunked_kv_tokens = 64;
  KimiK3CompressorSlotResource slots;
  slots.Init(runtime_config_);
  slots.Alloc(7);
  reqs_ = {MakeReq(5, 0, 7)};
  auto run_build = [&](bool is_draft) {
    auto shared = MakeGlm5NextSharedMeta(runtime_config_);
    shared.is_speculative_draft = is_draft;
    shared.layer_num_on_node = 3;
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
    shared.layer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1 + 3 * 2});
    auto* tbl = shared.layer_kv_cache_ptr.GetPtr<int64_t>();
    tbl[0] = 4;  // dummy + 3 blocks
    shared.layer_kv_cache_ptr_initialized = true;
    auto config = MakeConfig();
    if (is_draft) {
      config.run_mode = RunMode::kNextN;
    }
    Glm5NextFlashAttentionMetaBuilder builder(config);
    Glm5NextFlashAttentionMeta meta;
    meta.use_cache = false;
    meta.dp_reqs.clear();
    meta.total_dp_input_ids_len = 0;
    meta.block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 8});
    builder.Build(meta, shared, /*dp_total_prefix_len=*/0);
    StreamSynchronize(context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    return std::pair<size_t, std::vector<int64_t>>{
        shared.int8_attention_pool.GetTotalBytes(),
        std::vector<int64_t>(tbl + 1, tbl + 1 + 6)};
  };

  const size_t per_layer_bytes = 4u * 64u * Glm5Int8MixedTokenBytes(512);
  auto [main_bytes, main_ptrs] = run_build(false);
  auto [draft_bytes, draft_ptrs] = run_build(true);
  EXPECT_EQ(main_bytes, 3u * per_layer_bytes);
  EXPECT_EQ(draft_bytes, 1u * per_layer_bytes);
  EXPECT_NE(main_ptrs[0], 0);
  EXPECT_NE(main_ptrs[2], 0);
  EXPECT_NE(main_ptrs[4], 0);
  EXPECT_EQ(draft_ptrs[0], 0);
  EXPECT_EQ(draft_ptrs[2], 0);
  EXPECT_NE(draft_ptrs[4], 0);

  // Edge case: layers == nextn_layers (no backbone layers -> layer_begin == 0, draft still allocates all layers).
  model_config_->num_layer = 1;
  model_config_->num_nextn_predict_layers = 1;
  kv_cache_layer_offsets_["attention"] = {{1, 1}};
  auto run_nextn_only = [&](bool is_draft) {
    auto shared = MakeGlm5NextSharedMeta(runtime_config_);
    shared.is_speculative_draft = is_draft;
    shared.layer_num_on_node = 1;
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
    shared.layer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1 + 1 * 2});
    auto* tbl = shared.layer_kv_cache_ptr.GetPtr<int64_t>();
    tbl[0] = 4;
    shared.layer_kv_cache_ptr_initialized = true;
    auto config = MakeConfig();
    if (is_draft) config.run_mode = RunMode::kNextN;
    Glm5NextFlashAttentionMetaBuilder builder(config);
    Glm5NextFlashAttentionMeta meta;
    meta.use_cache = false;
    meta.dp_reqs.clear();
    meta.total_dp_input_ids_len = 0;
    meta.block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 8});
    builder.Build(meta, shared, /*dp_total_prefix_len=*/0);
    StreamSynchronize(context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    return shared.int8_attention_pool.GetTotalBytes();
  };
  EXPECT_EQ(run_nextn_only(false), 1u * per_layer_bytes);
  EXPECT_EQ(run_nextn_only(true), 1u * per_layer_bytes);
}
#endif

}  // namespace ksana_llm
