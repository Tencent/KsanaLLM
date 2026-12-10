/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/base/attention_meta/paged_attention_meta_builder.h"

#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/base/attention_meta/dsa_attention_meta_builder.h"
#ifdef ENABLE_CUDA
#  include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#  include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#  include "device/device_context.h"
#  include "models/deepseek_v3/attention_meta/deepseek_v3_attention_meta_creator.h"
#  include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"
#  include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"
#  include "utils/singleton.h"
#endif
#include "tests/test.h"

namespace ksana_llm {

TEST(StaticBlockTableCapacityFormulaTest, CoversSpeculativeLookaheadAndAvoidsQuadraticBatchScaling) {
  BaseModelConfig model{};

  RuntimeConfig runtime{};
  runtime.max_batch_size = 256;
  runtime.max_step_token_num = 4096;
  runtime.max_seq_len = 32768;
  runtime.attn_backend_config.block_token_num = 64;
  runtime.mtp_step_num = 3;
  runtime.spec_extra_kv_tokens = 3;

  // Prefill two-stage rounding: (32768 + 64) / 64 + ceil(3 / 64) = 513 + 1 = 514 columns.
  const size_t cols = attention_meta_builder_detail::ComputeMaxBlocksPerSeq(model, runtime);
  EXPECT_EQ(cols, 514u);
  // Linear in B (256 * 514), never B^2 * cols (256 * 256 * 514).
  EXPECT_EQ(attention_meta_builder_detail::GetStandardBlockTableCapacity(model, runtime), 256u * 514u);

  // MTP=3 => threshold=4: on CUDA (kMaxQueriesPerRow=2), q=3 needs 3 expanded rows while q=4 needs 2,
  // so worst-case expanded rows per request is max(1, 1, 3, 2) = 3 (or 4 when kMaxQueriesPerRow=1).
  constexpr size_t kExpectedMaxExp = DSAAttentionMeta::kMaxQueriesPerBlockTableRow == 2 ? 3u : 4u;
  EXPECT_EQ(attention_meta_builder_detail::GetDSAExpandedBlockTableCapacity(cols, runtime, 4096, 4),
            256u * kExpectedMaxExp * 514u);
  EXPECT_EQ(attention_meta_builder_detail::GetDSAExpandedBlockTableCapacity(0, runtime, 4096, 4), 0u);

  // PTP / DSpark decode lookahead even when spec_extra_kv_tokens=0.
  RuntimeConfig ptp_runtime{};
  ptp_runtime.max_batch_size = 8;
  ptp_runtime.max_seq_len = 32;
  ptp_runtime.attn_backend_config.block_token_num = 16;
  BaseModelConfig ptp_model{};
  ptp_model.ptp_step_num = 5;
  EXPECT_EQ(attention_meta_builder_detail::ComputeMaxBlocksPerSeq(ptp_model, ptp_runtime), 4u);

  DsparkConfig dspark_config{};
  dspark_config.dspark_block_size = 8;
  BaseModelConfig dspark_model{};
  dspark_model.dspark = &dspark_config;
  EXPECT_EQ(attention_meta_builder_detail::ComputeMaxBlocksPerSeq(dspark_model, ptp_runtime), 4u);
}

#ifdef ENABLE_CUDA
// Use the real typed metas/builders without model files or the process-global config parser.
class BlockMetadataCreatorForTest : public DeepSeekV3AttentionMetaCreator {
 public:
  using AttentionMetaCreator::InitStandardSharedAttentionMeta;
  using DeepSeekV3AttentionMetaCreator::DeepSeekV3AttentionMetaCreator;
};

class BlockMetadataReservationTest : public testing::Test {
 protected:
  void SetUp() override {
    // CPU-only unit-test runners may expose no CUDA device; DeviceContext cannot be constructed there.
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 1) {
      GTEST_SKIP() << "BlockMetadataReservationTest needs a visible CUDA device";
    }
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    runtime_.max_batch_size = 3;
    runtime_.max_step_token_num = 128;
    runtime_.max_seq_len = 64;
    runtime_.attn_backend_config.block_token_num = 16;
    runtime_.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    runtime_.eagle3_step_num = 2;
    runtime_.spec_extra_kv_tokens = 2;
    model_.num_layer = 2;
    model_.dsa = &dsa_config_;
    sampling_.max_new_tokens = 1;
    EventCreateWithFlags(&cache_event_, EVENT_DISABLE_TIMING);
    EventCreateWithFlags(&rotary_event_, EVENT_DISABLE_TIMING);
    InitCreator();
  }

  void TearDown() override {
    if (context_ == nullptr || context_->device == nullptr) {
      return;  // SetUp skipped on a runner without a visible CUDA device.
    }
    StreamSynchronize(context_->device->GetH2DStream());
    EventDestroy(cache_event_);
    EventDestroy(rotary_event_);
  }

  void InitCreator(size_t threshold = 3, size_t dense_budget = 3) {
    const AttentionMetaCreator::Config config{model_, runtime_, 2, dense_budget, 128,      threshold,
                                              true,   0,        0, nullptr,      context_, false};
    creator_ = std::make_unique<BlockMetadataCreatorForTest>(config);
    shared_ = DeepSeekV3SharedAttentionMeta{};
    creator_->InitStandardSharedAttentionMeta(shared_);
    shared_.layer_kv_cache_ptr_initialized = true;
    const size_t max_blocks_per_seq = attention_meta_builder_detail::ComputeMaxBlocksPerSeq(model_, runtime_);
    shared_.dsa.Init(runtime_, 2, max_blocks_per_seq, 128, threshold);
  }

  ForwardRequest Request(std::vector<int32_t> ids, size_t cached, size_t queries, bool flash = false,
                         uint32_t dp_group = 0) {
    ForwardRequest req;
    req.forwarding_tokens = std::make_shared<std::vector<int>>(cached + queries, 0);
    req.kv_cached_token_num = cached;
    req.prefix_cache_len = cached;
    req.sampling_config = &sampling_;
    req.attn_dp_group_id = dp_group;
    req.kv_from_remote = !flash;  // kPage independently of the process-global decode threshold.
    req.force_flash_attention = flash;
    req.atb_kv_cache_base_blk_ids = std::move(ids);
    for (const int32_t id : req.atb_kv_cache_base_blk_ids) {
      req.eagle3_draft_kv_page_ids.push_back(id * 2);
    }
    return req;
  }

  void Upload(AttentionMetaCreator::MetaArrays& metas, bool graph_capturing = false) {
    shared_.block_table.shape = {0};
    if (runtime_.eagle3_step_num > 0) {
      shared_.eagle3_draft_block_table.shape = {0};
    }
    shared_.dsa.expanded_block_table.shape = {0};

    auto config = AttentionBuilderConfig{model_,       runtime_,      true,           false, 0,       2,
                                         64,           cache_types_,  layer_offsets_, 0,     0,       context_,
                                         cache_event_, rotary_event_, RunMode::kMain, false, nullptr, graph_capturing};
    auto upload = [&](StandardAttentionMeta& meta) {
      attention_meta_builder_detail::PrepareKVCacheBlockTable(meta, shared_, config, 2, 2);
      if (auto* dsa = meta.GetDSA()) PrepareDSAExpandedBlockTable(*dsa, shared_.dsa, meta, config);
    };
    if (!metas.flash_meta->dp_reqs.empty() && metas.flash_meta->use_cache) upload(*metas.flash_meta);
    for (auto& page : metas.page_metas) upload(*page);
    StreamSynchronize(context_->device->GetH2DStream());
  }

  template <typename T>
  std::vector<T> Read(const Tensor& tensor) {
    std::vector<T> result(tensor.GetElementNumber());
    Memcpy(result.data(), tensor.GetPtr<void>(), result.size() * sizeof(T), MEMCPY_DEVICE_TO_HOST);
    return result;
  }

  // Wrap backing inside leading and trailing canary sentinels to verify exact in-bounds writes.
  Tensor Guard(Tensor& backing, size_t& capacity, size_t advertised) {
    Tensor guard(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {advertised + 2});
    std::vector<int32_t> values(advertised + 2, 0x5a5a5a5a);
    Memcpy(guard.GetPtr<void>(), values.data(), values.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
    backing = guard.GetView({advertised}, 1);
    capacity = advertised;
    return guard;
  }

  BaseModelConfig model_;
  DsaConfig dsa_config_;
  RuntimeConfig runtime_{};
  SamplingConfig sampling_{};
  std::shared_ptr<Context> context_;
  DeepSeekV3SharedAttentionMeta shared_;
  std::unique_ptr<BlockMetadataCreatorForTest> creator_;
  std::vector<std::string> cache_types_;
  std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> layer_offsets_;
  Event cache_event_, rotary_event_;
};

TEST_F(BlockMetadataReservationTest, Dsv4SkipsLegacyKvPointerAllocationAndUpload) {
  Dsv4AttnConfig dsv4_config{};
  model_.dsv4_attn = &dsv4_config;
  runtime_.eagle3_step_num = 0;
  InitCreator();
  ASSERT_TRUE(shared_.kv_list.shape.empty());
  ASSERT_TRUE(shared_.kv_cache_offset.shape.empty());
  ASSERT_EQ(shared_.kv_list.GetPtr<void>(false), nullptr);
  ASSERT_EQ(shared_.kv_cache_offset.GetPtr<void>(false), nullptr);
  // Match ModelInput's per-batch cursor reset without allocating legacy storage.
  shared_.kv_list.shape = {0};
  shared_.kv_cache_offset.shape = {0};

  auto request = Request({1}, 0, 1, true);
  StandardAttentionMeta meta;
  meta.dp_reqs = {&request};
  auto config =
      AttentionBuilderConfig{model_, runtime_, true,         false,        0, 2, 64, cache_types_, layer_offsets_, 0,
                             0,      context_, cache_event_, rotary_event_};
  EXPECT_NO_THROW(attention_meta_builder_detail::PrepareKVCacheBlocks(meta, shared_, config));
  EXPECT_EQ(shared_.kv_list.shape, std::vector<size_t>{0});
  EXPECT_EQ(shared_.kv_cache_offset.shape, std::vector<size_t>{0});
  EXPECT_TRUE(meta.kv_list.shape.empty());
  EXPECT_TRUE(meta.kv_cache_offset.shape.empty());
  EXPECT_EQ(meta.kv_list.GetPtr<void>(false), nullptr);
  EXPECT_EQ(meta.kv_cache_offset.GetPtr<void>(false), nullptr);
}

TEST_F(BlockMetadataReservationTest, Dsv41KeepsCachePointersWithoutAllocatingStandardBlockTables) {
  Dsv4AttnConfig v4;
  Dsv41AttnConfig v41;
  model_.dsv4_attn = &v4;
  model_.dsv41_attn = &v41;
  runtime_.eagle3_step_num = 0;
  InitCreator();
  ASSERT_EQ(shared_.block_table_capacity, 0u);
  ASSERT_EQ(shared_.block_table.GetPtr<void>(false), nullptr);
  const std::vector<int64_t> cache_pointers{7, 100, 100, 200, 200};
  std::copy(cache_pointers.begin(), cache_pointers.end(), shared_.layer_kv_cache_ptr.GetPtr<int64_t>());

  auto request = Request({1, 2}, 16, 2);
  FlashAttentionMeta flash;
  PagedAttentionMeta page;
  flash.dp_reqs = page.dp_reqs = {&request};
  auto config =
      AttentionBuilderConfig{model_, runtime_, true,         false,        0, 2, 64, cache_types_, layer_offsets_, 0,
                             0,      context_, cache_event_, rotary_event_};
  DeepSeekV41FlashAttentionMetaBuilder flash_builder(config);
  DeepSeekV41PagedAttentionMetaBuilder paged_builder(config);
  flash_builder.OnPrepareKVCacheBlockTable(flash, shared_);
  paged_builder.OnPrepareKVCacheBlockTable(page, shared_);
  EXPECT_TRUE(shared_.layer_kv_cache_ptr_initialized);
  EXPECT_EQ(Read<int64_t>(shared_.layer_kv_cache_ptr), cache_pointers);
  EXPECT_EQ(shared_.block_table_capacity, 0u);
  EXPECT_EQ(shared_.block_table.GetPtr<void>(false), nullptr);
  EXPECT_EQ(flash.block_table.GetPtr<void>(false), nullptr);
  EXPECT_EQ(page.block_table.GetPtr<void>(false), nullptr);
  EXPECT_TRUE(flash.block_table_host.empty());
  EXPECT_TRUE(page.block_table_host.empty());
}

TEST_F(BlockMetadataReservationTest, Dsv41CreatorReusesRoutedViewsAcrossMainAndDSparkBatches) {
  Dsv4AttnConfig v4;
  v4.sliding_window = 128;
  v4.compress_ratios = {0, 0};
  Dsv41AttnConfig v41;
  DsparkConfig draft;
  draft.dspark_block_size = 4;
  model_.dsv4_attn = &v4;
  model_.dsv41_attn = &v41;
  model_.dspark = &draft;
  model_.mla = nullptr;
  model_.head_num = 16;
  model_.size_per_head = 512;
  runtime_.eagle3_step_num = 0;
  runtime_.enable_speculative_decoding = true;
  runtime_.mtp_step_num = 2;
  runtime_.max_batch_size = 8;
  runtime_.max_chunked_kv_tokens = 64;
  runtime_.attn_backend_config.kv_cache_dtype = TYPE_FP8_DS_MLA;
  auto& env = *Singleton<Environment>::GetInstance();
  struct EnvironmentGuard {
    Environment& env;
    std::shared_ptr<BaseModelConfig> model;
    RuntimeConfig runtime;
    ~EnvironmentGuard() {
      env.SetBaseModelConfig(model);
      env.SetRuntimeConfig(runtime);
    }
  } guard{env, env.GetBaseModelConfig(), {}};
  env.GetRuntimeConfig(guard.runtime);
  env.SetBaseModelConfig(std::shared_ptr<BaseModelConfig>(&model_, [](BaseModelConfig*) {}));
  env.SetRuntimeConfig(runtime_);
  PipelineConfig pipeline;
  pipeline.lower_layer_idx = 0;
  pipeline.upper_layer_idx = 1;
  auto layout = std::make_shared<BaseModelCacheLayout>();
  layout->RegisterBlockCacheLayout("SWA-cache",
                                   std::make_shared<DeepSeekV41SwaCacheLayout>(model_, pipeline, runtime_));
  layout->RegisterBlockCacheLayout("C2-state",
                                   std::make_shared<DeepSeekV41CompressorStateLayout>(model_, pipeline, runtime_));
  DeepSeekV41AttentionMetaCreator creator({model_, runtime_, 2, 128, 128, 3, true, 0, 0, layout, context_});
  auto owner = creator.CreateSharedAttentionMeta();
  auto& shared = static_cast<DeepSeekV41SharedAttentionMeta&>(*owner);
  shared.layer_kv_cache_ptr_initialized = true;
  void* cache_table = shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>();
  ASSERT_NE(cache_table, nullptr);
  // The decode limit is cached for the process; respect a limit established by an earlier test.
  const size_t decode_width = std::min<size_t>(2, GetDecodeTokenNumThreshold());
  std::vector<ForwardRequest> requests{Request({1}, 0, 3, true), Request({2}, 0, 1, true, 1),
                                       Request({3}, 4, decode_width), Request({4}, 4, 1)};
  for (auto& request : requests) {
    request.swa_kv_cache_blocks = {request.atb_kv_cache_base_blk_ids.front()};
    request.swa_kv_cache_block_idx_offsets = {0};
  }
  std::vector<int32_t> expected_slots{16, 17, 18, 52};
  if (decode_width == 2) expected_slots.push_back(53);
  expected_slots.push_back(68);
  void* first_positions = nullptr;
  for (RunMode mode : {RunMode::kMain, RunMode::kDSpark, RunMode::kMain}) {
    shared.input_length.shape = {0};
    shared.rotary_embedding_pos.shape = {0};
    shared.rotary_embedding_mask.shape = {0};
    shared.dp_dst_flexible_kv_cache_tensor.shape = {0};
    shared.SetRunMode(mode);
    auto metas = creator.BuildAttentionMetas(requests, 0, shared);
    auto& flash = *metas.flash_meta;
    EXPECT_EQ(shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>(), cache_table);
    EXPECT_EQ(shared.mqa_v41.batch.token_num, 4 + decode_width);
    ASSERT_EQ(metas.page_metas.size(), decode_width == 2 ? 2u : 1u);
    auto config = AttentionBuilderConfig{model_, runtime_, true,         false,          0,
                                         2,      64,       cache_types_, layer_offsets_, 0,
                                         0,      context_, cache_event_, rotary_event_,  mode};
    DeepSeekV41FlashAttentionMetaBuilder flash_builder(config);
    DeepSeekV41PagedAttentionMetaBuilder paged_builder(config);
    flash_builder.Build(flash, shared, 0);
    EXPECT_EQ(shared.shared_indexer.decode.prepared, mode == RunMode::kMain);
    for (auto& page : metas.page_metas) paged_builder.Build(*page, shared);
    StreamSynchronize(context_->device->GetH2DStream());
    EXPECT_TRUE(shared.mqa_v41.batch.prepared);
    EXPECT_TRUE(shared.mqa_v41.prefill.prepared);
    EXPECT_EQ(shared.mqa_v41.prefill.type, Dsv41MqaBatchMeta::Type::kPrefill);
    EXPECT_EQ(shared.mqa_v41.prefill.c1_num_splits.GetElementNumber(), 2u);
    const auto& decode_mqa = shared.mqa_v41.decode;
    EXPECT_TRUE(decode_mqa.prepared);
    EXPECT_EQ(decode_mqa.type, Dsv41MqaBatchMeta::Type::kDecode);
    EXPECT_EQ(decode_mqa.token_num, decode_width + 1);
    EXPECT_EQ(decode_mqa.requests.size(), 2u);
    EXPECT_EQ(decode_mqa.c1_num_splits.GetElementNumber(), decode_mqa.token_num + 1);
    // Builds without the SM90 FlashMLA scheduler have zero-sized scheduler storage.
    if (llm_kernels::nvidia::GetDecodingSchedMetaSize() > 0) {
      EXPECT_NE(decode_mqa.c1_tile_scheduler_metadata.GetPtr<void>(),
                shared.mqa_v41.prefill.c1_tile_scheduler_metadata.GetPtr<void>());
    } else {
      EXPECT_EQ(decode_mqa.c1_tile_scheduler_metadata.GetPtr<void>(), nullptr);
      EXPECT_EQ(shared.mqa_v41.prefill.c1_tile_scheduler_metadata.GetPtr<void>(), nullptr);
    }
    const auto& raw_out_loc = shared.mqa_v41.batch.raw_out_loc_host;
    EXPECT_EQ(std::vector<int32_t>(raw_out_loc.GetPtr<int32_t>(),
                                   raw_out_loc.GetPtr<int32_t>() + raw_out_loc.GetElementNumber()),
              expected_slots);
    if (mode == RunMode::kDSpark) {
      EXPECT_FALSE(shared.shared_compressor_v41.batch.prepared);
      EXPECT_TRUE(shared.shared_indexer.prefill.requests.empty());
      EXPECT_TRUE(shared.shared_indexer.decode.requests.empty());
      continue;
    }
    EXPECT_TRUE(shared.shared_compressor_v41.batch.prepared);
    EXPECT_TRUE(shared.shared_indexer.prefill.prepared);
    EXPECT_EQ(shared.shared_indexer.prefill.requests, flash.dp_reqs);
    EXPECT_EQ(shared.shared_indexer.prefill.token_num, 3u);
    if (first_positions == nullptr) first_positions = shared.shared_indexer.prefill.positions_tensor.GetPtr<void>();
    EXPECT_EQ(shared.shared_indexer.prefill.positions_tensor.GetPtr<void>(), first_positions);
    const auto& indexer = shared.shared_indexer.decode;
    EXPECT_TRUE(indexer.prepared);
    EXPECT_EQ(indexer.requests, (std::vector<ForwardRequest*>{&requests[2], &requests[3]}));
    EXPECT_EQ(indexer.token_num, decode_width + 1);
    EXPECT_EQ(indexer.block_table_tensor.shape[0], indexer.token_num);
    EXPECT_EQ(indexer.layer_kv_cache_ptr_tensor.GetPtr<void>(), cache_table);
  }
}

TEST_F(BlockMetadataReservationTest, Dsv41PartitionsMatchStandardDpAndAddCardCpRouting) {
  Dsv4AttnConfig v4;
  v4.sliding_window = 128;
  Dsv41AttnConfig v41;
  model_.dsv4_attn = &v4;
  model_.dsv41_attn = &v41;
  model_.head_num = 16;
  model_.size_per_head = 512;
  runtime_.max_batch_size = 8;
  runtime_.max_chunked_kv_tokens = 64;
  runtime_.attn_backend_config.kv_cache_dtype = TYPE_FP8_DS_MLA;
  std::vector<ForwardRequest> requests{Request({1}, 0, 3, true), Request({2}, 4, 2), Request({3}, 0, 5, true, 1),
                                       Request({4}, 4, 1, false, 1)};
  for (auto& request : requests) {
    request.swa_kv_cache_blocks = {request.atb_kv_cache_base_blk_ids.front()};
    request.swa_kv_cache_block_idx_offsets = {0};
  }
  for (bool global_prefill : {false, true}) {
    SCOPED_TRACE(global_prefill);
    runtime_.parallel_basic_config.attn_cp_size = global_prefill ? 2 : 1;
    runtime_.parallel_basic_config.decode_grouping = 1;
    InitCreator();
    PipelineConfig pipeline;
    pipeline.lower_layer_idx = 0;
    pipeline.upper_layer_idx = 1;
    BaseModelCacheLayout layout;
    layout.RegisterBlockCacheLayout("SWA-cache",
                                    std::make_shared<DeepSeekV41SwaCacheLayout>(model_, pipeline, runtime_));
    MqaV41SharedAttentionMeta mqa;
    mqa.Init(runtime_, model_, 2, 0, layout);
    Dsv4IndexerMeta indexer;
    indexer.Init(runtime_, model_, 2, 128, 0);
    for (uint32_t group : {0u, 1u, 2u}) {
      SCOPED_TRACE(group);
      auto routed = creator_->AttentionMetaCreator::BuildAttentionMetas(requests, group, shared_);
      std::vector<ForwardRequest*> expected_decode;
      for (const auto& page : routed.page_metas) {
        expected_decode.insert(expected_decode.end(), page->dp_reqs.begin(), page->dp_reqs.end());
      }
      mqa.Partition(requests, group, false);
      indexer.Partition(requests, group);
      const auto& batch = mqa.batch;
      const auto& prefill = indexer.prefill;
      const auto& decode = indexer.decode;
      EXPECT_EQ(mqa.prefill.requests, (std::vector<const ForwardRequest*>(routed.flash_meta->dp_reqs.begin(),
                                                                          routed.flash_meta->dp_reqs.end())));
      EXPECT_EQ(mqa.decode.requests,
                (std::vector<const ForwardRequest*>(expected_decode.begin(), expected_decode.end())));
      EXPECT_EQ(prefill.requests, routed.flash_meta->dp_reqs);
      EXPECT_EQ(decode.requests, expected_decode);
      EXPECT_EQ(mqa.decode.token_offset, mqa.prefill.token_num);
      EXPECT_EQ(batch.token_num, mqa.prefill.token_num + mqa.decode.token_num);
      EXPECT_EQ(mqa.prefill.token_num, prefill.token_num);
      EXPECT_EQ(mqa.decode.token_num, decode.token_num);
      std::vector<const ForwardRequest*> expected_batch(routed.flash_meta->dp_reqs.begin(),
                                                        routed.flash_meta->dp_reqs.end());
      expected_batch.insert(expected_batch.end(), expected_decode.begin(), expected_decode.end());
      EXPECT_EQ(batch.requests, expected_batch);
    }
  }
}

TEST_F(BlockMetadataReservationTest, StaticLinearCapacityFitsBoundaryLookaheadAndPreservesSentinels) {
  // max_seq_len=64, block_token_num=16, spec_extra_kv_tokens=2 => ComputeMaxBlocksPerSeq = (64+16)/16 + 1 = 6 cols.
  // B=3 => static block_table_capacity = 18 (not B^2 * 6 = 54), expanded_block_table_capacity = 3 * 3 * 6 = 54.
  EXPECT_EQ(shared_.block_table_capacity, 18u);
  EXPECT_EQ(shared_.eagle3_draft_block_table_capacity, 18u);
  EXPECT_EQ(shared_.dsa.expanded_block_table_capacity, 54u);

  std::vector<ForwardRequest> reqs{Request({10, 11, 12, 13, 14, 15}, 61, 3), Request({40, 41}, 4, 3)};
  auto metas = creator_->BuildAttentionMetas(reqs, 0, shared_);
  Tensor table_guard = Guard(shared_.block_table, shared_.block_table_capacity, 12);
  Tensor draft_guard = Guard(shared_.eagle3_draft_block_table, shared_.eagle3_draft_block_table_capacity, 12);
  Tensor expanded_guard = Guard(shared_.dsa.expanded_block_table, shared_.dsa.expanded_block_table_capacity, 36);
  Upload(metas);

  ASSERT_EQ(metas.page_metas.size(), 1u);
  const auto& page = *metas.page_metas.front();
  const std::vector<int32_t> table{10, 11, 12, 13, 14, 15, 40, 41, -1, -1, -1, -1};
  const std::vector<int32_t> draft{20, 22, 24, 26, 28, 30, 80, 82, -1, -1, -1, -1};
  EXPECT_EQ(Read<int32_t>(page.block_table), table);
  EXPECT_EQ(Read<int32_t>(page.eagle3_draft_block_table), draft);
  std::vector<int32_t> expanded;
  for (size_t row = 0; row < 2; ++row) {
    for (size_t query = 0; query < 3; ++query) {
      expanded.insert(expanded.end(), table.begin() + row * 6, table.begin() + (row + 1) * 6);
    }
  }
  EXPECT_EQ(Read<int32_t>(page.GetDSA()->expanded_block_table), expanded);
  EXPECT_EQ(Read<int32_t>(table_guard).front(), 0x5a5a5a5a);
  EXPECT_EQ(Read<int32_t>(table_guard).back(), 0x5a5a5a5a);
  EXPECT_EQ(Read<int32_t>(draft_guard).front(), 0x5a5a5a5a);
  EXPECT_EQ(Read<int32_t>(draft_guard).back(), 0x5a5a5a5a);
  EXPECT_EQ(Read<int32_t>(expanded_guard).front(), 0x5a5a5a5a);
  EXPECT_EQ(Read<int32_t>(expanded_guard).back(), 0x5a5a5a5a);
}

TEST_F(BlockMetadataReservationTest, ExpandedRowsFollowBackendQueryGrouping) {
  runtime_.eagle3_step_num = 3;
  runtime_.spec_extra_kv_tokens = 3;
  InitCreator(4);
  std::vector<ForwardRequest> reqs{Request({10, 11, 12, 13, 14, 15}, 60, 4), Request({40, 41}, 4, 4)};
  auto metas = creator_->BuildAttentionMetas(reqs, 0, shared_);
  Upload(metas);
  ASSERT_EQ(metas.page_metas.size(), 1u);
  const auto& page = *metas.page_metas.front();
  const std::vector<int32_t> rows{10, 11, 12, 13, 14, 15, 40, 41, -1, -1, -1, -1};
  constexpr size_t kMaxQueriesPerRow = DSAAttentionMeta::kMaxQueriesPerBlockTableRow;
  constexpr size_t repeats = 4 % kMaxQueriesPerRow == 0 ? 4 / kMaxQueriesPerRow : 4;
  std::vector<int32_t> expanded;
  for (size_t row = 0; row < 2; ++row) {
    for (size_t query = 0; query < repeats; ++query) {
      expanded.insert(expanded.end(), rows.begin() + row * 6, rows.begin() + (row + 1) * 6);
    }
  }
  EXPECT_EQ(Read<int32_t>(page.GetDSA()->expanded_block_table), expanded);
}

TEST_F(BlockMetadataReservationTest, MixedBucketsCoexistAndCapacitySurvivesSmallerSteps) {
  // Four requests fit the global batch budget; three belong to DP0.
  runtime_.max_batch_size = 4;
  runtime_.parallel_basic_config.attn_data_parallel_size = 2;
  runtime_.parallel_basic_config.tensor_parallel_size = 2;
  InitCreator();
  void* const initial_ptr = shared_.block_table.GetPtr<void>();
  EXPECT_EQ(shared_.block_table_capacity, 24u);  // 4 * 6, not 4 * (4 * 6) = 96.

  std::vector<ForwardRequest> reqs{Request({10, 11, 12, 13, 14, 15}, 0, 35, true), Request({20, 21, 22, 23}, 32, 3),
                                   Request({40, 41}, 16, 1), Request({50, 51, 52, 53, 54, 55}, 32, 3, false, 1)};
  auto metas = creator_->BuildAttentionMetas(reqs, 0, shared_);
  Upload(metas);
  ASSERT_EQ(metas.page_metas.size(), 2u);
  EXPECT_EQ(Read<int32_t>(metas.flash_meta->block_table), (std::vector<int32_t>{10, 11, 12, 13, 14, 15}));
  EXPECT_EQ(Read<int32_t>(metas.page_metas[0]->block_table), (std::vector<int32_t>{20, 21, 22, 23}));
  EXPECT_EQ(Read<int32_t>(metas.page_metas[1]->block_table), (std::vector<int32_t>{40, 41}));
  // DP0 wrote 6 + 4 + 2 = 12 elements; foreign DP1's six blocks were not uploaded here.
  EXPECT_EQ(shared_.block_table.shape[0], 12u);
  EXPECT_EQ(shared_.block_table.GetPtr<void>(), initial_ptr);

  reqs = {Request({5, 6}, 16, 1)};
  auto next = creator_->BuildAttentionMetas(reqs, 0, shared_);
  Upload(next);
  EXPECT_EQ(shared_.block_table.GetPtr<void>(), initial_ptr);
  EXPECT_EQ(shared_.block_table_capacity, 24u);
  EXPECT_EQ(Read<int32_t>(next.page_metas.front()->block_table), (std::vector<int32_t>{5, 6}));
}

TEST_F(BlockMetadataReservationTest, StartupPaddingDoesNotMultiplyTheDenseBatchBudgetAgain) {
  // B=3, cols=6 => 18 int32 elements regardless of whether kv_list's dense_budget is large (18) or clipped (1).
  InitCreator(3, /*dense_budget=*/18);
  EXPECT_EQ(shared_.block_table.GetTotalBytes(), 18u * sizeof(int32_t));
  EXPECT_EQ(shared_.eagle3_draft_block_table.GetTotalBytes(), 18u * sizeof(int32_t));

  InitCreator(3, /*dense_budget=*/1);
  EXPECT_EQ(shared_.block_table.GetTotalBytes(), 18u * sizeof(int32_t));
}

TEST_F(BlockMetadataReservationTest, EagerOverflowLogsWarningGrowsBufferAndPreservesEarlierViews) {
  // Multi-bucket step: page_metas[0] writes 4 elements (q=3), then page_metas[1] writes 5 elements (q=1),
  // overflowing the advertised 6-element buffer at offset=4 without corrupting either canary or bucket 0's view.
  std::vector<ForwardRequest> reqs{Request({20, 21, 22, 23}, 32, 3), Request({40, 41, 42, 43, 44}, 16, 1)};
  auto metas = creator_->BuildAttentionMetas(reqs, 0, shared_);

  Tensor table_guard = Guard(shared_.block_table, shared_.block_table_capacity, 6);
  Tensor draft_guard = Guard(shared_.eagle3_draft_block_table, shared_.eagle3_draft_block_table_capacity, 6);
  Tensor expanded_guard = Guard(shared_.dsa.expanded_block_table, shared_.dsa.expanded_block_table_capacity, 12);
  ASSERT_NO_THROW(Upload(metas));
  ASSERT_EQ(metas.page_metas.size(), 2u);
  EXPECT_EQ(Read<int32_t>(metas.page_metas[0]->block_table), (std::vector<int32_t>{20, 21, 22, 23}));
  EXPECT_EQ(Read<int32_t>(metas.page_metas[1]->block_table), (std::vector<int32_t>{40, 41, 42, 43, 44}));
  EXPECT_EQ(Read<int32_t>(metas.page_metas[1]->eagle3_draft_block_table), (std::vector<int32_t>{80, 82, 84, 86, 88}));
  EXPECT_GE(shared_.block_table_capacity, 9u);
  EXPECT_EQ(Read<int32_t>(table_guard).front(), 0x5a5a5a5a);
  EXPECT_EQ(Read<int32_t>(table_guard).back(), 0x5a5a5a5a);
  EXPECT_EQ(Read<int32_t>(draft_guard).front(), 0x5a5a5a5a);
  EXPECT_EQ(Read<int32_t>(draft_guard).back(), 0x5a5a5a5a);
  EXPECT_EQ(Read<int32_t>(expanded_guard).front(), 0x5a5a5a5a);
  EXPECT_EQ(Read<int32_t>(expanded_guard).back(), 0x5a5a5a5a);
}

TEST_F(BlockMetadataReservationTest, GraphPinnedOverflowFailsFastBeforeCorruptingCanary) {
  std::vector<ForwardRequest> reqs{Request({10, 11, 12, 13, 14, 15, 16}, 64, 3)};
  auto metas = creator_->BuildAttentionMetas(reqs, 0, shared_);

  Tensor table_guard = Guard(shared_.block_table, shared_.block_table_capacity, 6);
  try {
    Upload(metas, /*graph_capturing=*/true);
    FAIL() << "Expected graph-pinned block_table overflow to throw std::runtime_error";
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find("block_table overflow while graph-pinned"), std::string::npos) << msg;
    EXPECT_EQ(msg.find("draft_block_table"), std::string::npos) << msg;
    EXPECT_EQ(msg.find("expanded_block_table"), std::string::npos) << msg;
  }
  EXPECT_EQ(Read<int32_t>(table_guard), std::vector<int32_t>(8, 0x5a5a5a5a));
}
#endif

}  // namespace ksana_llm
