/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/kunlun/dsv41_mqa_meta.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/dspark_layer.h"
#include "layers/flash_dsv4_attention_layer.h"
#include "layers/paged_dsv4_attention_layer.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"
#include "tests/batch_meta_test_helper.h"

namespace ksana_llm {
namespace {

constexpr int kHeads = 8, kHeadDim = 512, kBlockTokens = 64, kPoolBlocks = 8, kPoolStride = 128;
constexpr int kMaxPosition = 256, kRopeDim = 64;

class MqaCacheLayout : public BaseModelCacheLayout {
 public:
  MqaCacheLayout(const BaseModelConfig& model, const RuntimeConfig& runtime) {
    PipelineConfig pipeline;
    pipeline.lower_layer_idx = 0;
    pipeline.upper_layer_idx = 1;
    RegisterBlockCacheLayout("SWA-cache", std::make_shared<DeepSeekV41SwaCacheLayout>(model, pipeline, runtime));
  }
};

std::vector<std::any> AttentionParameters(int layer, void* cos_sin,
                                          PositionEncoding position_encoding = PositionEncoding::ROPE,
                                          int heads = kHeads) {
  return {QUANT_NONE,
          1e-6f,
          false,
          layer,
          2,
          kMaxPosition,
          heads,
          1,
          uint32_t{kHeadDim},
          heads * kHeadDim,
          size_t{1},
          TYPE_BF16,
          1.0f,
          1.0f,
          uint32_t{kRopeDim},
          10000.0f,
          uint32_t{kRopeDim},
          uint32_t{kHeadDim - kRopeDim},
          uint32_t{0},
          uint32_t{0},
          uint32_t{kHeadDim},
          false,
          position_encoding,
          cos_sin,
          RoPEScalingFactor{},
          size_t{4},
          size_t{0},
          0.0f,
          size_t{0},
          false,
          Tensor{},
          false};
}

class Dsv41MqaMetaTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 4, nullptr);
    context_->device = std::make_shared<DeviceContext>(1);
    runtime_.inter_data_type = TYPE_FP32;
    runtime_.max_batch_size = 4;
    runtime_.max_step_token_num = 256;
    runtime_.mtp_step_num = 4;
    runtime_.attn_backend_config.block_token_num = kBlockTokens;
    runtime_.attn_backend_config.block_size = kPoolStride * kHeadDim * sizeof(uint16_t);
    runtime_.attn_backend_config.kv_cache_dtype = TYPE_BF16;
    runtime_.parallel_basic_config.attn_cp_size = 2;
    model_.num_layer = 2;
    model_.size_per_head = kHeadDim;
    model_.vocab_size = 4096;
    v4_.sliding_window = 128;
    v4_.compress_ratios = {0, 0};
    model_.dsv4_attn = &v4_;
    model_.dsv41_attn = &v41_;
    swa_cache_tensor_ = Tensor(LOCATION_DEVICE, TYPE_BF16, {kPoolBlocks, kPoolStride, kHeadDim});
    compressed_cache_tensor_ = Tensor(LOCATION_DEVICE, TYPE_BF16, {kPoolBlocks, kPoolStride, kHeadDim});
    Zero(swa_cache_tensor_);
    compressed_cache_ptr_tensor_ = Tensor(LOCATION_HOST, TYPE_INT64, {5});
    compressed_cache_ptr_tensor_.GetPtr<int64_t>()[0] = kPoolBlocks;
    cos_sin_tensor_ = Tensor(LOCATION_DEVICE, TYPE_FP32, {kMaxPosition, kRopeDim});
    std::vector<float> cache(kMaxPosition * kRopeDim);
    for (int pos = 0; pos < kMaxPosition; ++pos) {
      for (int d = 0; d < kRopeDim / 2; ++d) {
        const float angle = pos / std::pow(10000.0f, 2.0f * d / kRopeDim);
        cache[pos * kRopeDim + d] = std::cos(angle);
        cache[pos * kRopeDim + kRopeDim / 2 + d] = std::sin(angle);
      }
    }
    Memcpy(cos_sin_tensor_.GetPtr<void>(), cache.data(), cos_sin_tensor_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  }

  void Init(int ratio = 0) {
    v4_.compress_ratios = {static_cast<uint32_t>(ratio), static_cast<uint32_t>(ratio)};
    MqaCacheLayout layout(model_, runtime_);
    meta_.Init(runtime_, model_, 2, 0, layout);
    ASSERT_TRUE(meta_.ResolveSwaBasePointers(swa_cache_tensor_.GetPtr<void>(), kPoolBlocks).OK());
    const int compressed_block_tokens = kBlockTokens / std::max(ratio, 1);
    for (int layer = 0; layer < 2; ++layer) {
      auto* base = compressed_cache_tensor_.GetPtr<uint16_t>() + layer * compressed_block_tokens * kHeadDim;
      compressed_cache_ptr_tensor_.GetPtr<void*>()[1 + layer * 2] = base;
      compressed_cache_ptr_tensor_.GetPtr<void*>()[2 + layer * 2] = base;
    }
    // XB uses FP16 encoding for these exactly representable test values.
    std::vector<uint16_t> compressed(kPoolBlocks * kPoolStride * kHeadDim, 0);
    for (int layer = 0; layer < 2; ++layer) {
      for (int row = 0; row < kPoolBlocks * compressed_block_tokens; ++row) {
        const int slot = row / compressed_block_tokens * kPoolStride + row % compressed_block_tokens +
                         layer * compressed_block_tokens;
        compressed[slot * kHeadDim] = kunlun_host::Fp32ToHalf<float16>(10.0f + row % 3);
      }
    }
    Memcpy(compressed_cache_tensor_.GetPtr<void>(), compressed.data(), compressed_cache_tensor_.GetTotalBytes(),
           MEMCPY_HOST_TO_DEVICE);
  }

  ForwardRequest Request(int prefix, int extend, std::vector<int> blocks = {3, 1, 4}) {
    ForwardRequest request;
    request.forwarding_tokens = std::make_shared<std::vector<int>>(prefix + extend, 1);
    request.kv_cached_token_num = prefix;
    request.swa_kv_cache_blocks = blocks;
    request.swa_kv_cache_block_idx_offsets.resize(blocks.size());
    std::iota(request.swa_kv_cache_block_idx_offsets.begin(), request.swa_kv_cache_block_idx_offsets.end(), 0);
    request.swa_block_base_addr = swa_cache_tensor_.GetPtr<void>();
    request.swa_pool_block_num = kPoolBlocks;
    return request;
  }

  // A request whose SWA pool binding starts at `first_block`, i.e. only positions from
  // `first_block * kBlockTokens` on are addressable. That is what encoder replay leaves behind and what
  // bounded replay consumes: the leading blocks of a cached prompt are released.
  ForwardRequest ReplayRequest(int seq_len, std::vector<int> blocks, int first_block) {
    ForwardRequest request = Request(seq_len, 0);
    request.swa_kv_cache_blocks = blocks;
    request.swa_kv_cache_block_idx_offsets.resize(blocks.size());
    std::iota(request.swa_kv_cache_block_idx_offsets.begin(), request.swa_kv_cache_block_idx_offsets.end(),
              first_block);
    return request;
  }

  void Prepare(std::vector<ForwardRequest> requests, bool noncausal = false, uint32_t attn_dp_group_id = 0) {
    requests_ = std::move(requests);
    meta_.Partition(requests_, attn_dp_group_id, noncausal);
    meta_.Prepare(compressed_cache_ptr_tensor_, context_->device->GetH2DStream());
  }

  template <typename T>
  std::vector<T> Download(const Tensor& tensor) {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    return testing_utils::Download<T>(tensor, context_->device->GetH2DStream());
  }

  void Zero(Tensor& tensor) {
    const std::vector<uint8_t> values(tensor.GetTotalBytes(), 0);
    Memcpy(tensor.GetPtr<void>(), values.data(), values.size(), MEMCPY_HOST_TO_DEVICE);
  }

  template <typename Layer>
  void CheckStep(int prefix, int extend, int ratio = 0, bool noncausal = false) {
    auto request = Request(prefix, extend);
    auto& batch = meta_.batch;
    Prepare({request}, noncausal);
    Tensor q_tensor(LOCATION_DEVICE, TYPE_BF16, {size_t(extend), kHeads, kHeadDim});
    Tensor kv_tensor(LOCATION_DEVICE, TYPE_BF16, {size_t(extend), kHeadDim});
    Tensor output_tensor(LOCATION_DEVICE, TYPE_BF16, {size_t(extend), kHeads, kHeadDim});
    Tensor sink_tensor(LOCATION_DEVICE, TYPE_FP32, {kHeads});
    Zero(q_tensor);
    Zero(sink_tensor);
    Tensor topk_tensor(LOCATION_DEVICE, TYPE_INT32, {size_t(extend), 512});
    if (ratio > 0) {
      const int block_tokens = kBlockTokens / ratio;
      std::vector<int32_t> indices(extend * 512, -1);
      for (int t = 0; t < extend; ++t) {
        for (int row = 0; row < (prefix + t + 1) / ratio; ++row) {
          indices[t * 512 + row] = row / block_tokens * kPoolStride + row % block_tokens;
        }
      }
      Memcpy(topk_tensor.GetPtr<void>(), indices.data(), topk_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    }
    for (int layer = 0; layer < 2; ++layer) {
      SCOPED_TRACE(testing::Message() << "prefix=" << prefix << " ratio=" << ratio << " layer=" << layer);
      std::vector<uint16_t> kv(extend * kHeadDim, 0);
      for (int t = 0; t < extend; ++t) {
        kv[t * kHeadDim] = kunlun_host::Fp32ToBf16Rounded(1.0f + (prefix + t) % 7 + layer);
        kv[t * kHeadDim + kHeadDim - kRopeDim] = kunlun_host::Fp32ToBf16Rounded(1.0f);
      }
      Memcpy(kv_tensor.GetPtr<void>(), kv.data(), kv_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      Layer attention;
      ASSERT_TRUE(
          attention.Init(AttentionParameters(layer, cos_sin_tensor_.GetPtr<void>()), runtime_, context_, 0).OK());
      Dsv4AttentionInputs inputs;
      inputs.q = &q_tensor;
      inputs.kv = &kv_tensor;
      inputs.attn_sink = &sink_tensor;
      inputs.mqa_meta = &batch;
      if (ratio > 0) inputs.extra_indices = &topk_tensor;
      StreamSynchronize(context_->device->GetH2DStream());
      ASSERT_TRUE(attention.Forward(inputs, &output_tensor).OK());
      EXPECT_EQ(Download<uint16_t>(kv_tensor), kv);  // cache insertion preserves its input.
      const auto output = Download<uint16_t>(output_tensor);
      for (int t = 0; t < extend; ++t) {
        const int pos = prefix + t;
        const int begin = std::max(0, noncausal ? prefix - 128 : pos - 127);
        const int end = noncausal ? prefix + extend : pos + 1;
        const int compressed_count = ratio > 0 ? (pos + 1) / ratio : 0;
        const float denominator = end - begin + compressed_count + 1.0f;  // sink at logit zero.
        float value = 0, real = 0, imag = 0;
        for (int p = begin; p < end; ++p) {
          value += 1.0f + p % 7 + layer;
          real += std::cos(static_cast<float>(p));
          imag += std::sin(static_cast<float>(p));
        }
        for (int row = 0; row < compressed_count; ++row) value += 10.0f + row % 3;
        for (int head = 0; head < kHeads; ++head) {
          const size_t base = (t * kHeads + head) * kHeadDim;
          EXPECT_NEAR(kunlun_host::HalfToFp32<bfloat16>(output[base]), value / denominator, 0.05f);
          EXPECT_NEAR(
              kunlun_host::HalfToFp32<bfloat16>(output[base + kHeadDim - kRopeDim]),
              (real * std::cos(static_cast<float>(pos)) + imag * std::sin(static_cast<float>(pos))) / denominator,
              0.01f);
          EXPECT_NEAR(
              kunlun_host::HalfToFp32<bfloat16>(output[base + kHeadDim - kRopeDim + 1]),
              (imag * std::cos(static_cast<float>(pos)) - real * std::sin(static_cast<float>(pos))) / denominator,
              0.01f);
        }
      }
    }
  }

  void CheckPcpWriteAttend(int ratio, int heads = kHeads, bool compact_query = false);

  std::shared_ptr<Context> context_;
  RuntimeConfig runtime_;
  BaseModelConfig model_;
  Dsv4AttnConfig v4_;
  Dsv41AttnConfig v41_;
  MqaV41SharedAttentionMeta meta_;
  std::vector<ForwardRequest> requests_;

  Tensor swa_cache_tensor_;
  Tensor compressed_cache_tensor_;
  Tensor compressed_cache_ptr_tensor_;
  Tensor cos_sin_tensor_;
};

TEST_F(Dsv41MqaMetaTest, RejectsCompressRatiosShorterThanGlobalLayerRange) {
  MqaCacheLayout layout(model_, runtime_);
  v4_.compress_ratios.clear();
  EXPECT_THROW(meta_.Init(runtime_, model_, 2, 0, layout), std::runtime_error);
  v4_.compress_ratios = {0};
  EXPECT_THROW(meta_.Init(runtime_, model_, 2, 0, layout), std::runtime_error);
  v4_.compress_ratios = {0, 0};
  EXPECT_THROW(meta_.Init(runtime_, model_, 2, 1, layout), std::runtime_error);
}

TEST_F(Dsv41MqaMetaTest, AcceptsGlobalLayerRangeEndingAtCompressRatiosSize) {
  v4_.compress_ratios = {0, 2};
  MqaCacheLayout layout(model_, runtime_);
  meta_.Init(runtime_, model_, 1, 1, layout);
  auto& batch = meta_.batch;
  meta_.Partition({}, 0, false);
  ASSERT_EQ(batch.layers->size(), 1u);
  EXPECT_EQ(batch.layers->at(0).compress_ratio, 2u);
}

TEST_F(Dsv41MqaMetaTest, StartupBindsSwaGeometryBeforeRequestsAndKeepsItAcrossResets) {
  MqaCacheLayout layout(model_, runtime_);
  meta_.Init(runtime_, model_, 2, 0, layout);
  EXPECT_TRUE(meta_.NeedsSwaBasePointers());
  EXPECT_THROW(meta_.ResolveSwaBasePointers(nullptr, kPoolBlocks), std::runtime_error);
  EXPECT_THROW(meta_.ResolveSwaBasePointers(swa_cache_tensor_.GetPtr<void>(), 0), std::runtime_error);
  EXPECT_THROW(Prepare({Request(3, 1, {3})}), std::runtime_error);
  ASSERT_TRUE(meta_.ResolveSwaBasePointers(swa_cache_tensor_.GetPtr<void>(), kPoolBlocks).OK());
  EXPECT_FALSE(meta_.NeedsSwaBasePointers());
  EXPECT_THROW(meta_.ResolveSwaBasePointers(swa_cache_tensor_.GetPtr<void>(), kPoolBlocks), std::runtime_error);
  auto& empty = meta_.batch;
  meta_.Partition({}, 0, false);
  ASSERT_EQ(empty.layers->size(), 2u);
  for (size_t layer = 0; layer < empty.layers->size(); ++layer) {
    const auto& geometry = empty.layers->at(layer);
    const size_t offset = layout.GetBlockCacheLayout("SWA-cache")->GetKvCacheLayerOffsets(layer, "swa").k_offset;
    EXPECT_EQ(geometry.swa_cache, swa_cache_tensor_.GetPtr<uint8_t>() + offset);
    EXPECT_EQ(geometry.swa_rows, kPoolBlocks * kPoolStride);
    EXPECT_EQ(geometry.swa_blocks, kPoolBlocks);
    EXPECT_EQ(geometry.swa_block_bytes, kPoolStride * kHeadDim * sizeof(uint16_t));
  }
  meta_.Prepare(compressed_cache_ptr_tensor_, context_->device->GetH2DStream());
  const void* swa_base = empty.layers->front().swa_cache;
  for (bool noncausal : {false, true, false}) {
    auto& batch = meta_.batch;
    Prepare({Request(3, 1, {3})}, noncausal);
    EXPECT_EQ(batch.layers, empty.layers);
    EXPECT_EQ(batch.layers->front().swa_cache, swa_base);
    EXPECT_FALSE(meta_.NeedsSwaBasePointers());
    StreamSynchronize(context_->device->GetH2DStream());
  }
  meta_.ResetCursor();
  auto foreign_pool = Request(3, 1, {3});
  foreign_pool.swa_block_base_addr = compressed_cache_tensor_.GetPtr<void>();
  EXPECT_THROW(Prepare({foreign_pool}), std::runtime_error);
}

TEST_F(Dsv41MqaMetaTest, MixedRequestsKeepOrderAndPoolStrides) {
  Init();
  auto first = Request(129, 2);
  auto second = Request(0, 3, {6});
  auto decode = Request(3, 1, {6});
  auto other_group = Request(0, 1, {7});
  first.infer_stage = InferStage::kContext;
  decode.infer_stage = InferStage::kDecode;
  other_group.attn_dp_group_id = 1;
  auto& meta = meta_.batch;
  Prepare({first, other_group, second, decode});
  EXPECT_EQ(meta.token_num, 6u);
  EXPECT_EQ(Download<int64_t>(meta.positions_tensor), (std::vector<int64_t>{129, 130, 0, 1, 2, 3}));
  EXPECT_EQ(Download<int32_t>(meta.query_start_loc_tensor), (std::vector<int32_t>{0, 2, 5, 6}));
  EXPECT_EQ(Download<int32_t>(meta.kv_len_tensor), (std::vector<int32_t>{131, 3, 4}));
  EXPECT_EQ(Download<int64_t>(meta.slot_mapping_tensor),
            (std::vector<int64_t>{4 * kPoolStride + 1, 4 * kPoolStride + 2, 6 * kPoolStride, 6 * kPoolStride + 1,
                                  6 * kPoolStride + 2, 6 * kPoolStride + 3}));
  const auto windows = Download<int32_t>(meta.window_indices_tensor);
  EXPECT_EQ(Download<int32_t>(meta.raw_out_loc_tensor),
            (std::vector<int32_t>{4 * kBlockTokens + 1, 4 * kBlockTokens + 2, 6 * kBlockTokens, 6 * kBlockTokens + 1,
                                  6 * kBlockTokens + 2, 6 * kBlockTokens + 3}));
  EXPECT_EQ(windows[0], 3 * kPoolStride + 2);
  EXPECT_EQ(windows[127], 4 * kPoolStride + 1);
  EXPECT_EQ(windows[2 * 128 + 3], 6 * kPoolStride);  // safe padding after short request.
  ASSERT_EQ(meta.layers->size(), 2u);
  EXPECT_EQ(meta.layers->at(1).swa_cache, swa_cache_tensor_.GetPtr<uint16_t>() + kBlockTokens * kHeadDim);
  EXPECT_EQ(meta.layers->at(1).swa_rows, kPoolBlocks * kPoolStride);
  auto* original = meta.positions_tensor.GetPtr<void>();
  Prepare({decode});
  EXPECT_EQ(meta.positions_tensor.GetPtr<void>(), original);
  EXPECT_EQ(Download<int64_t>(meta.positions_tensor), (std::vector<int64_t>{3}));
}

TEST_F(Dsv41MqaMetaTest, BindsSwaCacheOnceAndPreservesReplayZeroRowState) {
  runtime_.enable_decoder_swa_bounded_replay = true;
  MqaCacheLayout layout(model_, runtime_);
  meta_.Init(runtime_, model_, 2, 0, layout);
  MqaV41SharedAttentionMeta replay;
  replay.Init(runtime_, model_, 2, 0, layout);
  EXPECT_THROW(replay.BindSwaCacheFrom(meta_), std::runtime_error);
  EXPECT_TRUE(replay.NeedsSwaBasePointers());
  ASSERT_TRUE(meta_.ResolveSwaBasePointers(swa_cache_tensor_.GetPtr<void>(), kPoolBlocks).OK());
  auto& source_batch = meta_.batch;
  auto& replay_batch = replay.batch;
  meta_.Partition({}, 0, false);
  replay.Partition({}, 0, false);
  source_batch.layers->front().zero_row_needs_clear = false;
  ASSERT_TRUE(replay.BindSwaCacheFrom(meta_).OK());
  EXPECT_FALSE(replay.NeedsSwaBasePointers());
  EXPECT_NE(source_batch.layers, replay_batch.layers);
  EXPECT_NE(source_batch.positions_tensor.GetPtr<void>(), replay_batch.positions_tensor.GetPtr<void>());
  for (size_t layer = 0; layer < replay_batch.layers->size(); ++layer) {
    const auto& source = source_batch.layers->at(layer);
    const auto& target = replay_batch.layers->at(layer);
    EXPECT_EQ(target.swa_cache, source.swa_cache);
    EXPECT_EQ(target.swa_rows, source.swa_rows);
    EXPECT_EQ(target.swa_blocks, source.swa_blocks);
    EXPECT_EQ(target.swa_block_bytes, source.swa_block_bytes);
  }
  EXPECT_TRUE(replay_batch.layers->front().zero_row_needs_clear);
  replay_batch.layers->front().zero_row_needs_clear = false;
  source_batch.layers->front().zero_row_needs_clear = true;
  replay.ResetCursor();
  ASSERT_TRUE(replay.BindSwaCacheFrom(meta_).OK());
  replay.Partition({}, 0, false);
  EXPECT_FALSE(replay_batch.layers->front().zero_row_needs_clear);
  EXPECT_EQ(replay_batch.layers->front().swa_cache, source_batch.layers->front().swa_cache);

  MqaV41SharedAttentionMeta incompatible;
  incompatible.Init(runtime_, model_, 1, 0, layout);
  EXPECT_THROW(incompatible.BindSwaCacheFrom(meta_), std::runtime_error);
  EXPECT_TRUE(incompatible.NeedsSwaBasePointers());
}

TEST_F(Dsv41MqaMetaTest, DSparkBuildersSkipCompressorAndIndexerAndKeepSwaAcrossModeChanges) {
  runtime_.max_seq_len = kMaxPosition;
  runtime_.max_batch_size = 8;
  runtime_.parallel_basic_config.attn_cp_size = 1;
  class DraftCacheLayout : public MqaCacheLayout {
   public:
    DraftCacheLayout(const BaseModelConfig& model, const RuntimeConfig& runtime) : MqaCacheLayout(model, runtime) {
      PipelineConfig pipeline;
      pipeline.lower_layer_idx = 0;
      pipeline.upper_layer_idx = 1;
      RegisterBlockCacheLayout("C2-state",
                               std::make_shared<DeepSeekV41CompressorStateLayout>(model, pipeline, runtime));
    }
  };
  AttentionMetaCreator::Config creator_config{model_, runtime_, 2, 16, 256, 4, false, 0};
  creator_config.block_cache_layout = std::make_shared<DraftCacheLayout>(model_, runtime_);
  DeepSeekV41AttentionMetaCreator creator(creator_config);
  auto owner = creator.CreateSharedAttentionMeta();
  auto& shared = static_cast<DeepSeekV41SharedAttentionMeta&>(*owner);
  ASSERT_TRUE(shared.mqa_v41.ResolveSwaBasePointers(swa_cache_tensor_.GetPtr<void>(), kPoolBlocks).OK());
  ASSERT_NE(shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>(), nullptr);
  EXPECT_EQ(shared.block_table.GetPtr<void>(false), nullptr);
  EXPECT_EQ(shared.block_table_capacity, 0u);
  shared.layer_kv_cache_ptr_initialized = true;
  shared.dp_dst_flexible_kv_cache_tensor.shape = {0};

  const std::vector<std::string> cache_types;
  const std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> cache_offsets;
  struct ScopedEvent {
    Event event;
    ScopedEvent() { EventCreate(&event); }
    ~ScopedEvent() { EventDestroy(event); }
  } cache_event, rotary_event;
  AttentionBuilderConfig builder_config{model_,
                                        runtime_,
                                        true,
                                        false,
                                        0,
                                        2,
                                        0,
                                        cache_types,
                                        cache_offsets,
                                        0,
                                        0,
                                        context_,
                                        cache_event.event,
                                        rotary_event.event,
                                        RunMode::kDSpark};
  DeepSeekV41FlashAttentionMetaBuilder flash_builder(builder_config);
  DeepSeekV41PagedAttentionMetaBuilder paged_builder(builder_config);

  // Exercise flash-only, paged-only and mixed batches, with an excluded DP request.
  for (int kind = 0; kind < 3; ++kind) {
    std::vector<ForwardRequest> requests;
    if (kind != 1) requests.push_back(Request(0, 2, {3}));
    if (kind != 0) {
      requests.push_back(Request(8, 3, {1}));
      requests.back().kv_from_remote = true;
    }
    requests.push_back(Request(0, 1, {4}));
    requests.back().attn_dp_group_id = 1;
    const size_t tokens = kind == 0 ? 2 : kind == 1 ? 3 : 5;
    // Both DSpark -> main and main -> DSpark must reset the cursors and routing.
    for (RunMode mode : {RunMode::kDSpark, RunMode::kMain, RunMode::kDSpark}) {
      shared.SetRunMode(mode);
      auto metas = creator.BuildAttentionMetas(requests, 0, shared);
      // First DSpark binds the cache table without partitioning indexer queries.
      ASSERT_NE(shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>(), nullptr);
      auto& flash = *metas.flash_meta;
      ASSERT_EQ(shared.mqa_v41.batch.token_num, tokens);
      if (mode == RunMode::kMain) {
        EXPECT_EQ(shared.shared_compressor_v41.batch.token_num, tokens);
        EXPECT_EQ(shared.shared_indexer.prefill.token_num, kind == 1 ? 0u : 2u);
        EXPECT_EQ(shared.shared_indexer.prefill.layer_kv_cache_ptr_tensor.GetPtr<void>(),
                  shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>());
        const auto& indexer = shared.shared_indexer.decode;
        EXPECT_EQ(indexer.token_num, kind == 0 ? 0u : 3u);
        EXPECT_EQ(indexer.layer_kv_cache_ptr_tensor.GetPtr<void>(),
                  shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>());
        continue;
      }
      EXPECT_TRUE(shared.shared_indexer.prefill.requests.empty());
      EXPECT_TRUE(shared.shared_indexer.decode.requests.empty());
      shared.rotary_embedding_pos.shape = {0};
      shared.rotary_embedding_mask.shape = {0};
      shared.input_length.shape = {0};
      shared.block_table.shape = {0};
      flash_builder.Build(flash, shared, 0);
      EXPECT_TRUE(flash.block_table_host.empty());
      EXPECT_EQ(flash.block_table.GetElementNumber(), 0u);
      for (auto& page : metas.page_metas) {
        paged_builder.Build(*page, shared);
        EXPECT_TRUE(page->block_table_host.empty());
        EXPECT_EQ(page->block_table.GetElementNumber(), 0u);
      }
      EXPECT_EQ(shared.block_table.GetElementNumber(), 0u);
      EXPECT_EQ(shared.block_table.GetPtr<void>(false), nullptr);
      StreamSynchronize(context_->device->GetH2DStream());
      EXPECT_FALSE(shared.shared_indexer.decode.prepared);
      EXPECT_FALSE(shared.shared_compressor_v41.batch.prepared);
      EXPECT_TRUE(shared.mqa_v41.batch.prepared);
      EXPECT_TRUE(shared.mqa_v41.batch.noncausal);
      std::vector<int64_t> positions(tokens);
      Memcpy(positions.data(), shared.mqa_v41.batch.positions_tensor.GetPtr<void>(), tokens * sizeof(int64_t),
             MEMCPY_DEVICE_TO_HOST);
      EXPECT_EQ(positions, kind == 0   ? (std::vector<int64_t>{0, 1})
                           : kind == 1 ? (std::vector<int64_t>{8, 9, 10})
                                       : (std::vector<int64_t>{0, 1, 8, 9, 10}));
      EXPECT_EQ(shared.mqa_v41.batch.raw_out_loc_host.GetElementNumber(), tokens);
    }
  }
}

TEST_F(Dsv41MqaMetaTest, CausalMultiTokenBucketWithoutMtpMapsWindowAtCapacity) {
  runtime_.mtp_step_num = 0;
  Init();
  auto& batch = meta_.batch;
  Prepare({Request(130, 4)});
  ASSERT_EQ(batch.window_width, 128);
  ASSERT_EQ(batch.window_indices_tensor.shape, (std::vector<size_t>{4, 128}));
  EXPECT_EQ(Download<int64_t>(batch.positions_tensor), (std::vector<int64_t>{130, 131, 132, 133}));
  EXPECT_EQ(Download<int32_t>(batch.query_start_loc_tensor), (std::vector<int32_t>{0, 4}));
  EXPECT_EQ(Download<int32_t>(batch.kv_len_tensor), (std::vector<int32_t>{134}));

  // Each causal window advances one row and crosses physical SWA blocks 3, 1 and 4.
  const auto windows = Download<int32_t>(batch.window_indices_tensor);
  for (int token = 0; token < 4; ++token) {
    const int offset = token * 128;
    EXPECT_EQ(windows[offset], 3 * kPoolStride + 3 + token);
    EXPECT_EQ(windows[offset + 61 - token], kPoolStride);
    EXPECT_EQ(windows[offset + 125 - token], 4 * kPoolStride);
    EXPECT_EQ(windows[offset + 127], 4 * kPoolStride + 2 + token);
  }
}

TEST_F(Dsv41MqaMetaTest, NoncausalWindowAtCapacityMapsEveryVisibleAndPaddingColumn) {
  runtime_.mtp_step_num = 4;
  Init();
  auto& batch = meta_.batch;
  Prepare({Request(130, 4)}, true);
  // RoundUp(128 + mtp_step_num=4, 64) is the capacity the owner reserves for a DSpark window.
  ASSERT_EQ(batch.window_width, 192);
  ASSERT_EQ(batch.window_indices_tensor.shape, (std::vector<size_t>{4, 192}));

  // The visible logical range [2, 134) spans physical SWA blocks 3, 1 and 4.
  std::vector<int32_t> visible_rows;
  for (int pos = 2; pos < kBlockTokens; ++pos) visible_rows.push_back(3 * kPoolStride + pos);
  for (int pos = 0; pos < kBlockTokens; ++pos) visible_rows.push_back(kPoolStride + pos);
  for (int pos = 0; pos < 6; ++pos) visible_rows.push_back(4 * kPoolStride + pos);
  ASSERT_EQ(visible_rows.size(), 132u);
  EXPECT_EQ(Download<int32_t>(batch.kv_len_host), (std::vector<int32_t>{132, 132, 132, 132}));
  ASSERT_EQ(batch.window_indices_host.GetElementNumber(), 4u * 192);
  for (size_t token = 0; token < 4; ++token) {
    const int32_t write_slot = 4 * kPoolStride + 2 + token;
    EXPECT_EQ(batch.slot_mapping_host.GetPtr<int64_t>()[token], write_slot);
    for (size_t column = 0; column < 192; ++column) {
      const int32_t expected = column < visible_rows.size() ? visible_rows[column] : write_slot;
      EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[token * 192 + column], expected)
          << "token=" << token << " column=" << column;
    }
  }
  EXPECT_EQ(Download<int32_t>(batch.window_indices_tensor), Download<int32_t>(batch.window_indices_host));
}

TEST_F(Dsv41MqaMetaTest, WholeBatchFillsCapacityAndNextPartitionReusesStorage) {
  Init();
  std::vector<ForwardRequest> requests{Request(0, 128), Request(128, 128, {3, 1, 4, 2})};
  auto& batch = meta_.batch;
  Prepare(requests);
  EXPECT_EQ(batch.token_num, runtime_.max_step_token_num);
  const auto* positions = batch.positions_tensor.GetPtr<void>();
  const auto actual = Download<int64_t>(batch.positions_tensor);
  ASSERT_EQ(actual.size(), runtime_.max_step_token_num);
  for (size_t token = 0; token < actual.size(); ++token) EXPECT_EQ(actual[token], static_cast<int64_t>(token));
  EXPECT_EQ(Download<int32_t>(batch.query_start_loc_tensor), (std::vector<int32_t>{0, 128, 256}));
  Prepare({Request(0, runtime_.max_step_token_num, {3, 1, 4, 2})});
  EXPECT_EQ(batch.token_num, runtime_.max_step_token_num);
  EXPECT_EQ(batch.positions_tensor.GetPtr<void>(), positions);
  EXPECT_EQ(Download<int32_t>(batch.query_start_loc_tensor), (std::vector<int32_t>{0, 256}));
  EXPECT_EQ(Download<int64_t>(batch.positions_tensor).back(), 255);
}

TEST_F(Dsv41MqaMetaTest, TailBuildKeepsPackedPromptAndDecodeRows) {
  runtime_.parallel_basic_config.attn_cp_size = 1;
  runtime_.max_step_token_num = 512;
  runtime_.max_seq_len = 512;
  runtime_.max_chunked_kv_tokens = 512;
  DsaConfig dsa;
  dsa.index_topk = 4;
  model_.dsa = &dsa;
  MqaCacheLayout cache_layout(model_, runtime_);
  DeepSeekV41SharedAttentionMeta full_shared;
  full_shared.layer_kv_cache_ptr = compressed_cache_ptr_tensor_;
  full_shared.dsa.layer_indexer_kv_cache_ptr = compressed_cache_ptr_tensor_;
  full_shared.mqa_v41.Init(runtime_, model_, 2, 0, cache_layout);
  ASSERT_TRUE(full_shared.mqa_v41.ResolveSwaBasePointers(swa_cache_tensor_.GetPtr<void>(), kPoolBlocks).OK());
  DeepSeekV41TailAttentionMetadata tail;
  tail.Init(runtime_, model_, full_shared, 0, 2, 0, 20, &cache_layout);
  EXPECT_TRUE(tail.shared->mqa_v41.NeedsSwaBasePointers());

  auto prompt = ReplayRequest(300, {3, 1, 4}, 2);
  prompt.kv_cached_token_num = 0;
  auto short_prompt = Request(7, 5, {2});
  prompt.sampling_token_num = prompt.own_logits_row_num = 2;
  short_prompt.sampling_token_num = short_prompt.own_logits_row_num = 3;
  for (auto* req : {&prompt, &short_prompt}) req->atb_kv_cache_base_blk_ids = {1, 2, 3, 4, 5};
  std::iota(prompt.forwarding_tokens->begin(), prompt.forwarding_tokens->end(), 0);
  std::iota(short_prompt.forwarding_tokens->begin(), short_prompt.forwarding_tokens->end(), 1000);
  auto decode = Request(4, 2, {6});
  decode.sampling_token_num = decode.own_logits_row_num = 2;
  std::iota(decode.forwarding_tokens->begin(), decode.forwarding_tokens->end(), 2000);
  std::vector<std::unique_ptr<PagedAttentionMeta>> pages;
  pages.push_back(std::make_unique<PagedAttentionMeta>());
  pages.back()->dp_reqs = {&decode};
  pages.back()->total_dp_input_ids_len = 2;

  std::vector<int32_t> expected_ids(128);
  std::iota(expected_ids.begin(), expected_ids.end(), 172);
  expected_ids.insert(expected_ids.end(), {1007, 1008, 1009, 1010, 1011, 2004, 2005});
  std::vector<int32_t> expected_rows(128);
  std::iota(expected_rows.begin(), expected_rows.end(), 172);
  expected_rows.insert(expected_rows.end(), {300, 301, 302, 303, 304, 305, 306});
  FlashAttentionMeta full;
  full.dp_reqs = {&prompt, &short_prompt};
  full.total_dp_input_ids_len = 305;
  const Status status = tail.Build(full, full_shared, runtime_, context_->device->GetH2DStream(), &pages);
  StreamSynchronize(context_->device->GetH2DStream());
  ASSERT_TRUE(status.OK()) << status.ToString();
  ASSERT_TRUE(tail.prepared);
  EXPECT_EQ(tail.layout.tail_lens.size(), full.dp_reqs.size());
  EXPECT_EQ(tail.layout.total_tail_tokens, 133u);
  EXPECT_EQ(tail.full_tokens, 307u);
  EXPECT_EQ(tail.input_ids_host, expected_ids);
  EXPECT_EQ(tail.token_indices_host, expected_rows);
  EXPECT_EQ(Download<int32_t>(tail.input_ids), expected_ids);
  EXPECT_EQ(Download<int32_t>(tail.token_indices), expected_rows);
  const std::vector<uint64_t> expected_logits{126, 127, 130, 131, 132, 133, 134};
  EXPECT_EQ(tail.logits_indices_host, expected_logits);
  const auto& indexer = tail.shared->shared_indexer.prefill;
  EXPECT_EQ(indexer.requests, (std::vector<ForwardRequest*>{&prompt, &short_prompt}));
  EXPECT_EQ(indexer.query_lens, (std::vector<int32_t>{128, 5}));
  EXPECT_EQ(indexer.layer_kv_cache_ptr_tensor.GetPtr<void>(), compressed_cache_ptr_tensor_.GetPtr<void>());
  EXPECT_EQ(tail.shared->mqa_v41.batch.requests, (std::vector<const ForwardRequest*>{&prompt, &short_prompt, &decode}));
  EXPECT_EQ(Download<int32_t>(tail.shared->mqa_v41.batch.query_start_loc_host),
            (std::vector<int32_t>{0, 128, 133, 135}));
  EXPECT_EQ(tail.shared->mqa_v41.batch.query_spans[1].start, 7);
  EXPECT_EQ(tail.shared->mqa_v41.batch.query_spans[1].replay_floor, 0);
  // The short request's first query retains its seven cached SWA rows.
  for (int pos = 0; pos < 8; ++pos) {
    EXPECT_EQ(tail.shared->mqa_v41.batch.window_indices_host.GetPtr<int32_t>()[128 * 128 + pos], 2 * kPoolStride + pos);
  }

  prompt.is_last_prefill_step = short_prompt.is_last_prefill_step = false;
  prompt.sampling_token_num = prompt.own_logits_row_num = 0;
  short_prompt.sampling_token_num = short_prompt.own_logits_row_num = 0;
  ASSERT_TRUE(tail.Build(full, full_shared, runtime_, context_->device->GetH2DStream(), &pages).OK());
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(tail.logits_indices_host, (std::vector<uint64_t>{133, 134}));

  ASSERT_TRUE(tail.Build(full, full_shared, runtime_, context_->device->GetH2DStream()).OK());
  StreamSynchronize(context_->device->GetH2DStream());
  ASSERT_TRUE(tail.prepared);
  EXPECT_EQ(Download<int32_t>(tail.token_indices),
            std::vector<int32_t>(expected_rows.begin(), expected_rows.begin() + 133));

  // A remote DP group changes trunk rows and IDs, while attention still uses the local packed rows.
  RuntimeConfig dp_runtime = runtime_;
  dp_runtime.parallel_basic_config.tensor_parallel_size = 2;
  dp_runtime.parallel_basic_config.attn_tensor_parallel_size = 1;
  dp_runtime.parallel_basic_config.attn_data_parallel_size = 2;
  for (auto* req : {&prompt, &short_prompt, &decode}) req->attn_dp_group_id = 1;
  const std::vector<ForwardRequest> all_reqs{Request(0, 5), prompt, short_prompt, decode};
  ASSERT_TRUE(tail.Build(full, full_shared, dp_runtime, context_->device->GetH2DStream(), &pages, &all_reqs).OK());
  ASSERT_TRUE(tail.prepared);
  EXPECT_EQ(tail.local_full_tokens, 307u);
  EXPECT_EQ(tail.full_tokens, 312u);
  EXPECT_EQ(tail.trunk_group_offsets, (std::vector<int32_t>{0, 5}));
  EXPECT_EQ(tail.logits_indices_host, (std::vector<uint64_t>{4, 138, 139}));
  EXPECT_EQ(Download<int32_t>(tail.token_indices), expected_rows);
  std::vector<int32_t> global_ids(5, 1);
  global_ids.insert(global_ids.end(), expected_ids.begin(), expected_ids.end());
  EXPECT_EQ(Download<int32_t>(tail.input_ids), global_ids);

  full.dp_reqs = {&prompt};
  full.total_dp_input_ids_len = 300;
  full_shared.dsa.layer_indexer_kv_cache_ptr = Tensor{};
  EXPECT_FALSE(tail.Build(full, full_shared, runtime_, context_->device->GetH2DStream(), &pages).OK());
  EXPECT_FALSE(tail.prepared);
  EXPECT_TRUE(tail.input_ids_host.empty());
  EXPECT_TRUE(tail.token_indices_host.empty());
}

// Prepare must keep absolute positions and visibility lengths so RoPE and the compressed KV range stay on
// the prompt's real coordinates, while columns below the replay floor read the reserved zero row.
TEST_F(Dsv41MqaMetaTest, ReplayPartitionPrepareKeepsAbsoluteCoordinatesAndZeroFloorsBelowWindow) {
  Init();
  auto prompt = ReplayRequest(300, {3, 1, 4}, 2);
  auto decode = ReplayRequest(5, {6}, 0);
  prompt.kv_cached_token_num = 0;
  decode.kv_cached_token_num = 4;
  const std::vector<ForwardRequest*> requests{&prompt, &decode};
  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(requests, 128, layout).OK());
  auto& batch = meta_.batch;
  meta_.ResetCursor();
  meta_.PartitionReplay(requests, layout, batch);
  ASSERT_EQ(batch.requests.size(), 2u);
  EXPECT_EQ(batch.requests[0], &prompt);
  EXPECT_EQ(batch.requests[1], &decode);
  ASSERT_EQ(batch.query_spans.size(), 2u);
  EXPECT_EQ(batch.query_spans[0].start, 172);
  EXPECT_EQ(batch.query_spans[0].length, 128);
  EXPECT_EQ(batch.query_spans[0].replay_floor, 172);
  EXPECT_EQ(batch.query_spans[1].start, 4);
  EXPECT_EQ(batch.query_spans[1].length, 1);
  EXPECT_EQ(batch.query_spans[1].replay_floor, 0);

  EXPECT_EQ(batch.token_num, 129u);
  // The replay budget widens the rows this batch covers, never the per-query attention window.
  EXPECT_EQ(batch.window_width, 128);
  EXPECT_FALSE(batch.noncausal);
  EXPECT_FALSE(batch.prepared);

  meta_.Prepare(compressed_cache_ptr_tensor_, context_->device->GetH2DStream());
  ASSERT_TRUE(batch.prepared);

  ASSERT_EQ(batch.positions_host.GetElementNumber(), 129u);
  EXPECT_EQ(batch.positions_host.GetPtr<int64_t>()[0], 172);
  EXPECT_EQ(batch.positions_host.GetPtr<int64_t>()[127], 299);
  EXPECT_EQ(batch.positions_host.GetPtr<int64_t>()[batch.positions_host.GetElementNumber() - 1], 4);
  EXPECT_EQ(Download<int32_t>(batch.query_start_loc_host), (std::vector<int32_t>{0, 128, 129}));
  // Absolute visibility ends: the tail keeps the prompt end, the decode row its own position.
  EXPECT_EQ(Download<int32_t>(batch.kv_len_host), (std::vector<int32_t>{300, 5}));
  EXPECT_EQ(batch.max_seq_q, 128);
  EXPECT_EQ(batch.max_seq_kv, 300);

  const int32_t row_172 = 3 * kPoolStride + 44;  // pool row of absolute position 172
  const int32_t row_299 = 4 * kPoolStride + 43;  // pool row of absolute position 299
  ASSERT_EQ(batch.slot_mapping_host.GetElementNumber(), 129u);
  EXPECT_EQ(batch.slot_mapping_host.GetPtr<int64_t>()[0], row_172);
  EXPECT_EQ(batch.raw_out_loc_host.GetPtr<int32_t>()[0], 3 * kBlockTokens + 44);

  // The first tail token opens the window: 127 columns precede the floor and become the zero row.
  for (int column = 0; column < 127; ++column) {
    EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[column], 0) << "column=" << column;
  }
  EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[127], row_172);
  // One token later exactly one column still falls below the floor.
  const size_t previous = 126 * 128;
  EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[previous], 0);
  EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[previous + 1], row_172);
  EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[previous + 127], 4 * kPoolStride + 42);  // position 298
  // The last tail token sees the full 128-row window with no padding.
  const size_t last = 127 * 128;
  EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[last], row_172);
  EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[last + 127], row_299);

  // Decode rows keep their own history window and pad short requests with their own write slot.
  const size_t decode_offset = 128 * 128;
  EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[decode_offset], 6 * kPoolStride);
  EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[decode_offset + 4], 6 * kPoolStride + 4);
  for (int column = 5; column < 128; ++column) {
    EXPECT_EQ(batch.window_indices_host.GetPtr<int32_t>()[decode_offset + column], 6 * kPoolStride + 4)
        << "column=" << column;
  }

  EXPECT_EQ(Download<int64_t>(batch.positions_tensor), Download<int64_t>(batch.positions_host));
  EXPECT_EQ(Download<int32_t>(batch.window_indices_tensor), Download<int32_t>(batch.window_indices_host));
  EXPECT_EQ(Download<int32_t>(batch.kv_len_tensor), Download<int32_t>(batch.kv_len_host));
  EXPECT_EQ(Download<int32_t>(batch.query_start_loc_tensor), Download<int32_t>(batch.query_start_loc_host));
}

// The tail and the full buckets of one step must not overlap in the owner's backing storage, and
// ResetCursor has to hand the storage back to the next step.
TEST_F(Dsv41MqaMetaTest, ReplayPartitionAdvancesCursorPerBucketAndResetReusesStorage) {
  Init();
  auto prompt = ReplayRequest(300, {3, 1, 4}, 2);
  auto decode = ReplayRequest(5, {6}, 0);
  prompt.kv_cached_token_num = 0;
  decode.kv_cached_token_num = 4;
  const std::vector<ForwardRequest*> requests{&prompt, &decode};
  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(requests, 128, layout).OK());
  Dsv41MqaBatchMeta first, second;
  meta_.ResetCursor();
  meta_.PartitionReplay(requests, layout, first);
  ASSERT_TRUE(BuildLateLayerTailLayout(std::vector<ForwardRequest*>{&decode}, 128, layout).OK());
  meta_.PartitionReplay({&decode}, layout, second);

  EXPECT_GE(second.positions_tensor.GetPtr<int64_t>(), first.positions_tensor.GetPtr<int64_t>() + 129);
  EXPECT_GE(second.slot_mapping_tensor.GetPtr<int64_t>(), first.slot_mapping_tensor.GetPtr<int64_t>() + 129);
  EXPECT_GE(second.raw_out_loc_tensor.GetPtr<int32_t>(), first.raw_out_loc_tensor.GetPtr<int32_t>() + 129);
  EXPECT_GE(second.window_indices_tensor.GetPtr<int32_t>(), first.window_indices_tensor.GetPtr<int32_t>() + 129 * 128);
  EXPECT_GE(second.query_start_loc_tensor.GetPtr<int32_t>(), first.query_start_loc_tensor.GetPtr<int32_t>() + 3);
  EXPECT_GE(second.kv_len_tensor.GetPtr<int32_t>(), first.kv_len_tensor.GetPtr<int32_t>() + 2);
  EXPECT_EQ(second.token_num, 1u);
  EXPECT_EQ(second.window_width, 128);

  meta_.ResetCursor();
  auto& reused = meta_.batch;
  meta_.PartitionReplay({&decode}, layout, reused);
  EXPECT_EQ(reused.positions_tensor.GetPtr<void>(), first.positions_tensor.GetPtr<void>());
  EXPECT_EQ(reused.token_num, 1u);
}

TEST_F(Dsv41MqaMetaTest, RejectsUnsupportedSwaLayout) {
  Init();
  auto request = Request(0, 1);
  request.swa_kv_cache_block_idx_offsets = {0, 2, 3};
  EXPECT_ANY_THROW(Prepare({request}));
}

TEST_F(Dsv41MqaMetaTest, RejectsInvalidCompressionGeometryDuringInit) {
  for (uint32_t ratio : {3u, 128u}) {
    v4_.compress_ratios = {0, ratio};
    MqaCacheLayout layout(model_, runtime_);
    try {
      meta_.Init(runtime_, model_, 2, 0, layout);
      FAIL() << "Expected invalid compression geometry to fail during Init";
    } catch (const std::runtime_error& error) {
      EXPECT_THAT(error.what(), testing::HasSubstr("layer 1"));
      EXPECT_THAT(error.what(), testing::HasSubstr("divisible by compress_ratio"));
    }
  }
  v4_.compress_ratios = {0, 2};
  runtime_.attn_backend_config.block_size = kHeadDim * sizeof(uint16_t) - 1;
  MqaCacheLayout layout(model_, runtime_);
  EXPECT_THROW(meta_.Init(runtime_, model_, 2, 0, layout), std::runtime_error);
}

TEST_F(Dsv41MqaMetaTest, RejectsMissingRopeCacheDuringInit) {
  auto check = [&](auto& attention) {
    for (auto encoding : {PositionEncoding::ROPE, PositionEncoding::NO_ROPE, PositionEncoding::LEARNED_ABSOLUTE}) {
      void* cache = encoding == PositionEncoding::ROPE ? nullptr : cos_sin_tensor_.GetPtr<void>();
      try {
        attention.Init(AttentionParameters(0, cache, encoding), runtime_, context_, 0);
        FAIL() << "Expected missing RoPE cache to fail during Init";
      } catch (const std::runtime_error& error) {
        EXPECT_THAT(error.what(), testing::HasSubstr("Dsv4SwaAttentionLayer requires a RoPE cache"));
      }
    }
  };
  FlashDsv4AttentionLayer flash;
  PagedDsv4AttentionLayer paged;
  check(flash);
  check(paged);
}

TEST_F(Dsv41MqaMetaTest, PrefillThenDecodeMatchesWindowSinkAndInverseRope) {
  Init();
  CheckStep<FlashDsv4AttentionLayer>(0, 130);
  CheckStep<FlashDsv4AttentionLayer>(130, 3);
  Zero(swa_cache_tensor_);
  CheckStep<PagedDsv4AttentionLayer>(0, 130);
  CheckStep<PagedDsv4AttentionLayer>(130, 3);
}

TEST_F(Dsv41MqaMetaTest, ReservedZeroRowsClearOnceAndNormalRowsStayUntouched) {
  const std::vector<uint16_t> marker(kHeadDim, kunlun_host::Fp32ToHalf<float16>(9.0f));
  for (bool replay : {false, true}) {
    SCOPED_TRACE(replay);
    runtime_.enable_swa_encoder_replay = replay;
    Init();
    auto write_markers = [&] {
      for (int row : {0, kBlockTokens}) {
        Memcpy(swa_cache_tensor_.GetPtr<uint16_t>() + row * kHeadDim, marker.data(), marker.size() * sizeof(uint16_t),
               MEMCPY_HOST_TO_DEVICE);
      }
    };
    auto expect_rows = [&](const std::vector<uint16_t>& expected) {
      const auto cache = Download<uint16_t>(swa_cache_tensor_);
      for (int row : {0, kBlockTokens}) {
        EXPECT_EQ(std::vector<uint16_t>(cache.begin() + row * kHeadDim, cache.begin() + (row + 1) * kHeadDim),
                  expected);
      }
    };
    write_markers();
    CheckStep<PagedDsv4AttentionLayer>(0, 1);
    expect_rows(replay ? std::vector<uint16_t>(kHeadDim, 0) : marker);

    // Dirty the reserved rows deliberately: the next batch must not launch another clear.
    write_markers();
    CheckStep<PagedDsv4AttentionLayer>(1, 1);
    expect_rows(marker);
  }
}

TEST_F(Dsv41MqaMetaTest, DSparkMatchesNoncausalReference) {
  Init();
  CheckStep<PagedDsv4AttentionLayer>(0, 130);
  CheckStep<PagedDsv4AttentionLayer>(130, 3, 0, true);
}

TEST_F(Dsv41MqaMetaTest, C1AndC2JointAttentionKeepOneSoftmaxAndSink) {
  for (int ratio : {1, 2}) {
    Init(ratio);
    CheckStep<PagedDsv4AttentionLayer>(0, 130, ratio);
    CheckStep<PagedDsv4AttentionLayer>(130, 3, ratio);
  }
}

TEST_F(Dsv41MqaMetaTest, MixedPrefillAndDecodeMatchSeparateForwards) {
  for (int ratio : {0, 1, 2}) {
    Init(ratio);
    std::vector<ForwardRequest> requests{Request(129, 3, {0, 1, 2}), Request(2, 1, {6}), Request(2, 2, {7})};
    requests[1].infer_stage = InferStage::kDecode;
    requests[2].infer_stage = InferStage::kDecode;
    std::vector<uint16_t> values(6 * kHeadDim, 0);
    for (int t = 0; t < 6; ++t) {
      values[t * kHeadDim] = kunlun_host::Fp32ToBf16Rounded(t + 1.0f);
      values[t * kHeadDim + kHeadDim - kRopeDim] = kunlun_host::Fp32ToBf16Rounded(0.5f * (t + 1));
    }
    auto run = [&](const std::vector<ForwardRequest>& reqs, const std::vector<uint16_t>& kv) {
      auto& meta = meta_.batch;
      Prepare(reqs);
      Tensor q_tensor(LOCATION_DEVICE, TYPE_BF16, {meta.token_num, kHeads, kHeadDim});
      Tensor kv_tensor(LOCATION_DEVICE, TYPE_BF16, {meta.token_num, kHeadDim});
      Tensor output_tensor(LOCATION_DEVICE, TYPE_BF16, {meta.token_num, kHeads, kHeadDim});
      Tensor sink_tensor(LOCATION_DEVICE, TYPE_FP32, {kHeads});
      Zero(q_tensor);
      Zero(sink_tensor);
      Memcpy(kv_tensor.GetPtr<void>(), kv.data(), kv_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      Tensor topk_tensor(LOCATION_DEVICE, TYPE_INT32, {meta.token_num, 512});
      if (ratio > 0) {
        std::vector<int32_t> topk(meta.token_num * 512, -1);
        size_t token = 0;
        const int block_tokens = kBlockTokens / ratio;
        for (const auto& req : reqs) {
          for (size_t pos = req.kv_cached_token_num; pos < req.forwarding_tokens->size(); ++pos, ++token) {
            for (size_t row = 0; row < (pos + 1) / ratio; ++row) {
              topk[token * 512 + row] = row / block_tokens * kPoolStride + row % block_tokens;
            }
          }
        }
        Memcpy(topk_tensor.GetPtr<void>(), topk.data(), topk_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      }
      PagedDsv4AttentionLayer attention;
      EXPECT_TRUE(attention.Init(AttentionParameters(0, cos_sin_tensor_.GetPtr<void>()), runtime_, context_, 0).OK());
      Dsv4AttentionInputs inputs;
      inputs.q = &q_tensor;
      inputs.kv = &kv_tensor;
      inputs.attn_sink = &sink_tensor;
      inputs.mqa_meta = &meta;
      if (ratio > 0) inputs.extra_indices = &topk_tensor;
      StreamSynchronize(context_->device->GetH2DStream());
      EXPECT_TRUE(attention.Forward(inputs, &output_tensor).OK());
      return Download<uint16_t>(output_tensor);
    };
    Zero(swa_cache_tensor_);
    std::vector<uint16_t> separate;
    size_t offset = 0;
    for (const auto& request : requests) {
      const size_t count = request.GetInputIdsLength() * kHeadDim;
      const auto output =
          run({request}, std::vector<uint16_t>(values.begin() + offset, values.begin() + offset + count));
      separate.insert(separate.end(), output.begin(), output.end());
      offset += count;
    }
    Zero(swa_cache_tensor_);
    const auto mixed = run(requests, values);
    ASSERT_EQ(mixed.size(), separate.size());
    for (size_t i = 0; i < mixed.size(); ++i) {
      EXPECT_NEAR(kunlun_host::HalfToFp32<bfloat16>(mixed[i]), kunlun_host::HalfToFp32<bfloat16>(separate[i]), 0.015f)
          << "ratio=" << ratio << " element=" << i;
    }
  }
}

TEST_F(Dsv41MqaMetaTest, DSparkInjectionConsumesMixedBatchInOneCall) {
  Init();
  auto prefill = Request(0, 2);
  auto decode = Request(1, 1, {6});
  auto& meta = meta_.batch;
  Prepare({prefill, decode});
  context_->global = std::make_shared<GlobalContext>(1, 1, 3, nullptr);
  DSparkLayer injection;
  ASSERT_TRUE(injection.Init({}, runtime_, context_, 0).OK());
  Tensor norm_tensor(LOCATION_DEVICE, TYPE_BF16, {kHeadDim});
  const std::vector<uint16_t> norm(kHeadDim, kunlun_host::Fp32ToBf16Rounded(1.0f));
  Memcpy(norm_tensor.GetPtr<void>(), norm.data(), norm_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Tensor kv_tensor(LOCATION_DEVICE, TYPE_BF16, {meta.token_num, kHeadDim});
  const std::vector<uint16_t> kv(meta.token_num * kHeadDim, kunlun_host::Fp32ToBf16Rounded(2.0f));
  Memcpy(kv_tensor.GetPtr<void>(), kv.data(), kv_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  const auto& layer = meta.layers->at(1);
  StreamSynchronize(context_->device->GetH2DStream());
  ASSERT_TRUE(injection
                  .ForwardInjectKV(kv_tensor.GetPtr<void>(), norm_tensor.GetPtr<void>(), layer.swa_cache,
                                   meta.positions_tensor.GetPtr<int64_t>(), cos_sin_tensor_.GetPtr<void>(),
                                   meta.raw_out_loc_tensor.GetPtr<int32_t>(), 1e-6f, meta.token_num,
                                   layer.swa_block_bytes, 6, TYPE_BF16, layer.swa_blocks)
                  .OK());
  const auto cache = Download<uint16_t>(swa_cache_tensor_);
  for (const auto& slot_and_pos :
       std::vector<std::pair<int, int>>{{3 * kPoolStride, 0}, {3 * kPoolStride + 1, 1}, {6 * kPoolStride + 1, 1}}) {
    const size_t row = (slot_and_pos.first + kBlockTokens) * kHeadDim;
    const float angle = slot_and_pos.second;
    EXPECT_NEAR(kunlun_host::HalfToFp32<float16>(cache[row]), 1.0f, 0.01f);
    EXPECT_NEAR(kunlun_host::HalfToFp32<float16>(cache[row + kHeadDim - kRopeDim]), std::cos(angle) - std::sin(angle),
                0.01f);
    EXPECT_EQ(cache[slot_and_pos.first * kHeadDim], 0);  // The other layer remains untouched.
  }
}

// PCP plan of a mixed batch, checked against the non-CP plan of the same batch. Two CP ranks are simulated by their
// zigzag shares of the prefill set ({0, 2} and {1}); each rank's plan must carry its own prefill rows and the decode
// rows, and every row must match the single-rank window, position and visible length. This is the geometry the
// two-card PCP output depends on, checked without a second card.
TEST_F(Dsv41MqaMetaTest, PcpPlanOfMixedBatchMatchesNonCpRowsForEachCpRank) {
  Init(0);
  std::vector<ForwardRequest> requests{Request(129, 3, {0, 1, 2}), Request(2, 1, {6}), Request(5, 1, {7})};
  auto& batch = meta_.batch;
  Prepare(requests);
  ASSERT_EQ(batch.token_num, 5u);
  const size_t context_tokens = 3;
  ASSERT_EQ(batch.requests[0]->GetType(), ForwardRequestType::kFlash);
  ASSERT_EQ(batch.requests[1]->GetType(), ForwardRequestType::kPage);
  ASSERT_EQ(batch.requests[2]->GetType(), ForwardRequestType::kPage);
  const size_t window = static_cast<size_t>(batch.window_width);
  ASSERT_GE(window, static_cast<size_t>(kDsv41SwaSize));

  const std::vector<std::vector<int>> zigzag{{0, 2}, {1}};
  for (const auto& local : zigzag) {
    meta_.PreparePcp(local, context_->device->GetH2DStream());
    const size_t decode = batch.token_num - context_tokens;
    ASSERT_EQ(batch.pcp_rows, local.size() + decode);
    // Rows: this rank's prefill rows, then the decode rows. Each row names its meta token and its expected values.
    std::vector<size_t> meta_token;
    for (int f : local) meta_token.push_back(static_cast<size_t>(f));
    for (size_t j = 0; j < decode; ++j) meta_token.push_back(context_tokens + j);
    for (size_t t = 0; t < meta_token.size(); ++t) {
      const size_t m = meta_token[t];
      const int64_t pos = batch.positions_host.GetPtr<int64_t>()[m];
      EXPECT_EQ(batch.pcp_positions_host.GetPtr<int64_t>()[t], pos) << "row " << t;
      EXPECT_EQ(batch.pcp_kv_len_host.GetPtr<int32_t>()[t], pos + 1) << "row " << t;
      for (int k = 0; k < kDsv41SwaSize; ++k) {
        EXPECT_EQ(batch.pcp_win_indices_host.GetPtr<int32_t>()[t * kDsv41SwaSize + k],
                  batch.window_indices_host.GetPtr<int32_t>()[m * window + k])
            << "row " << t << " column " << k;
      }
    }
    for (size_t t = 0; t <= meta_token.size(); ++t) {
      EXPECT_EQ(batch.pcp_q_lod_host[t], static_cast<int32_t>(t));
    }
  }
}

// PCP write/attend NUMERICS of a pure-prefill batch, against the single-phase forward of the same batch. The plan test
// above only checks metadata; this one runs the real kernels. Phase 1 writes the whole gathered set once (every rank
// writes the same rows into the replicated pool), then each simulated CP rank attends only its own zigzag rows, and
// every row must equal the corresponding row of the non-CP output. This is the geometry the two-card PCP output
// depends on, checked without a second card.
TEST_F(Dsv41MqaMetaTest, PcpWriteAttendMatchesSinglePhaseRowsForEachCpRank) {
  for (int ratio : {0, 1, 2}) CheckPcpWriteAttend(ratio);
  // Production geometry: head_num=64 with CP=2 gives n_local_heads=32, i.e. a narrower
  // compaction out of the fixed 64-head expanded-Q pitch than the 8-head cases above.
  for (int ratio : {0, 1, 2}) CheckPcpWriteAttend(ratio, 32);
}

TEST_F(Dsv41MqaMetaTest, PcpCompactQueryMatchesSinglePhaseForReplicatedSwa) {
  for (int ratio : {0, 1, 2}) {
    CheckPcpWriteAttend(ratio, kHeads, /*compact_query=*/true);
    CheckPcpWriteAttend(ratio, 32, /*compact_query=*/true);
  }
}

void Dsv41MqaMetaTest::CheckPcpWriteAttend(int ratio, int heads, bool compact_query) {
  SCOPED_TRACE(testing::Message() << "ratio=" << ratio << " heads=" << heads);
  Init(ratio);
  constexpr size_t kMinNumHeads = 64;  // the expanded-Q pitch the write/attend pair uses
  constexpr int kExtend = 6;           // the gathered prefill set, split zigzag below
  const std::vector<std::vector<int>> zigzag{{0, 1, 4, 5}, {2, 3}};

  // Q/KV of the gathered set. Distinct per row so a row read at the wrong offset cannot match by luck.
  std::vector<uint16_t> q_host(size_t(kExtend) * heads * kHeadDim, 0);
  std::vector<uint16_t> kv_host(size_t(kExtend) * kHeadDim, 0);
  for (int t = 0; t < kExtend; ++t) {
    for (int head = 0; head < heads; ++head) {
      q_host[(size_t(t) * heads + head) * kHeadDim] = kunlun_host::Fp32ToBf16Rounded(1.0f + 0.25f * t);
      q_host[(size_t(t) * heads + head) * kHeadDim + kHeadDim - kRopeDim] =
          kunlun_host::Fp32ToBf16Rounded(0.5f + 0.125f * t);
    }
    kv_host[size_t(t) * kHeadDim] = kunlun_host::Fp32ToBf16Rounded(1.0f + t % 7);
    kv_host[size_t(t) * kHeadDim + kHeadDim - kRopeDim] = kunlun_host::Fp32ToBf16Rounded(1.0f);
  }
  Tensor q_tensor(LOCATION_DEVICE, TYPE_BF16, {size_t(kExtend), heads, kHeadDim});
  Tensor kv_tensor(LOCATION_DEVICE, TYPE_BF16, {size_t(kExtend), kHeadDim});
  Tensor sink_tensor(LOCATION_DEVICE, TYPE_FP32, {heads});
  Zero(sink_tensor);

  // Top-K rows of the gathered set, as the indexer would publish them (row r of the compressed pool for every
  // visible compressed row). The attend phase must read the rows of ITS OWN zigzag share, so a scatter that
  // mis-selects them shows up as a row mismatch below.
  constexpr size_t kTopK = 512;
  Tensor full_topk_tensor(LOCATION_DEVICE, TYPE_INT32, {size_t(kExtend), kTopK});
  std::vector<int32_t> topk_host(size_t(kExtend) * kTopK, -1);
  if (ratio > 0) {
    const int compressed_block_tokens = kBlockTokens / ratio;
    for (int t = 0; t < kExtend; ++t) {
      for (int row = 0; row < (t + 1) / ratio; ++row) {
        topk_host[size_t(t) * kTopK + row] =
            row / compressed_block_tokens * kPoolStride + row % compressed_block_tokens;
      }
    }
  }
  Memcpy(full_topk_tensor.GetPtr<void>(), topk_host.data(), full_topk_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);

  // Reference: the ordinary single-phase forward of the same batch, which the PCP rows must reproduce.
  std::vector<uint16_t> reference;
  {
    auto& batch = meta_.batch;
    Prepare({Request(0, kExtend, {3, 1, 4})});
    Zero(swa_cache_tensor_);
    Memcpy(q_tensor.GetPtr<void>(), q_host.data(), q_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Memcpy(kv_tensor.GetPtr<void>(), kv_host.data(), kv_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Tensor out(LOCATION_DEVICE, TYPE_BF16, {size_t(kExtend), heads, kHeadDim});
    FlashDsv4AttentionLayer attention;
    ASSERT_TRUE(attention
                    .Init(AttentionParameters(0, cos_sin_tensor_.GetPtr<void>(), PositionEncoding::ROPE, heads),
                          runtime_, context_, 0)
                    .OK());
    Dsv4AttentionInputs inputs;
    inputs.q = &q_tensor;
    inputs.kv = &kv_tensor;
    inputs.attn_sink = &sink_tensor;
    inputs.mqa_meta = &batch;
    if (ratio > 0) inputs.extra_indices = &full_topk_tensor;
    StreamSynchronize(context_->device->GetH2DStream());
    ASSERT_TRUE(attention.Forward(inputs, &out).OK());
    reference = Download<uint16_t>(out);
  }

  for (size_t rank = 0; rank < zigzag.size(); ++rank) {
    const auto& local = zigzag[rank];
    SCOPED_TRACE(testing::Message() << "cp_rank=" << rank);
    auto& batch = meta_.batch;
    Prepare({Request(0, kExtend, {3, 1, 4})});
    ASSERT_EQ(batch.token_num, size_t(kExtend));
    // Every rank writes the whole gathered set into its own replicated pool, exactly as Forward's write phase does.
    Zero(swa_cache_tensor_);
    Memcpy(q_tensor.GetPtr<void>(), q_host.data(), q_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Memcpy(kv_tensor.GetPtr<void>(), kv_host.data(), kv_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    meta_.PreparePcp(local, context_->device->GetH2DStream());
    ASSERT_EQ(batch.pcp_rows, local.size());

    FlashDsv4AttentionLayer attention;
    ASSERT_TRUE(attention
                    .Init(AttentionParameters(0, cos_sin_tensor_.GetPtr<void>(), PositionEncoding::ROPE, heads),
                          runtime_, context_, 0)
                    .OK());
    Tensor attend_out(LOCATION_DEVICE, TYPE_BF16, {local.size(), heads, kHeadDim});
    Zero(attend_out);
    // ScatterToLocal of the top-K rows, the same selection the expanded Q above went through.
    std::vector<int32_t> local_topk(local.size() * kTopK, -1);
    for (size_t t = 0; t < local.size(); ++t) {
      std::copy_n(topk_host.begin() + size_t(local[t]) * kTopK, kTopK, local_topk.begin() + t * kTopK);
    }
    Tensor local_topk_tensor(LOCATION_DEVICE, TYPE_INT32, {local.size(), kTopK});
    Memcpy(local_topk_tensor.GetPtr<void>(), local_topk.data(), local_topk_tensor.GetTotalBytes(),
           MEMCPY_HOST_TO_DEVICE);
    Dsv4AttentionInputs attend_inputs;
    attend_inputs.attn_sink = &sink_tensor;
    attend_inputs.mqa_meta = &batch;
    if (ratio > 0) attend_inputs.extra_indices = &local_topk_tensor;
    StreamSynchronize(context_->device->GetH2DStream());
    if (compact_query) {
      const size_t width = heads * kHeadDim;
      std::vector<uint16_t> local_rows(local.size() * width);
      for (size_t t = 0; t < local.size(); ++t) {
        std::copy_n(q_host.begin() + size_t(local[t]) * width, width, local_rows.begin() + t * width);
      }
      Tensor local_q(LOCATION_DEVICE, TYPE_BF16, {local.size(), width});
      Memcpy(local_q.GetPtr<void>(), local_rows.data(), local_q.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      attend_inputs.q = &local_q;
      attend_inputs.kv = &kv_tensor;
      ASSERT_TRUE(attention.ForwardPcpLocal(attend_inputs, &attend_out).OK());
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
    } else {
      Dsv4AttentionInputs write_inputs;
      write_inputs.q = &q_tensor;
      write_inputs.kv = &kv_tensor;
      write_inputs.mqa_meta = &batch;
      Tensor full_q(LOCATION_DEVICE, TYPE_BF16, {size_t(kExtend), kMinNumHeads * kHeadDim});
      Zero(full_q);
      ASSERT_TRUE(attention.ForwardWriteOnly(write_inputs, &full_q).OK());
      const auto full_rows = Download<uint16_t>(full_q);
      const size_t width = kMinNumHeads * kHeadDim;
      std::vector<uint16_t> local_rows(local.size() * width);
      for (size_t t = 0; t < local.size(); ++t) {
        std::copy_n(full_rows.begin() + size_t(local[t]) * width, width, local_rows.begin() + t * width);
      }
      Tensor local_q(LOCATION_DEVICE, TYPE_BF16, {local.size(), width});
      Memcpy(local_q.GetPtr<void>(), local_rows.data(), local_q.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      ASSERT_TRUE(attention.ForwardAttendOnly(attend_inputs, local_q, &attend_out).OK());
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
    }
    const auto output = Download<uint16_t>(attend_out);

    for (size_t t = 0; t < local.size(); ++t) {
      for (int head = 0; head < heads; ++head) {
        for (int d : {0, kHeadDim - kRopeDim, kHeadDim - kRopeDim + 1}) {
          const size_t got = (t * heads + head) * kHeadDim + d;
          const size_t want = (size_t(local[t]) * heads + head) * kHeadDim + d;
          EXPECT_NEAR(kunlun_host::HalfToFp32<bfloat16>(output[got]),
                      kunlun_host::HalfToFp32<bfloat16>(reference[want]), 0.02f)
              << "row " << t << " (gathered row " << local[t] << ") head " << head << " dim " << d;
        }
      }
    }
  }
}

// The PCP plan reads the context requests before the decode requests. A batch that lists a decode request first has its
// context tokens off the request boundary, which must fail rather than build a plan over the wrong rows.
TEST_F(Dsv41MqaMetaTest, PcpPlanRejectsDecodeRequestBeforeContext) {
  Init(0);
  std::vector<ForwardRequest> requests{Request(2, 1, {6}), Request(129, 3, {0, 1, 2})};
  Prepare(requests);
  EXPECT_THROW(meta_.PreparePcp({0, 2}, context_->device->GetH2DStream()), std::runtime_error);
}

// A causal batch reusing a cached prefix whose leading SWA blocks encoder replay released: the prefix-tail
// positions (prefix-127 .. prefix-1) fall below the first bound block. Their tail rows must read the reserved
// zero row instead of resolving the released blocks (PoolRow aborts on them with "missing SWA cache block"),
// matching how the below-floor window columns are handled. With PCP off the tail geometry is skipped entirely.
TEST_F(Dsv41MqaMetaTest, PrefixTailBelowReleasedSwaFloorReadsZeroRow) {
  runtime_.enable_swa_encoder_replay = true;  // reserves the zero row, so below-floor columns may point at it
  Init();
  // Prefix 128 tokens; blocks at FA indices 0-1 (positions 0-127) were released by encoder replay, only the
  // block covering the new tokens (FA index 2, pool block 5) is still bound.
  auto request = Request(128, 2, {5});
  request.swa_kv_cache_block_idx_offsets = {2};
  auto& batch = meta_.batch;
  Prepare({request});
  ASSERT_TRUE(batch.prepared);
  ASSERT_EQ(batch.host_prefix_tail_rows.size(), static_cast<size_t>(Dsv41MqaBatchMeta::kPrefixTailStride));
  // Entries 0 .. kPrefixTailStride-2 hold the documented positions prefix-127 .. prefix-1: all below the released
  // floor, so they read the reserved zero row. The final entry (position == prefix, the query start) is not a
  // prefix position: PreparePcp never reads it (its tail index tops out at kPrefixTailStride-2) and it keeps
  // the -1 sentinel for non-prefix entries.
  for (int m = 0; m < Dsv41MqaBatchMeta::kPrefixTailStride - 1; ++m) {
    EXPECT_EQ(batch.host_prefix_tail_rows[m], 0) << "tail entry " << m;
  }
  EXPECT_EQ(batch.host_prefix_tail_rows[Dsv41MqaBatchMeta::kPrefixTailStride - 1], -1);

  // The PCP plan built on those tails: the first new token (position 128) sees positions 1..127 through the
  // zero row and its own row last.
  meta_.PreparePcp({0}, context_->device->GetH2DStream());
  ASSERT_EQ(batch.pcp_rows, 1u);
  for (int k = 0; k < kDsv41SwaSize - 1; ++k) {
    EXPECT_EQ(batch.pcp_win_indices_host.GetPtr<int32_t>()[k], 0) << "column " << k;
  }
  EXPECT_EQ(batch.pcp_win_indices_host.GetPtr<int32_t>()[kDsv41SwaSize - 1], 5 * kPoolStride);

  // PCP off: the same released-prefix batch must not even attempt the tail resolution — the PCP-only
  // geometry stays empty and Prepare succeeds.
  runtime_.parallel_basic_config.attn_cp_size = 1;
  Init();
  auto& batch_no_pcp = meta_.batch;
  Prepare({request});
  EXPECT_TRUE(batch_no_pcp.prepared);
  EXPECT_TRUE(batch_no_pcp.host_prefix_tail_rows.empty());
}

}  // namespace
// TP=4/CP=4 head shards, on one device with four simulated CP ranks. Compare
// both PCP mixed-batch attend and plain decode row-offset views to full-head attention.
TEST_F(Dsv41MqaMetaTest, PcpDecodeTpSlicesMatchFullHeadReference) {
  constexpr size_t heads = 64, shards = 4, decode_heads = heads / shards, topk_width = 512;
  for (int ratio : {0, 1, 2}) {
    for (size_t prefill_rows : {size_t{5}, size_t{1}}) {
      SCOPED_TRACE(testing::Message() << "ratio=" << ratio << "prefill=" << prefill_rows);
      Init(ratio);
      std::vector<ForwardRequest> requests{Request(0, prefill_rows, {3}), Request(5, 1, {6}), Request(9, 1, {7})};
      const size_t rows = prefill_rows + 2;
      std::vector<uint16_t> q_host(rows * heads * kHeadDim), kv_host(rows * kHeadDim);
      std::vector<float> sink_host(heads);
      for (size_t h = 0; h < heads; ++h) sink_host[h] = static_cast<float>(h) / 64.f;
      for (size_t t = 0; t < rows; ++t) {
        for (size_t d = 0; d < kHeadDim; ++d) {
          kv_host[t * kHeadDim + d] = kunlun_host::Fp32ToBf16Rounded(static_cast<float>((t + d) % 7 + 1) / 8.f);
          for (size_t h = 0; h < heads; ++h)
            q_host[(t * heads + h) * kHeadDim + d] =
                kunlun_host::Fp32ToBf16Rounded(static_cast<float>((t + h + d) % 13 - 6.f) / 64.f);
        }
      }
      Tensor sink(LOCATION_DEVICE, TYPE_FP32, {heads});
      Tensor kv(LOCATION_DEVICE, TYPE_BF16, {rows, kHeadDim});
      Tensor topk(LOCATION_DEVICE, TYPE_INT32, {rows, topk_width});
      std::vector<int32_t> indices(rows * topk_width, -1);
      if (ratio > 0) {
        const size_t block_tokens = kBlockTokens / ratio;
        size_t row_offset = 0;
        for (const auto& request : requests) {
          const size_t query_rows = request.GetInputIdsLength();
          for (size_t t = 0; t < query_rows; ++t) {
            const size_t compressed_count = std::min<size_t>((request.kv_cached_token_num + t + 1) / ratio, topk_width);
            // Fill every visible compressed row; only unused top-k columns keep the -1 padding.
            for (size_t row = 0; row < compressed_count; ++row) {
              indices[(row_offset + t) * topk_width + row] = row / block_tokens * kPoolStride + row % block_tokens;
            }
          }
          row_offset += query_rows;
        }
      }
      Memcpy(sink.GetPtr<void>(), sink_host.data(), sink.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      Memcpy(topk.GetPtr<void>(), indices.data(), topk.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      auto reset_kv = [&] {
        Zero(swa_cache_tensor_);
        Memcpy(kv.GetPtr<void>(), kv_host.data(), kv.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      };
      FlashDsv4AttentionLayer full_attention, decode_attention;
      PagedDsv4AttentionLayer decode_paged;
      ASSERT_TRUE(full_attention
                      .Init(AttentionParameters(0, cos_sin_tensor_.GetPtr<void>(), PositionEncoding::ROPE, heads),
                            runtime_, context_, 0)
                      .OK());
      ASSERT_TRUE(
          decode_attention
              .Init(AttentionParameters(0, cos_sin_tensor_.GetPtr<void>(), PositionEncoding::ROPE, decode_heads),
                    runtime_, context_, 0)
              .OK());
      ASSERT_TRUE(
          decode_paged
              .Init(AttentionParameters(0, cos_sin_tensor_.GetPtr<void>(), PositionEncoding::ROPE, decode_heads),
                    runtime_, context_, 0)
              .OK());
      auto& batch = meta_.batch;
      Prepare(requests);
      Tensor full_q(LOCATION_DEVICE, TYPE_BF16, {rows, heads * kHeadDim});
      Tensor full_out(LOCATION_DEVICE, TYPE_BF16, {rows, heads * kHeadDim});
      reset_kv();
      Memcpy(full_q.GetPtr<void>(), q_host.data(), full_q.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      Dsv4AttentionInputs input;
      input.q = &full_q;
      input.kv = &kv;
      input.attn_sink = &sink;
      input.mqa_meta = &batch;
      if (ratio > 0) input.extra_indices = &topk;
      StreamSynchronize(context_->device->GetH2DStream());
      ASSERT_TRUE(full_attention.Forward(input, &full_out).OK());
      const auto reference = Download<uint16_t>(full_out);
      for (size_t rank = 0; rank < shards; ++rank) {
        SCOPED_TRACE(testing::Message() << "rank=" << rank);
        std::vector<int> local;
        for (size_t t = rank; t < prefill_rows; t += shards) local.push_back(t);
        meta_.PreparePcp(local, context_->device->GetH2DStream());
        reset_kv();
        Tensor local_q(LOCATION_DEVICE, TYPE_BF16, {local.size(), heads * kHeadDim});
        Tensor local_out(LOCATION_DEVICE, TYPE_BF16, {local.size(), heads * kHeadDim});
        Tensor local_topk(LOCATION_DEVICE, TYPE_INT32, {local.size(), topk_width});
        std::vector<uint16_t> local_values;
        std::vector<int32_t> local_indices;
        for (int t : local) {
          local_values.insert(local_values.end(), q_host.begin() + t * heads * kHeadDim,
                              q_host.begin() + (t + 1) * heads * kHeadDim);
          local_indices.insert(local_indices.end(), indices.begin() + t * topk_width,
                               indices.begin() + (t + 1) * topk_width);
        }
        if (!local.empty()) {
          Memcpy(local_q.GetPtr<void>(), local_values.data(), local_q.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
          Memcpy(local_topk.GetPtr<void>(), local_indices.data(), local_topk.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
        }
        input.q = &local_q;
        input.attn_sink = &sink;
        if (ratio > 0) input.extra_indices = &local_topk;
        StreamSynchronize(context_->device->GetH2DStream());
        ASSERT_TRUE(full_attention.ForwardPcpLocal(input, &local_out).OK());
        const auto prefill_result = Download<uint16_t>(local_out);
        for (size_t t = 0; t < local.size(); ++t)
          for (size_t d = 0; d < heads * kHeadDim; ++d)
            ASSERT_NEAR(kunlun_host::HalfToFp32<bfloat16>(prefill_result[t * heads * kHeadDim + d]),
                        kunlun_host::HalfToFp32<bfloat16>(reference[local[t] * heads * kHeadDim + d]), 0.02f);
        const size_t width = decode_heads * kHeadDim;
        Tensor decode_q(LOCATION_DEVICE, TYPE_BF16, {2, width});
        Tensor decode_out(LOCATION_DEVICE, TYPE_BF16, {2, width});
        Tensor decode_sink = sink.GetView({decode_heads}, rank * decode_heads);
        Tensor decode_topk = topk.GetView({2, topk_width}, prefill_rows * topk_width);
        std::vector<uint16_t> decode_values(2 * width);
        for (size_t t = 0; t < 2; ++t)
          std::copy_n(q_host.begin() + ((prefill_rows + t) * heads + rank * decode_heads) * kHeadDim, width,
                      decode_values.begin() + t * width);
        Memcpy(decode_q.GetPtr<void>(), decode_values.data(), decode_q.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
        input.q = &decode_q;
        input.attn_sink = &decode_sink;
        if (ratio > 0) input.extra_indices = &decode_topk;
        ASSERT_TRUE(decode_attention.ForwardPcpLocal(input, &decode_out, local.size(), false).OK());
        const auto pcp_result = Download<uint16_t>(decode_out);
        auto check = [&](const std::vector<uint16_t>& actual) {
          for (size_t t = 0; t < 2; ++t)
            for (size_t d = 0; d < width; ++d)
              ASSERT_NEAR(kunlun_host::HalfToFp32<bfloat16>(actual[t * width + d]),
                          kunlun_host::HalfToFp32<bfloat16>(
                              reference[(prefill_rows + t) * heads * kHeadDim + rank * width + d]),
                          0.02f);
        };
        check(pcp_result);
        // Plain decode also reads offset metadata without rebuilding the batch.
        reset_kv();
        Memcpy(decode_q.GetPtr<void>(), decode_values.data(), decode_q.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
        Tensor decode_kv = kv.GetView({2, kHeadDim}, prefill_rows * kHeadDim);
        input.kv = &decode_kv;
        ASSERT_TRUE(decode_paged.ForwardRows(input, &decode_out, prefill_rows).OK());
        check(Download<uint16_t>(decode_out));
        input.kv = &kv;
      }
    }
  }
}

}  // namespace ksana_llm
