/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/kunlun/dsv4_indexer_layer.h"
#include "layers/kunlun/dsv4_indexer_meta.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/position_encoding.h"
#include "test.h"

namespace ksana_llm {
namespace {

constexpr int kRows = 2, kHeads = 16, kHeadDim = 128, kRopeDim = 64;
constexpr int kTopk = 512, kKvLen = 640, kBlockSize = 8, kPages = kKvLen / kBlockSize;
constexpr int kAttnHeadDim = 512, kBlockStride = 25 * kBlockSize * kHeadDim;

template <typename Layer>
class Dsv4IndexerLayerTest : public testing::Test {
 protected:
  static constexpr bool kPrefill = std::is_same_v<Layer, FlashDsv4IndexerLayer>;
  using Params = std::conditional_t<kPrefill, FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams,
                                    PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams>;
  using BaseLayer = std::conditional_t<kPrefill, FlashSparseMlaIndexerLayer, PagedSparseMlaIndexerLayer>;

  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(1, 1, kRows, nullptr);
    InitLayer(2);
  }

  void InitLayer(uint32_t ratio, int width = 1, int stride_padding = 0) {
    stride_ = kBlockStride + stride_padding;
    RuntimeConfig config;
    config.inter_data_type = TYPE_BF16;
    config.max_batch_size = kRows;
    config.max_step_token_num = kRows * width;
    config.max_seq_len = 2 * ratio * kKvLen + 2;
    config.max_chunked_kv_tokens = kRows * config.max_seq_len;
    config.attn_backend_config.block_token_num = ratio * kBlockSize;
    config.attn_backend_config.block_size = stride_ * sizeof(uint16_t);
    cos_sin_ = Tensor(LOCATION_DEVICE, TYPE_FP32, {2, kRopeDim});
    RoPEScalingFactor scaling;
    scaling.type = "default";
    std::vector<std::any> params = {kHeads,
                                    kHeadDim,
                                    kRopeDim,
                                    kTopk,
                                    static_cast<int>(ratio * kBlockSize),
                                    128,
                                    ROPE,
                                    10000.0f,
                                    cos_sin_.GetPtr<void>(),
                                    scaling,
                                    kRows,
                                    2,
                                    1,
                                    2,
                                    true,
                                    std::string(),
                                    ratio,
                                    0,
                                    uint32_t{0},
                                    uint32_t{0}};
    if constexpr (!kPrefill) params.emplace_back(width);
    ASSERT_TRUE(layer_.Init(params, config, context_, 0).OK());
    auto workspace =
        std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_BYTES, std::vector<size_t>{layer_.GetWorkspaceSize()});
    MemsetAsync(workspace->GetPtr<void>(), 0xff, workspace->GetTotalBytes(),
                context_->device->GetPrimaryComputeStream());
    ASSERT_TRUE(layer_.SetWorkspaceBuffer(workspace).OK());
    BaseModelConfig model;
    model.size_per_head = kAttnHeadDim;
    owner_.Init(config, model, 2, 2 * kPages);
  }

  template <typename T>
  Tensor Upload(const std::vector<T>& values, DataType dtype, std::vector<size_t> shape = {}) {
    Tensor tensor(LOCATION_DEVICE, dtype, shape.empty() ? std::vector<size_t>{values.size()} : shape);
    Memcpy(tensor.GetPtr<void>(), values.data(), values.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE);
    return tensor;
  }

  // One fixture exercises both scoring paths with real request/chunk metadata.
  void CheckForward(uint32_t ratio, const std::vector<int32_t>& final_lens, const std::vector<int>& widths = {1, 1},
                    int split_q = 0, bool padded_table = false, int stride_padding = 0) {
    ASSERT_EQ(final_lens.size(), kRows);
    ASSERT_EQ(widths.size(), kRows);
    const size_t rows = widths[0] + widths[1];
    const int width = *std::max_element(widths.begin(), widths.end());
    InitLayer(ratio, width, stride_padding);
    if (split_q > 0) owner_.max_chunked_q_tokens_ = {static_cast<size_t>(split_q), static_cast<size_t>(split_q)};
    const size_t pages = padded_table ? 2 * kPages : kPages;
    std::vector<ForwardRequest> requests(kRows);
    std::vector<ForwardRequest*> request_ptrs;
    std::vector<int32_t> table(kRows * pages, -1), lengths, batch_indices;
    std::vector<uint16_t> query(rows * kHeads * kHeadDim, 0);
    // Include a leading unused block and a nonzero cache base; allocate only physical blocks.
    std::vector<uint16_t> cache_data((kRows * kPages + 1) * stride_ + kHeadDim, 0);
    for (int r = 0; r < kRows; ++r) {
      for (int p = 0; p < kPages; ++p) table[r * pages + p] = r * kPages + kPages - p;
      for (int token = 0; token < kKvLen; ++token) {
        const size_t offset =
            kHeadDim + table[r * pages + token / kBlockSize] * stride_ + (token % kBlockSize) * kHeadDim;
        // Opposite strict rankings reveal request-table mixing and future-token selection.
        const float value = (r == 0 ? token + 1 : kKvLen - token) / 128.0f;
        cache_data[offset + kHeadDim - kRopeDim + 1] = kunlun_host::Fp32ToHalf<float16>(value);
      }
      auto& request = requests[r];
      request.forwarding_tokens = std::make_shared<std::vector<int>>(std::max(final_lens[r], widths[r]), 0);
      request.kv_cached_token_num = request.forwarding_tokens->size() - widths[r];
      request.atb_kv_cache_base_blk_ids.assign(table.begin() + r * pages, table.begin() + (r + 1) * pages);
      request_ptrs.push_back(&request);
      for (int token = 0; token < widths[r]; ++token) {
        lengths.push_back(std::max(0, final_lens[r] - widths[r] + token + 1) / ratio);
        batch_indices.push_back(r);
      }
    }
    for (size_t row = 0; row < rows; ++row) {
      for (int head = 0; head < kHeads; ++head) {
        query[(row * kHeads + head) * kHeadDim + kHeadDim - kRopeDim] =
            kunlun_host::Fp32ToBf16Rounded(1.0f + row / 8.0f);
      }
    }
    Tensor q = Upload(query, TYPE_BF16, {rows, kHeads, kHeadDim});
    Tensor weights = Upload(std::vector<float>(rows * kHeads, 1.0f), TYPE_FP32, {rows, kHeads});
    Tensor cache = Upload(cache_data, TYPE_BF16);
    Dsv4IndexerBatchMeta meta;
    owner_.BindBatchViews(request_ptrs,
                          kPrefill ? Dsv4IndexerBatchMeta::Type::kPrefill : Dsv4IndexerBatchMeta::Type::kDecode, meta);
    owner_.Prepare(meta, context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetH2DStream());
    auto& ratio_meta = meta.ratio_metas[ratio - 1];
    // Zero-length rows are synthetic bypass inputs; real request rows always contain Q.
    if (std::find(final_lens.begin(), final_lens.end(), 0) != final_lens.end()) {
      ratio_meta.seq_lens_host = lengths;
      ratio_meta.seq_lens_tensor = Upload(lengths, TYPE_INT32);
      ratio_meta.max_seq_kv = *std::max_element(lengths.begin(), lengths.end());
    } else {
      ASSERT_EQ(ratio_meta.seq_lens_host, lengths);
    }
    meta.positions_tensor = Upload(std::vector<int64_t>(rows, 1), TYPE_INT64);
    auto* cache_ptrs = meta.layer_kv_cache_ptr_tensor.GetPtr<void*>();
    meta.layer_kv_cache_ptr_tensor.GetPtr<int64_t>()[0] = kRows * kPages + 1;
    cache_ptrs[1] = nullptr;
    cache_ptrs[3] = cache.GetPtr<uint16_t>() + kHeadDim;
    cache_ptrs[2] = cache_ptrs[4] = nullptr;
    if constexpr (!kPrefill) {
      if (ratio == 1) {
        // A merged call must succeed without the independent-query table.
        meta.expanded_block_table_tensor = Tensor{};
      }
    } else if (split_q > 0) {
      ASSERT_GT(ratio_meta.chunks.size(), 1u);
      for (auto& chunk : ratio_meta.chunks) {
        if (chunk.max_seq_kv <= kTopk) {
          // A skipped chunk must not read its LODs.
          MemsetAsync(ratio_meta.chunk_lod_tensor.GetPtr<int32_t>() + chunk.lod_offset, 0xff,
                      (ratio == 2 ? 3 : 2) * (chunk.request_num + 1) * sizeof(int32_t),
                      context_->device->GetPrimaryComputeStream());
        }
      }
    }
    const bool bypass = ratio_meta.max_seq_kv <= kTopk;
    if (bypass) {
      meta.positions_tensor = meta.layer_kv_cache_ptr_tensor = Tensor{};
      ratio_meta.chunks.clear();
    }
    Tensor guarded = Upload(std::vector<int32_t>(rows * kTopk + 2, -2), TYPE_INT32);
    Tensor output = guarded.GetView({rows, kTopk}, 1);
    Params params{};
    params.q = &q;
    params.weights = &weights;
    params.indexer_meta = &meta;
    const auto status = static_cast<BaseLayer&>(layer_).Forward(params, &output);
    ASSERT_TRUE(status.OK()) << status.ToString();
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<int32_t> actual(rows * kTopk + 2);
    Memcpy(actual.data(), guarded.GetPtr<void>(), guarded.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(actual.front(), -2);
    EXPECT_EQ(actual.back(), -2);
    for (size_t row = 0; row < rows; ++row) {
      std::vector<int32_t> expected(kTopk, -1);
      const int request = batch_indices[row], count = std::min(lengths[row], kTopk);
      for (int i = 0; i < count; ++i) {
        const int token = request == 0 && lengths[row] > kTopk ? lengths[row] - kTopk + i : i;
        expected[i] = table[request * pages + token / kBlockSize] * (stride_ / kAttnHeadDim) + token % kBlockSize;
      }
      std::vector<int32_t> selected(actual.begin() + 1 + row * kTopk, actual.begin() + 1 + (row + 1) * kTopk);
      if (lengths[row] > kTopk) {
        std::sort(selected.begin(), selected.end());
        std::sort(expected.begin(), expected.end());
      }
      EXPECT_EQ(selected, expected) << "query row " << row << " visible length " << lengths[row];
    }
    std::vector<float> scaled_weights(rows * kHeads);
    Memcpy(scaled_weights.data(), weights.GetPtr<void>(), weights.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (float value : scaled_weights) EXPECT_NEAR(value, bypass ? 1.0f : 1.0f / std::sqrt(kHeads * kHeadDim), 1e-6f);
    if (bypass) {
      std::vector<uint16_t> actual_query(query.size());
      Memcpy(actual_query.data(), q.GetPtr<void>(), q.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
      EXPECT_EQ(actual_query, query);
    }
  }

  std::shared_ptr<Context> context_;
  Tensor cos_sin_;
  Layer layer_;
  Dsv4IndexerMeta owner_;
  int stride_ = kBlockStride;
};

using IndexerLayers = testing::Types<FlashDsv4IndexerLayer, PagedDsv4IndexerLayer>;
TYPED_TEST_SUITE(Dsv4IndexerLayerTest, IndexerLayers);

TYPED_TEST(Dsv4IndexerLayerTest, SelectsTopkAndMapsCacheRows) {
  for (int32_t ratio : {1, 2}) this->CheckForward(ratio, {ratio * 3, ratio * kKvLen});
}

TYPED_TEST(Dsv4IndexerLayerTest, MapsShortRowsAndPreservesTopkBoundary) {
  for (int32_t ratio : {1, 2}) {
    for (const std::vector<int32_t>& lengths : {std::vector<int32_t>{0, 0}, {0, 3}, {3, kTopk}, {3, kTopk + 1}}) {
      SCOPED_TRACE(testing::Message() << "ratio=" << ratio << " lengths=" << lengths[0] << "," << lengths[1]);
      this->CheckForward(ratio, {ratio * lengths[0], ratio * lengths[1]});
    }
  }
}

using Dsv4FlashIndexerLayerTest = Dsv4IndexerLayerTest<FlashDsv4IndexerLayer>;
TEST_F(Dsv4FlashIndexerLayerTest, RaggedQueriesPreserveCausalTopkAcrossChunks) {
  for (int32_t ratio : {1, 2}) {
    for (int split_q : {0, 4}) {
      for (int odd = 0; odd < ratio; ++odd) {
        for (int first_length : {kTopk + 1, 600}) {
          SCOPED_TRACE(testing::Message() << "ratio=" << ratio << " split_q=" << split_q << " odd=" << odd
                                          << " first_length=" << first_length);
          CheckForward(ratio, {ratio * first_length + odd, ratio * kKvLen + odd}, {6, 3}, split_q);
        }
      }
    }
  }
}

TEST_F(Dsv4FlashIndexerLayerTest, SkipsShortChunksInMixedBucket) {
  for (int32_t ratio : {1, 2}) CheckForward(ratio, {ratio * kTopk, ratio * kKvLen}, {1, 1}, 1);
}

using Dsv4PagedIndexerLayerTest = Dsv4IndexerLayerTest<PagedDsv4IndexerLayer>;
TEST_F(Dsv4PagedIndexerLayerTest, MixedWidthsPreserveCausalTopkAndRequestTables) {
  for (int32_t ratio : {1, 2}) {
    for (const std::vector<int>& widths : {std::vector<int>{6, 6}, {6, 3}, {3, 1}, {1, 6}}) {
      for (bool padded : {false, true}) {
        for (int odd = 0; odd < ratio; ++odd) {
          SCOPED_TRACE(testing::Message() << "ratio=" << ratio << " widths=" << widths[0] << "," << widths[1]
                                          << " padded=" << padded << " odd=" << odd);
          CheckForward(ratio, {ratio * (kTopk + 1) + odd, ratio * kKvLen + odd}, widths, 0, padded);
        }
      }
    }
  }
}

TEST_F(Dsv4PagedIndexerLayerTest, ShortMultiTokenRowsBypassScoring) {
  for (int32_t ratio : {1, 2}) CheckForward(ratio, {ratio * kTopk, ratio * kTopk}, {2, 3});
}

TEST_F(Dsv4PagedIndexerLayerTest, C2DecodeHandlesPaddedStride) {
  CheckForward(2, {2 * (kTopk + 1) + 1, 2 * kKvLen}, {6, 3}, 0, true, kAttnHeadDim);
}

TYPED_TEST(Dsv4IndexerLayerTest, RejectsUnsupportedRatiosAndMissingMetadata) {
  for (uint32_t ratio : {0u, 3u, 4u}) EXPECT_THROW(this->InitLayer(ratio), std::runtime_error);
  typename TestFixture::Params params{};
  const Dsv4IndexerBatchMeta meta;
  params.indexer_meta = &meta;
  for (uint32_t ratio : {0u, 3u, 4u}) {
    this->layer_.compress_ratio_ = ratio;
    EXPECT_THROW(this->layer_.Forward(params, nullptr), std::runtime_error);
  }
  params.indexer_meta = nullptr;
  EXPECT_THROW(static_cast<typename TestFixture::BaseLayer&>(this->layer_).Forward(params, nullptr),
               std::runtime_error);
}

}  // namespace
}  // namespace ksana_llm
