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
constexpr int kTopk = 512, kKvLen = 640, kBlockSize = 64, kPages = kKvLen / kBlockSize;
constexpr int kAttnHeadDim = 512, kBlockStride = (kBlockSize + 1) * kAttnHeadDim;

template <typename Layer>
class Dsv4IndexerLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(1, 1, kRows, nullptr);
    InitLayer(2);
  }

  void InitLayer(uint32_t compress_ratio, int decode_width = 1) {
    compress_ratio_ = compress_ratio;
    RuntimeConfig config;
    config.inter_data_type = TYPE_BF16;
    config.max_step_token_num = kRows * decode_width;
    config.max_chunked_kv_tokens = kRows * kKvLen;
    config.max_seq_len = compress_ratio * kKvLen;
    config.attn_backend_config.block_size = kBlockStride * sizeof(uint16_t);
    cos_sin_ = Tensor(LOCATION_DEVICE, TYPE_FP32, {2, kRopeDim});
    RoPEScalingFactor scaling;
    scaling.type = "default";
    std::vector<std::any> params = {kHeads,
                                    kHeadDim,
                                    kRopeDim,
                                    kTopk,
                                    static_cast<int>(compress_ratio * kBlockSize),
                                    128,  // quant_block_size
                                    ROPE,
                                    10000.0f,
                                    cos_sin_.GetPtr<void>(),
                                    scaling,
                                    kRows,          // max_batch_size
                                    2,              // max_position_embeddings
                                    0,              // layer_index
                                    1,              // layer_num
                                    true,           // interleaved RoPE
                                    std::string(),  // scale_fmt
                                    compress_ratio,
                                    0,             // hierarchical_mode
                                    uint32_t{0},   // hierarchical_topk_blocks
                                    uint32_t{0}};  // hierarchical_block_size
    if constexpr (std::is_same_v<Layer, PagedDsv4IndexerLayer>) params.emplace_back(decode_width);
    ASSERT_TRUE(layer_.Init(params, config, context_, 0).OK());
    auto workspace =
        std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_BYTES, std::vector<size_t>{layer_.GetWorkspaceSize()});
    ASSERT_TRUE(layer_.SetWorkspaceBuffer(workspace).OK());
  }

  void CheckMultiTokenDecode(bool chunk_requests = false) {
    static_assert(std::is_same_v<Layer, PagedDsv4IndexerLayer>);
    constexpr int width = 6, rows = kRows * width;
    InitLayer(compress_ratio_, width);
    const int pages = chunk_requests ? 2 * kPages : kPages;
    const std::vector<int32_t> final_lens{static_cast<int32_t>(compress_ratio_ * (kTopk + 1)),
                                          static_cast<int32_t>(compress_ratio_ * kKvLen)};
    std::vector<int32_t> lengths, table(kRows * pages, -1), expanded(rows * pages);
    std::vector<uint16_t> query(rows * kHeads * kHeadDim, 0), cache_data(kRows * kPages * kBlockStride, 0);
    std::vector<float> head_weights(rows * kHeads);
    for (int r = 0; r < kRows; ++r) {
      for (int p = 0; p < kPages; ++p) table[r * pages + p] = r * kPages + kPages - 1 - p;
      for (int t = 0; t < kKvLen; ++t) {
        const size_t offset = table[r * pages + t / kBlockSize] * kBlockStride + (t % kBlockSize) * kHeadDim;
        // Opposite rankings on the two requests expose accidental table mixing.
        const float value = (r == 0 ? t + 1 : kKvLen - t) / 128.0f;
        cache_data[offset + kHeadDim - kRopeDim + 1] = kunlun_host::Fp32ToHalf<float16>(value);
      }
      for (int t = 0; t < width; ++t) {
        const int row = r * width + t;
        lengths.push_back((final_lens[r] - width + 1 + t) / compress_ratio_);
        std::copy_n(table.data() + r * pages, pages, expanded.data() + row * pages);
        for (int h = 0; h < kHeads; ++h) {
          query[(row * kHeads + h) * kHeadDim + kHeadDim - kRopeDim] = kunlun_host::Fp32ToBf16Rounded(1.0f + t / 8.0f);
          head_weights[row * kHeads + h] = 1.0f + row / 16.0f;
        }
      }
    }
    Tensor q = Upload(query, TYPE_BF16, {rows, kHeads, kHeadDim});
    Tensor weights = Upload(head_weights, TYPE_FP32, {rows, kHeads});
    Tensor cache = Upload(cache_data, TYPE_BF16, {kRows * kPages, kBlockStride});
    Tensor cache_ptr(LOCATION_HOST, TYPE_INT64, {3});
    cache_ptr.GetPtr<int64_t>()[0] = kRows * kPages;
    cache_ptr.GetPtr<void*>()[1] = cache.GetPtr<void>();
    cache_ptr.GetPtr<void*>()[2] = nullptr;
    Dsv4IndexerBatchMeta meta;
    meta.type = Dsv4IndexerBatchMeta::Type::kDecode;
    meta.token_num = rows;
    meta.extend_len = width;
    meta.attn_head_dim = kAttnHeadDim;
    meta.positions_tensor = Upload(std::vector<int64_t>(rows, 1), TYPE_INT64, {rows});
    meta.block_table_tensor = Upload(table, TYPE_INT32, {kRows, static_cast<size_t>(pages)});
    meta.request_seq_lens_host = final_lens;
    meta.request_seq_lens_tensor = Upload(final_lens, TYPE_INT32, {kRows});
    // No expanded table is supplied when C1 merging must succeed. Falling back
    // unexpectedly would fail rather than silently pass the same oracle.
    if (compress_ratio_ != 1) {
      meta.expanded_block_table_tensor = Upload(expanded, TYPE_INT32, {rows, static_cast<size_t>(pages)});
    }
    meta.layer_kv_cache_ptr_tensor = cache_ptr;
    auto& ratio_meta = meta.ratio_metas[compress_ratio_ - 1];
    ratio_meta.compress_ratio = compress_ratio_;
    ratio_meta.seq_lens_host = lengths;
    ratio_meta.seq_lens_tensor = Upload(lengths, TYPE_INT32, {rows});
    ratio_meta.max_seq_kv = *std::max_element(lengths.begin(), lengths.end());
    Tensor guarded_output = Upload(std::vector<int32_t>(rows * kTopk + 2, -2), TYPE_INT32, {rows * kTopk + 2});
    Tensor output = guarded_output.GetView({rows, kTopk}, 1);
    PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams params{};
    params.q = &q;
    params.weights = &weights;
    params.indexer_meta = &meta;
    const auto status = layer_.Forward(params, &output);
    ASSERT_TRUE(status.OK()) << status.ToString();
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<int32_t> actual(rows * kTopk + 2);
    Memcpy(actual.data(), guarded_output.GetPtr<void>(), guarded_output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(actual.front(), -2);
    EXPECT_EQ(actual.back(), -2);
    for (int row = 0; row < rows; ++row) {
      const int request = row / width, count = std::min(lengths[row], kTopk);
      std::vector<int32_t> expected(kTopk, -1);
      for (int i = 0; i < count; ++i) {
        const int token = request == 0 && lengths[row] > kTopk ? lengths[row] - kTopk + i : i;
        expected[i] = table[request * pages + token / kBlockSize] * (kBlockStride / kAttnHeadDim) + token % kBlockSize;
      }
      std::vector<int32_t> selected(actual.begin() + 1 + row * kTopk, actual.begin() + 1 + (row + 1) * kTopk);
      std::sort(selected.begin(), selected.end());
      std::sort(expected.begin(), expected.end());
      EXPECT_EQ(selected, expected) << "query row " << row << " visible length " << lengths[row];
    }
  }

  template <typename T>
  Tensor Upload(const std::vector<T>& values, DataType dtype, const std::vector<size_t>& shape) {
    Tensor tensor(LOCATION_DEVICE, dtype, shape);
    Memcpy(tensor.GetPtr<void>(), values.data(), values.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE);
    return tensor;
  }

  void CheckForward(const std::vector<int32_t>& lengths = {3, kKvLen}, bool split_chunks = false,
                    int64_t extend_len = 1) {
    std::vector<uint16_t> query(kRows * kHeads * kHeadDim, 0);
    for (int i = 0; i < kRows * kHeads; ++i) {
      query[i * kHeadDim + kHeadDim - kRopeDim] = kunlun_host::Fp32ToBf16Rounded(1.0f);
    }
    Tensor q = Upload(query, TYPE_BF16, {kRows, kHeads, kHeadDim});
    Tensor weights = Upload(std::vector<float>(kRows * kHeads, 1.0f), TYPE_FP32, {kRows, kHeads});
    Tensor positions = Upload<int64_t>({1, 1}, TYPE_INT64, {kRows});
    std::vector<int32_t> table(kRows * kPages);
    std::vector<uint16_t> cache_data(kRows * kPages * kBlockStride, 0);
    for (int r = 0; r < kRows; ++r) {
      for (int p = 0; p < kPages; ++p) table[r * kPages + p] = r * kPages + kPages - 1 - p;
      for (int t = 0; t < kKvLen; ++t) {
        const size_t offset = table[r * kPages + t / kBlockSize] * kBlockStride + t % kBlockSize * kHeadDim;
        // XBF16 uses the FP16 layout. After RoPE, only the last 512 visible keys have positive scores.
        cache_data[offset + kHeadDim - kRopeDim + 1] =
            kunlun_host::Fp32ToHalf<float16>(t >= lengths[r] - kTopk ? 2.0f : -2.0f);
      }
    }
    Tensor cache = Upload(cache_data, TYPE_BF16, {kRows * kPages, kBlockStride});
    Tensor cache_ptr(LOCATION_HOST, TYPE_INT64, {3});
    cache_ptr.GetPtr<int64_t>()[0] = kRows * kPages;
    cache_ptr.GetPtr<void*>()[1] = cache.GetPtr<void>();
    cache_ptr.GetPtr<void*>()[2] = nullptr;
    Tensor block_table = Upload(table, TYPE_INT32, {kRows, kPages});
    Tensor seq_lens = Upload(lengths, TYPE_INT32, {kRows});
    Tensor output = Upload(std::vector<int32_t>(kRows * kTopk, -2), TYPE_INT32, {kRows, kTopk});

    using Params = std::conditional_t<std::is_same_v<Layer, FlashDsv4IndexerLayer>,
                                      FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams,
                                      PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams>;
    Params params{};
    params.q = &q;
    params.weights = &weights;
    Dsv4IndexerBatchMeta meta;
    auto& ratio_meta = meta.ratio_metas[compress_ratio_ - 1];
    ratio_meta.compress_ratio = compress_ratio_;
    meta.token_num = kRows;
    meta.attn_head_dim = kAttnHeadDim;
    ratio_meta.max_seq_kv = *std::max_element(lengths.begin(), lengths.end());
    meta.positions_tensor = positions;
    meta.block_table_tensor = block_table;
    ratio_meta.seq_lens_tensor = seq_lens;
    ratio_meta.seq_lens_host = lengths;
    meta.layer_kv_cache_ptr_tensor = cache_ptr;
    if constexpr (std::is_same_v<Layer, FlashDsv4IndexerLayer>) {
      meta.batch_indices_tensor = Upload<int32_t>({0, 1}, TYPE_INT32, {kRows});
      ratio_meta.chunk_lod_host = split_chunks ? std::vector<int32_t>{0, 1, 0, lengths[0], 0, 1, 0, lengths[1]}
                                               : std::vector<int32_t>{0, 1, 2, 0, lengths[0], lengths[0] + lengths[1]};
      ratio_meta.chunk_lod_tensor = Upload(ratio_meta.chunk_lod_host, TYPE_INT32, {ratio_meta.chunk_lod_host.size()});
      for (int i = 0; i < (split_chunks ? kRows : 1); ++i) {
        Dsv4IndexerChunkMeta chunk;
        chunk.token_offset = chunk.first_request = i;
        chunk.token_num = chunk.request_num = split_chunks ? 1 : kRows;
        chunk.kv_num = split_chunks ? lengths[i] : lengths[0] + lengths[1];
        chunk.max_seq_q = 1;
        chunk.max_seq_kv = split_chunks ? lengths[i] : ratio_meta.max_seq_kv;
        chunk.lod_offset = i * 4;
        // Short chunks need no gather/logits LOD views.
        if (!split_chunks || chunk.max_seq_kv > kTopk) {
          chunk.q_lod_tensor = ratio_meta.chunk_lod_tensor.GetView({chunk.request_num + 1}, chunk.lod_offset);
          chunk.k_lod_tensor =
              ratio_meta.chunk_lod_tensor.GetView({chunk.request_num + 1}, chunk.lod_offset + chunk.request_num + 1);
        }
        ratio_meta.chunks.push_back(chunk);
      }
    } else {
      meta.type = Dsv4IndexerBatchMeta::Type::kDecode;
      meta.extend_len = extend_len;
      meta.block_table_tensor = block_table.GetView({kRows / static_cast<size_t>(extend_len), kPages});
    }
    if (ratio_meta.max_seq_kv <= kTopk) {
      // No query preparation or cache access is necessary for the identity selection.
      meta.positions_tensor = Tensor{};
      meta.layer_kv_cache_ptr_tensor = Tensor{};
      ratio_meta.chunks.clear();
    }
    params.indexer_meta = &meta;
    using BaseIndexerLayer = std::conditional_t<std::is_same_v<Layer, FlashDsv4IndexerLayer>,
                                                FlashSparseMlaIndexerLayer, PagedSparseMlaIndexerLayer>;
    BaseIndexerLayer& base_layer = layer_;
    ASSERT_TRUE(base_layer.Forward(params, &output).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    std::vector<int32_t> actual(kRows * kTopk), expected(actual.size(), -1);
    Memcpy(actual.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (int r = 0; r < kRows; ++r) {
      const int count = std::min(lengths[r], kTopk);
      for (int i = 0; i < count; ++i) {
        const int token = lengths[r] <= kTopk ? i : lengths[r] - kTopk + i;
        const int request = std::is_same_v<Layer, PagedDsv4IndexerLayer> ? r / extend_len : r;
        expected[r * kTopk + i] =
            table[request * kPages + token / kBlockSize] * (kBlockStride / kAttnHeadDim) + token % kBlockSize;
      }
      // Top-k order is unspecified; compare sorted cache rows.
      if (lengths[r] > kTopk) {
        std::sort(actual.begin() + r * kTopk, actual.begin() + r * kTopk + count);
        std::sort(expected.begin() + r * kTopk, expected.begin() + r * kTopk + count);
      }
    }
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_EQ(actual[i], expected[i]) << "row " << i / kTopk << " index " << i % kTopk;
    }

    std::vector<float> scaled_weights(kRows * kHeads);
    Memcpy(scaled_weights.data(), weights.GetPtr<void>(), weights.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    const bool skipped_logits = ratio_meta.max_seq_kv <= kTopk;
    for (float value : scaled_weights) {
      EXPECT_NEAR(value, skipped_logits ? 1.0f : 1.0f / std::sqrt(kHeads * kHeadDim), 1e-6f);
    }
    if (skipped_logits) {
      std::vector<uint16_t> actual_query(query.size());
      Memcpy(actual_query.data(), q.GetPtr<void>(), q.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
      EXPECT_EQ(actual_query, query);
    }
  }

  std::shared_ptr<Context> context_;
  Tensor cos_sin_;
  Layer layer_;
  uint32_t compress_ratio_ = 2;
};

using IndexerLayers = testing::Types<FlashDsv4IndexerLayer, PagedDsv4IndexerLayer>;
TYPED_TEST_SUITE(Dsv4IndexerLayerTest, IndexerLayers);

TYPED_TEST(Dsv4IndexerLayerTest, SelectsTopkAndMapsCacheRows) { this->CheckForward(); }

TYPED_TEST(Dsv4IndexerLayerTest, SelectsTopkAndMapsCacheRowsForC1) {
  this->InitLayer(1);
  this->CheckForward();
}

TYPED_TEST(Dsv4IndexerLayerTest, MapsShortRowsAndPreservesTopkBoundary) {
  for (uint32_t ratio : {1u, 2u}) {
    this->InitLayer(ratio);
    for (const std::vector<int32_t>& lengths : {std::vector<int32_t>{0, 0}, {0, 3}, {3, kTopk}, {3, kTopk + 1}}) {
      SCOPED_TRACE(testing::Message() << "ratio=" << ratio << " lengths=" << lengths[0] << "," << lengths[1]);
      this->CheckForward(lengths);
    }
  }
}

using Dsv4FlashIndexerLayerTest = Dsv4IndexerLayerTest<FlashDsv4IndexerLayer>;
TEST_F(Dsv4FlashIndexerLayerTest, SkipsShortChunksInMixedBucket) {
  for (uint32_t ratio : {1u, 2u}) {
    this->InitLayer(ratio);
    this->CheckForward({kTopk, kKvLen}, true);
  }
}

using Dsv4PagedIndexerLayerTest = Dsv4IndexerLayerTest<PagedDsv4IndexerLayer>;
TEST_F(Dsv4PagedIndexerLayerTest, MapsShortRowsForMultiTokenDecode) {
  for (uint32_t ratio : {1u, 2u}) {
    this->InitLayer(ratio);
    this->CheckForward({kTopk - 1, kTopk}, false, 2);
  }
}

TEST_F(Dsv4PagedIndexerLayerTest, MergedC1PreservesCausalTopkAndRequestTables) {
  InitLayer(1);
  CheckMultiTokenDecode();
}

TEST_F(Dsv4PagedIndexerLayerTest, MergedC1ChunksWholeRequestsWithinCacheSpan) {
  InitLayer(1);
  CheckMultiTokenDecode(true);
}

TEST_F(Dsv4PagedIndexerLayerTest, MultiTokenC2RetainsIndependentCompressedLengths) {
  InitLayer(2);
  CheckMultiTokenDecode();
}

TYPED_TEST(Dsv4IndexerLayerTest, RejectsCompressionRatiosWithoutMetadataDuringInit) {
  for (uint32_t ratio : {0u, 3u, 4u}) {
    SCOPED_TRACE(ratio);
    EXPECT_THROW(this->InitLayer(ratio), std::runtime_error);
  }
}

TYPED_TEST(Dsv4IndexerLayerTest, RejectsCompressionRatiosWithoutMetadataBeforeForward) {
  using Params = std::conditional_t<std::is_same_v<TypeParam, FlashDsv4IndexerLayer>,
                                    FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams,
                                    PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams>;
  Params params{};
  const Dsv4IndexerBatchMeta meta;
  params.indexer_meta = &meta;
  for (uint32_t ratio : {0u, 3u, 4u}) {
    SCOPED_TRACE(ratio);
    this->layer_.compress_ratio_ = ratio;
    // Reject before touching any query, output or ratio metadata tensors.
    EXPECT_THROW(this->layer_.Forward(params, nullptr), std::runtime_error);
  }
}

TYPED_TEST(Dsv4IndexerLayerTest, RejectsMissingBatchMetadata) {
  using BaseIndexerLayer = std::conditional_t<std::is_same_v<TypeParam, FlashDsv4IndexerLayer>,
                                              FlashSparseMlaIndexerLayer, PagedSparseMlaIndexerLayer>;
  using Params = std::conditional_t<std::is_same_v<TypeParam, FlashDsv4IndexerLayer>,
                                    FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams,
                                    PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams>;
  const Params params{};
  BaseIndexerLayer& base_layer = this->layer_;
  EXPECT_THROW(base_layer.Forward(params, nullptr), std::runtime_error);
}

}  // namespace
}  // namespace ksana_llm
