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

  void InitLayer(uint32_t compress_ratio) {
    compress_ratio_ = compress_ratio;
    RuntimeConfig config;
    config.inter_data_type = TYPE_BF16;
    config.max_step_token_num = kRows;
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
    if constexpr (std::is_same_v<Layer, PagedDsv4IndexerLayer>) params.emplace_back(1);
    ASSERT_TRUE(layer_.Init(params, config, context_, 0).OK());
    auto workspace =
        std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_BYTES, std::vector<size_t>{layer_.GetWorkspaceSize()});
    ASSERT_TRUE(layer_.SetWorkspaceBuffer(workspace).OK());
  }

  template <typename T>
  Tensor Upload(const std::vector<T>& values, DataType dtype, const std::vector<size_t>& shape) {
    Tensor tensor(LOCATION_DEVICE, dtype, shape);
    Memcpy(tensor.GetPtr<void>(), values.data(), values.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE);
    return tensor;
  }

  void CheckForward() {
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
        // XBF16 uses the FP16 layout. After RoPE, only the last 512 keys have positive scores.
        cache_data[offset + kHeadDim - kRopeDim + 1] =
            kunlun_host::Fp32ToHalf<float16>(t >= kKvLen - kTopk ? 2.0f : -2.0f);
      }
    }
    Tensor cache = Upload(cache_data, TYPE_BF16, {kRows * kPages, kBlockStride});
    Tensor cache_ptr(LOCATION_HOST, TYPE_INT64, {3});
    cache_ptr.GetPtr<int64_t>()[0] = kRows * kPages;
    cache_ptr.GetPtr<void*>()[1] = cache.GetPtr<void>();
    cache_ptr.GetPtr<void*>()[2] = nullptr;
    Tensor block_table = Upload(table, TYPE_INT32, {kRows, kPages});
    const std::vector<int32_t> lengths = {3, kKvLen};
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
    ratio_meta.max_seq_kv = kKvLen;
    meta.positions_tensor = positions;
    meta.block_table_tensor = block_table;
    ratio_meta.seq_lens_tensor = seq_lens;
    ratio_meta.seq_lens_host = lengths;
    meta.layer_kv_cache_ptr_tensor = cache_ptr;
    if constexpr (std::is_same_v<Layer, FlashDsv4IndexerLayer>) {
      meta.batch_indices_tensor = Upload<int32_t>({0, 1}, TYPE_INT32, {kRows});
      ratio_meta.chunk_lod_host = {0, 1, 2, 0, 3, 3 + kKvLen};
      ratio_meta.chunk_lod_tensor = Upload(ratio_meta.chunk_lod_host, TYPE_INT32, {ratio_meta.chunk_lod_host.size()});
      Dsv4IndexerChunkMeta chunk;
      chunk.token_num = kRows;
      chunk.kv_num = 3 + kKvLen;
      chunk.max_seq_q = 1;
      chunk.max_seq_kv = kKvLen;
      chunk.request_num = kRows;
      chunk.q_lod_tensor = ratio_meta.chunk_lod_tensor.GetView({kRows + 1});
      chunk.k_lod_tensor = ratio_meta.chunk_lod_tensor.GetView({kRows + 1}, kRows + 1);
      ratio_meta.chunks.push_back(chunk);
    } else {
      meta.type = Dsv4IndexerBatchMeta::Type::kDecode;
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
        const int token = r == 0 ? i : kKvLen - kTopk + i;
        expected[r * kTopk + i] =
            table[r * kPages + token / kBlockSize] * (kBlockStride / kAttnHeadDim) + token % kBlockSize;
      }
      // Top-k order is unspecified; compare sorted cache rows.
      std::sort(actual.begin() + r * kTopk, actual.begin() + r * kTopk + count);
      std::sort(expected.begin() + r * kTopk, expected.begin() + r * kTopk + count);
    }
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_EQ(actual[i], expected[i]) << "row " << i / kTopk << " index " << i % kTopk;
    }

    std::vector<float> scaled_weights(kRows * kHeads);
    Memcpy(scaled_weights.data(), weights.GetPtr<void>(), weights.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (float value : scaled_weights) EXPECT_NEAR(value, 1.0f / std::sqrt(kHeads * kHeadDim), 1e-6f);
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
