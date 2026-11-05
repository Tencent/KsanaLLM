/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/kunlun/dsv4_indexer_meta.h"

#include <algorithm>
#include <cstdlib>
#include <string>

#include "device/device_context.h"
#include "device/kunlun/xpu_utils.h"
#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/base/attention_meta/indexer_attention_meta_builder.h"
#include "test.h"

namespace ksana_llm {
namespace {

struct LegacyChunkMeta {
  std::vector<int32_t> packed;
  std::vector<size_t> offsets{0};
};

// Frozen packing logic from PrepareKunlunChunkMeta before f23e0778. The input
// Q boundaries/KV ranges still come from the standard PrepareFlashIndexer,
// independently of Dsv4IndexerMeta::PrepareChunks. Each packed chunk contains
// Q LOD, K LOD, then request ids; offsets delimit those variable-length records.
LegacyChunkMeta PackLegacyChunkMeta(const IndexerAttentionMeta& meta, const IndexerSharedAttentionMeta& shared) {
  const auto* q_starts = shared.chunk_token_starts_host.GetPtr<int32_t>();
  const auto* kv_ranges = shared.chunk_kv_token_ranges_host.GetPtr<int32_t>();
  LegacyChunkMeta result;
  auto& packed = result.packed;
  const size_t chunks = shared.chunk_token_starts_host.shape[0] - 1;
  for (size_t c = 0; c < chunks; ++c) {
    const int q_start = q_starts[c];
    const int q_end = q_starts[c + 1];
    const size_t q_lod_offset = packed.size();
    packed.push_back(0);
    for (int row = q_start; row < q_end;) {
      const int request = meta.batch_indices_host[row];
      do {
        ++row;
      } while (row < q_end && meta.batch_indices_host[row] == request);
      packed.push_back(row - q_start);
    }
    const size_t requests = packed.size() - q_lod_offset - 1;
    const size_t k_lod_offset = packed.size();
    packed.push_back(0);
    for (size_t r = 0; r < requests; ++r) {
      const int request = meta.batch_indices_host[q_start + packed[q_lod_offset + r]];
      const size_t request_start = meta.compressed_seq_len_offset_host[request];
      const size_t request_end = meta.compressed_seq_len_offset_host[request + 1];
      KLLM_CHECK(request_start >= static_cast<size_t>(kv_ranges[2 * c]));
      const size_t k_end = std::min(request_end, static_cast<size_t>(kv_ranges[2 * c + 1]));
      KLLM_CHECK(k_end >= request_start);
      packed.push_back(packed.back() + static_cast<int32_t>(k_end - request_start));
    }
    KLLM_CHECK(packed[k_lod_offset + requests] == kv_ranges[2 * c + 1] - kv_ranges[2 * c]);
    for (size_t r = 0; r < requests; ++r) {
      packed.push_back(meta.batch_indices_host[q_start + packed[q_lod_offset + r]]);
    }
    result.offsets.push_back(packed.size());
  }
  return result;
}

class Dsv4IndexerMetaTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    runtime_.max_batch_size = 16;
    runtime_.max_step_token_num = 256;
    runtime_.max_seq_len = 8192;
    runtime_.max_chunked_kv_tokens = 100;
    runtime_.attn_backend_config.block_token_num = 16;
    model_.size_per_head = 512;
    owner_.Init(runtime_, model_, 2, 3);
  }

  ForwardRequest Request(int prefix, int extend, std::vector<int> blocks = {7, 2, 11}) {
    ForwardRequest request;
    request.forwarding_tokens = std::make_shared<std::vector<int>>(prefix + extend, 0);
    request.kv_cached_token_num = prefix;
    request.atb_kv_cache_base_blk_ids = std::move(blocks);
    request.force_flash_attention = true;
    return request;
  }

  void Prepare(Dsv4IndexerBatchMeta& meta) {
    owner_.Prepare(meta, context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetH2DStream());
  }

  void ExpectStandardRouting(const std::vector<ForwardRequest>& requests, uint32_t dp_group,
                             const Dsv4IndexerBatchMeta& prefill, const std::vector<Dsv4IndexerBatchMeta>& decode) {
    AttentionMetaCreator::Config config{
        model_, runtime_, 2, 3, runtime_.max_step_token_num, GetDecodeTokenNumThreshold(), false, 0};
    AttentionMetaCreator creator(config);
    StandardSharedAttentionMeta shared;
    const auto expected = creator.BuildAttentionMetas(requests, dp_group, shared);
    EXPECT_EQ(prefill.requests, expected.flash_meta->dp_reqs);
    EXPECT_EQ(prefill.token_num, expected.flash_meta->total_dp_input_ids_len);
    ASSERT_EQ(decode.size(), expected.page_metas.size());
    for (size_t i = 0; i < decode.size(); ++i) {
      EXPECT_EQ(decode[i].requests, expected.page_metas[i]->dp_reqs);
      EXPECT_EQ(decode[i].extend_len, expected.page_metas[i]->q_seq_len);
      EXPECT_EQ(decode[i].token_num, expected.page_metas[i]->total_dp_input_ids_len);
      EXPECT_EQ(decode[i].dcp_mtp_token_index, expected.page_metas[i]->dcp_mtp_token_index);
    }
  }

  template <typename T>
  std::vector<T> Read(const Tensor& tensor) {
    std::vector<T> result(tensor.GetElementNumber());
    Memcpy(result.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    return result;
  }

  void PrepareAndExpectLegacyChunkLods(std::vector<ForwardRequest>& requests, Dsv4IndexerBatchMeta& meta,
                                       std::array<size_t, 2> lod_offsets = {0, 0}) {
    const size_t capacity = 4 * runtime_.max_step_token_num + 2 * runtime_.max_batch_size + 2;
    constexpr int32_t kCanary = 0x5a5a5a5a;
    // Surround the advertised capacity with guard words, and initialize the
    // unused region too: an upload must only overwrite its bound batch view.
    for (size_t i = 0; i < guarded_chunk_lod_.size(); ++i) {
      guarded_chunk_lod_[i] = Tensor(LOCATION_DEVICE, TYPE_INT32, {capacity + 2});
      const std::vector<int32_t> initial(capacity + 2, kCanary);
      Memcpy(guarded_chunk_lod_[i].GetPtr<void>(), initial.data(), initial.size() * sizeof(int32_t),
             MEMCPY_HOST_TO_DEVICE);
      owner_.ratio_storage_[i].chunk_lod_tensor = guarded_chunk_lod_[i].GetView({lod_offsets[i]}, 1);
    }
    std::vector<Dsv4IndexerBatchMeta> decode;
    owner_.Partition(requests, 0, meta, decode);
    ASSERT_TRUE(decode.empty());
    Prepare(meta);

    const std::vector<std::string> cache_types;
    const std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> cache_offsets;
    Event unused_event;
    AttentionBuilderConfig config{model_, runtime_, false,        false,       0, 0, 0, cache_types, cache_offsets, 0,
                                  0,      context_, unused_event, unused_event};
    FlashAttentionMeta flash;
    for (auto& request : requests) {
      flash.dp_reqs.push_back(&request);
      flash.total_dp_input_ids_len += request.GetInputIdsLength();
    }
    for (size_t i = 0; i < meta.ratio_metas.size(); ++i) {
      const auto& ratio_meta = meta.ratio_metas[i];
      SCOPED_TRACE(ratio_meta.compress_ratio);
      // The legacy builder sized its chunk scratch by batch size. Reserve one
      // slot per token here so a single request can span more chunks than that.
      auto legacy_runtime = runtime_;
      legacy_runtime.max_batch_size = runtime_.max_step_token_num;
      legacy_runtime.parallel_basic_config.attn_tensor_parallel_size = 1;
      IndexerSharedAttentionMeta shared;
      shared.InitCore(legacy_runtime, 0, ratio_meta.compress_ratio);
      shared.max_chunked_q_tokens = owner_.max_chunked_q_tokens_[i];
      shared.ResetCursor();
      IndexerAttentionMeta legacy_meta;
      PrepareFlashIndexer(legacy_meta, shared, flash, config);
      StreamSynchronize(context_->device->GetH2DStream());
      const auto legacy = PackLegacyChunkMeta(legacy_meta, shared);
      ASSERT_EQ(ratio_meta.chunks.size() + 1, legacy.offsets.size());
      std::vector<int32_t> expanded_lod;
      for (size_t c = 0; c < ratio_meta.chunks.size(); ++c) {
        SCOPED_TRACE(c);
        const auto& chunk = ratio_meta.chunks[c];
        const size_t begin = legacy.offsets[c];
        const size_t record_size = legacy.offsets[c + 1] - begin;
        ASSERT_GE(record_size, 5u);
        ASSERT_EQ((record_size - 2) % 3, 0u);
        const size_t request_num = (record_size - 2) / 3;
        const size_t k_begin = begin + request_num + 1;
        const size_t ids_begin = k_begin + request_num + 1;
        const std::vector<int32_t> q_lod(legacy.packed.begin() + begin, legacy.packed.begin() + k_begin);
        const std::vector<int32_t> k_lod(legacy.packed.begin() + k_begin, legacy.packed.begin() + ids_begin);
        ASSERT_EQ(chunk.request_num, request_num);
        EXPECT_EQ(chunk.first_request, legacy.packed[ids_begin]);
        for (size_t r = 0; r < request_num; ++r) EXPECT_EQ(chunk.first_request + r, legacy.packed[ids_begin + r]);
        EXPECT_EQ(chunk.token_offset, shared.chunk_token_starts_host.GetPtr<int32_t>()[c]);
        EXPECT_EQ(q_lod.front(), 0);
        EXPECT_EQ(k_lod.front(), 0);
        EXPECT_EQ(chunk.token_num, q_lod.back());
        EXPECT_EQ(chunk.kv_num, k_lod.back());
        EXPECT_LE(chunk.token_num, owner_.max_chunked_q_tokens_[i]);
        EXPECT_LE(chunk.kv_num, runtime_.max_chunked_kv_tokens);
        EXPECT_EQ(chunk.lod_offset, expanded_lod.size());
        ASSERT_LE(chunk.lod_offset + 2 * (request_num + 1), ratio_meta.chunk_lod_host.size());
        EXPECT_EQ(chunk.q_lod_tensor.GetPtr<int32_t>(),
                  ratio_meta.chunk_lod_tensor.GetPtr<int32_t>() + chunk.lod_offset);
        EXPECT_EQ(chunk.k_lod_tensor.GetPtr<int32_t>(),
                  ratio_meta.chunk_lod_tensor.GetPtr<int32_t>() + chunk.lod_offset + request_num + 1);
        EXPECT_EQ(chunk.q_lod_tensor.GetElementNumber(), request_num + 1);
        EXPECT_EQ(chunk.k_lod_tensor.GetElementNumber(), request_num + 1);
        EXPECT_EQ(Read<int32_t>(chunk.q_lod_tensor), q_lod);
        EXPECT_EQ(Read<int32_t>(chunk.k_lod_tensor), k_lod);
        expanded_lod.insert(expanded_lod.end(), q_lod.begin(), q_lod.end());
        expanded_lod.insert(expanded_lod.end(), k_lod.begin(), k_lod.end());
      }
      EXPECT_EQ(ratio_meta.chunk_lod_host, expanded_lod);
      EXPECT_EQ(Read<int32_t>(ratio_meta.chunk_lod_tensor), expanded_lod);
      EXPECT_EQ(ratio_meta.chunk_lod_tensor.GetElementNumber(), expanded_lod.size());
      ASSERT_LE(lod_offsets[i] + expanded_lod.size(), capacity);
      EXPECT_EQ(owner_.ratio_storage_[i].chunk_lod_tensor.shape[0], lod_offsets[i] + expanded_lod.size());
      std::vector<int32_t> guarded_expected(capacity + 2, kCanary);
      std::copy(expanded_lod.begin(), expanded_lod.end(), guarded_expected.begin() + 1 + lod_offsets[i]);
      EXPECT_EQ(Read<int32_t>(guarded_chunk_lod_[i]), guarded_expected);
    }
  }

  std::shared_ptr<Context> context_;
  RuntimeConfig runtime_;
  BaseModelConfig model_;
  Dsv4IndexerMeta owner_;
  std::array<Tensor, 2> guarded_chunk_lod_;
};

TEST_F(Dsv4IndexerMetaTest, SingleRequestSpanningChunksMatchesLegacyPackedLod) {
  runtime_.max_batch_size = 1;
  runtime_.max_step_token_num = 13;
  owner_.Init(runtime_, model_, 2, 3);
  // Keep the token allocation at the full step size while forcing small chunks.
  owner_.max_chunked_q_tokens_ = {4, 4};
  std::vector<ForwardRequest> requests{Request(3, 13)};
  Dsv4IndexerBatchMeta meta;
  PrepareAndExpectLegacyChunkLods(requests, meta);
  for (const auto& ratio_meta : meta.ratio_metas) {
    const int32_t ratio = ratio_meta.compress_ratio;
    ASSERT_EQ(ratio_meta.chunks.size(), 4u);
    EXPECT_EQ(ratio_meta.chunk_lod_host, (std::vector<int32_t>{0, 4, 0, 7 / ratio, 0, 4, 0, 11 / ratio, 0, 4, 0,
                                                               15 / ratio, 0, 1, 0, 16 / ratio}));
  }
}

TEST_F(Dsv4IndexerMetaTest, MultipleRequestsInOneChunkMatchLegacyPackedLod) {
  runtime_.max_batch_size = 3;
  runtime_.max_step_token_num = 8;
  owner_.Init(runtime_, model_, 2, 3);
  std::vector<ForwardRequest> requests{Request(0, 1), Request(3, 3), Request(0, 4)};
  Dsv4IndexerBatchMeta meta;
  PrepareAndExpectLegacyChunkLods(requests, meta);
  for (const auto& ratio_meta : meta.ratio_metas) {
    ASSERT_EQ(ratio_meta.chunks.size(), 1u);
    EXPECT_EQ(ratio_meta.chunks[0].request_num, 3u);
  }
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host, (std::vector<int32_t>{0, 1, 4, 8, 0, 1, 7, 11}));
  // The first request contributes Q but has no complete C2 KV pair.
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host, (std::vector<int32_t>{0, 1, 4, 8, 0, 0, 3, 5}));
}

TEST_F(Dsv4IndexerMetaTest, KvTruncatedChunksMatchLegacyPackedLod) {
  runtime_.max_batch_size = 2;
  runtime_.max_step_token_num = 14;
  runtime_.max_chunked_kv_tokens = 12;
  owner_.Init(runtime_, model_, 2, 3);
  std::vector<ForwardRequest> requests{Request(2, 4), Request(0, 10)};
  Dsv4IndexerBatchMeta meta;
  PrepareAndExpectLegacyChunkLods(requests, meta);
  ASSERT_EQ(meta.ratio_metas[0].chunks.size(), 2u);
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host, (std::vector<int32_t>{0, 4, 10, 0, 6, 12, 0, 4, 0, 10}));
  ASSERT_EQ(meta.ratio_metas[1].chunks.size(), 1u);
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host, (std::vector<int32_t>{0, 4, 14, 0, 3, 8}));
}

TEST_F(Dsv4IndexerMetaTest, FullBatchChunkLodUploadEndsAtCapacityWithoutOverwritingGuards) {
  runtime_.max_batch_size = 32;
  runtime_.max_step_token_num = 32;
  runtime_.max_chunked_kv_tokens = 8;
  owner_.Init(runtime_, model_, 2, 3);
  std::vector<ForwardRequest> requests;
  for (int r = 0; r < runtime_.max_batch_size; ++r) requests.push_back(Request(7, 1));
  // C1 uses one chunk per token (4 ints); C2 packs two requests per chunk
  // (6 ints). Place their last K endpoints at capacity.
  const size_t capacity = 4 * runtime_.max_step_token_num + 2 * runtime_.max_batch_size + 2;
  Dsv4IndexerBatchMeta meta;
  PrepareAndExpectLegacyChunkLods(requests, meta, {capacity - 4 * requests.size(), capacity - 3 * requests.size()});
  ASSERT_EQ(meta.ratio_metas[0].chunks.size(), 32u);
  ASSERT_EQ(meta.ratio_metas[1].chunks.size(), 16u);
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host.size(), 128u);
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host.size(), 96u);
  for (const auto& storage : owner_.ratio_storage_) EXPECT_EQ(storage.chunk_lod_tensor.shape[0], capacity);
}

TEST_F(Dsv4IndexerMetaTest, PartitionMixedBatchMatchesStandardRoutingAndPreservesViews) {
  std::vector<ForwardRequest> requests{Request(2, 3), Request(5, 4), Request(1, 3), Request(2, 4, {4}),
                                       Request(0, 2), Request(7, 2), Request(3, 1)};
  requests[0].force_flash_attention = true;
  requests[2].attn_dp_group_id = 1;
  for (size_t i : {1u, 2u, 3u, 5u, 6u}) requests[i].kv_from_remote = true;
  Dsv4IndexerBatchMeta prefill;
  std::vector<Dsv4IndexerBatchMeta> decode;
  owner_.Partition(requests, 0, prefill, decode);
  ExpectStandardRouting(requests, 0, prefill, decode);
  ASSERT_EQ(decode.size(), 3u);
  EXPECT_EQ(decode[0].extend_len, 4u);
  EXPECT_EQ(decode[1].extend_len, 2u);
  EXPECT_EQ(decode[2].extend_len, 1u);
  owner_.Prepare(prefill, context_->device->GetH2DStream());
  for (auto& meta : decode) owner_.Prepare(meta, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(Read<int64_t>(prefill.positions_tensor), (std::vector<int64_t>{2, 3, 4, 0, 1}));
  EXPECT_EQ(Read<int64_t>(decode[0].positions_tensor), (std::vector<int64_t>{5, 6, 7, 8, 2, 3, 4, 5}));
  EXPECT_EQ(Read<int64_t>(decode[1].positions_tensor), (std::vector<int64_t>{7, 8}));
  EXPECT_EQ(Read<int64_t>(decode[2].positions_tensor), (std::vector<int64_t>{3}));
  for (const auto& meta : decode) {
    for (const auto& ratio : meta.ratio_metas) EXPECT_EQ(Read<int32_t>(ratio.seq_lens_tensor), ratio.seq_lens_host);
    EXPECT_EQ(meta.layer_kv_cache_ptr_tensor.GetPtr<void>(), prefill.layer_kv_cache_ptr_tensor.GetPtr<void>());
  }

  const auto* first_ptr = prefill.positions_tensor.GetPtr<void>();
  owner_.ResetCursor();
  owner_.Partition(requests, 1, prefill, decode);
  ExpectStandardRouting(requests, 1, prefill, decode);
  ASSERT_EQ(decode.size(), 1u);
  EXPECT_TRUE(prefill.requests.empty());
  EXPECT_EQ(decode[0].positions_tensor.GetPtr<void>(), first_ptr);
}

TEST_F(Dsv4IndexerMetaTest, PartitionDcpMtpMatchesRequestMajorSingleTokenBuckets) {
  runtime_.parallel_basic_config.dcp_size = 2;
  runtime_.max_batch_size = 3;
  owner_.Init(runtime_, model_, 2, 3);
  std::vector<ForwardRequest> requests{Request(5, 3), Request(2, 2, {4}), Request(7, 1)};
  for (auto& request : requests) request.kv_from_remote = true;
  Dsv4IndexerBatchMeta prefill;
  std::vector<Dsv4IndexerBatchMeta> decode;
  owner_.Partition(requests, 0, prefill, decode);
  ExpectStandardRouting(requests, 0, prefill, decode);
  ASSERT_EQ(decode.size(), 5u);
  for (auto& meta : decode) owner_.Prepare(meta, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());
  const std::vector<std::vector<int64_t>> positions{{5}, {6}, {7}, {2}, {3, 7}};
  for (size_t i = 0; i < decode.size(); ++i) {
    EXPECT_EQ(Read<int64_t>(decode[i].positions_tensor), positions[i]);
    EXPECT_EQ(decode[i].extend_len, 1u);
    EXPECT_EQ(decode[i].expanded_block_table_tensor.GetElementNumber(), 0u);
    EXPECT_EQ(decode[i].request_seq_lens_tensor.GetElementNumber(), 0u);
    EXPECT_TRUE(decode[i].request_seq_lens_host.empty());
    for (const auto& ratio : decode[i].ratio_metas) {
      std::vector<int32_t> lengths;
      for (const auto pos : positions[i]) lengths.push_back((pos + 1) / ratio.compress_ratio);
      EXPECT_EQ(Read<int32_t>(ratio.seq_lens_tensor), lengths);
    }
  }
}

TEST_F(Dsv4IndexerMetaTest, PartitionEmptyBatchClearsBucketsAndRetainsCacheView) {
  std::vector<ForwardRequest> requests{Request(3, 1)};
  requests[0].kv_from_remote = true;
  Dsv4IndexerBatchMeta prefill;
  std::vector<Dsv4IndexerBatchMeta> decode;
  owner_.Partition(requests, 0, prefill, decode);
  ExpectStandardRouting(requests, 0, prefill, decode);
  ASSERT_EQ(decode.size(), 1u);
  const auto* cache_ptr = decode[0].layer_kv_cache_ptr_tensor.GetPtr<void>();
  EXPECT_EQ(prefill.layer_kv_cache_ptr_tensor.GetPtr<void>(), cache_ptr);

  owner_.ResetCursor();
  owner_.Partition(std::vector<ForwardRequest>{}, 0, prefill, decode);
  ExpectStandardRouting({}, 0, prefill, decode);
  EXPECT_TRUE(decode.empty());
  EXPECT_EQ(prefill.token_num, 0u);
  EXPECT_EQ(prefill.layer_kv_cache_ptr_tensor.GetPtr<void>(), cache_ptr);
}

TEST_F(Dsv4IndexerMetaTest, ZeroCompressedRequestRetainsQueryLod) {
  std::vector<ForwardRequest> requests{Request(0, 1), Request(0, 3)};
  Dsv4IndexerBatchMeta meta;
  std::vector<Dsv4IndexerBatchMeta> paged;
  owner_.Partition(requests, 0, meta, paged);
  Prepare(meta);
  const auto& c1 = meta.ratio_metas[0];
  const auto& c2 = meta.ratio_metas[1];
  ASSERT_EQ(c2.chunks.size(), 1u);
  EXPECT_EQ(c1.seq_lens_host, (std::vector<int32_t>{1, 1, 2, 3}));
  EXPECT_EQ(c2.chunk_lod_host, (std::vector<int32_t>{0, 1, 4, 0, 0, 1}));
  EXPECT_EQ(c2.seq_lens_host, (std::vector<int32_t>{0, 0, 1, 1}));
  EXPECT_EQ(Read<int32_t>(c1.seq_lens_tensor), c1.seq_lens_host);
  EXPECT_EQ(Read<int32_t>(c2.chunk_lod_tensor), c2.chunk_lod_host);
  EXPECT_EQ(Read<int32_t>(meta.batch_indices_tensor), (std::vector<int32_t>{0, 1, 1, 1}));
  EXPECT_EQ(Read<int64_t>(meta.positions_tensor), (std::vector<int64_t>{0, 0, 1, 2}));
}

TEST_F(Dsv4IndexerMetaTest, QuerySplitRetainsFullPrefixAndClosesBeforeNextRequest) {
  // Force the same Q limit that the layer uses, without large logits allocations.
  const char* previous = std::getenv("KLLM_INDEXER_MAX_CHUNKED_Q_SIZE");
  const std::string saved = previous ? previous : "";
  setenv("KLLM_INDEXER_MAX_CHUNKED_Q_SIZE", "12", 1);
  owner_.Init(runtime_, model_, 2, 3);
  if (previous)
    setenv("KLLM_INDEXER_MAX_CHUNKED_Q_SIZE", saved.c_str(), 1);
  else
    unsetenv("KLLM_INDEXER_MAX_CHUNKED_Q_SIZE");

  std::vector<ForwardRequest> requests{Request(0, 12), Request(6, 3)};
  Dsv4IndexerBatchMeta meta;
  std::vector<Dsv4IndexerBatchMeta> paged;
  owner_.Partition(requests, 0, meta, paged);
  Prepare(meta);
  for (const auto& ratio_meta : meta.ratio_metas) {
    const auto ratio = ratio_meta.compress_ratio;
    ASSERT_EQ(ratio_meta.chunks.size(), 2u);
    EXPECT_EQ(ratio_meta.chunk_lod_host,
              (std::vector<int32_t>{0, 12, 0, int32_t(12 / ratio), 0, 3, 0, int32_t(9 / ratio)}));
    EXPECT_EQ(ratio_meta.chunks[1].first_request, 1u);
    EXPECT_EQ(ratio_meta.chunks[1].token_offset, 12u);
  }

  owner_.ResetCursor();
  requests = {Request(4, 20)};
  owner_.Partition(requests, 0, meta, paged);
  Prepare(meta);
  for (const auto& ratio_meta : meta.ratio_metas) {
    const auto ratio = ratio_meta.compress_ratio;
    ASSERT_EQ(ratio_meta.chunks.size(), 2u);
    EXPECT_EQ(ratio_meta.chunk_lod_host,
              (std::vector<int32_t>{0, 12, 0, int32_t(16 / ratio), 0, 8, 0, int32_t(24 / ratio)}));
    EXPECT_EQ(Read<int32_t>(ratio_meta.chunk_lod_tensor), ratio_meta.chunk_lod_host);
  }
}

TEST_F(Dsv4IndexerMetaTest, KvLimitSplitsAndPacksConsecutiveRequests) {
  runtime_.max_chunked_kv_tokens = 12;
  owner_.Init(runtime_, model_, 2, 3);
  std::vector<ForwardRequest> requests{Request(2, 4), Request(0, 10)};
  Dsv4IndexerBatchMeta meta;
  std::vector<Dsv4IndexerBatchMeta> paged;
  owner_.Partition(requests, 0, meta, paged);
  Prepare(meta);
  const auto& c1 = meta.ratio_metas[0];
  const auto& c2 = meta.ratio_metas[1];
  ASSERT_EQ(c1.chunks.size(), 2u);
  EXPECT_EQ(c1.chunk_lod_host, (std::vector<int32_t>{0, 4, 10, 0, 6, 12, 0, 4, 0, 10}));
  EXPECT_EQ(c1.chunks[0].request_num, 2u);
  EXPECT_EQ(c1.chunks[1].first_request, 1u);
  EXPECT_EQ(c1.chunks[1].token_offset, 10u);
  EXPECT_EQ(c1.chunks[1].max_seq_kv, 10);
  // C2 fits both requests in one chunk; its LOD must remain separate from C1.
  ASSERT_EQ(c2.chunks.size(), 1u);
  EXPECT_EQ(c2.chunk_lod_host, (std::vector<int32_t>{0, 4, 14, 0, 3, 8}));
  EXPECT_EQ(Read<int32_t>(c1.chunk_lod_tensor), c1.chunk_lod_host);
  EXPECT_EQ(Read<int32_t>(c2.chunk_lod_tensor), c2.chunk_lod_host);
}

TEST_F(Dsv4IndexerMetaTest, KvBoundaryKeepsPrefixWithItsQueries) {
  runtime_.max_chunked_kv_tokens = 12;
  owner_.Init(runtime_, model_, 2, 3);
  std::vector<ForwardRequest> requests{Request(0, 6), Request(6, 2)};
  Dsv4IndexerBatchMeta meta;
  std::vector<Dsv4IndexerBatchMeta> paged;
  owner_.Partition(requests, 0, meta, paged);
  ASSERT_EQ(meta.ratio_metas[0].chunks.size(), 2u);
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host, (std::vector<int32_t>{0, 6, 0, 6, 0, 2, 0, 8}));

  // An odd query reuses its C2 prefix without adding a KV entry.
  owner_.ResetCursor();
  requests = {Request(4, 1)};
  owner_.Partition(requests, 0, meta, paged);
  Prepare(meta);
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host, (std::vector<int32_t>{0, 1, 0, 2}));
  EXPECT_EQ(meta.ratio_metas[1].seq_lens_host, (std::vector<int32_t>{2}));
}

TEST_F(Dsv4IndexerMetaTest, DecodeBucketsAndRatiosKeepIndependentViews) {
  Dsv4IndexerBatchMeta prefill;
  std::vector<Dsv4IndexerBatchMeta> metas;
  std::vector<ForwardRequest> requests;
  requests.reserve(6);
  for (size_t extend : {4u, 3u, 2u}) {
    requests.push_back(Request(5, extend));
    requests.push_back(Request(2, extend, {4}));
  }
  for (auto& request : requests) request.kv_from_remote = true;
  owner_.Partition(requests, 0, prefill, metas);
  ASSERT_EQ(metas.size(), 3u);
  for (auto& meta : metas) owner_.Prepare(meta, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());
  for (const auto& meta : metas) {
    std::vector<int32_t> expected;
    for (size_t q = 0; q < meta.extend_len; ++q) expected.insert(expected.end(), {7, 2, 11});
    for (size_t q = 0; q < meta.extend_len; ++q) expected.insert(expected.end(), {4, -1, -1});
    EXPECT_EQ(Read<int32_t>(meta.expanded_block_table_tensor), expected);
    const std::vector<int32_t> request_lengths{static_cast<int32_t>(5 + meta.extend_len),
                                               static_cast<int32_t>(2 + meta.extend_len)};
    EXPECT_EQ(meta.request_seq_lens_host, request_lengths);
    EXPECT_EQ(Read<int32_t>(meta.request_seq_lens_tensor), request_lengths);
    EXPECT_NE(meta.request_seq_lens_tensor.GetPtr<void>(), meta.ratio_metas[0].seq_lens_tensor.GetPtr<void>());
    for (const auto& ratio_meta : meta.ratio_metas) {
      EXPECT_EQ(Read<int32_t>(ratio_meta.seq_lens_tensor), ratio_meta.seq_lens_host);
      EXPECT_EQ(ratio_meta.seq_lens_host.front(), 6 / ratio_meta.compress_ratio);
      EXPECT_EQ(ratio_meta.seq_lens_host.back(), (2 + meta.extend_len) / ratio_meta.compress_ratio);
    }
    EXPECT_NE(meta.ratio_metas[0].seq_lens_tensor.GetPtr<void>(), meta.ratio_metas[1].seq_lens_tensor.GetPtr<void>());
    EXPECT_EQ(meta.layer_kv_cache_ptr_tensor.GetPtr<void>(), metas.front().layer_kv_cache_ptr_tensor.GetPtr<void>());
  }
  const auto* first_ptr = metas.front().positions_tensor.GetPtr<void>();
  const auto* first_request_lengths = metas.front().request_seq_lens_tensor.GetPtr<void>();
  EXPECT_NE(first_request_lengths, metas[1].request_seq_lens_tensor.GetPtr<void>());
  EXPECT_NE(metas[1].request_seq_lens_tensor.GetPtr<void>(), metas[2].request_seq_lens_tensor.GetPtr<void>());
  owner_.ResetCursor();
  requests = {Request(7, 1)};
  requests[0].kv_from_remote = true;
  owner_.Partition(requests, 0, prefill, metas);
  ASSERT_EQ(metas.size(), 1u);
  auto& meta = metas.front();
  Prepare(meta);
  EXPECT_EQ(meta.positions_tensor.GetPtr<void>(), first_ptr);
  EXPECT_EQ(meta.expanded_block_table_tensor.GetElementNumber(), 0u);
  EXPECT_EQ(meta.request_seq_lens_tensor.GetElementNumber(), 0u);
  EXPECT_TRUE(meta.request_seq_lens_host.empty());
  EXPECT_EQ(Read<int32_t>(meta.ratio_metas[0].seq_lens_tensor), (std::vector<int32_t>{8}));
  EXPECT_EQ(Read<int32_t>(meta.ratio_metas[1].seq_lens_tensor), (std::vector<int32_t>{4}));
  owner_.ResetCursor();
  requests = {Request(3, 6), Request(1, 6)};
  for (auto& request : requests) request.kv_from_remote = true;
  owner_.Partition(requests, 0, prefill, metas);
  ASSERT_EQ(metas.size(), 1u);
  Prepare(metas.front());
  EXPECT_EQ(metas.front().request_seq_lens_tensor.GetPtr<void>(), first_request_lengths);
  EXPECT_EQ(metas.front().request_seq_lens_host, (std::vector<int32_t>{9, 7}));
  EXPECT_EQ(Read<int32_t>(metas.front().request_seq_lens_tensor), (std::vector<int32_t>{9, 7}));
}

TEST_F(Dsv4IndexerMetaTest, EmptyPrefillExposesCacheViewForDecodeOnlyBatch) {
  std::vector<ForwardRequest> requests{Request(3, 1)};
  requests[0].kv_from_remote = true;
  Dsv4IndexerBatchMeta empty;
  std::vector<Dsv4IndexerBatchMeta> paged;
  owner_.Partition(requests, 0, empty, paged);
  ASSERT_EQ(paged.size(), 1u);
  auto& decode = paged.front();
  EXPECT_EQ(empty.token_num, 0u);
  EXPECT_EQ(empty.layer_kv_cache_ptr_tensor.shape, (std::vector<size_t>{5}));
  EXPECT_EQ(empty.layer_kv_cache_ptr_tensor.GetPtr<void>(), decode.layer_kv_cache_ptr_tensor.GetPtr<void>());
  Prepare(decode);
  EXPECT_EQ(Read<int32_t>(decode.ratio_metas[0].seq_lens_tensor), (std::vector<int32_t>{4}));
  EXPECT_EQ(Read<int32_t>(decode.ratio_metas[1].seq_lens_tensor), (std::vector<int32_t>{2}));
}

TEST_F(Dsv4IndexerMetaTest, MixedBatchKeepsCommonViewsAndRatioLengthsAliveUntilUploadCompletes) {
  std::vector<ForwardRequest> requests{Request(2, 3), Request(0, 2), Request(7, 2)};
  requests[2].kv_from_remote = true;
  Dsv4IndexerBatchMeta prefill;
  std::vector<Dsv4IndexerBatchMeta> paged;
  owner_.Partition(requests, 0, prefill, paged);
  ASSERT_EQ(paged.size(), 1u);
  auto& decode = paged.front();
  owner_.Prepare(prefill, context_->device->GetH2DStream());
  owner_.Prepare(decode, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());

  EXPECT_EQ(Read<int64_t>(prefill.positions_tensor), (std::vector<int64_t>{2, 3, 4, 0, 1}));
  EXPECT_EQ(Read<int64_t>(decode.positions_tensor), (std::vector<int64_t>{7, 8}));
  EXPECT_EQ(Read<int32_t>(prefill.batch_indices_tensor), (std::vector<int32_t>{0, 0, 0, 1, 1}));
  EXPECT_EQ(Read<int32_t>(prefill.block_table_tensor), (std::vector<int32_t>{7, 2, 11, 7, 2, 11}));
  EXPECT_EQ(Read<int32_t>(decode.expanded_block_table_tensor), (std::vector<int32_t>{7, 2, 11, 7, 2, 11}));
  EXPECT_EQ(Read<int32_t>(prefill.ratio_metas[0].seq_lens_tensor), (std::vector<int32_t>{3, 4, 5, 1, 2}));
  EXPECT_EQ(Read<int32_t>(prefill.ratio_metas[1].seq_lens_tensor), (std::vector<int32_t>{1, 2, 2, 0, 1}));
  EXPECT_EQ(Read<int32_t>(decode.ratio_metas[0].seq_lens_tensor), (std::vector<int32_t>{8, 9}));
  EXPECT_EQ(Read<int32_t>(decode.ratio_metas[1].seq_lens_tensor), (std::vector<int32_t>{4, 4}));
  for (const auto& ratio_meta : prefill.ratio_metas) {
    EXPECT_EQ(Read<int32_t>(ratio_meta.chunk_lod_tensor), ratio_meta.chunk_lod_host);
  }
}

TEST_F(Dsv4IndexerMetaTest, LongContextFullBatchStaysWithinMetadataMemoryBudget) {
  auto runtime = runtime_;
  runtime.max_batch_size = 128;
  runtime.max_step_token_num = 12288;
  runtime.max_seq_len = 131072;
  runtime.attn_backend_config.block_token_num = 256;

  ASSERT_EQ(xpumlInit(), XPUML_SUCCESS);
  auto device = GetXpumlHandleForCurrentDevice();
  xpumlMemory_t before{}, after{};
  ASSERT_EQ(xpumlDeviceGetMemoryInfo(device, &before), XPUML_SUCCESS);
  Dsv4IndexerMeta owner;
  owner.Init(runtime, model_, 2, 65536);
  ASSERT_EQ(xpumlDeviceGetMemoryInfo(device, &after), XPUML_SUCCESS);
  // One shared expansion table needs 24 MiB, not one allocation per ratio.
  ASSERT_GE(after.usedGlobalMemory, before.usedGlobalMemory);
  EXPECT_LE(after.usedGlobalMemory - before.usedGlobalMemory, 32ULL * 1024 * 1024);

  std::vector<ForwardRequest> requests;
  requests.reserve(runtime.max_batch_size);
  for (int i = 0; i < runtime.max_batch_size; ++i) {
    requests.push_back(Request(runtime.max_seq_len - 4, 4, std::vector<int>(512, 7)));
    requests.back().kv_from_remote = true;
  }
  Dsv4IndexerBatchMeta prefill;
  std::vector<Dsv4IndexerBatchMeta> paged;
  owner.Partition(requests, 0, prefill, paged);
  ASSERT_EQ(paged.size(), 1u);
  auto& meta = paged.front();
  owner.Prepare(meta, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(meta.expanded_block_table_tensor.shape, (std::vector<size_t>{512, 512}));
  EXPECT_EQ(Read<int32_t>(meta.expanded_block_table_tensor), std::vector<int32_t>(512 * 512, 7));
  for (const auto& ratio_meta : meta.ratio_metas) {
    EXPECT_EQ(Read<int32_t>(ratio_meta.seq_lens_tensor).back(), 131072 / ratio_meta.compress_ratio);
  }
}

}  // namespace
}  // namespace ksana_llm
