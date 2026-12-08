/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/kunlun/dsv4_indexer_meta.h"

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "device/device_context.h"
#include "device/kunlun/xpu_utils.h"
#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/base/attention_meta/indexer_attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "test.h"

namespace ksana_llm {
namespace {

struct LegacyChunkMeta {
  std::vector<int32_t> packed;
  std::vector<size_t> offsets{0};
};

// Frozen packing logic from PrepareKunlunChunkMeta before f23e0778. The input
// Q boundaries/KV ranges still come from the standard PrepareFlashIndexer,
// independently of Dsv4IndexerMeta::PreparePrefillChunks. Each packed chunk contains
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
    model_.vocab_size = 1024;
    owner_.Init(runtime_, model_, 2, 3, 0);
    owner_.layer_kv_cache_ptr_tensor_.GetPtr<int64_t>()[0] = 1024;
  }

  ForwardRequest Request(int prefix, int extend, std::vector<int> blocks = {7, 2, 11}) {
    ForwardRequest request;
    request.forwarding_tokens = std::make_shared<std::vector<int>>(prefix + extend, 0);
    request.kv_cached_token_num = prefix;
    request.atb_kv_cache_base_blk_ids = std::move(blocks);
    request.force_flash_attention = true;
    return request;
  }

  void ConfigureSharding(int rank) {
    runtime_.max_step_token_num = 1024;
    runtime_.max_seq_len = 65536;
    runtime_.max_chunked_kv_tokens = 65536;
    runtime_.parallel_basic_config.tensor_parallel_size = 4;
    owner_.Init(runtime_, model_, 2, 3, rank);
  }

  void Prepare(Dsv4IndexerBatchMeta& meta) {
    owner_.Prepare(meta, context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetH2DStream());
  }

  void ExpectStandardRouting(const std::vector<ForwardRequest>& requests, uint32_t dp_group,
                             const Dsv4IndexerBatchMeta& prefill, const std::vector<Dsv4IndexerBatchMeta>& decode) {
    Dsv41AttnConfig v41_attn;
    BaseModelConfig v41_model;
    v41_model.dsv41_attn = &v41_attn;
    AttentionMetaCreator::Config config{
        v41_model, runtime_, 2, 3, runtime_.max_step_token_num, GetDecodeTokenNumThreshold(), false, 0};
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
    const std::array<size_t, 2> capacities{4 * runtime_.max_step_token_num + 2 * runtime_.max_batch_size + 2,
                                           6 * runtime_.max_step_token_num + 2 * runtime_.max_batch_size + 2};
    constexpr int32_t kCanary = 0x5a5a5a5a;
    // Surround the advertised capacity with guard words, and initialize the
    // unused region too: an upload must only overwrite its bound batch view.
    for (size_t i = 0; i < guarded_chunk_lod_.size(); ++i) {
      const size_t capacity = capacities[i];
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
    std::vector<int32_t> request_q_starts{0};
    for (auto& request : requests) {
      flash.dp_reqs.push_back(&request);
      flash.total_dp_input_ids_len += request.GetInputIdsLength();
      request_q_starts.push_back(flash.total_dp_input_ids_len);
    }
    for (size_t i = 0; i < meta.ratio_metas.size(); ++i) {
      const size_t capacity = capacities[i];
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
        ASSERT_LE(chunk.lod_offset + (i == 1 ? 3 : 2) * (request_num + 1), ratio_meta.chunk_lod_host.size());
        expanded_lod.insert(expanded_lod.end(), q_lod.begin(), q_lod.end());
        expanded_lod.insert(expanded_lod.end(), k_lod.begin(), k_lod.end());
        if (i == 1) {
          int32_t endpoint = 0;
          expanded_lod.push_back(endpoint);
          for (size_t r = 0; r < request_num; ++r) {
            const int request = legacy.packed[ids_begin + r];
            endpoint +=
                requests[request].kv_cached_token_num + chunk.token_offset + q_lod[r + 1] - request_q_starts[request];
            expanded_lod.push_back(endpoint);
          }
        }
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

TEST_F(Dsv4IndexerMetaTest, PcpZigzagChunksKeepRequestAndCausalEndpoints) {
  runtime_.parallel_basic_config.attn_cp_size = 2;
  owner_.Init(runtime_, model_, 2, 3, 0);
  auto first = Request(/*prefix=*/3, /*extend=*/6);
  auto skipped = Request(/*prefix=*/0, /*extend=*/2);
  auto last = Request(/*prefix=*/4, /*extend=*/3);
  const std::vector<ForwardRequest*> requests{&first, &skipped, &last};
  Dsv4IndexerBatchMeta meta;
  owner_.BindBatchViews(requests, Dsv4IndexerBatchMeta::Type::kPrefill, meta);
  // Disjoint spans of the first request, followed by a span of the third.
  owner_.SetPcpPrefillRows(meta, {0, 1, 4, 5, 9});
  owner_.Prepare(meta, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(meta.token_num, 5u);
  EXPECT_EQ(meta.positions_host, (std::vector<int64_t>{3, 4, 7, 8, 5}));
  EXPECT_EQ(meta.batch_indices_host, (std::vector<int32_t>{0, 0, 0, 0, 2}));
  const auto& c2 = meta.ratio_metas[1];
  EXPECT_EQ(c2.seq_lens_host, (std::vector<int32_t>{2, 2, 4, 4, 3}));
  ASSERT_EQ(c2.chunks.size(), 3u);
  EXPECT_EQ(c2.chunks[0].first_request, 0u);
  EXPECT_EQ(c2.chunks[1].first_request, 0u);
  EXPECT_EQ(c2.chunks[2].first_request, 2u);
  EXPECT_EQ(c2.chunk_lod_host, (std::vector<int32_t>{0, 2, 0, 2, 0, 5, 0, 2, 0, 4, 0, 9, 0, 1, 0, 3, 0, 6}));

  owner_.ResetCursor();
  owner_.BindBatchViews(requests, Dsv4IndexerBatchMeta::Type::kPrefill, meta);
  owner_.SetPcpPrefillRows(meta, {});
  owner_.Prepare(meta, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(meta.token_num, 0u);
  EXPECT_TRUE(meta.positions_host.empty());
  EXPECT_TRUE(meta.ratio_metas[1].chunks.empty());
}

TEST_F(Dsv4IndexerMetaTest, RuntimeTableWidthAndSpeculativeLookaheadRemainAddressable) {
  runtime_.max_batch_size = 3;
  runtime_.max_seq_len = 32;
  runtime_.spec_extra_kv_tokens = 1;
  // ModelInput supplies columns * requests, including a potentially wider graph table.
  // A clipped device budget must still cover the sequence's speculative boundary.
  for (const size_t budget : {24u, 2u}) {
    SCOPED_TRACE(budget);
    owner_.Init(runtime_, model_, 2, budget, 0);
    const size_t expected_columns = budget == 24 ? 8 : 3;
    EXPECT_EQ(owner_.max_table_block_num_, expected_columns);
    std::vector<int> blocks(expected_columns);
    std::iota(blocks.begin(), blocks.end(), 0);
    std::vector<ForwardRequest> requests(3, Request(32, 1, blocks));
    for (auto& request : requests) request.kv_from_remote = true;
    Dsv4IndexerBatchMeta prefill;
    std::vector<Dsv4IndexerBatchMeta> decode;
    owner_.Partition(requests, 0, prefill, decode);
    ASSERT_EQ(decode.size(), 1u);
    EXPECT_EQ(decode.front().block_table_tensor.shape, (std::vector<size_t>{3, expected_columns}));
    Prepare(decode.front());
    EXPECT_EQ(Read<int64_t>(decode.front().positions_tensor), (std::vector<int64_t>{32, 32, 32}));
    EXPECT_EQ(Read<int32_t>(decode.front().block_table_tensor).size(), 3 * expected_columns);
  }
}

TEST_F(Dsv4IndexerMetaTest, SingleRequestSpanningChunksMatchesLegacyPackedLod) {
  runtime_.max_batch_size = 1;
  runtime_.max_step_token_num = 13;
  owner_.Init(runtime_, model_, 2, 3, 0);
  // Keep the token allocation at the full step size while forcing small chunks.
  owner_.max_chunked_q_tokens_ = {4, 4};
  std::vector<ForwardRequest> requests{Request(3, 13)};
  Dsv4IndexerBatchMeta meta;
  PrepareAndExpectLegacyChunkLods(requests, meta);
  for (const auto& ratio_meta : meta.ratio_metas) {
    ASSERT_EQ(ratio_meta.chunks.size(), 4u);
  }
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host,
            (std::vector<int32_t>{0, 4, 0, 7, 0, 4, 0, 11, 0, 4, 0, 15, 0, 1, 0, 16}));
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host,
            (std::vector<int32_t>{0, 4, 0, 3, 0, 7, 0, 4, 0, 5, 0, 11, 0, 4, 0, 7, 0, 15, 0, 1, 0, 8, 0, 16}));
}

TEST_F(Dsv4IndexerMetaTest, MultipleRequestsInOneChunkMatchLegacyPackedLod) {
  runtime_.max_batch_size = 3;
  runtime_.max_step_token_num = 8;
  owner_.Init(runtime_, model_, 2, 3, 0);
  std::vector<ForwardRequest> requests{Request(0, 1), Request(3, 3), Request(0, 4)};
  Dsv4IndexerBatchMeta meta;
  PrepareAndExpectLegacyChunkLods(requests, meta);
  for (const auto& ratio_meta : meta.ratio_metas) {
    ASSERT_EQ(ratio_meta.chunks.size(), 1u);
    EXPECT_EQ(ratio_meta.chunks[0].request_num, 3u);
  }
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host, (std::vector<int32_t>{0, 1, 4, 8, 0, 1, 7, 11}));
  // The first request contributes Q but has no complete C2 KV pair.
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host, (std::vector<int32_t>{0, 1, 4, 8, 0, 0, 3, 5, 0, 1, 7, 11}));
}

TEST_F(Dsv4IndexerMetaTest, KvTruncatedChunksMatchLegacyPackedLod) {
  runtime_.max_batch_size = 2;
  runtime_.max_step_token_num = 14;
  runtime_.max_chunked_kv_tokens = 12;
  owner_.Init(runtime_, model_, 2, 3, 0);
  std::vector<ForwardRequest> requests{Request(2, 4), Request(0, 10)};
  Dsv4IndexerBatchMeta meta;
  PrepareAndExpectLegacyChunkLods(requests, meta);
  ASSERT_EQ(meta.ratio_metas[0].chunks.size(), 2u);
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host, (std::vector<int32_t>{0, 4, 10, 0, 6, 12, 0, 4, 0, 10}));
  ASSERT_EQ(meta.ratio_metas[1].chunks.size(), 1u);
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host, (std::vector<int32_t>{0, 4, 14, 0, 3, 8, 0, 6, 16}));
}

TEST_F(Dsv4IndexerMetaTest, FullBatchChunkLodUploadEndsAtCapacityWithoutOverwritingGuards) {
  runtime_.max_batch_size = 32;
  runtime_.max_step_token_num = 32;
  runtime_.max_chunked_kv_tokens = 8;
  owner_.Init(runtime_, model_, 2, 3, 0);
  std::vector<ForwardRequest> requests;
  for (int r = 0; r < runtime_.max_batch_size; ++r) requests.push_back(Request(7, 1));
  // C1 uses one chunk per token (4 ints); C2 packs two requests per chunk
  // (9 ints). Place their last K endpoints at capacity.
  const std::array<size_t, 2> capacities{4 * runtime_.max_step_token_num + 2 * runtime_.max_batch_size + 2,
                                         6 * runtime_.max_step_token_num + 2 * runtime_.max_batch_size + 2};
  Dsv4IndexerBatchMeta meta;
  PrepareAndExpectLegacyChunkLods(requests, meta, {capacities[0] - 128, capacities[1] - 144});
  ASSERT_EQ(meta.ratio_metas[0].chunks.size(), 32u);
  ASSERT_EQ(meta.ratio_metas[1].chunks.size(), 16u);
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host.size(), 128u);
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host.size(), 144u);
  for (size_t i = 0; i < capacities.size(); ++i) {
    EXPECT_EQ(owner_.ratio_storage_[i].chunk_lod_tensor.shape[0], capacities[i]);
  }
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
  ASSERT_EQ(decode.size(), 1u);
  EXPECT_EQ(decode[0].extend_len, 4u);
  owner_.Prepare(prefill, context_->device->GetH2DStream());
  for (auto& meta : decode) owner_.Prepare(meta, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(Read<int64_t>(prefill.positions_tensor), (std::vector<int64_t>{2, 3, 4, 0, 1}));
  EXPECT_EQ(Read<int64_t>(decode[0].positions_tensor), (std::vector<int64_t>{5, 6, 7, 8, 2, 3, 4, 5, 7, 8, 3}));
  EXPECT_EQ(Read<int32_t>(decode[0].batch_indices_tensor), (std::vector<int32_t>{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3}));
  EXPECT_EQ(decode[0].query_lod_host, (std::vector<int32_t>{0, 4, 8, 10, 11}));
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

TEST_F(Dsv4IndexerMetaTest, ReplayTailDerivesPositionsAndChunkBoundsFromQueryLength) {
  auto request = Request(5, 9);
  Dsv4IndexerBatchMeta meta;
  owner_.BindBatchViews({&request}, Dsv4IndexerBatchMeta::Type::kPrefill, meta, {4});
  Prepare(meta);
  EXPECT_EQ(meta.query_lens, (std::vector<int32_t>{4}));
  EXPECT_EQ(Read<int64_t>(meta.positions_tensor), (std::vector<int64_t>{10, 11, 12, 13}));
  EXPECT_EQ(meta.ratio_metas[0].seq_lens_host, (std::vector<int32_t>{11, 12, 13, 14}));
  EXPECT_EQ(meta.ratio_metas[1].seq_lens_host, (std::vector<int32_t>{5, 6, 6, 7}));
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host, (std::vector<int32_t>{0, 4, 0, 14}));
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host, (std::vector<int32_t>{0, 4, 0, 7, 0, 14}));
}

TEST_F(Dsv4IndexerMetaTest, PartitionPrefillOnlyClearsDecodeBucket) {
  std::vector<ForwardRequest> requests{Request(3, 1)};
  requests[0].kv_from_remote = true;
  Dsv4IndexerBatchMeta prefill;
  std::vector<Dsv4IndexerBatchMeta> decode;
  owner_.Partition(requests, 0, prefill, decode);
  ASSERT_EQ(decode.size(), 1u);

  owner_.ResetCursor();
  requests = {Request(2, 3), Request(0, 2)};
  owner_.Partition(requests, 0, prefill, decode);
  ExpectStandardRouting(requests, 0, prefill, decode);
  EXPECT_TRUE(decode.empty());
  EXPECT_EQ(prefill.requests.size(), 2u);
  EXPECT_EQ(prefill.token_num, 5u);
  Prepare(prefill);
  EXPECT_EQ(Read<int64_t>(prefill.positions_tensor), (std::vector<int64_t>{2, 3, 4, 0, 1}));
}

TEST_F(Dsv4IndexerMetaTest, LaunchLimitsResetWhenBuildingTheNextForward) {
  std::vector<ForwardRequest> requests{Request(3, 1)};
  requests[0].kv_from_remote = true;
  Dsv4IndexerBatchMeta prefill;
  std::vector<Dsv4IndexerBatchMeta> decode;
  owner_.Partition(requests, 0, prefill, decode);
  ASSERT_EQ(decode.size(), 1u);
  for (const auto& ratio : decode[0].ratio_metas) EXPECT_EQ(ratio.launch_batch_limit, 0);
  decode[0].ratio_metas[0].launch_batch_limit = 159;
  decode[0].ratio_metas[1].launch_batch_limit = 80;
  prefill.ratio_metas[0].launch_batch_limit = 7;

  owner_.ResetCursor();
  owner_.Partition(requests, 0, prefill, decode);
  ASSERT_EQ(decode.size(), 1u);
  for (const auto& ratio : decode[0].ratio_metas) EXPECT_EQ(ratio.launch_batch_limit, 0);
  for (const auto& ratio : prefill.ratio_metas) EXPECT_EQ(ratio.launch_batch_limit, 0);
}

TEST_F(Dsv4IndexerMetaTest, PartitionOtherDpGroupDecodeDoesNotCreateLocalBucket) {
  std::vector<ForwardRequest> requests{Request(2, 3), Request(3, 1)};
  requests[1].kv_from_remote = true;
  requests[1].attn_dp_group_id = 1;
  Dsv4IndexerBatchMeta prefill;
  std::vector<Dsv4IndexerBatchMeta> decode;
  owner_.Partition(requests, 1, prefill, decode);
  ASSERT_EQ(decode.size(), 1u);

  owner_.ResetCursor();
  owner_.Partition(requests, 0, prefill, decode);
  ExpectStandardRouting(requests, 0, prefill, decode);
  EXPECT_TRUE(decode.empty());
  EXPECT_EQ(prefill.requests, (std::vector<ForwardRequest*>{&requests[0]}));
  EXPECT_EQ(prefill.token_num, 3u);

  owner_.ResetCursor();
  owner_.Partition(requests, 2, prefill, decode);
  ExpectStandardRouting(requests, 2, prefill, decode);
  EXPECT_TRUE(decode.empty());
  EXPECT_TRUE(prefill.requests.empty());
  EXPECT_EQ(prefill.token_num, 0u);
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
  EXPECT_TRUE(prefill.requests.empty());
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
  EXPECT_EQ(c2.chunk_lod_host, (std::vector<int32_t>{0, 1, 4, 0, 0, 1, 0, 1, 4}));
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
  owner_.Init(runtime_, model_, 2, 3, 0);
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
    ASSERT_EQ(ratio_meta.chunks.size(), 2u);
    EXPECT_EQ(ratio_meta.chunks[1].first_request, 1u);
    EXPECT_EQ(ratio_meta.chunks[1].token_offset, 12u);
  }
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host, (std::vector<int32_t>{0, 12, 0, 12, 0, 3, 0, 9}));
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host, (std::vector<int32_t>{0, 12, 0, 6, 0, 12, 0, 3, 0, 4, 0, 9}));

  owner_.ResetCursor();
  requests = {Request(4, 20)};
  owner_.Partition(requests, 0, meta, paged);
  Prepare(meta);
  for (const auto& ratio_meta : meta.ratio_metas) {
    ASSERT_EQ(ratio_meta.chunks.size(), 2u);
    EXPECT_EQ(Read<int32_t>(ratio_meta.chunk_lod_tensor), ratio_meta.chunk_lod_host);
  }
  EXPECT_EQ(meta.ratio_metas[0].chunk_lod_host, (std::vector<int32_t>{0, 12, 0, 16, 0, 8, 0, 24}));
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host, (std::vector<int32_t>{0, 12, 0, 8, 0, 16, 0, 8, 0, 12, 0, 24}));
}

TEST_F(Dsv4IndexerMetaTest, KvLimitSplitsAndPacksConsecutiveRequests) {
  runtime_.max_chunked_kv_tokens = 12;
  owner_.Init(runtime_, model_, 2, 3, 0);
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
  EXPECT_EQ(c2.chunk_lod_host, (std::vector<int32_t>{0, 4, 14, 0, 3, 8, 0, 6, 16}));
  EXPECT_EQ(Read<int32_t>(c1.chunk_lod_tensor), c1.chunk_lod_host);
  EXPECT_EQ(Read<int32_t>(c2.chunk_lod_tensor), c2.chunk_lod_host);
}

TEST_F(Dsv4IndexerMetaTest, KvBoundaryKeepsPrefixWithItsQueries) {
  runtime_.max_chunked_kv_tokens = 12;
  owner_.Init(runtime_, model_, 2, 3, 0);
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
  EXPECT_EQ(meta.ratio_metas[1].chunk_lod_host, (std::vector<int32_t>{0, 1, 0, 2, 0, 5}));
  EXPECT_EQ(meta.ratio_metas[1].seq_lens_host, (std::vector<int32_t>{2}));
}

TEST_F(Dsv4IndexerMetaTest, MixedDecodeWidthsAndRatiosShareOneBucketAndReuseViews) {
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
  ASSERT_EQ(metas.size(), 1u);
  for (auto& meta : metas) owner_.Prepare(meta, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());
  for (const auto& meta : metas) {
    std::vector<int32_t> expected;
    for (size_t extend : {4u, 3u, 2u}) {
      for (size_t q = 0; q < extend; ++q) expected.insert(expected.end(), {7, 2, 11});
      for (size_t q = 0; q < extend; ++q) expected.insert(expected.end(), {4, -1, -1});
    }
    EXPECT_EQ(Read<int32_t>(meta.expanded_block_table_tensor), expected);
    const std::vector<int32_t> request_lengths{9, 6, 8, 5, 7, 4};
    EXPECT_EQ(meta.request_seq_lens_host, request_lengths);
    EXPECT_EQ(Read<int32_t>(meta.request_seq_lens_tensor), request_lengths);
    EXPECT_NE(meta.request_seq_lens_tensor.GetPtr<void>(), meta.ratio_metas[0].seq_lens_tensor.GetPtr<void>());
    for (const auto& ratio_meta : meta.ratio_metas) {
      EXPECT_EQ(Read<int32_t>(ratio_meta.seq_lens_tensor), ratio_meta.seq_lens_host);
      EXPECT_EQ(ratio_meta.seq_lens_host.front(), 6 / ratio_meta.compress_ratio);
      EXPECT_EQ(ratio_meta.seq_lens_host.back(), 4 / ratio_meta.compress_ratio);
    }
    EXPECT_NE(meta.ratio_metas[0].seq_lens_tensor.GetPtr<void>(), meta.ratio_metas[1].seq_lens_tensor.GetPtr<void>());
    EXPECT_EQ(meta.layer_kv_cache_ptr_tensor.GetPtr<void>(), metas.front().layer_kv_cache_ptr_tensor.GetPtr<void>());
  }
  const auto* first_ptr = metas.front().positions_tensor.GetPtr<void>();
  const auto* first_request_lengths = metas.front().request_seq_lens_tensor.GetPtr<void>();
  owner_.ResetCursor();
  requests = {Request(7, 1)};
  requests[0].kv_from_remote = true;
  owner_.Partition(requests, 0, prefill, metas);
  ASSERT_EQ(metas.size(), 1u);
  auto& meta = metas.front();
  Prepare(meta);
  EXPECT_EQ(meta.positions_tensor.GetPtr<void>(), first_ptr);
  EXPECT_EQ(meta.expanded_block_table_tensor.GetPtr<void>(), meta.block_table_tensor.GetPtr<void>());
  EXPECT_EQ(meta.request_seq_lens_tensor.GetPtr<void>(), first_request_lengths);
  EXPECT_EQ(meta.request_seq_lens_host, (std::vector<int32_t>{8}));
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

TEST_F(Dsv4IndexerMetaTest, MixedDecodeQueryLodDoesNotDependOnCacheSpan) {
  std::vector<ForwardRequest> requests{Request(5, 1), Request(7, 3), Request(9, 6)};
  for (auto& request : requests) request.kv_from_remote = true;
  Dsv4IndexerBatchMeta prefill;
  std::vector<Dsv4IndexerBatchMeta> decode;
  owner_.layer_kv_cache_ptr_tensor_.GetPtr<int64_t>()[0] = 6;
  owner_.Partition(requests, 0, prefill, decode);
  ASSERT_EQ(decode.size(), 1u);
  Prepare(decode.front());
  const auto& meta = decode.front();
  EXPECT_EQ(meta.query_lod_host, (std::vector<int32_t>{0, 1, 4, 10}));
  const auto& c1 = meta.ratio_metas[0];
  EXPECT_TRUE(c1.chunks.empty());
  EXPECT_EQ(Read<int32_t>(meta.query_lod_tensor), meta.query_lod_host);
  EXPECT_EQ(meta.extend_len, 6u);
  EXPECT_EQ(meta.ratio_metas[1].seq_lens_host, (std::vector<int32_t>{3, 4, 4, 5, 5, 5, 6, 6, 7, 7}));
}

TEST_F(Dsv4IndexerMetaTest, StandardCreatorKeepsUniformDecodeBuckets) {
  std::vector<ForwardRequest> requests{Request(5, 6), Request(7, 3), Request(9, 1)};
  for (auto& request : requests) request.kv_from_remote = true;
  AttentionMetaCreator::Config config{model_, runtime_, 2, 3, runtime_.max_step_token_num, GetDecodeTokenNumThreshold(),
                                      false,  0};
  AttentionMetaCreator creator(config);
  StandardSharedAttentionMeta shared;
  const auto result = creator.BuildAttentionMetas(requests, 0, shared);
  ASSERT_EQ(result.page_metas.size(), 3u);
  EXPECT_EQ(result.page_metas[0]->q_seq_len, 6u);
  EXPECT_EQ(result.page_metas[1]->q_seq_len, 3u);
  EXPECT_EQ(result.page_metas[2]->q_seq_len, 1u);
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
  owner.Init(runtime, model_, 2, 65536, 0);
  owner.layer_kv_cache_ptr_tensor_.GetPtr<int64_t>()[0] = 65536;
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
  // Changing the physical pool size must not split or rebase the query LOD.
  owner.layer_kv_cache_ptr_tensor_.GetPtr<int64_t>()[0] = 512;
  owner.Prepare(meta, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_TRUE(meta.ratio_metas[0].chunks.empty());
  EXPECT_EQ(meta.query_lod_host.size(), 129u);
  EXPECT_EQ(Read<int32_t>(meta.query_lod_tensor), meta.query_lod_host);
  EXPECT_EQ(meta.query_lod_host.back(), 512);
}

TEST_F(Dsv4IndexerMetaTest, ShardingSelectsEachRatioAndPreservesCausalEndpoints) {
  ConfigureSharding(1);
  struct Case {
    int rows, seq;
    bool c1, c2;
  };
  for (const auto& [rows, seq, c1, c2] : std::vector<Case>{{511, 8192, false, false},
                                                           {512, 1024, true, false},
                                                           {512, 1279, true, false},
                                                           {512, 1280, true, true},
                                                           {512, 2047, true, true},
                                                           {512, 2048, true, true},
                                                           {512, 4095, true, true},
                                                           {512, 4096, true, true},
                                                           {513, 2047, true, true},
                                                           {513, 2048, true, true},
                                                           {513, 4095, true, true},
                                                           {513, 4096, true, true},
                                                           {1024, 1536, true, true},
                                                           {1024, 2048, true, true},
                                                           {1024, 4096, true, true},
                                                           {513, 65536, true, true}}) {
    SCOPED_TRACE(testing::Message() << "Q=" << rows << "seq=" << seq);
    // Use exact configured capacities to exercise the shared support decision.
    runtime_.max_step_token_num = rows;
    runtime_.max_seq_len = seq;
    owner_.Init(runtime_, model_, 2, 3, 1);
    auto request = Request(seq - rows, rows);
    Dsv4IndexerBatchMeta meta;
    owner_.BindBatchViews({&request}, Dsv4IndexerBatchMeta::Type::kPrefill, meta);
    Prepare(meta);
    for (const auto& ratio : meta.ratio_metas) {
      const bool expected = ratio.compress_ratio == 1 ? c1 : c2;
      EXPECT_EQ(ratio.shard.enabled, expected);
      if (ratio.shard.enabled) {
        EXPECT_TRUE(Dsv4IndexerShardMeta::SupportsSharding(runtime_));
      }
      EXPECT_EQ(Read<int32_t>(ratio.chunk_lod_tensor), ratio.chunk_lod_host);
      EXPECT_EQ(ratio.seq_lens_host.size(), static_cast<size_t>(rows));
      const size_t padded = expected ? (rows + 3) / 4 : rows;
      EXPECT_EQ(ratio.shard.token_begin, expected ? padded : 0);
      EXPECT_EQ(ratio.shard.token_num, padded);
      size_t covered = 0;
      for (const auto& chunk : ratio.chunks) {
        covered += chunk.token_num;
        const auto* lod = ratio.chunk_lod_host.data() + chunk.lod_offset;
        const int endpoint = ratio.compress_ratio == 2 ? lod[5] : lod[3];
        for (size_t i = 0; i < chunk.token_num; ++i) {
          EXPECT_EQ((endpoint - static_cast<int>(chunk.token_num - i - 1)) / ratio.compress_ratio,
                    ratio.seq_lens_host[chunk.token_offset + i]);
        }
      }
      EXPECT_EQ(covered, padded);
    }
  }
}

TEST_F(Dsv4IndexerMetaTest, ShardedBucketsOwnDisjointUploadViewsAndCanBePreparedAgain) {
  ConfigureSharding(2);
  auto first_request = Request(32000, 256);
  auto peer_request = Request(32000, 256);
  auto second_request = Request(40000, 512, {9, 3, 15});
  Dsv4IndexerBatchMeta first, second;
  owner_.BindBatchViews({&first_request, &peer_request}, Dsv4IndexerBatchMeta::Type::kPrefill, first);
  const std::array<size_t, 2> reserved_lods{first.ratio_metas[0].chunk_lod_tensor.GetElementNumber(),
                                            first.ratio_metas[1].chunk_lod_tensor.GetElementNumber()};
  owner_.Prepare(first, context_->device->GetH2DStream());
  // Bind the next bucket after the first view shrinks, with its upload pending.
  owner_.BindBatchViews({&second_request}, Dsv4IndexerBatchMeta::Type::kPrefill, second);
  owner_.Prepare(second, context_->device->GetH2DStream());
  StreamSynchronize(context_->device->GetH2DStream());
  for (size_t i = 0; i < first.ratio_metas.size(); ++i) {
    const auto& a = first.ratio_metas[i];
    const auto& b = second.ratio_metas[i];
    ASSERT_TRUE(a.shard.enabled && b.shard.enabled);
    EXPECT_EQ(a.shard.token_begin, 256u);
    EXPECT_LT(a.chunk_lod_tensor.GetElementNumber(), reserved_lods[i]);
    EXPECT_NE(a.chunk_lod_tensor.GetPtr<void>(), b.chunk_lod_tensor.GetPtr<void>());
    const auto separation = b.chunk_lod_tensor.GetPtr<uint8_t>() - a.chunk_lod_tensor.GetPtr<uint8_t>();
    EXPECT_EQ(static_cast<size_t>(separation), reserved_lods[i] * sizeof(int32_t));
    EXPECT_EQ(Read<int32_t>(a.chunk_lod_tensor), a.chunk_lod_host);
    EXPECT_EQ(Read<int32_t>(b.chunk_lod_tensor), b.chunk_lod_host);
    const auto original = a.chunk_lod_host;
    Prepare(first);
    EXPECT_EQ(a.chunk_lod_host, original);
    EXPECT_EQ(Read<int32_t>(a.chunk_lod_tensor), original);
    EXPECT_EQ(Read<int32_t>(b.chunk_lod_tensor), b.chunk_lod_host);
  }
}

TEST_F(Dsv4IndexerMetaTest, ShardedReplayUsesItsRankAndAbsoluteTailPositions) {
  ConfigureSharding(3);
  auto request = Request(30000, 1024);
  Dsv4IndexerBatchMeta meta;
  owner_.BindBatchViews({&request}, Dsv4IndexerBatchMeta::Type::kPrefill, meta, {512});
  Prepare(meta);
  EXPECT_EQ(meta.positions_host.front(), 30512);
  for (const auto& ratio : meta.ratio_metas) {
    ASSERT_TRUE(ratio.shard.enabled);
    EXPECT_EQ(ratio.shard.token_begin, 384u);
    EXPECT_EQ(ratio.shard.padded_rows, 128u);
    for (const auto& chunk : ratio.chunks) {
      const auto* lod = ratio.chunk_lod_host.data() + chunk.lod_offset;
      const int endpoint = ratio.compress_ratio == 2 ? lod[5] : lod[3];
      EXPECT_EQ(endpoint, meta.positions_host[chunk.token_offset + chunk.token_num - 1] + 1);
    }
    EXPECT_EQ(Read<int32_t>(ratio.chunk_lod_tensor), ratio.chunk_lod_host);
  }
}

TEST_F(Dsv4IndexerMetaTest, TailInitUsesExplicitRankWithIndependentReplayBuffers) {
  runtime_.max_step_token_num = 1024;
  runtime_.max_seq_len = 65536;
  runtime_.max_chunked_kv_tokens = 65536;
  runtime_.parallel_basic_config.tensor_parallel_size = 4;
  runtime_.attn_backend_config.kv_cache_dtype = TYPE_BF16;
  runtime_.attn_backend_config.block_size = 16 * model_.size_per_head * sizeof(uint16_t);
  DsaConfig dsa;
  dsa.index_topk = 512;
  Dsv4AttnConfig v4;
  v4.sliding_window = 128;
  v4.compress_ratios = {1, 2};
  Dsv41AttnConfig v41;
  model_.num_layer = 2;
  model_.dsa = &dsa;
  model_.dsv4_attn = &v4;
  model_.dsv41_attn = &v41;
  PipelineConfig pipeline;
  pipeline.lower_layer_idx = 0;
  pipeline.upper_layer_idx = 1;
  BaseModelCacheLayout cache_layout;
  cache_layout.RegisterBlockCacheLayout("SWA-cache",
                                        std::make_shared<DeepSeekV41SwaCacheLayout>(model_, pipeline, runtime_));
  for (int rank : {1, 3}) {
    SCOPED_TRACE(rank);
    DeepSeekV41SharedAttentionMeta full_shared;
    auto& full = full_shared.shared_indexer;
    full.Init(runtime_, model_, 2, 3, 0);
    auto request = Request(30000, 1024);
    Dsv4IndexerBatchMeta full_batch;
    full.BindBatchViews({&request}, Dsv4IndexerBatchMeta::Type::kPrefill, full_batch);
    full.Prepare(full_batch, context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetH2DStream());
    ASSERT_TRUE(full_batch.ratio_metas[0].shard.enabled);
    EXPECT_EQ(full_batch.ratio_metas[0].shard.token_begin, 0u);
    EXPECT_EQ(full_batch.ratio_metas[0].shard.padded_rows, 256u);
    const auto full_lods = full_batch.ratio_metas[0].chunk_lod_host;

    DeepSeekV41TailAttentionMetadata tail;
    tail.Init(runtime_, model_, full_shared, rank, 2, 0, 3, &cache_layout);
    auto& replay = tail.shared->shared_indexer;
    Dsv4IndexerBatchMeta replay_batch;
    replay.BindBatchViews({&request}, Dsv4IndexerBatchMeta::Type::kPrefill, replay_batch, {512});
    replay.Prepare(replay_batch, context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetH2DStream());
    EXPECT_NE(replay_batch.positions_tensor.GetPtr<void>(), full_batch.positions_tensor.GetPtr<void>());
    EXPECT_NE(replay_batch.block_table_tensor.GetPtr<void>(), full_batch.block_table_tensor.GetPtr<void>());
    EXPECT_EQ(replay_batch.positions_host.front(), 30512);
    for (size_t i = 0; i < replay_batch.ratio_metas.size(); ++i) {
      const auto& ratio = replay_batch.ratio_metas[i];
      ASSERT_TRUE(ratio.shard.enabled);
      EXPECT_EQ(ratio.shard.token_begin, static_cast<size_t>(rank) * 128);
      EXPECT_EQ(ratio.shard.padded_rows, 128u);
      EXPECT_NE(ratio.seq_lens_tensor.GetPtr<void>(), full_batch.ratio_metas[i].seq_lens_tensor.GetPtr<void>());
      EXPECT_NE(ratio.chunk_lod_tensor.GetPtr<void>(), full_batch.ratio_metas[i].chunk_lod_tensor.GetPtr<void>());
      for (const auto& chunk : ratio.chunks) {
        const auto* lod = ratio.chunk_lod_host.data() + chunk.lod_offset;
        const int endpoint = ratio.compress_ratio == 2 ? lod[5] : lod[3];
        EXPECT_EQ(endpoint, replay_batch.positions_host[chunk.token_offset + chunk.token_num - 1] + 1);
      }
      EXPECT_EQ(Read<int32_t>(ratio.chunk_lod_tensor), ratio.chunk_lod_host);
    }
    EXPECT_TRUE(full_batch.ratio_metas[0].shard.enabled);
    EXPECT_EQ(full_batch.ratio_metas[0].chunk_lod_host, full_lods);
    EXPECT_EQ(Read<int32_t>(full_batch.ratio_metas[0].chunk_lod_tensor), full_lods);
  }
}

TEST_F(Dsv4IndexerMetaTest, ReusedBatchClearsLayoutsAndUploadsDecodeFragments) {
  ConfigureSharding(1);
  auto request = Request(32000, 512);
  Dsv4IndexerBatchMeta meta;
  owner_.BindBatchViews({&request}, Dsv4IndexerBatchMeta::Type::kPrefill, meta);
  Prepare(meta);
  ASSERT_TRUE(meta.ratio_metas[0].shard.enabled);
  owner_.ResetCursor();
  owner_.BindBatchViews({}, Dsv4IndexerBatchMeta::Type::kPrefill, meta);
  Prepare(meta);
  for (const auto& ratio : meta.ratio_metas) {
    EXPECT_FALSE(ratio.shard.enabled);
    EXPECT_EQ(ratio.shard.token_begin, 0u);
    EXPECT_EQ(ratio.shard.token_num, 0u);
    EXPECT_TRUE(ratio.chunks.empty());
  }
  // A single wide MTP request now meets the decode workload gates and spans ranks.
  request = Request(65024, 512);
  owner_.BindBatchViews({&request}, Dsv4IndexerBatchMeta::Type::kDecode, meta);
  Prepare(meta);
  for (const auto& ratio : meta.ratio_metas) {
    EXPECT_TRUE(ratio.shard.enabled);
    EXPECT_EQ(ratio.shard.token_begin, 128u);
    EXPECT_EQ(ratio.shard.token_num, 128u);
    EXPECT_TRUE(ratio.chunks.empty());
  }
  EXPECT_EQ(meta.query_lod_host, (std::vector<int32_t>{0, 512}));
  EXPECT_EQ(Read<int32_t>(meta.query_lod_tensor), meta.query_lod_host);
  const auto& c1 = meta.ratio_metas[0];
  EXPECT_EQ(c1.chunk_lod_host, (std::vector<int32_t>{0, 128, 65280}));
  EXPECT_EQ(Read<int32_t>(c1.chunk_lod_tensor), c1.chunk_lod_host);
  EXPECT_TRUE(meta.ratio_metas[1].chunk_lod_host.empty());

  // Rebind the same batch for a small decode step; no shard or local LOD may leak through.
  owner_.ResetCursor();
  request = Request(65024, 1);
  owner_.BindBatchViews({&request}, Dsv4IndexerBatchMeta::Type::kDecode, meta);
  Prepare(meta);
  EXPECT_EQ(Read<int32_t>(meta.query_lod_tensor), (std::vector<int32_t>{0, 1}));
  for (const auto& ratio : meta.ratio_metas) {
    EXPECT_FALSE(ratio.shard.enabled);
    EXPECT_EQ(ratio.shard.token_begin, 0u);
    EXPECT_EQ(ratio.shard.token_num, meta.token_num);
    EXPECT_TRUE(ratio.chunks.empty());
    EXPECT_TRUE(ratio.chunk_lod_host.empty());
  }
}

}  // namespace
}  // namespace ksana_llm
