/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "device/device_context.h"
#include "models/base/attention_meta/dsa_attention_meta_builder.h"
#include "models/base/attention_meta/indexer_attention_meta_builder.h"
#include "models/base/cp_coordinator.h"
#include "tests/test.h"

namespace ksana_llm {

class IndexerAttentionMetaTest : public testing::Test {
 protected:
  void SetUp() override {
    // These builders only need synthetic request geometry and an H2D stream.
    model_config_ = std::make_shared<BaseModelConfig>();
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);

    runtime_config_.max_chunked_kv_tokens = 100;
    runtime_config_.max_batch_size = 16;
    runtime_config_.max_step_token_num = 256;
    runtime_config_.max_seq_len = 8192;
    runtime_config_.parallel_basic_config.attn_tensor_parallel_size = 1;

    EventCreateWithFlags(&kvcache_offset_event_, EVENT_DISABLE_TIMING);
    EventCreateWithFlags(&rotary_embedding_event_, EVENT_DISABLE_TIMING);

    InitIndexerShared(/*compress_ratio=*/1, runtime_config_);
  }

  void TearDown() override {
    StreamSynchronize(context_->device->GetH2DStream());
    EventDestroy(kvcache_offset_event_);
    EventDestroy(rotary_embedding_event_);
  }

  // (Re-)initialize IndexerSharedAttentionMeta fields directly without going through Init().
  // This allows tests to reconfigure chunk limits mid-test.
  void InitIndexerShared(int compress_ratio, const RuntimeConfig& rc) {
    indexer_shared_ = IndexerSharedAttentionMeta{};
    indexer_shared_.InitCore(rc, 0, compress_ratio);
    // Reset all write-offset cursors to zero (shape[0] tracks how many elements are in use).
    ResetSharedOffsets();
  }

  void ResetSharedOffsets() { indexer_shared_.ResetCursor(); }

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

  // Bind a fixture-owned Dsv41AttnConfig so PrepareCuSeqLen takes the
  // hierarchical branch; model_config_ is rebuilt in every
  // SetUp, so the pointer never leaks across tests.
  void EnableHierarchicalIndexer() {
    dsv41_attn_cfg_.candidate_source_layer_id = 0;
    dsv41_attn_cfg_.candidate_block_size = 8;
    dsv41_attn_cfg_.candidate_topk_blocks = 2048;
    model_config_->dsv41_attn = &dsv41_attn_cfg_;
  }

  // Build a FlashAttentionMeta with dp_reqs populated from extend/prefix arrays.
  void BuildFlashInput(const std::vector<int>& extend_lens, const std::vector<int>& prefix_lens) {
    flash_meta_.dp_reqs.clear();
    flash_meta_.total_dp_input_ids_len = 0;
    reqs_.clear();
    for (size_t i = 0; i < extend_lens.size(); ++i) {
      const int seq_len = extend_lens[i] + prefix_lens[i];
      ForwardRequest req;
      req.forwarding_tokens = std::make_shared<std::vector<int>>(seq_len, 0);
      req.kv_cached_token_num = prefix_lens[i];
      req.prefix_cache_len = prefix_lens[i];
      reqs_.push_back(req);
    }
    for (size_t i = 0; i < reqs_.size(); ++i) {
      flash_meta_.dp_reqs.push_back(&reqs_[i]);
      flash_meta_.total_dp_input_ids_len += extend_lens[i];
    }
  }

  void SetLocalPositions(const std::vector<int>& positions) {
    flash_meta_.local_abs_positions_host = Tensor(LOCATION_HOST, TYPE_INT32, {positions.size()});
    if (!positions.empty()) {
      std::copy(positions.begin(), positions.end(), flash_meta_.local_abs_positions_host.GetPtr<int>());
    }
  }

  IndexerSharedAttentionMeta indexer_shared_;
  IndexerAttentionMeta indexer_meta_;
  FlashAttentionMeta flash_meta_;
  std::vector<ForwardRequest> reqs_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<BaseModelConfig> model_config_;
  Dsv41AttnConfig dsv41_attn_cfg_;
  RuntimeConfig runtime_config_;
  std::vector<std::string> kv_cache_types_;
  std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> kv_cache_layer_offsets_;
  Event kvcache_offset_event_;
  Event rotary_embedding_event_;
};

// ── PrepareChunk (exercised via PrepareFlashIndexer) ──────────────────────────

TEST_F(IndexerAttentionMetaTest, PrepareChunk_SingleReqNoPrefix) {
  // Single req, no prefix → one chunk.
  BuildFlashInput(/*extend_lens=*/{5}, /*prefix_lens=*/{0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const int* token_starts = indexer_shared_.chunk_token_starts_host.GetPtr<int>();
  const int* kv_ranges = indexer_shared_.chunk_kv_token_ranges_host.GetPtr<int>();

  EXPECT_EQ(indexer_shared_.chunk_token_starts_host.shape[0], 2);
  EXPECT_EQ(indexer_shared_.chunk_kv_token_ranges_host.shape[0], 2);
  EXPECT_EQ(token_starts[0], 0);
  EXPECT_EQ(token_starts[1], 5);
  EXPECT_EQ(kv_ranges[0], 0);
  EXPECT_EQ(kv_ranges[1], 5);
}

TEST_F(IndexerAttentionMetaTest, ColdChunksCanExceedRequestCapacity) {
  const std::vector<int> extend = {4608, 4608};
  const size_t total_tokens = std::accumulate(extend.begin(), extend.end(), size_t{0});
  constexpr size_t kChunkQTokens = 128;
  const size_t expected_chunks = (total_tokens + kChunkQTokens - 1) / kChunkQTokens;
  runtime_config_.max_step_token_num = total_tokens;
  runtime_config_.max_batch_size = 64;
  runtime_config_.max_seq_len = 1048576;
  runtime_config_.max_chunked_kv_tokens = 1048576;
  ASSERT_GT(expected_chunks, runtime_config_.max_batch_size);
  for (int ratio : {1, 2}) {
    InitIndexerShared(ratio, runtime_config_);
    indexer_shared_.max_chunked_q_tokens = kChunkQTokens;
    BuildFlashInput(extend, std::vector<int>(extend.size(), 0));
    PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
    StreamSynchronize(context_->device->GetH2DStream());
    ASSERT_EQ(indexer_shared_.chunk_token_starts_host.shape[0], expected_chunks + 1);
    const auto* starts = indexer_shared_.chunk_token_starts_host.GetPtr<int>();
    for (size_t chunk = 0; chunk <= expected_chunks; ++chunk) {
      EXPECT_EQ(starts[chunk], std::min(chunk * kChunkQTokens, total_tokens));
    }
    EXPECT_EQ(indexer_meta_.cu_seq_len_end_host.size(), total_tokens);
    EXPECT_GT(indexer_shared_.chunk_capacity, expected_chunks);
  }
}

TEST_F(IndexerAttentionMetaTest, PrefixMixedChunksPreserveEveryCausalRow) {
  constexpr int kSequence = 1048576;
  runtime_config_.max_step_token_num = 9216;
  runtime_config_.max_batch_size = 64;
  runtime_config_.max_seq_len = kSequence;
  runtime_config_.max_chunked_kv_tokens = kSequence;
  std::vector<int> extend(64, 1), prefix(64, kSequence - 1);
  extend[0] = 8192;
  prefix[0] = kSequence - extend[0];
  const size_t total_tokens = std::accumulate(extend.begin(), extend.end(), size_t{0});
  BuildFlashInput(extend, prefix);
  // Keep explicit chunk counts as independent oracles for mixed Q/KV boundary behavior.
  const std::pair<int, size_t> cases[] = {{1024, 71}, {352, 87}, {128, 127}};
  for (const auto& [q, expected_chunks] : cases) {
    SCOPED_TRACE(::testing::Message() << "Q=" << q);
    InitIndexerShared(1, runtime_config_);
    indexer_shared_.max_chunked_q_tokens = q;
    PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
    StreamSynchronize(context_->device->GetH2DStream());
    ASSERT_EQ(indexer_shared_.chunk_token_starts_host.shape[0], expected_chunks + 1);
    const auto* starts = indexer_shared_.chunk_token_starts_host.GetPtr<int>();
    const auto* ranges = indexer_shared_.chunk_kv_token_ranges_host.GetPtr<int>();
    EXPECT_EQ(starts[0], 0);
    EXPECT_EQ(starts[expected_chunks], total_tokens);
    for (size_t chunk = 0; chunk < expected_chunks; ++chunk) {
      EXPECT_GT(starts[chunk + 1], starts[chunk]);
      EXPECT_LE(starts[chunk + 1] - starts[chunk], q);
      EXPECT_GE(ranges[2 * chunk + 1], ranges[2 * chunk]);
      EXPECT_LE(ranges[2 * chunk + 1] - ranges[2 * chunk], kSequence);
    }
    size_t row = 0;
    ASSERT_EQ(indexer_meta_.cu_seq_len_end_host.size(), total_tokens);
    ASSERT_EQ(indexer_meta_.batch_indices_host.size(), total_tokens);
    for (size_t request = 0; request < extend.size(); ++request) {
      for (int token = 0; token < extend[request]; ++token, ++row) {
        EXPECT_EQ(indexer_meta_.cu_seq_len_end_host[row], prefix[request] + token + 1);
        EXPECT_EQ(indexer_meta_.batch_indices_host[row], static_cast<int>(request));
        EXPECT_EQ(indexer_meta_.cu_seq_len_k_end_host[row] - indexer_meta_.cu_seq_len_k_start_host[row],
                  prefix[request] + token + 1);
      }
    }
  }
}

TEST_F(IndexerAttentionMetaTest, LiveShapeDoesNotShrinkChunkAllocation) {
  indexer_shared_.max_chunked_q_tokens = 4;
  const auto capacity = indexer_shared_.chunk_capacity;
  auto* pointer = indexer_shared_.chunk_token_starts_host.GetPtr<int>();
  for (int tokens : {100, 1, 100}) {
    ResetSharedOffsets();
    BuildFlashInput({tokens}, {0});
    PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
    StreamSynchronize(context_->device->GetH2DStream());
    EXPECT_EQ(indexer_shared_.chunk_capacity, capacity);
    EXPECT_EQ(indexer_shared_.chunk_token_starts_host.GetPtr<int>(), pointer);
    EXPECT_EQ(indexer_shared_.chunk_token_starts_host.shape[0], static_cast<size_t>((tokens + 3) / 4 + 1));
  }
}

TEST_F(IndexerAttentionMetaTest, ChunkGuardPreservesPhysicalTailCanaries) {
  constexpr int kGuard = 0x13579bdf;
  for (bool cp : {false, true}) {
    std::array<int, 3> starts{kGuard, kGuard, kGuard}, ranges{kGuard, kGuard, kGuard};
    std::array<int, 2> maxima{kGuard, kGuard};
    indexer_shared_.chunk_capacity = 1;
    indexer_shared_.chunk_token_starts_host =
        Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2}, starts.data());
    indexer_shared_.chunk_kv_token_ranges_host =
        Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2}, ranges.data());
    indexer_shared_.chunk_max_compressed_kv_lens_host =
        Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1}, maxima.data());
    indexer_shared_.max_chunked_q_tokens = 2;
    BuildFlashInput({8}, {0});
    auto config = MakeConfig();
    if (cp) {
      config.cp_size = 2;
      SetLocalPositions({0, 1, 6, 7});
    }
    EXPECT_THROW(PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, config), std::runtime_error);
    EXPECT_EQ(starts.back(), kGuard);
    EXPECT_EQ(ranges.back(), kGuard);
    EXPECT_EQ(maxima.back(), kGuard);
  }
}

TEST_F(IndexerAttentionMetaTest, InvalidChunkBudgetsThrowBeforeLooping) {
  BuildFlashInput({1}, {0});
  indexer_shared_.max_chunked_q_tokens = 0;
  EXPECT_THROW(PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig()), std::runtime_error);
  indexer_shared_.max_chunked_q_tokens = 4;
  BuildFlashInput({1}, {100});
  EXPECT_THROW(PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig()), std::runtime_error);
}

TEST_F(IndexerAttentionMetaTest, InitRejectsCapacityOverflowBeforeAllocating) {
  IndexerSharedAttentionMeta other;
  auto invalid = runtime_config_;
  invalid.max_step_token_num = std::numeric_limits<size_t>::max();
  EXPECT_THROW(other.InitCore(invalid, 0, 1), std::runtime_error);
  EXPECT_THROW(other.InitCore(runtime_config_, 0, 0), std::runtime_error);
}

TEST_F(IndexerAttentionMetaTest, PrepareChunk_TwoReqsNoPrefix_SingleChunk) {
  // Two reqs, no prefix → single chunk covering both.
  BuildFlashInput(/*extend_lens=*/{5, 3}, /*prefix_lens=*/{0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const int* token_starts = indexer_shared_.chunk_token_starts_host.GetPtr<int>();
  const int* kv_ranges = indexer_shared_.chunk_kv_token_ranges_host.GetPtr<int>();

  EXPECT_EQ(indexer_shared_.chunk_token_starts_host.shape[0], 2);
  EXPECT_EQ(indexer_shared_.chunk_kv_token_ranges_host.shape[0], 2);
  EXPECT_EQ(token_starts[0], 0);
  EXPECT_EQ(token_starts[1], 8);
  EXPECT_EQ(kv_ranges[0], 0);
  EXPECT_EQ(kv_ranges[1], 8);
}

TEST_F(IndexerAttentionMetaTest, PrepareChunk_PrefixCausesKVSplit) {
  // Prefix causes split when accumulated KV exceeds max_chunked_kv_tokens.
  runtime_config_.max_chunked_kv_tokens = 10;
  InitIndexerShared(/*compress_ratio=*/1, runtime_config_);
  // req0: extend=5, prefix=0 → KV=5. req1: extend=3, prefix=6 → prefix KV (6) + req0 KV (5) = 11 ≥ 10 → split.
  BuildFlashInput(/*extend_lens=*/{5, 3}, /*prefix_lens=*/{0, 6});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const int* token_starts = indexer_shared_.chunk_token_starts_host.GetPtr<int>();
  const int* kv_ranges = indexer_shared_.chunk_kv_token_ranges_host.GetPtr<int>();

  EXPECT_EQ(indexer_shared_.chunk_token_starts_host.shape[0], 3);
  EXPECT_EQ(indexer_shared_.chunk_kv_token_ranges_host.shape[0], 4);
  EXPECT_EQ(token_starts[0], 0);
  EXPECT_EQ(token_starts[1], 5);
  EXPECT_EQ(token_starts[2], 8);
  EXPECT_EQ(kv_ranges[0], 0);
  EXPECT_EQ(kv_ranges[1], 5);
  EXPECT_EQ(kv_ranges[2], 5);
  EXPECT_EQ(kv_ranges[3], 14);
}

TEST_F(IndexerAttentionMetaTest, PrepareChunk_QTokenLimitCausesSplit) {
  // Q token limit causes split even when KV budget is ample.
  // Allocate tensors large enough for 20 tokens, then override max_chunked_q_tokens
  // to 12 to trigger the split — the two values must be kept separate because the
  // device tensors must be >= total token count while the chunk limit can be smaller.
  runtime_config_.max_step_token_num = 64;
  runtime_config_.max_seq_len = 256;
  runtime_config_.max_chunked_kv_tokens = 100;
  InitIndexerShared(/*compress_ratio=*/1, runtime_config_);
  indexer_shared_.max_chunked_q_tokens = 12;  // force Q-limit split on 20-token request
  // One request with 20 tokens, max Q per chunk = 12 → split into two chunks.
  BuildFlashInput(/*extend_lens=*/{20}, /*prefix_lens=*/{0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const int* token_starts = indexer_shared_.chunk_token_starts_host.GetPtr<int>();
  const int* kv_ranges = indexer_shared_.chunk_kv_token_ranges_host.GetPtr<int>();

  EXPECT_EQ(indexer_shared_.chunk_token_starts_host.shape[0], 3);
  EXPECT_EQ(indexer_shared_.chunk_kv_token_ranges_host.shape[0], 4);
  EXPECT_EQ(token_starts[0], 0);
  EXPECT_EQ(token_starts[1], 12);
  EXPECT_EQ(token_starts[2], 20);
  EXPECT_EQ(kv_ranges[0], 0);
  EXPECT_EQ(kv_ranges[1], 12);
  EXPECT_EQ(kv_ranges[2], 0);
  EXPECT_EQ(kv_ranges[3], 20);
}

TEST_F(IndexerAttentionMetaTest, PrepareChunk_FullQChunkBeforeNextRequestPrefix) {
  for (const int ratio : {1, 2, 4}) {
    SCOPED_TRACE(ratio);
    InitIndexerShared(ratio, runtime_config_);
    indexer_shared_.max_chunked_q_tokens = 12;
    BuildFlashInput(/*extend_lens=*/{12, 3}, /*prefix_lens=*/{0, 6});
    PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

    ASSERT_EQ(indexer_shared_.chunk_token_starts_host.shape[0], 3u);
    const auto* q_starts = indexer_shared_.chunk_token_starts_host.GetPtr<int32_t>();
    EXPECT_EQ((std::vector<int32_t>(q_starts, q_starts + 3)), (std::vector<int32_t>{0, 12, 15}));
    const auto* kv_ranges = indexer_shared_.chunk_kv_token_ranges_host.GetPtr<int32_t>();
    EXPECT_EQ((std::vector<int32_t>(kv_ranges, kv_ranges + 4)),
              (std::vector<int32_t>{0, 12 / ratio, 12 / ratio, 12 / ratio + 9 / ratio}));
    StreamSynchronize(context_->device->GetH2DStream());
  }
}

// ── PrepareBatchIndices (exercised via PrepareFlashIndexer) ───────────────────

TEST_F(IndexerAttentionMetaTest, PrepareBatchIndices_SingleReq) {
  ResetSharedOffsets();
  // Single request → batch_indices are all 0.
  BuildFlashInput(/*extend_lens=*/{5}, /*prefix_lens=*/{0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& batch_indices = indexer_meta_.batch_indices_host;
  ASSERT_EQ(batch_indices.size(), 5u);
  for (size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(batch_indices[i], 0);
  }
}

TEST_F(IndexerAttentionMetaTest, PrepareBatchIndices_MultiReqs) {
  ResetSharedOffsets();
  // Multiple requests → batch_indices match each token's owning request.
  BuildFlashInput(/*extend_lens=*/{3, 2, 4}, /*prefix_lens=*/{0, 0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& batch_indices = indexer_meta_.batch_indices_host;
  ASSERT_EQ(batch_indices.size(), 9u);
  EXPECT_EQ(batch_indices[0], 0);
  EXPECT_EQ(batch_indices[1], 0);
  EXPECT_EQ(batch_indices[2], 0);
  EXPECT_EQ(batch_indices[3], 1);
  EXPECT_EQ(batch_indices[4], 1);
  EXPECT_EQ(batch_indices[5], 2);
  EXPECT_EQ(batch_indices[6], 2);
  EXPECT_EQ(batch_indices[7], 2);
  EXPECT_EQ(batch_indices[8], 2);
}

// ── PrepareCuSeqLen flash path (exercised via PrepareFlashIndexer) ─────────────

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Flash_NoChunking) {
  ResetSharedOffsets();
  // Flash, no chunking → each token's cu_seq_len starts at 0, end = position within request.
  BuildFlashInput(/*extend_lens=*/{3, 2}, /*prefix_lens=*/{0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& end = indexer_meta_.cu_seq_len_end_host;
  ASSERT_EQ(end.size(), 5u);
  std::vector<int> expected_end = {1, 2, 3, 1, 2};
  for (size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(end[i], expected_end[i]) << "end i=" << i;
  }
}

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Flash_WithChunking) {
  // Flash with chunking → tokens after a split continue from their prefix position.
  runtime_config_.max_chunked_kv_tokens = 10;
  InitIndexerShared(/*compress_ratio=*/1, runtime_config_);
  ResetSharedOffsets();
  // req0: extend=3, prefix=0 → KV=3. req1: extend=2, prefix=8 → prefix alone (8) + req0 KV (3) = 11 > 10 → split.
  BuildFlashInput(/*extend_lens=*/{3, 2}, /*prefix_lens=*/{0, 8});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& end = indexer_meta_.cu_seq_len_end_host;
  ASSERT_EQ(end.size(), 5u);
  std::vector<int> expected_end = {1, 2, 3, 9, 10};
  for (size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(end[i], expected_end[i]) << "end i=" << i;
  }
}

// ── cu_seq_len_k (GEMM-facing chunk-relative KV ranges) ────────────────────────

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Flash_MultiReqsSameChunk) {
  ResetSharedOffsets();
  BuildFlashInput(/*extend_lens=*/{5, 3}, /*prefix_lens=*/{0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& end = indexer_meta_.cu_seq_len_end_host;
  const auto& k_start = indexer_meta_.cu_seq_len_k_start_host;
  const auto& k_end = indexer_meta_.cu_seq_len_k_end_host;
  ASSERT_EQ(end.size(), 8u);
  ASSERT_EQ(k_start.size(), 8u);
  ASSERT_EQ(k_end.size(), 8u);
  std::vector<int> expected_end = {1, 2, 3, 4, 5, 1, 2, 3};
  // GEMM-facing arrays: req0 occupies chunk-KV rows [0,5), req1 rows [5,8).
  std::vector<int> expected_k_start = {0, 0, 0, 0, 0, 5, 5, 5};
  std::vector<int> expected_k_end = {1, 2, 3, 4, 5, 6, 7, 8};
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(end[i], expected_end[i]) << "end i=" << i;
    EXPECT_EQ(k_start[i], expected_k_start[i]) << "k_start i=" << i;
    EXPECT_EQ(k_end[i], expected_k_end[i]) << "k_end i=" << i;
  }
}

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Flash_ChunkSplitRestartsAtZero) {
  // Each chunk re-gathers the KV starting at its first request's compressed
  // offset → k_start stays 0 when every chunk holds exactly one request.
  runtime_config_.max_chunked_kv_tokens = 10;
  InitIndexerShared(/*compress_ratio=*/1, runtime_config_);
  ResetSharedOffsets();
  // req0: extend=3, prefix=0. req1: extend=2, prefix=8 → split into 2 chunks.
  BuildFlashInput(/*extend_lens=*/{3, 2}, /*prefix_lens=*/{0, 8});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& k_start = indexer_meta_.cu_seq_len_k_start_host;
  const auto& k_end = indexer_meta_.cu_seq_len_k_end_host;
  ASSERT_EQ(k_start.size(), 5u);
  ASSERT_EQ(k_end.size(), 5u);
  for (size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(k_start[i], 0) << "k_start i=" << i;
  }
  // req1 (prefix=8): k_end = k_start + (prefix + i) = {9, 10}.
  EXPECT_EQ(k_end[3], 9);
  EXPECT_EQ(k_end[4], 10);
}

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Flash_ReqSpanningChunks) {
  // A single request split across chunks by the Q-token limit: every chunk
  // re-gathers the request's full KV from its own compressed offset, so the
  // chunk-relative start is 0 in both chunks.
  runtime_config_.max_step_token_num = 64;
  runtime_config_.max_seq_len = 256;
  runtime_config_.max_chunked_kv_tokens = 100;
  InitIndexerShared(/*compress_ratio=*/1, runtime_config_);
  indexer_shared_.max_chunked_q_tokens = 12;  // force Q-limit split on 20-token request
  ResetSharedOffsets();
  BuildFlashInput(/*extend_lens=*/{20}, /*prefix_lens=*/{0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& k_start = indexer_meta_.cu_seq_len_k_start_host;
  const auto& k_end = indexer_meta_.cu_seq_len_k_end_host;
  ASSERT_EQ(k_start.size(), 20u);
  ASSERT_EQ(k_end.size(), 20u);
  for (size_t i = 0; i < 20; ++i) {
    EXPECT_EQ(k_start[i], 0) << "k_start i=" << i;
  }
  EXPECT_EQ(k_end[0], 1);
  EXPECT_EQ(k_end[11], 12);
  EXPECT_EQ(k_end[19], 20);
}

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Flash_CompressRatio4MultiReqs) {
  // compress_ratio=4 (kpool/C4): the chunk-relative offset is measured in
  // compressed (pooled) entries.
  InitIndexerShared(/*compress_ratio=*/4, runtime_config_);
  ResetSharedOffsets();
  // req0: 16 tokens → 4 pools; req1: 8 tokens → 2 pools. Single chunk.
  BuildFlashInput(/*extend_lens=*/{16, 8}, /*prefix_lens=*/{0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& k_start = indexer_meta_.cu_seq_len_k_start_host;
  const auto& k_end = indexer_meta_.cu_seq_len_k_end_host;
  ASSERT_EQ(k_start.size(), 24u);
  ASSERT_EQ(k_end.size(), 24u);
  // req0 rows [0,4); req1 rows [4,6).
  EXPECT_EQ(k_start[0], 0);
  EXPECT_EQ(k_start[15], 0);
  EXPECT_EQ(k_start[16], 4);
  EXPECT_EQ(k_start[23], 4);
  // req0 last token (i=16): k_end = 4; req1 last token (i=8): k_end = 4 + 2.
  EXPECT_EQ(k_end[15], 4);
  EXPECT_EQ(k_end[23], 6);
}

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Flash_CompressRatio2MultiReqs) {
  // compress_ratio=2 (V4.1 C2): entries count complete (even, odd) pairs, so
  // end = (prefix + i) / 2 counts the pairs stored after 0-based position
  // prefix + i - 1.
  InitIndexerShared(/*compress_ratio=*/2, runtime_config_);
  ResetSharedOffsets();
  // req0: 6 tokens → 3 compressed entries; req1: 4 tokens → 2.
  BuildFlashInput(/*extend_lens=*/{6, 4}, /*prefix_lens=*/{0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& end = indexer_meta_.cu_seq_len_end_host;
  const auto& k_start = indexer_meta_.cu_seq_len_k_start_host;
  const auto& k_end = indexer_meta_.cu_seq_len_k_end_host;
  ASSERT_EQ(k_start.size(), 10u);
  ASSERT_EQ(k_end.size(), 10u);
  // req0 rows [0,3); req1 rows [3,5).
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(k_start[i], 0) << "k_start i=" << i;
  }
  for (int i = 6; i < 10; ++i) {
    EXPECT_EQ(k_start[i], 3) << "k_start i=" << i;
  }
  // req0 tokens i=[1..6]: end = i/2 = {0,1,1,2,2,3}; req1: 3 + i/2.
  std::vector<int> expected_end = {0, 1, 1, 2, 2, 3, 0, 1, 1, 2};
  std::vector<int> expected_k_end = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5};
  for (size_t i = 0; i < 10u; ++i) {
    EXPECT_EQ(end[i], expected_end[i]) << "end i=" << i;
    EXPECT_EQ(k_end[i], expected_k_end[i]) << "k_end i=" << i;
  }
}

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Flash_HierarchicalBlocks) {
  // Hierarchical indexer (dsv41_attn with candidate_block_size=8): each token
  // additionally records DivRoundUp(visible, 8) candidate blocks.
  // req0: prefix=32, i=[1..4] → visible={16,17,17,18} → blocks={2,3,3,3}
  // req1: prefix=0,  i=[1..8] → visible={0,1,1,2,2,3,3,4} → blocks={0,1,1,1,1,1,1,1}
  InitIndexerShared(/*compress_ratio=*/2, runtime_config_);
  ResetSharedOffsets();
  EnableHierarchicalIndexer();
  BuildFlashInput(/*extend_lens=*/{4, 8}, /*prefix_lens=*/{32, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  if (!dsv41_attn_cfg_.IsHierarchicalIndexerEnabled()) {
    EXPECT_TRUE(indexer_meta_.cu_seq_len_blocks_host.empty());
    ResetSharedOffsets();
    PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
    EXPECT_TRUE(indexer_meta_.cu_seq_len_blocks_host.empty());
    return;
  }

  const std::vector<int> expected_blocks = {2, 3, 3, 3, 0, 1, 1, 1, 1, 1, 1, 1};
  ASSERT_EQ(indexer_meta_.cu_seq_len_blocks_host.size(), 12u);
  for (size_t i = 0; i < 12u; ++i) {
    EXPECT_EQ(indexer_meta_.cu_seq_len_blocks_host[i], expected_blocks[i]) << "blocks i=" << i;
  }
  EXPECT_EQ(indexer_shared_.cu_seq_len_blocks_tensor.shape[0], 12u);
  EXPECT_EQ(indexer_meta_.cu_seq_len_blocks_tensor.shape[0], 12u);

  // Second batch: the cursor reset must rewind the shared write offset, so the
  // new blocks view starts at element 0 again instead of past batch one.
  ResetSharedOffsets();
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
  ASSERT_EQ(indexer_meta_.cu_seq_len_blocks_host.size(), 12u);
  for (size_t i = 0; i < 12u; ++i) {
    EXPECT_EQ(indexer_meta_.cu_seq_len_blocks_host[i], expected_blocks[i]) << "blocks2 i=" << i;
  }
  EXPECT_EQ(indexer_shared_.cu_seq_len_blocks_tensor.shape[0], 12u);
  EXPECT_EQ(indexer_meta_.cu_seq_len_blocks_tensor.GetPtr<void>(),
            indexer_shared_.cu_seq_len_blocks_tensor.GetPtr<void>());
}

// ── PrepareCuSeqLen paged path (exercised via PreparePagedIndexer) ─────────────

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Paged) {
  ResetSharedOffsets();
  // Paged (decode) path: two requests with the same q_seq_len (=2).
  // Requests in a paged batch all have the same q_seq_len.
  ForwardRequest req0, req1;
  req0.forwarding_tokens = std::make_shared<std::vector<int>>(5, 0);  // seq=5, extend=2, prefix=3
  req0.kv_cached_token_num = 3;
  req0.prefix_cache_len = 3;
  req1.forwarding_tokens = std::make_shared<std::vector<int>>(11, 0);  // seq=11, extend=2, prefix=9
  req1.kv_cached_token_num = 9;
  req1.prefix_cache_len = 9;

  PagedAttentionMeta page_meta;
  page_meta.dp_reqs = {&req0, &req1};
  page_meta.q_seq_len = 2;
  page_meta.total_dp_input_ids_len = 4;  // 2 per request

  PreparePagedIndexer(indexer_meta_, indexer_shared_, page_meta, MakeConfig());

  const auto& end = indexer_meta_.cu_seq_len_end_host;
  ASSERT_EQ(end.size(), 4u);
  // req0: prefix=3, tokens i=[1,2] → end=[4, 5]
  // req1: prefix=9, tokens i=[1,2] → end=[10, 11]
  std::vector<int> expected_end = {4, 5, 10, 11};
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(end[i], expected_end[i]) << "end i=" << i;
  }
  EXPECT_EQ(indexer_shared_.dp_decode_tokens, 4u);
}

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Paged_CompressRatio2) {
  // compress_ratio=2, paged: end = (prefix + i) / 2 counts stored pairs; both
  // tokens of an incomplete trailing pair report the same entry count.
  InitIndexerShared(/*compress_ratio=*/2, runtime_config_);
  ResetSharedOffsets();
  ForwardRequest req0, req1;
  req0.forwarding_tokens = std::make_shared<std::vector<int>>(5, 0);  // seq=5, extend=2, prefix=3
  req0.kv_cached_token_num = 3;
  req0.prefix_cache_len = 3;
  req1.forwarding_tokens = std::make_shared<std::vector<int>>(11, 0);  // seq=11, extend=2, prefix=9
  req1.kv_cached_token_num = 9;
  req1.prefix_cache_len = 9;

  PagedAttentionMeta page_meta;
  page_meta.dp_reqs = {&req0, &req1};
  page_meta.q_seq_len = 2;
  page_meta.total_dp_input_ids_len = 4;

  PreparePagedIndexer(indexer_meta_, indexer_shared_, page_meta, MakeConfig());

  const auto& end = indexer_meta_.cu_seq_len_end_host;
  ASSERT_EQ(end.size(), 4u);
  // req0: prefix=3, tokens i=[1,2] → (3+i)/2 = {2, 2}
  // req1: prefix=9, tokens i=[1,2] → (9+i)/2 = {5, 5}
  std::vector<int> expected_end = {2, 2, 5, 5};
  for (size_t i = 0; i < 4u; ++i) {
    EXPECT_EQ(end[i], expected_end[i]) << "end i=" << i;
  }
  EXPECT_EQ(indexer_shared_.dp_decode_tokens, 4u);
}

TEST_F(IndexerAttentionMetaTest, PrepareCuSeqLen_Paged_HierarchicalBlocks) {
  // Hierarchical indexer (dsv41_attn with candidate_block_size=8), paged path:
  // blocks = DivRoundUp((prefix + i) / 2, 8). Prefixes 16/32/64 straddle block
  // boundaries 8/16/32 so the values exercise every ceil step.
  InitIndexerShared(/*compress_ratio=*/2, runtime_config_);
  ResetSharedOffsets();
  EnableHierarchicalIndexer();
  ForwardRequest req0, req1, req2;
  // req0: prefix=16, i=[1,2] → visible={8,9} → blocks={1,2}
  req0.forwarding_tokens = std::make_shared<std::vector<int>>(18, 0);  // seq=18, extend=2, prefix=16
  req0.kv_cached_token_num = 16;
  req0.prefix_cache_len = 16;
  // req1: prefix=32, i=[1,2] → visible={16,17} → blocks={2,3}
  req1.forwarding_tokens = std::make_shared<std::vector<int>>(34, 0);  // seq=34, extend=2, prefix=32
  req1.kv_cached_token_num = 32;
  req1.prefix_cache_len = 32;
  // req2: prefix=64, i=[1,2] → visible={32,33} → blocks={4,5}
  req2.forwarding_tokens = std::make_shared<std::vector<int>>(66, 0);  // seq=66, extend=2, prefix=64
  req2.kv_cached_token_num = 64;
  req2.prefix_cache_len = 64;

  PagedAttentionMeta page_meta;
  page_meta.dp_reqs = {&req0, &req1, &req2};
  page_meta.q_seq_len = 2;
  page_meta.total_dp_input_ids_len = 6;

  PreparePagedIndexer(indexer_meta_, indexer_shared_, page_meta, MakeConfig());

  if (!dsv41_attn_cfg_.IsHierarchicalIndexerEnabled()) {
    EXPECT_TRUE(indexer_meta_.cu_seq_len_blocks_host.empty());
    ResetSharedOffsets();
    PreparePagedIndexer(indexer_meta_, indexer_shared_, page_meta, MakeConfig());
    EXPECT_TRUE(indexer_meta_.cu_seq_len_blocks_host.empty());
    return;
  }

  const std::vector<int> expected_blocks = {1, 2, 2, 3, 4, 5};
  const auto& blocks = indexer_meta_.cu_seq_len_blocks_host;
  ASSERT_EQ(blocks.size(), 6u);
  for (size_t i = 0; i < 6u; ++i) {
    EXPECT_EQ(blocks[i], expected_blocks[i]) << "blocks i=" << i;
  }
  EXPECT_EQ(indexer_shared_.cu_seq_len_blocks_tensor.shape[0], 6u);
  EXPECT_EQ(indexer_meta_.cu_seq_len_blocks_tensor.shape[0], 6u);

  // Second batch: cursor reset must restart the shared blocks view at offset 0.
  ResetSharedOffsets();
  PreparePagedIndexer(indexer_meta_, indexer_shared_, page_meta, MakeConfig());
  ASSERT_EQ(indexer_meta_.cu_seq_len_blocks_host.size(), 6u);
  for (size_t i = 0; i < 6u; ++i) {
    EXPECT_EQ(indexer_meta_.cu_seq_len_blocks_host[i], expected_blocks[i]) << "blocks2 i=" << i;
  }
  EXPECT_EQ(indexer_shared_.cu_seq_len_blocks_tensor.shape[0], 6u);
  EXPECT_EQ(indexer_meta_.cu_seq_len_blocks_tensor.GetPtr<void>(),
            indexer_shared_.cu_seq_len_blocks_tensor.GetPtr<void>());
  EXPECT_EQ(indexer_shared_.dp_decode_tokens, 6u);
}

// ── PrepareCompressedSeqLenOffset (exercised via PrepareFlashIndexer) ──────────

TEST_F(IndexerAttentionMetaTest, PrepareCompressedSeqLenOffset_CompressRatioOne) {
  // compress_ratio=1: compressed cumsum equals the raw cumsum.
  BuildFlashInput(/*extend_lens=*/{5, 3}, /*prefix_lens=*/{0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& off = indexer_meta_.compressed_seq_len_offset_host;
  ASSERT_EQ(off.size(), 3u);
  EXPECT_EQ(off[0], 0u);
  EXPECT_EQ(off[1], 5u);
  EXPECT_EQ(off[2], 8u);
}

TEST_F(IndexerAttentionMetaTest, PrepareCompressedSeqLenOffset_NonDivisibleNoCarry) {
  // compress_ratio=4, lens {13, 7}: per-request floors {3, 1} → {0, 3, 4}.
  // Dividing the raw cumsum instead would give floor(20/4) = 5, inventing a
  // phantom pool for req 1.
  InitIndexerShared(/*compress_ratio=*/4, runtime_config_);
  BuildFlashInput(/*extend_lens=*/{13, 7}, /*prefix_lens=*/{0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& off = indexer_meta_.compressed_seq_len_offset_host;
  ASSERT_EQ(off.size(), 3u);
  EXPECT_EQ(off[0], 0u);
  EXPECT_EQ(off[1], 3u);
  EXPECT_EQ(off[2], 4u);
}

TEST_F(IndexerAttentionMetaTest, PrepareCompressedSeqLenOffset_NonDivisibleCarry) {
  // compress_ratio=4, lens {5, 3}: per-request floors {1, 0} → {0, 1, 1}.
  // Dividing the raw cumsum instead would give floor(8/4) = 2, stealing an
  // entry from req 0's successor: req 1 has no complete pool and must claim
  // zero entries.
  InitIndexerShared(/*compress_ratio=*/4, runtime_config_);
  BuildFlashInput(/*extend_lens=*/{5, 3}, /*prefix_lens=*/{0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& off = indexer_meta_.compressed_seq_len_offset_host;
  ASSERT_EQ(off.size(), 3u);
  EXPECT_EQ(off[0], 0u);
  EXPECT_EQ(off[1], 1u);
  EXPECT_EQ(off[2], 1u);
}

TEST_F(IndexerAttentionMetaTest, PrepareCompressedSeqLenOffset_CompressRatio2) {
  // compress_ratio=2, lens {6, 4}: per-request floors {3, 2} → {0, 3, 5}; the
  // final chunk KV end must live in the same halved entry space.
  InitIndexerShared(/*compress_ratio=*/2, runtime_config_);
  ResetSharedOffsets();
  BuildFlashInput(/*extend_lens=*/{6, 4}, /*prefix_lens=*/{0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& off = indexer_meta_.compressed_seq_len_offset_host;
  ASSERT_EQ(off.size(), 3u);
  EXPECT_EQ(off[0], 0u);
  EXPECT_EQ(off[1], 3u);
  EXPECT_EQ(off[2], 5u);
  const int* kv_ranges = indexer_shared_.chunk_kv_token_ranges_host.GetPtr<int>();
  const size_t num_chunks = indexer_shared_.chunk_kv_token_ranges_host.shape[0] / 2;
  EXPECT_EQ(static_cast<size_t>(kv_ranges[2 * (num_chunks - 1) + 1]), off.back());
}

TEST_F(IndexerAttentionMetaTest, PrepareCompressedSeqLenOffset_WithPrefix) {
  // compress_ratio=4, lens {9, 17} (prefix {6, 5}): floors {2, 4} → {0, 2, 6}.
  InitIndexerShared(/*compress_ratio=*/4, runtime_config_);
  BuildFlashInput(/*extend_lens=*/{3, 12}, /*prefix_lens=*/{6, 5});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());

  const auto& off = indexer_meta_.compressed_seq_len_offset_host;
  ASSERT_EQ(off.size(), 3u);
  EXPECT_EQ(off[0], 0u);
  EXPECT_EQ(off[1], 2u);
  EXPECT_EQ(off[2], 6u);
  // Chunk KV ranges and the compressed cumsum must live in the same global
  // entry space: the last chunk end equals the final cumsum entry.
  const int* kv_ranges = indexer_shared_.chunk_kv_token_ranges_host.GetPtr<int>();
  const size_t num_chunks = indexer_shared_.chunk_kv_token_ranges_host.shape[0] / 2;
  EXPECT_EQ(static_cast<size_t>(kv_ranges[2 * (num_chunks - 1) + 1]), off.back());
}

// ── CP-localized indexer metadata (always on) ────────

TEST_F(IndexerAttentionMetaTest, CpLocalIndexerMatchesFullSequence) {
  const int ratio = 4;
  InitIndexerShared(ratio, runtime_config_);

  // Two requests (different lengths, no prefix) so batch-indices localization is exercised.
  BuildFlashInput(/*extend_lens=*/{16, 8}, /*prefix_lens=*/{0, 0});

  // Compute rank-0's zigzag-local new-token positions (cp_size=2).
  std::vector<int> seq_lens = {16, 8};
  std::vector<int> split_list, cp_reverse_index, per_rank_logical, per_rank_actual, local_abs;
  CpCoordinator::PartitionZigzag(seq_lens, 2, 0, split_list, cp_reverse_index, per_rank_logical,
                                 per_rank_actual, local_abs);

  // Reference: full-sequence path (cp_size=1).
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
  const std::vector<int> full_end = indexer_meta_.cu_seq_len_end_host;
  const std::vector<int> full_batch = indexer_meta_.batch_indices_host;
  const size_t full_context = indexer_shared_.dp_context_tokens;

  // Localized path (cp_size=2).
  ResetSharedOffsets();
  SetLocalPositions(local_abs);
  auto local_config = MakeConfig();
  local_config.cp_size = 2;
  local_config.cp_rank = 0;
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, local_config);

  const auto& local_end = indexer_meta_.cu_seq_len_end_host;
  const auto& local_batch = indexer_meta_.batch_indices_host;
  const auto& local_k_start = indexer_meta_.cu_seq_len_k_start_host;
  const auto& local_k_end = indexer_meta_.cu_seq_len_k_end_host;

  ASSERT_EQ(local_end.size(), local_abs.size());
  ASSERT_EQ(local_batch.size(), local_abs.size());
  ASSERT_EQ(local_k_start.size(), local_abs.size());
  ASSERT_EQ(local_k_end.size(), local_abs.size());

  for (size_t i = 0; i < local_abs.size(); ++i) {
    const int full_row = local_abs[i];
    EXPECT_EQ(local_end[i], full_end[full_row]) << "cu_seq_len_end i=" << i;
    EXPECT_EQ(local_batch[i], full_batch[full_row]) << "batch_indices i=" << i;
    // k_end - k_start == visible: chunk-relative offsets may differ from the full-seq path when the
    // local chunk's KV range starts at a later request, but the span must equal the causal count.
    EXPECT_EQ(local_k_end[i] - local_k_start[i], local_end[i]) << "k_range i=" << i;
  }

  // dp_context_tokens must equal this rank's local token count (the full-seq path used the full 24).
  EXPECT_EQ(indexer_shared_.dp_context_tokens, local_abs.size());
  EXPECT_EQ(full_context, size_t{24});
}

// Prefix only shifts the K-visible range; the zigzag localization of NEW tokens is unchanged, so the
// local-vs-full cu_seq_len_end mapping must still hold.
TEST_F(IndexerAttentionMetaTest, CpLocalIndexerWithPrefix) {
  const int ratio = 4;
  InitIndexerShared(ratio, runtime_config_);
  BuildFlashInput(/*extend_lens=*/{16, 8}, /*prefix_lens=*/{8, 4});

  std::vector<int> seq_lens = {16, 8};
  std::vector<int> split_list, cp_reverse_index, per_rank_logical, per_rank_actual, local_abs;
  CpCoordinator::PartitionZigzag(seq_lens, 2, 0, split_list, cp_reverse_index, per_rank_logical,
                                 per_rank_actual, local_abs);

  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
  const std::vector<int> full_end = indexer_meta_.cu_seq_len_end_host;

  ResetSharedOffsets();
  SetLocalPositions(local_abs);
  auto local_config = MakeConfig();
  local_config.cp_size = 2;
  local_config.cp_rank = 0;
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, local_config);

  const auto& local_end = indexer_meta_.cu_seq_len_end_host;
  ASSERT_EQ(local_end.size(), local_abs.size());
  for (size_t i = 0; i < local_abs.size(); ++i) {
    EXPECT_EQ(local_end[i], full_end[local_abs[i]]) << "cu_seq_len_end i=" << i;
  }
  EXPECT_EQ(indexer_shared_.dp_context_tokens, local_abs.size());
}

// rank 1 owns the complementary zigzag partition; its local rows map to the full-seq rows rank 0 does
// not own, and the same local-vs-full cu_seq_len_end mapping holds.
TEST_F(IndexerAttentionMetaTest, CpLocalIndexerRank1ComplementaryPartition) {
  const int ratio = 4;
  InitIndexerShared(ratio, runtime_config_);
  BuildFlashInput(/*extend_lens=*/{16, 8}, /*prefix_lens=*/{0, 0});

  std::vector<int> seq_lens = {16, 8};
  std::vector<int> split_list, cp_reverse_index, per_rank_logical, per_rank_actual, local_abs;
  CpCoordinator::PartitionZigzag(seq_lens, 2, 1, split_list, cp_reverse_index, per_rank_logical,
                                 per_rank_actual, local_abs);

  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
  const std::vector<int> full_end = indexer_meta_.cu_seq_len_end_host;

  ResetSharedOffsets();
  SetLocalPositions(local_abs);
  auto local_config = MakeConfig();
  local_config.cp_size = 2;
  local_config.cp_rank = 1;
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, local_config);

  const auto& local_end = indexer_meta_.cu_seq_len_end_host;
  ASSERT_EQ(local_end.size(), local_abs.size());
  ASSERT_FALSE(local_abs.empty());
  for (size_t i = 0; i < local_abs.size(); ++i) {
    EXPECT_EQ(local_end[i], full_end[local_abs[i]]) << "cu_seq_len_end i=" << i;
  }
  EXPECT_EQ(indexer_shared_.dp_context_tokens, local_abs.size());
}

// Forcing chunk boundaries (max_chunked_kv_tokens below the batch total) must keep the local rows
// mapped to the full-seq rows across chunks.
TEST_F(IndexerAttentionMetaTest, CpLocalIndexerMultiChunk) {
  const int ratio = 4;
  runtime_config_.max_chunked_kv_tokens = 8;  // 24 new tokens -> multiple chunks.
  InitIndexerShared(ratio, runtime_config_);
  BuildFlashInput(/*extend_lens=*/{16, 8}, /*prefix_lens=*/{0, 0});

  std::vector<int> seq_lens = {16, 8};
  std::vector<int> split_list, cp_reverse_index, per_rank_logical, per_rank_actual, local_abs;
  CpCoordinator::PartitionZigzag(seq_lens, 2, 0, split_list, cp_reverse_index, per_rank_logical,
                                 per_rank_actual, local_abs);

  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
  const std::vector<int> full_end = indexer_meta_.cu_seq_len_end_host;

  ResetSharedOffsets();
  SetLocalPositions(local_abs);
  auto local_config = MakeConfig();
  local_config.cp_size = 2;
  local_config.cp_rank = 0;
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, local_config);

  const auto& local_end = indexer_meta_.cu_seq_len_end_host;
  ASSERT_EQ(local_end.size(), local_abs.size());
  for (size_t i = 0; i < local_abs.size(); ++i) {
    EXPECT_EQ(local_end[i], full_end[local_abs[i]]) << "cu_seq_len_end i=" << i;
  }
  EXPECT_EQ(indexer_shared_.dp_context_tokens, local_abs.size());

  // The chunk_* host arrays drive the per-chunk KV reads; a wrong chunk split keeps cu_seq_len_end
  // correct but silently scrambles compressed-KV ranges, so verify their shapes/consistency too.
  EXPECT_GT(indexer_shared_.chunk_token_starts_host.shape[0], 1);
  const int* starts = indexer_shared_.chunk_token_starts_host.GetPtr<int>();
  EXPECT_EQ(starts[0], 0);
  EXPECT_EQ(indexer_shared_.chunk_kv_token_ranges_host.shape[0],
            2 * (indexer_shared_.chunk_token_starts_host.shape[0] - 1));
  EXPECT_EQ(indexer_shared_.chunk_max_compressed_kv_lens_host.shape[0],
            indexer_shared_.chunk_token_starts_host.shape[0] - 1);
}

// Hierarchical (DSV4.1) indexer falls through to the full-sequence path even when cp_size>1: the
// CP-local branch is gated by !hierarchical and must not read local_abs_positions.
TEST_F(IndexerAttentionMetaTest, CpLocalIndexerHierarchicalFallsThrough) {
  const int ratio = 4;
  InitIndexerShared(ratio, runtime_config_);
  EnableHierarchicalIndexer();
  BuildFlashInput(/*extend_lens=*/{16, 8}, /*prefix_lens=*/{0, 0});

  // Simulate PrepareCpLocalPositions narrowing flash_meta_.total_dp_input_ids_len to the zigzag-local
  // share while hierarchical indexer metadata must still cover the global gathered batch.
  flash_meta_.total_dp_input_ids_len = 12;

  // No local_abs_positions set: the hierarchical branch must not read them.
  auto config = MakeConfig();
  config.cp_size = 2;
  config.cp_rank = 0;
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, config);

  if (!dsv41_attn_cfg_.IsHierarchicalIndexerEnabled()) {
    // Kunlun never enables the hierarchical indexer, so the CP-local branch runs here instead and
    // the hierarchical fall-through premise doesn't apply.
    return;
  }

  EXPECT_EQ(indexer_shared_.dp_context_tokens, size_t{24});
  EXPECT_EQ(indexer_meta_.total_dp_input_ids_len, size_t{24});
  EXPECT_EQ(indexer_meta_.cu_seq_len_end_host.size(), size_t{24});
}

// PrepareFlashIndexerLocal is the rank-local entry point the CUDA PCP indexer run reads. For a
// non-hierarchical model it must produce exactly what the CP-local branch of PrepareFlashIndexer does,
// row for row, with dp_context_tokens equal to this rank's own share.
TEST_F(IndexerAttentionMetaTest, CpLocalFlashIndexerLocalMatchesCpBranch) {
  const int ratio = 4;
  InitIndexerShared(ratio, runtime_config_);
  BuildFlashInput(/*extend_lens=*/{16, 8}, /*prefix_lens=*/{3, 1});

  std::vector<int> seq_lens = {16, 8};
  std::vector<int> split_list, cp_reverse_index, per_rank_logical, per_rank_actual, local_abs;
  CpCoordinator::PartitionZigzag(seq_lens, 2, 0, split_list, cp_reverse_index, per_rank_logical, per_rank_actual,
                                 local_abs);
  ASSERT_FALSE(local_abs.empty());
  SetLocalPositions(local_abs);
  const size_t local_rows = flash_meta_.total_dp_input_ids_len = local_abs.size();

  // Reference: the CP-local branch of PrepareFlashIndexer (cp_size > 1, non-hierarchical model).
  auto config = MakeConfig();
  config.cp_size = 2;
  config.cp_rank = 0;
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, config);
  const std::vector<int> branch_end = indexer_meta_.cu_seq_len_end_host;
  const std::vector<int> branch_k_start = indexer_meta_.cu_seq_len_k_start_host;
  const std::vector<int> branch_k_end = indexer_meta_.cu_seq_len_k_end_host;
  const std::vector<int> branch_batch = indexer_meta_.batch_indices_host;
  const std::vector<size_t> branch_max = indexer_meta_.chunk_max_compressed_seq_lens;

  ResetSharedOffsets();
  indexer_meta_ = IndexerAttentionMeta{};
  PrepareFlashIndexerLocal(indexer_meta_, indexer_shared_, flash_meta_, config);

  EXPECT_EQ(indexer_meta_.cu_seq_len_end_host, branch_end);
  EXPECT_EQ(indexer_meta_.cu_seq_len_k_start_host, branch_k_start);
  EXPECT_EQ(indexer_meta_.cu_seq_len_k_end_host, branch_k_end);
  EXPECT_EQ(indexer_meta_.batch_indices_host, branch_batch);
  EXPECT_EQ(indexer_meta_.chunk_max_compressed_seq_lens, branch_max);
  EXPECT_EQ(indexer_meta_.total_dp_input_ids_len, local_rows);
  EXPECT_EQ(indexer_shared_.dp_context_tokens, local_rows);
}

// Hierarchical (DSV4.1 candidate-block) top-k: the rank-local meta must also carry the per-row
// candidate-block count, keep the K side in the global compressed space, and stay empty (not invalid)
// on a rank that owns no prefill rows.
TEST_F(IndexerAttentionMetaTest, CpLocalFlashIndexerLocalHierarchicalCandidateBlocks) {
  const int ratio = 1;
  InitIndexerShared(ratio, runtime_config_);
  EnableHierarchicalIndexer();
  if (!dsv41_attn_cfg_.IsHierarchicalIndexerEnabled()) {
    GTEST_SKIP() << "the hierarchical indexer is disabled on this backend";
  }
  BuildFlashInput(/*extend_lens=*/{16, 8}, /*prefix_lens=*/{4, 2});

  std::vector<int> seq_lens = {16, 8};
  std::vector<int> split_list, cp_reverse_index, per_rank_logical, per_rank_actual, local_abs;
  CpCoordinator::PartitionZigzag(seq_lens, 2, 0, split_list, cp_reverse_index, per_rank_logical, per_rank_actual,
                                 local_abs);
  ASSERT_FALSE(local_abs.empty());
  SetLocalPositions(local_abs);
  flash_meta_.total_dp_input_ids_len = local_abs.size();

  // Reference: the full-sequence walk, which is what the late-layer tail replay reads.
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
  const std::vector<int> full_end = indexer_meta_.cu_seq_len_end_host;
  const std::vector<int> full_blocks = indexer_meta_.cu_seq_len_blocks_host;
  const std::vector<int> full_batch = indexer_meta_.batch_indices_host;

  ResetSharedOffsets();
  indexer_meta_ = IndexerAttentionMeta{};
  auto config = MakeConfig();
  config.cp_size = 2;
  config.cp_rank = 0;
  PrepareFlashIndexerLocal(indexer_meta_, indexer_shared_, flash_meta_, config);

  const size_t local_rows = local_abs.size();
  ASSERT_EQ(indexer_meta_.cu_seq_len_end_host.size(), local_rows);
  ASSERT_EQ(indexer_meta_.cu_seq_len_blocks_host.size(), local_rows);
  ASSERT_EQ(indexer_meta_.cu_seq_len_k_start_host.size(), local_rows);
  ASSERT_EQ(indexer_meta_.cu_seq_len_k_end_host.size(), local_rows);
  ASSERT_EQ(indexer_meta_.batch_indices_host.size(), local_rows);
  const int group = static_cast<int>(dsv41_attn_cfg_.candidate_block_size);
  ASSERT_EQ(group, 8);
  for (size_t i = 0; i < local_rows; ++i) {
    const int full_row = local_abs[i];
    EXPECT_EQ(indexer_meta_.cu_seq_len_end_host[i], full_end[full_row]) << "row " << i;
    EXPECT_EQ(indexer_meta_.cu_seq_len_blocks_host[i], full_blocks[full_row]) << "row " << i;
    EXPECT_EQ(indexer_meta_.cu_seq_len_blocks_host[i], (full_end[full_row] + group - 1) / group) << "row " << i;
    EXPECT_EQ(indexer_meta_.batch_indices_host[i], full_batch[full_row]) << "row " << i;
    // K side stays in the global compressed space: the span is the row's own visible length.
    EXPECT_EQ(indexer_meta_.cu_seq_len_k_end_host[i] - indexer_meta_.cu_seq_len_k_start_host[i],
              indexer_meta_.cu_seq_len_end_host[i])
        << "row " << i;
  }
  // Chunk capacities agree with the host arrays the flash layer walks.
  EXPECT_EQ(indexer_shared_.chunk_token_starts_host.shape[0],
            indexer_shared_.chunk_kv_token_ranges_host.shape[0] / 2 + 1);
  EXPECT_EQ(indexer_shared_.chunk_max_compressed_kv_lens_host.shape[0],
            indexer_shared_.chunk_token_starts_host.shape[0] - 1);
  EXPECT_EQ(indexer_shared_.dp_context_tokens, local_rows);

  // A rank that owns no prefill rows must still produce a valid, empty meta: zero chunks, zero rows.
  ResetSharedOffsets();
  indexer_meta_ = IndexerAttentionMeta{};
  SetLocalPositions({});
  flash_meta_.total_dp_input_ids_len = 0;
  PrepareFlashIndexerLocal(indexer_meta_, indexer_shared_, flash_meta_, config);
  EXPECT_EQ(indexer_meta_.total_dp_input_ids_len, size_t{0});
  EXPECT_TRUE(indexer_meta_.cu_seq_len_end_host.empty());
  EXPECT_TRUE(indexer_meta_.cu_seq_len_blocks_host.empty());
  EXPECT_TRUE(indexer_meta_.cu_seq_len_k_start_host.empty());
  EXPECT_TRUE(indexer_meta_.batch_indices_host.empty());
  EXPECT_EQ(indexer_shared_.chunk_token_starts_host.shape[0], size_t{1});
  EXPECT_EQ(indexer_shared_.chunk_kv_token_ranges_host.shape[0], size_t{0});
  EXPECT_EQ(indexer_shared_.chunk_max_compressed_kv_lens_host.shape[0], size_t{0});
  EXPECT_EQ(indexer_shared_.dp_context_tokens, size_t{0});
}

}  // namespace ksana_llm
