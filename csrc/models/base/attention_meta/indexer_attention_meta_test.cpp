/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <filesystem>

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#endif
#include "configure/global_context.h"
#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "models/base/attention_meta/c4_indexer_attention_meta_builder.h"
#include "models/base/attention_meta/dsa_attention_meta_builder.h"
#include "models/base/attention_meta/indexer_attention_meta_builder.h"
#include "tests/test.h"
#include "utils/singleton.h"

namespace ksana_llm {

class IndexerAttentionMetaTest : public testing::Test {
 protected:
  void SetUp() override {
    const auto& env = Singleton<Environment>::GetInstance();
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../../examples/llama7b/ksana_llm.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();
    env->ParseConfig(config_path);

    auto context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, env));
    context->global->InitDistributedConfig();

#ifdef ENABLE_CUDA
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device = std::make_shared<DeviceContext>(1);
    context->device->ext->InitNcclParam(nccl_uid);
#else
    context->device = std::make_shared<DeviceContext>(1);
#endif

    model_config_ = env->GetBaseModelConfig();
    InitPipelineConfigForTest(env, *model_config_);

    auto block_cache_layout = GetTestModelCacheLayout(env);
    env->InitializeBlockManagerConfig(block_cache_layout);
    BlockManagerConfig block_manager_config;
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.block_host_memory_factor = 0.0;
    block_manager_config.device_allocator_config.blocks_num = 10;
    block_manager_config.host_allocator_config.blocks_num = block_manager_config.device_allocator_config.blocks_num;
    env->SetBlockManagerConfig(block_manager_config);

    env->GetRuntimeConfig(runtime_config_);
    runtime_config_.max_chunked_kv_tokens = 100;
    runtime_config_.max_batch_size = 16;
    runtime_config_.max_step_token_num = 256;
    runtime_config_.max_seq_len = 8192;
    runtime_config_.parallel_basic_config.attn_tensor_parallel_size = 1;

    context_ = context;

    EventCreateWithFlags(&kvcache_offset_event_, EVENT_DISABLE_TIMING);
    EventCreateWithFlags(&rotary_embedding_event_, EVENT_DISABLE_TIMING);

    InitIndexerShared(/*compress_ratio=*/1, runtime_config_);
  }

  // (Re-)initialize IndexerSharedAttentionMeta fields directly without going through Init().
  // This allows tests to reconfigure chunk limits mid-test.
  void InitIndexerShared(int compress_ratio, const RuntimeConfig& rc) {
    const size_t max_batch_size = rc.max_batch_size;
    const size_t max_token_num = rc.max_step_token_num;
    const size_t max_chunks = max_batch_size;
    indexer_shared_ = IndexerSharedAttentionMeta{};
    indexer_shared_.compress_ratio = compress_ratio;
    indexer_shared_.max_chunked_q_tokens =
        static_cast<int>(ComputeIndexerMaxQChunkSize(rc.max_seq_len / compress_ratio, rc.max_step_token_num));
    indexer_shared_.max_chunked_kv_tokens = static_cast<int>(rc.max_chunked_kv_tokens);
    indexer_shared_.attn_dp_group_id = 0;
    indexer_shared_.chunk_token_starts_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_chunks + 1});
    indexer_shared_.chunk_kv_token_ranges_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_chunks * 2});
    indexer_shared_.chunk_max_compressed_kv_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_chunks});
    // Pre-allocate device backing tensors at full capacity.
    indexer_shared_.cu_seq_len_end_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
    indexer_shared_.cu_seq_len_k_start_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
    indexer_shared_.cu_seq_len_k_end_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
    indexer_shared_.cu_seq_len_blocks_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
    indexer_shared_.batch_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
    indexer_shared_.compressed_seq_len_offset_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_batch_size + 1});
#ifdef ENABLE_KUNLUN
    indexer_shared_.chunk_meta_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {5 * max_token_num + 2 * max_batch_size + 2});
#endif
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
  // hierarchical branch; model_config_ is rebuilt by ParseConfig in every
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

#ifdef ENABLE_KUNLUN
TEST_F(IndexerAttentionMetaTest, KunlunChunkLodsHandleZeroCompressedRequest) {
  InitIndexerShared(/*compress_ratio=*/2, runtime_config_);
  BuildFlashInput(/*extend_lens=*/{1, 3}, /*prefix_lens=*/{0, 0});
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
  EXPECT_EQ(indexer_meta_.chunk_meta_offsets, (std::vector<size_t>{0, 8}));
  EXPECT_EQ(indexer_meta_.chunk_meta_host, (std::vector<int32_t>{0, 1, 4, 0, 0, 1, 0, 1}));
  EXPECT_EQ(indexer_meta_.cu_seq_len_end_host, (std::vector<int32_t>{0, 0, 1, 1}));
}
#endif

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
#ifdef ENABLE_KUNLUN
  EXPECT_EQ(indexer_meta_.chunk_meta_offsets, (std::vector<size_t>{0, 8}));
  EXPECT_EQ(indexer_meta_.chunk_meta_host, (std::vector<int32_t>{0, 5, 8, 0, 5, 8, 0, 1}));
#endif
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
#ifdef ENABLE_KUNLUN
  EXPECT_EQ(indexer_meta_.chunk_meta_offsets, (std::vector<size_t>{0, 5, 10}));
  EXPECT_EQ(indexer_meta_.chunk_meta_host, (std::vector<int32_t>{0, 12, 0, 12, 0, 0, 8, 0, 20, 0}));
  StreamSynchronize(context_->device->GetH2DStream());
  std::vector<int32_t> actual(indexer_meta_.chunk_meta_host.size());
  Memcpy(actual.data(), indexer_meta_.chunk_meta_tensor.GetPtr<void>(), actual.size() * sizeof(int32_t),
         MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(actual, indexer_meta_.chunk_meta_host);
#endif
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
#ifdef ENABLE_KUNLUN
    EXPECT_EQ(indexer_meta_.chunk_meta_offsets, (std::vector<size_t>{0, 5, 10}));
    EXPECT_EQ(indexer_meta_.chunk_meta_host, (std::vector<int32_t>{0, 12, 0, 12 / ratio, 0, 0, 3, 0, 9 / ratio, 1}));
#endif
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

#ifdef ENABLE_KUNLUN
  EXPECT_TRUE(indexer_meta_.cu_seq_len_blocks_host.empty());
  ResetSharedOffsets();
  PrepareFlashIndexer(indexer_meta_, indexer_shared_, flash_meta_, MakeConfig());
  EXPECT_TRUE(indexer_meta_.cu_seq_len_blocks_host.empty());
#else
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
#endif
}

#ifdef ENABLE_KUNLUN
TEST_F(IndexerAttentionMetaTest, DsaExpandedBlockTableSharedAcrossDecodeBuckets) {
  DsaConfig dsa_config;
  auto* original_dsa = model_config_->dsa;
  model_config_->dsa = &dsa_config;
  DSASharedAttentionMeta two_token_shared, shared;
  two_token_shared.Init(runtime_config_, 1, /*max_table_block_num=*/3, runtime_config_.max_step_token_num,
                        /*decode_token_num_threshold=*/2);
  shared.Init(runtime_config_, 1, /*max_table_block_num=*/3, runtime_config_.max_step_token_num,
              /*decode_token_num_threshold=*/4);
  model_config_->dsa = original_dsa;
  ASSERT_NE(two_token_shared.expanded_block_table.GetPtr<void>(), nullptr);
  EXPECT_EQ(two_token_shared.expanded_block_table.GetElementNumber(), runtime_config_.max_batch_size * 3 * 2);
  shared.expanded_block_table.shape = {0};

  ForwardRequest first, second;
  first.atb_kv_cache_base_blk_ids = {7, 2, 11};
  second.atb_kv_cache_base_blk_ids = {4};
  PagedAttentionMeta input;
  input.dp_reqs = {&first, &second};
  std::vector<Tensor> views;
  std::vector<std::vector<int32_t>> expected_tables;
  size_t offset = 0;
  for (size_t q_len : {2u, 3u, 4u}) {
    input.q_seq_len = q_len;
    input.expanded_batch_size = q_len;
    input.total_dp_input_ids_len = 2 * q_len;
    DSAAttentionMeta meta;
    // Kunlun needs expanded rows even with both NVIDIA backend flags disabled.
    PrepareDSAExpandedBlockTable(meta, shared, input, MakeConfig());
    ASSERT_EQ(meta.expanded_block_table.shape, (std::vector<size_t>{2 * q_len, 3}));
    EXPECT_EQ(meta.expanded_block_table.GetPtr<int32_t>(), shared.expanded_block_table.GetPtr<int32_t>() + offset);
    offset += 2 * q_len * 3;
    EXPECT_EQ(shared.expanded_block_table.shape[0], offset);
    std::vector<int32_t> expected;
    for (size_t q = 0; q < q_len; ++q) expected.insert(expected.end(), {7, 2, 11});
    for (size_t q = 0; q < q_len; ++q) expected.insert(expected.end(), {4, -1, -1});
    views.push_back(meta.expanded_block_table);
    expected_tables.push_back(std::move(expected));
  }
  // Preparing the next bucket must preserve every earlier layer-visible view.
  StreamSynchronize(context_->device->GetH2DStream());
  for (size_t i = 0; i < views.size(); ++i) {
    std::vector<int32_t> actual(views[i].GetElementNumber());
    Memcpy(actual.data(), views[i].GetPtr<void>(), views[i].GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(actual, expected_tables[i]);
  }
  input.q_seq_len = 1;
  input.expanded_batch_size = 1;
  DSAAttentionMeta single_token;
  PrepareDSAExpandedBlockTable(single_token, shared, input, MakeConfig());
  EXPECT_EQ(shared.expanded_block_table.shape[0], offset);
}
#endif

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

#ifdef ENABLE_KUNLUN
  EXPECT_TRUE(indexer_meta_.cu_seq_len_blocks_host.empty());
  ResetSharedOffsets();
  PreparePagedIndexer(indexer_meta_, indexer_shared_, page_meta, MakeConfig());
  EXPECT_TRUE(indexer_meta_.cu_seq_len_blocks_host.empty());
#else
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
#endif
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

}  // namespace ksana_llm
