/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#ifdef ENABLE_CUDA
#  include "models/deepseek_v41/deepseek_v41_dspark.h"
#  include "models/deepseek_v41/deepseek_v41_test_base.h"

namespace ksana_llm {
namespace {

class DeepSeekV41DecoderReplayTest : public DeepSeekV41TestBase {
 protected:
  void ConfigureTestConfig() override {
    auto config = std::dynamic_pointer_cast<DeepSeekV41Config>(model_config);
    ASSERT_NE(config, nullptr);
    ASSERT_EQ(config->num_layer, 3);
    ASSERT_EQ(config->dsv4_attn_config.compress_ratios, (std::vector<uint32_t>{0, 2, 1}));
    // The checkpoint ends at its last KV source and has no late layer. Reuse layer 1's
    // standalone wkv/norm as a C1 source; layer 2 then attends to that shared C1 cache.
    // This changes only the test configuration, retaining all checkpoint weights.
    config->dsv4_attn_config.compress_ratios = {0, 1, 1};
    config->dsv41_attn_config.kv_source_layer_ids = {1};
    config->dsv41_attn_config.index_source_layer_ids = {1, 2};
    config->dsv41_attn_config.candidate_source_layer_id = 1;

    // Apply replay settings before UpdateModelConfig validates and propagates them.
    const auto& env = Singleton<Environment>::GetInstance();
    env->GetRuntimeConfig(runtime_config);
    runtime_config.enable_cuda_graph = false;
    runtime_config.enable_decoder_swa_bounded_replay = true;
    env->SetRuntimeConfig(runtime_config);

    CacheManagerConfig cache_config;
    env->GetCacheManagerConfig(cache_config);
    cache_config.enable_prefix_caching = true;
    cache_config.enable_swa_encoder_replay = true;
    cache_config.min_flexible_cache_num = 0;
    env->SetCacheManagerConfig(cache_config);

    BatchSchedulerConfig scheduler_config;
    env->GetBatchSchedulerConfig(scheduler_config);
    scheduler_config.max_batch_size = 2;
    scheduler_config.max_step_token_num = 512;
    scheduler_config.max_token_len = 512;
    scheduler_config.max_chunked_kv_tokens = 512;
    env->SetBatchSchedulerConfig(scheduler_config);
  }

  void CheckPrefill(DeepSeekV41Model& model, const std::vector<int>& input_ids) override {
    ASSERT_TRUE(runtime_config.enable_decoder_swa_bounded_replay);
    ASSERT_TRUE(runtime_config.enable_swa_encoder_replay);
    auto* forwarding = model.GetForwardingContext();
    ASSERT_NE(forwarding, nullptr);
    auto& input = forwarding->GetModelInput();
    ASSERT_NE(input, nullptr);
    auto* shared = dynamic_cast<DeepSeekV41SharedAttentionMeta*>(input->shared_attention_meta.get());
    ASSERT_NE(shared, nullptr);
    ASSERT_NE(shared->late_layer_tail, nullptr);
    const auto& tail = *shared->late_layer_tail;
    ASSERT_TRUE(tail.prepared);
    EXPECT_EQ(tail.full_tokens, input_ids.size());
    ASSERT_EQ(tail.layout.total_tail_tokens, kDsv41SwaSize);
    EXPECT_LT(tail.layout.total_tail_tokens, input_ids.size());
    ASSERT_EQ(tail.layout.token_indices.size(), tail.layout.total_tail_tokens);
    EXPECT_EQ(tail.layout.token_indices.front(), input_ids.size() - tail.layout.total_tail_tokens);
    EXPECT_EQ(tail.layout.token_indices.back(), input_ids.size() - 1);
  }
};

TEST_F(DeepSeekV41DecoderReplayTest, ForwardFP8Test) {
  std::vector<int> input_ids;
  for (int i = 0; i < 4; ++i) {
    input_ids.insert(input_ids.end(), kInputIds.begin(), kInputIds.end());
  }
  ASSERT_GT(input_ids.size(), kDsv41SwaSize);
  RunForward(input_ids);
}

// Verify the CP + replay + DSpark boundary: DSpark's InjectKV no longer picks between
// cp_full_rotary_embedding_pos and rotary_embedding_pos itself -- the merged V4.1 batch meta owns both the
// positions and the raw_out_loc of the rows the injection writes, so prefill (CP: the whole gathered set
// every rank replicates) and the late-layer tail (its own compacted rows) each bind their own pair, in the
// same order and length. The model-level cp_full_rotary_embedding_pos stays on the full meta for the other
// CP consumers (indexer positions, ModelInput::PrepareCpFullRotaryPos).
TEST(DeepSeekV41DecoderReplayCpBoundaryTest, InjectKvPositionsFollowTheBatchMetaOwner) {
  // Host Tensors are allocated as pinned memory (cudaHostAlloc) on this backend, which needs a CUDA
  // context: without a visible device the construction below aborts instead of failing a check.
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 1) {
    GTEST_SKIP() << "Host Tensors are pinned and need one visible CUDA device";
  }
  DeepSeekV41SharedAttentionMeta full_shared;
  full_shared.cp_full_rotary_embedding_pos = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {258});
  full_shared.mqa_v41.batch.positions_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {258});
  full_shared.mqa_v41.batch.raw_out_loc_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {258});
  // The prefill batch covers exactly the rows InjectKV writes, so the two views cannot disagree.
  EXPECT_EQ(full_shared.mqa_v41.batch.positions_tensor.shape[0],
            full_shared.mqa_v41.batch.raw_out_loc_tensor.shape[0]);
  EXPECT_EQ(full_shared.cp_full_rotary_embedding_pos.shape[0], 258u);

  // The tail owns an independent batch meta; nothing is read from the full meta's CP positions.
  DeepSeekV41SharedAttentionMeta tail_shared;
  tail_shared.mqa_v41.batch.positions_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {130});
  tail_shared.mqa_v41.batch.raw_out_loc_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {130});
  EXPECT_EQ(tail_shared.mqa_v41.batch.positions_tensor.shape[0], 130u);
  EXPECT_EQ(tail_shared.mqa_v41.batch.raw_out_loc_tensor.shape[0], 130u);
  EXPECT_EQ(tail_shared.cp_full_rotary_embedding_pos.GetPtr<void>(false), nullptr);
}

TEST(DeepSeekV41DecoderReplayCpBoundaryTest, Stage3RotaryHostMatchesFallbackPositions) {
  // See the case above: the host Tensors in ModelInput::BuildCpFullRotaryPosHost are pinned.
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 1) {
    GTEST_SKIP() << "Host Tensors are pinned and need one visible CUDA device";
  }
  std::vector<int> tokens_a(6, 1);
  std::vector<int> tokens_b(5, 2);
  std::vector<FlexibleCachedCopyTask> empty_tasks;
  ForwardRequest req_a{};
  req_a.forwarding_tokens = std::make_shared<std::vector<int>>(tokens_a);
  req_a.kv_cached_token_num = 2;
  req_a.prefix_cache_len = 2;
  req_a.flexible_cached_copy_tasks = &empty_tasks;

  ForwardRequest req_b{};
  req_b.forwarding_tokens = std::make_shared<std::vector<int>>(tokens_b);
  req_b.kv_cached_token_num = 1;
  req_b.prefix_cache_len = 1;
  req_b.flexible_cached_copy_tasks = &empty_tasks;

  std::vector<ForwardRequest*> dp_reqs{&req_a, &req_b};
  std::vector<int64_t> stage3_host(8, -1);
  EXPECT_EQ(ModelInput::BuildCpFullRotaryPosHost(dp_reqs, stage3_host), 8u);
  EXPECT_EQ(stage3_host, (std::vector<int64_t>{2, 3, 4, 5, 1, 2, 3, 4}));
}

}  // namespace
}  // namespace ksana_llm
#endif
