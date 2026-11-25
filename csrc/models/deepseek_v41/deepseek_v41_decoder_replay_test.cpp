/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#ifdef ENABLE_CUDA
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
    ASSERT_EQ(tail.layout.total_tail_tokens, MqaV41SharedAttentionMeta::kSwaSize);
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
  ASSERT_GT(input_ids.size(), MqaV41SharedAttentionMeta::kSwaSize);
  RunForward(input_ids);
}

}  // namespace
}  // namespace ksana_llm
#endif
