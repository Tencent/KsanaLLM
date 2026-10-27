/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_model.h"
#include "models/deepseek_v41/deepseek_v41_config.h"

#include <memory>
#include <vector>

#include "configure/environment.h"
#include "models/base/model_input.h"
#include "models/deepseek_v41/deepseek_v41_config_parser.h"
#include "modules/engram/engram_hash.h"
#include "nlohmann/json.hpp"
#include "runtime/forward_request.h"
#include "tests/test.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

nlohmann::json BuildV41ModelConfigJson() {
  return {
      {"model_type", "deepseek_v41"},
      {"vocab_size", 129280},
      {"hidden_size", 5120},
      {"intermediate_size", 2304},
      {"num_hidden_layers", 40},
      {"num_attention_heads", 64},
      {"num_key_value_heads", 1},
      {"head_dim", 512},
      {"qk_rope_head_dim", 64},
      {"q_lora_rank", 1280},
      {"o_lora_rank", 1024},
      {"o_groups", 8},
      {"hidden_act", "silu"},
      {"rms_norm_eps", 1e-6},
      {"max_position_embeddings", 1048576},
      {"rope_theta", 10000.0},
      {"rope_scaling",
       {{"rope_type", "yarn"},
        {"factor", 16.0},
        {"beta_fast", 32.0},
        {"beta_slow", 1.0},
        {"original_max_position_embeddings", 65536}}},
      {"n_routed_experts", 384},
      {"n_shared_experts", 1},
      {"num_experts_per_tok", 6},
      {"moe_intermediate_size", 2304},
      {"scoring_func", "sqrtsoftplus"},
      {"topk_method", "noaux_tc"},
      {"norm_topk_prob", true},
      {"routed_scaling_factor", 1.5},
      {"sliding_window", 128},
      {"compress_ratios", std::vector<int>{0, 2, 1}},
      {"compress_rope_theta", 160000.0},
      {"index_n_heads", 32},
      {"index_head_dim", 128},
      {"index_topk", 512},
      {"hc_mult", 2},
      {"hc_sinkhorn_iters", 20},
      {"hc_eps", 1e-6},
      {"engram_layer_ids", std::vector<int>{1, 14}},
      {"engram_num_embeddings", std::vector<size_t>{384006168, 384005265}},
      {"engram_max_ngram_size", 4},
      {"engram_vocab_size", 100000},
      {"engram_n_heads", 8},
      {"engram_head_dim", 256},
      {"engram_pad_token_id", 2},
      {"engram_compressed_vocab_size", 99092},
      {"num_nextn_predict_layers", 1},
      {"dspark_block_size", 0},
      {"dspark_noise_token_id", 0},
      {"num_hash_layers", 3},
      {"bos_token_id", 0},
      {"eos_token_id", 1},
      {"pad_token_id", 2},
  };
}

class DeepSeekV41ModelTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto cfg_json = BuildV41ModelConfigJson();

    DeepSeekV41ConfigParser parser;
    ParallelismBasicConfig parallel_config;
    parallel_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> parsed_config;
    Status parse_status = parser.ParseModelConfig(cfg_json, parallel_config, "", parsed_config);
    ASSERT_TRUE(parse_status.OK()) << parse_status.GetMessage();
    v41_config_ = std::dynamic_pointer_cast<DeepSeekV41Config>(parsed_config);
    ASSERT_NE(v41_config_, nullptr);
  }

  std::shared_ptr<DeepSeekV41Config> v41_config_;
};

TEST_F(DeepSeekV41ModelTest, ConfigHasEngramFields) {
  const auto& e = v41_config_->engram_config;
  EXPECT_EQ(e.engram_layer_ids.size(), 2u);
  EXPECT_EQ(e.engram_layer_ids[0], 1);
  EXPECT_EQ(e.engram_layer_ids[1], 14);
  EXPECT_EQ(e.engram_num_embeddings.size(), 2u);
  EXPECT_EQ(e.engram_max_ngram_size, 4u);
  EXPECT_EQ(e.engram_vocab_size, 100000u);
  EXPECT_EQ(e.engram_n_heads, 8u);
  EXPECT_EQ(e.engram_head_dim, 256u);
  EXPECT_EQ(e.engram_pad_token_id, 2u);
  EXPECT_EQ(e.engram_compressed_vocab_size, 99092u);
}

TEST_F(DeepSeekV41ModelTest, EngramConfigEnabled) { EXPECT_TRUE(v41_config_->engram_config.Enabled()); }

TEST_F(DeepSeekV41ModelTest, EngramConfigNumHashCols) {
  // engram_max_ngram_size=4, n_heads=8 => (4-1)*8 = 24
  EXPECT_EQ(v41_config_->engram_config.NumHashCols(), 24u);
}

TEST_F(DeepSeekV41ModelTest, EngramConfigHasLayer) {
  EXPECT_TRUE(v41_config_->engram_config.HasLayer(1));
  EXPECT_TRUE(v41_config_->engram_config.HasLayer(14));
  EXPECT_FALSE(v41_config_->engram_config.HasLayer(0));
}

TEST_F(DeepSeekV41ModelTest, ModelTypeIsDeepSeekV41) { EXPECT_EQ(v41_config_->type, "deepseek_v41"); }

TEST_F(DeepSeekV41ModelTest, ForwardRequestFieldsForEngram) {
  ForwardRequest req;
  req.req_id = 42;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(std::vector<int>{1, 2, 3, 4, 5});
  req.kv_cached_token_num = 10;

  ASSERT_NE(req.forwarding_tokens, nullptr);
  EXPECT_EQ(req.forwarding_tokens->size(), 5u);
  EXPECT_EQ(req.forwarding_tokens->data()[0], 1);
  EXPECT_EQ(req.forwarding_tokens->data()[4], 5);
  EXPECT_EQ(req.kv_cached_token_num, 10);
}

TEST_F(DeepSeekV41ModelTest, TailReadersAcceptGenerationButRejectMissingPromptRows) {
  ForwardRequest req;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(300, 0);
  std::vector<ForwardRequest*> reqs{&req};
  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  EXPECT_TRUE(ValidateLateLayerTailReaders(reqs, layout).OK());
  req.own_logits_row_num = 128;
  EXPECT_TRUE(ValidateLateLayerTailReaders(reqs, layout).OK());
  req.own_logits_row_num = 129;
  EXPECT_FALSE(ValidateLateLayerTailReaders(reqs, layout).OK());
  req.own_logits_row_num = 1;
  req.logits_custom_length = 2;
  EXPECT_FALSE(ValidateLateLayerTailReaders(reqs, layout).OK());
  req.logits_custom_length = 0;
  auto targets = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
  targets->emplace("transformer", TargetDescribe{});
  req.request_target = targets;
  EXPECT_FALSE(ValidateLateLayerTailReaders(reqs, layout).OK());
  req.request_target.reset();
  req.prefix_cache_len = 290;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  EXPECT_EQ(layout.tail_lens[0], 10);
  EXPECT_TRUE(ValidateLateLayerTailReaders(reqs, layout).OK());
  req.own_logits_row_num = 11;
  EXPECT_FALSE(ValidateLateLayerTailReaders(reqs, layout).OK());
}

TEST_F(DeepSeekV41ModelTest, TailReadersRejectRemoteKvAndIntermediateChunks) {
  ForwardRequest req;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(300, 0);
  std::vector<ForwardRequest*> reqs{&req};
  LateLayerTailLayout layout;
  ASSERT_TRUE(BuildLateLayerTailLayout(reqs, 128, layout).OK());
  req.kv_to_remote = true;
  EXPECT_FALSE(ValidateLateLayerTailReaders(reqs, layout).OK());
  req.kv_to_remote = false;
  req.kv_from_remote = true;
  EXPECT_FALSE(ValidateLateLayerTailReaders(reqs, layout).OK());
  req.kv_from_remote = false;
  req.is_last_prefill_step = false;
  EXPECT_FALSE(ValidateLateLayerTailReaders(reqs, layout).OK());
  req.sampling_token_num = req.own_logits_row_num = 0;
  EXPECT_TRUE(ValidateLateLayerTailReaders(reqs, layout).OK());
  req.is_last_prefill_step = true;
  req.flexible_cache_len = 8;
  EXPECT_FALSE(ValidateLateLayerTailReaders(reqs, layout).OK());
}

TEST_F(DeepSeekV41ModelTest, EmptyForwardingTokensHasZeroLength) {
  ForwardRequest req;
  req.req_id = 1;

  EXPECT_EQ(req.forwarding_tokens, nullptr);
  EXPECT_EQ(req.GetInputIdsLength(), 0u);
  EXPECT_EQ(req.GetSkipTokenNum(), 0u);
}

// BuildEngramRequests is a free function so it can be tested without constructing the full
// DeepSeekV41Model.  The config fixture provides engram_max_ngram_size = 4.
static constexpr int kTestMaxNgram = 4;

static std::shared_ptr<std::vector<int>> MakeTokens(std::vector<int> ids) {
  return std::make_shared<std::vector<int>>(std::move(ids));
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsForPrefill) {
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 100;
  reqs[0].forwarding_tokens = MakeTokens({10, 20, 30, 40, 50});
  reqs[0].kv_cached_token_num = 0;  // Prefill: no prefix.

  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  ASSERT_EQ(results.size(), 1u);
  EXPECT_EQ(results[0].token_num, 5u);
  EXPECT_EQ(results[0].token_ids[0], 10);
  EXPECT_EQ(results[0].token_ids[4], 50);
  EXPECT_EQ(results[0].history, nullptr);
  EXPECT_EQ(results[0].history_size, 0u);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsForDecode) {
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 200;
  // forwarding_tokens: [prefix(0..4), new(5,6)], kv_cached=5.
  reqs[0].forwarding_tokens = MakeTokens({1, 2, 3, 4, 5, 6, 7});
  reqs[0].kv_cached_token_num = 5;

  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  ASSERT_EQ(results.size(), 1u);

  // history = tail of prefix, up to max_ngram-1.
  EXPECT_EQ(results[0].history_size, 3u);
  EXPECT_EQ(results[0].history[0], 3);
  EXPECT_EQ(results[0].history[1], 4);
  EXPECT_EQ(results[0].history[2], 5);

  // token_ids = new tokens only.
  EXPECT_EQ(results[0].token_num, 2u);
  EXPECT_EQ(results[0].token_ids[0], 6);
  EXPECT_EQ(results[0].token_ids[1], 7);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsSkipsAllCached) {
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 300;
  reqs[0].forwarding_tokens = MakeTokens({1, 2, 3});
  reqs[0].kv_cached_token_num = 3;  // All tokens cached, none new.

  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  EXPECT_EQ(results.size(), 0u);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsNoTokens) {
  std::vector<ForwardRequest> reqs(2);
  reqs[0].req_id = 400;
  reqs[0].forwarding_tokens = MakeTokens({1, 2});
  reqs[0].kv_cached_token_num = 1;  // 1 new token.

  reqs[1].req_id = 401;
  // reqs[1].forwarding_tokens is nullptr, skipped.

  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  ASSERT_EQ(results.size(), 1u);
  EXPECT_EQ(results[0].token_num, 1u);  // 2 total - 1 cached = 1 new.
  EXPECT_EQ(results[0].token_ids[0], 2);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsEmptyVector) {
  std::vector<ForwardRequest> reqs;
  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  EXPECT_EQ(results.size(), 0u);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsMarksImageTokensDead) {
  constexpr int kImageTokenId = 129264;
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 450;
  reqs[0].forwarding_tokens = MakeTokens({10, kImageTokenId, kImageTokenId, 20});
  std::vector<std::vector<int32_t>> tag_storage;

  auto results = BuildEngramRequests(reqs, kTestMaxNgram, kImageTokenId, &tag_storage);
  ASSERT_EQ(results.size(), 1u);
  ASSERT_NE(results[0].token_tags, nullptr);
  EXPECT_EQ(results[0].token_tags[0], 0);
  EXPECT_EQ(results[0].token_tags[1], EngramHashMap::kDeadToken);
  EXPECT_EQ(results[0].token_tags[2], EngramHashMap::kDeadToken);
  EXPECT_EQ(results[0].token_tags[3], 0);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsMarksPrefixPadsDead) {
  constexpr int kImageTokenId = 129264;
  constexpr int kPad = kMmPrefixPadShift + 11;
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 452;
  reqs[0].forwarding_tokens = MakeTokens({10, kPad, kPad, 20});
  reqs[0].kv_cached_token_num = 3;
  std::vector<std::vector<int32_t>> tag_storage;

  auto results = BuildEngramRequests(reqs, kTestMaxNgram, kImageTokenId, &tag_storage);
  ASSERT_EQ(results.size(), 1u);
  ASSERT_NE(results[0].history_tags, nullptr);
  EXPECT_EQ(results[0].history_tags[1], EngramHashMap::kDeadToken);
  EXPECT_EQ(results[0].history_tags[2], EngramHashMap::kDeadToken);
  // 新 token 20 不是图像占位。tag 指针只在这段里真有 dead token 时挂上，
  // 空指针表示新 token 全部按 live 处理。
  EXPECT_EQ(results[0].token_tags, nullptr);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsMarksCachedImageHistoryDead) {
  constexpr int kImageTokenId = 129264;
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 451;
  reqs[0].forwarding_tokens = MakeTokens({10, kImageTokenId, kImageTokenId, 20});
  reqs[0].kv_cached_token_num = 3;
  std::vector<std::vector<int32_t>> tag_storage;

  auto results = BuildEngramRequests(reqs, kTestMaxNgram, kImageTokenId, &tag_storage);
  ASSERT_EQ(results.size(), 1u);
  ASSERT_NE(results[0].history_tags, nullptr);
  EXPECT_EQ(results[0].history_tags[0], 0);
  EXPECT_EQ(results[0].history_tags[1], EngramHashMap::kDeadToken);
  EXPECT_EQ(results[0].history_tags[2], EngramHashMap::kDeadToken);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsHistorySizeClamping) {
  // history_size is capped at max_ngram-1 even when kv_cached is larger.
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 500;
  std::vector<int> tokens(101);
  for (int i = 0; i < 101; ++i) tokens[i] = i;
  reqs[0].forwarding_tokens = MakeTokens(std::move(tokens));
  reqs[0].kv_cached_token_num = 100;  // 100 prefix + 1 new token.

  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  ASSERT_EQ(results.size(), 1u);
  // max_ngram=4 => history capped at 3.
  EXPECT_EQ(results[0].history_size, 3u);
  EXPECT_EQ(results[0].history[0], 97);
  EXPECT_EQ(results[0].history[1], 98);
  EXPECT_EQ(results[0].history[2], 99);
  EXPECT_EQ(results[0].token_num, 1u);
  EXPECT_EQ(results[0].token_ids[0], 100);
}

}  // namespace
}  // namespace ksana_llm
