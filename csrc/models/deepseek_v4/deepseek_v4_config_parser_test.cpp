/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/deepseek_v4_config_parser.h"

#include <memory>
#include <string>

#include "models/deepseek_v4/deepseek_v4_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class DeepSeekV4ConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<DeepSeekV4ConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // Minimal config based on DeepSeek-V4-Flash.
  nlohmann::json CreateBaseConfig() {
    return {{"model_type", "deepseek_v4"},
            {"hidden_size", 4096},
            {"num_attention_heads", 64},
            {"num_key_value_heads", 1},
            {"intermediate_size", 11008},
            {"vocab_size", 129280},
            {"num_hidden_layers", 43},
            {"num_nextn_predict_layers", 1},
            {"max_position_embeddings", 1048576},
            {"head_dim", 512},
            {"rope_theta", 10000.0},
            {"rms_norm_eps", 1e-6},
            {"bos_token_id", 0},
            {"eos_token_id", 1},
            {"n_routed_experts", 256},
            {"moe_intermediate_size", 2048},
            {"num_experts_per_tok", 6},
            {"first_k_dense_replace", 0},
            {"n_group", 1},
            {"topk_group", 1},
            {"scoring_func", "sqrtsoftplus"},
            {"topk_method", "noaux_tc"},
            {"norm_topk_prob", true},
            {"routed_scaling_factor", 1.5},
            {"n_shared_experts", 1},
            {"q_lora_rank", 1536},
            {"kv_lora_rank", 512},
            {"qk_nope_head_dim", 128},
            {"qk_rope_head_dim", 64},
            {"v_head_dim", 128},
            {"index_head_dim", 128},
            {"index_n_heads", 64},
            {"index_topk", 512},
            {"o_groups", 8},
            {"o_lora_rank", 1024},
            {"sliding_window", 128},
            {"compress_rope_theta", 160000.0},
            {"compress_ratios", {4, 4, 4}},
            {"hc_mult", 4},
            {"hc_sinkhorn_iters", 20},
            {"hc_eps", 1e-6},
            {"dspark_block_size", 0},
            {"dspark_noise_token_id", 0},
            {"hidden_act", "silu"},
            {"num_hash_layers", 3},
            {"swiglu_limit", 10.0},
            {"rope_scaling",
             {{"type", "yarn"},
              {"factor", 16.0},
              {"original_max_position_embeddings", 65536},
              {"beta_fast", 32.0},
              {"beta_slow", 1.0}}}};
  }

  std::shared_ptr<DeepSeekV4Config> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<DeepSeekV4Config>(model_config);
  }

  std::unique_ptr<DeepSeekV4ConfigParser> parser_;
};

TEST_F(DeepSeekV4ConfigParserTest, ExpertParallelCompatibilityAndSm120Validation) {
  for (size_t ep : {size_t{0}, size_t{3}, size_t{4}, size_t{8}}) {
    ParallelismBasicConfig parallel;
    parallel.tensor_parallel_size = 8;
    parallel.expert_parallel_size = ep;
    std::shared_ptr<BaseModelConfig> model;
#if defined(HAS_SM120) || defined(HAS_SM120A)
    if (ep == 0 || ep == 3) {
      EXPECT_ANY_THROW(parser_->ParseModelConfig(CreateBaseConfig(), parallel, "", model));
      continue;
    }
#endif
    ASSERT_TRUE(parser_->ParseModelConfig(CreateBaseConfig(), parallel, "", model).OK());
    const auto config = std::dynamic_pointer_cast<DeepSeekV4Config>(model);
    ASSERT_NE(config, nullptr);
    EXPECT_EQ(config->expert_para_size, ep == 0 ? 1 : ep);
    EXPECT_EQ(config->moe_tensor_para_size, 8 / (ep == 0 ? 1 : ep));
  }
}

// 字段完整性：历史踩坑的 inter_size 与 mla_config 必须非默认值。
TEST_F(DeepSeekV4ConfigParserTest, FieldCompleteness) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);

  // Common fields
  EXPECT_EQ(cfg->head_num, 64u);
  EXPECT_EQ(cfg->hidden_units, 4096u);
  EXPECT_EQ(cfg->inter_size, 11008u);  // 历史踩坑：曾被注释掉导致 OOM
  EXPECT_EQ(cfg->num_layer, 43u);
  EXPECT_EQ(cfg->vocab_size, 129280u);
  EXPECT_EQ(cfg->max_position_embeddings, 1048576);
  EXPECT_EQ(cfg->size_per_head, 512u);

  // MLA 字段（历史踩坑：曾整组缺失导致 illegal memory access）
  ASSERT_NE(cfg->mla, nullptr);
  EXPECT_EQ(cfg->mla->q_lora_rank, 1536u);
  EXPECT_EQ(cfg->mla->kv_lora_rank, 512u);
  EXPECT_EQ(cfg->mla->qk_nope_head_dim, 128u);
  EXPECT_EQ(cfg->mla->qk_rope_head_dim, 64u);
  EXPECT_EQ(cfg->mla->v_head_dim, 128u);

  // MoE 字段
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe->num_experts, 256u);
  EXPECT_EQ(cfg->moe->moe_inter_size, 2048u);
  EXPECT_EQ(cfg->moe->experts_topk, 6u);
  EXPECT_EQ(cfg->moe->num_shared_experts, 1u);

  // DSA 字段
  ASSERT_NE(cfg->dsa, nullptr);
  EXPECT_EQ(cfg->dsa->index_head_dim, 128u);

  // DSV4 attention 字段
  ASSERT_NE(cfg->dsv4_attn, nullptr);
  EXPECT_EQ(cfg->dsv4_attn->qk_rope_head_dim, 64u);
  EXPECT_EQ(cfg->dsv4_attn->sliding_window, 128u);
  EXPECT_FALSE(cfg->dsv4_attn->compress_ratios.empty());
  EXPECT_TRUE(cfg->use_qk_norm);

  // MHC 字段
  ASSERT_NE(cfg->mhc, nullptr);
  EXPECT_EQ(cfg->mhc->hc_mult, 4u);
}
