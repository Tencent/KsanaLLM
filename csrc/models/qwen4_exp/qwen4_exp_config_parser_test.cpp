/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <memory>

#include "models/qwen4_exp/qwen4_exp_config.h"
#include "models/qwen4_exp/qwen4_exp_config_parser.h"
#include "models/qwen4_exp/qwen4_exp_weight_loader.h"
#include "nlohmann/json.hpp"
#include "utils/ret_code.h"

namespace ksana_llm {

// Qwen4ExpConfigParser 单测：委托 Qwen35MoeConfigParser 解析 GDN + FA + MoE + FP8 + MTP，
// 增量解析 hyper_connection / PLE / QSA / mtp_rope_theta。纯 CPU 逻辑。
class Qwen4ExpConfigParserTest : public testing::Test {
 protected:
  void SetUp() override { parser_ = std::make_unique<Qwen4ExpConfigParser>(); }
  void TearDown() override { parser_.reset(); }

  // 构造一个贴近 Qwen3.8-Flash-Next-FP8 config.json.text_config 的最小配置。
  nlohmann::json CreateBaseConfig() {
    return {{"num_attention_heads", 24},
            {"num_key_value_heads", 2},
            {"intermediate_size", 17408},
            {"vocab_size", 248320},
            {"num_hidden_layers", 8},
            {"hidden_size", 2560},
            {"rms_norm_eps", 1e-6},
            {"bos_token_id", 248044},
            {"eos_token_id", 248044},
            {"head_dim", 256},
            {"tie_word_embeddings", false},
            {"linear_num_key_heads", 16},
            {"linear_num_value_heads", 48},
            {"linear_key_head_dim", 128},
            {"linear_value_head_dim", 128},
            {"linear_conv_kernel_dim", 4},
            {"full_attention_interval", 4},
            {"rope_parameters",
             {{"rope_theta", 10000000.0},
              {"partial_rotary_factor", 0.25},
              {"mrope_interleaved", true},
              {"mrope_section", {11, 11, 10}}}},
            // MoE
            {"num_experts", 512},
            {"moe_intermediate_size", 640},
            {"num_experts_per_tok", 10},
            {"norm_topk_prob", true},
            {"num_shared_experts", 1},
            {"shared_expert_intermediate_size", 640},
            // Qwen4-Exp 独有
            {"hc_count", 4},
            {"hc_lowrank", 320},
            {"ple_layer_ids", {2}},
            {"ngram_size", 3},
            {"heads_per_ngram", 8},
            {"ngram_vocab_size_base", 20000000},
            {"split_ngram_parts", 128},
            {"ple_conv_kernel_size", 4},
            {"ple_embed_dim", 2560},
            {"indexer_budget", 2048},
            {"indexer_compress_ratio", 4},
            {"indexer_head_dim", 128},
            {"indexer_n_heads", 4},
            {"indexer_kv_heads", 1},
            {"mtp", {{"num_hidden_layers", 1}, {"rope_theta", 10000000.0}}},
            {"mtp_num_hidden_layers", 1}};
  }

  std::shared_ptr<Qwen4ExpConfig> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK()) << status.GetMessage();
    return std::dynamic_pointer_cast<Qwen4ExpConfig>(model_config);
  }

  std::unique_ptr<Qwen4ExpConfigParser> parser_;
};

// 主干字段通过基类 Qwen35MoeConfigParser 解析（GDN + FA + MoE + FP8）。
TEST_F(Qwen4ExpConfigParserTest, InheritsQwen35MoeBackbone) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->head_num, 24u);
  EXPECT_EQ(cfg->num_key_value_heads, 2u);
  EXPECT_EQ(cfg->hidden_units, 2560u);
  EXPECT_EQ(cfg->num_layer, 8u);
  EXPECT_EQ(cfg->linear_num_key_heads, 16u);
  EXPECT_EQ(cfg->linear_num_value_heads, 48u);
  EXPECT_EQ(cfg->linear_conv_kernel_dim, 4u);
  ASSERT_NE(cfg->gdn, nullptr);
  EXPECT_EQ(cfg->gdn->full_attention_interval, 4);
  EXPECT_TRUE(cfg->use_linear_attn);
  // MoE fields
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe->num_experts, 512);
  EXPECT_EQ(cfg->moe->experts_topk, 10);
  EXPECT_TRUE(cfg->has_shared_experts);
  EXPECT_EQ(cfg->moe->num_shared_experts, 1);
}

// hyper_connection 字段被正确写入。
TEST_F(Qwen4ExpConfigParserTest, ParsesHyperConnection) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->hyper_connection_config.hc_count, 4u);
  EXPECT_EQ(cfg->hyper_connection_config.hc_lowrank, 320u);
  // checkpoint text_config 不含这两个 key：走默认值 = 权重实测语义
  // （per-branch grouped Gemma norm group=hs；MTP 层 hyper_connection 权重
  // 同为 [4, 10240]，hc 不 +1 → mtp_hc=false）。
  EXPECT_TRUE(cfg->hyper_connection_config.hc_per_branch_norm);
  EXPECT_FALSE(cfg->hyper_connection_config.mtp_hc);
}

// PLE 字段被正确写入。
TEST_F(Qwen4ExpConfigParserTest, ParsesPle) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);
  ASSERT_EQ(cfg->ple_config.layer_ids.size(), 1u);
  EXPECT_EQ(cfg->ple_config.layer_ids[0], 2u);
  EXPECT_EQ(cfg->ple_config.ngram_size, 3u);
  EXPECT_EQ(cfg->ple_config.heads_per_ngram, 8u);
  EXPECT_EQ(cfg->ple_config.ngram_vocab_size_base, 20000000u);
  EXPECT_EQ(cfg->ple_config.split_ngram_parts, 128u);
  EXPECT_EQ(cfg->ple_config.ple_conv_kernel_size, 4u);
  EXPECT_EQ(cfg->ple_config.ple_embed_dim, 2560u);
}

// QSA indexer 字段被正确写入。
TEST_F(Qwen4ExpConfigParserTest, ParsesQsa) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->qsa_config.indexer_budget, 2048u);
  EXPECT_EQ(cfg->qsa_config.indexer_compress_ratio, 4u);
  EXPECT_EQ(cfg->qsa_config.indexer_head_dim, 128u);
  EXPECT_EQ(cfg->qsa_config.indexer_n_heads, 4u);
  EXPECT_EQ(cfg->qsa_config.indexer_kv_heads, 1u);
}

// MTP 分支独立 rope_theta。
TEST_F(Qwen4ExpConfigParserTest, ParsesMtpRopeTheta) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);
  EXPECT_FLOAT_EQ(cfg->mtp_rope_theta, 10000000.0f);
  EXPECT_EQ(cfg->num_nextn_predict_layers, 1u);
}

// type 字符串被正确写入 config->type，供工厂与序列化消费。
TEST_F(Qwen4ExpConfigParserTest, WritesTypeField) {
  auto cfg = ParseConfig(CreateBaseConfig());
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->type, "qwen4_exp");
}

// 缺失 ple_layer_ids 时不崩溃，仅字段为空。
TEST_F(Qwen4ExpConfigParserTest, HandlesMissingPleLayerIds) {
  auto config_json = CreateBaseConfig();
  config_json.erase("ple_layer_ids");
  auto cfg = ParseConfig(config_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_TRUE(cfg->ple_config.layer_ids.empty());
}

// 缺失 mtp 块时 mtp_rope_theta 回退到主干 rope_theta。
TEST_F(Qwen4ExpConfigParserTest, FallsBackMtpRopeThetaWhenMissing) {
  auto config_json = CreateBaseConfig();
  config_json.erase("mtp");
  auto cfg = ParseConfig(config_json);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FLOAT_EQ(cfg->mtp_rope_theta, cfg->rope_theta);
}

// T12 PLE shard 名解析：匹配到 shard 时返回 (prefix, N)；否则 shard_idx=-1。
// 用于 MergePleShards 的 group-by-prefix 决策；纯字符串逻辑，无 CUDA 依赖。
TEST(Qwen4ExpPleShardParseTest, MatchesLayerShard) {
  // 真实 checkpoint 命名（ple_layer_ids=[2] 为 1-based，落在 HF layers.1）。
  auto k = Qwen4ExpWeightLoader::ParsePleShardName(
      "model.layers.1.ple.ple_embedding.ngram_embedding.shard_17.weight");
  EXPECT_EQ(k.prefix, "model.layers.1.ple.ple_embedding");
  EXPECT_EQ(k.shard_idx, 17);
}

TEST(Qwen4ExpPleShardParseTest, MatchesLanguageModelPrefix) {
  auto k = Qwen4ExpWeightLoader::ParsePleShardName(
      "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight");
  EXPECT_EQ(k.prefix, "model.language_model.layers.1.ple.ple_embedding");
  EXPECT_EQ(k.shard_idx, 0);
}

TEST(Qwen4ExpPleShardParseTest, RejectsMergedName) {
  // 合并后的单表名不应再被当成 shard。
  auto k = Qwen4ExpWeightLoader::ParsePleShardName(
      "model.layers.1.ple.ple_embedding.ngram_embedding.weight");
  EXPECT_EQ(k.shard_idx, -1);
}

TEST(Qwen4ExpPleShardParseTest, RejectsNonPle) {
  auto k = Qwen4ExpWeightLoader::ParsePleShardName(
      "model.layers.0.mlp.gate_proj.weight");
  EXPECT_EQ(k.shard_idx, -1);
}

TEST(Qwen4ExpPleShardParseTest, RejectsIndexerLikeShard) {
  // shard_ 前缀在别处（缺 .ngram_embedding. 段）也不应误伤。
  auto k = Qwen4ExpWeightLoader::ParsePleShardName(
      "model.layers.0.self_attn.indexer.shard_3.weight");
  EXPECT_EQ(k.shard_idx, -1);
}

}  // namespace ksana_llm
