/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_config_parser.h"

#include <memory>
#include <string>
#include <vector>

#include "models/base/layer_creation_context.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/logger.h"
#include "utils/singleton.h"

using namespace ksana_llm;

namespace {

// compress_ratios of the released DeepSeek-V4.1 checkpoint (40 main layers + 3 DSpark stages):
// layers 2..19 compress by 2 (those carry the wgate), layers 20..39 by 1, stages and layer 0/1 not.
std::vector<uint32_t> ReferenceCompressRatios() {
  std::vector<uint32_t> ratios(43, 1);
  ratios[0] = 0;
  ratios[1] = 0;
  for (size_t i = 2; i <= 19; ++i) {
    ratios[i] = 2;
  }
  ratios[40] = 0;
  ratios[41] = 0;
  ratios[42] = 0;
  return ratios;
}

}  // namespace

class DeepSeekV41ConfigParserTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    parser_ = std::make_unique<DeepSeekV41ConfigParser>();
  }

  void TearDown() override { parser_.reset(); }

  // The `text_config` half of DeepSeek-V4.1/config.json, reduced to the keys the parser reads.
  nlohmann::json CreateTextConfig() {
    return {{"model_type", "deepseek_v41_text"},
            {"vocab_size", 129280},
            {"hidden_size", 5120},
            {"moe_intermediate_size", 2304},
            {"num_hidden_layers", 40},
            {"num_attention_heads", 64},
            {"num_key_value_heads", 1},
            {"head_dim", 512},
            {"qk_rope_head_dim", 64},
            {"q_lora_rank", 1280},
            {"o_lora_rank", 1024},
            {"o_groups", 8},
            {"hidden_act", "silu"},
            {"swiglu_limit", 10.0},
            {"rms_norm_eps", 1e-20},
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
            {"scoring_func", "sqrtsoftplus"},
            {"topk_method", "noaux_tc"},
            {"norm_topk_prob", true},
            {"routed_scaling_factor", 1.5},
            {"sliding_window", 128},
            {"compress_ratios", ReferenceCompressRatios()},
            {"compress_rope_theta", 160000.0},
            {"kv_source_layer_ids", {2, 8, 14, 20}},
            {"index_source_layer_ids", {2, 8, 14, 20, 24, 28, 32, 36}},
            {"candidate_source_layer_id", 20},
            {"candidate_topk_blocks", 2048},
            {"candidate_block_size", 8},
            {"index_n_heads", 32},
            {"index_head_dim", 128},
            {"index_topk", 512},
            {"hc_mult", 4},
            {"hc_sinkhorn_iters", 20},
            {"hc_eps", 1e-06},
            {"engram_layer_ids", {1, 14}},
            {"engram_num_embeddings", {384006168, 384016682}},
            {"engram_max_ngram_size", 4},
            {"engram_vocab_size", 16000000},
            {"engram_n_heads", 8},
            {"engram_head_dim", 256},
            {"engram_pad_token_id", 2},
            {"engram_compressed_vocab_size", 99092},
            {"num_nextn_predict_layers", 3},
            {"dspark_block_size", 5},
            {"dspark_noise_token_id", 128799},
            {"dspark_target_layer_ids", {37, 38, 39}},
            {"dspark_markov_rank", 256},
            {"dspark_n_routed_experts", 128},
            {"dspark_num_experts_per_tok", 3}};
  }

  // The full VL config.json layout: text backbone nested, special tokens + quantization at the top.
  nlohmann::json CreateVlConfig() {
    return {{"architectures", {"DeepseekV41ForCausalLM"}},
            {"model_type", "deepseek_v41"},
            {"dtype", "bfloat16"},
            {"bos_token_id", 0},
            {"eos_token_id", 1},
            {"pad_token_id", 2},
            {"image_token_id", 129264},
            {"quantization_config",
             {{"quant_method", "fp8"},
              {"activation_scheme", "dynamic"},
              {"weight_block_size", {32, 32}},
              {"scale_fmt", "ue8m0"},
              {"expert_dtype", "fp4"}}},
            {"text_config", CreateTextConfig()},
            {"vision_config", {{"model_type", "deepseek_v41_vision"}, {"num_hidden_layers", 32}}}};
  }

  std::shared_ptr<DeepSeekV41Config> ParseConfig(const nlohmann::json& config_json) {
    ParallelismBasicConfig parallel_basic_config;
    parallel_basic_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> model_config;
    Status status = parser_->ParseModelConfig(config_json, parallel_basic_config, "", model_config);
    EXPECT_TRUE(status.OK());
    return std::dynamic_pointer_cast<DeepSeekV41Config>(model_config);
  }

  std::unique_ptr<DeepSeekV41ConfigParser> parser_;
};

// The nested text_config must be flattened, and the top-level keys (special tokens,
// quantization_config) must still reach the shared V4 parsing.
TEST_F(DeepSeekV41ConfigParserTest, FlattensNestedTextConfigAndTopLevelKeys) {
  auto cfg = ParseConfig(CreateVlConfig());
  ASSERT_NE(cfg, nullptr);

  // text_config
  EXPECT_EQ(cfg->hidden_units, 5120u);
  EXPECT_EQ(cfg->num_layer, 40u);
  EXPECT_EQ(cfg->head_num, 64u);
  EXPECT_EQ(cfg->num_key_value_heads, 1u);
  EXPECT_EQ(cfg->vocab_size, 129280u);
  EXPECT_EQ(cfg->size_per_head, 512u);
  EXPECT_EQ(cfg->max_position_embeddings, 1048576);
  EXPECT_FLOAT_EQ(cfg->layernorm_eps, 1e-20f);

  // top-level special tokens
  EXPECT_EQ(cfg->start_id, 0u);
  ASSERT_EQ(cfg->end_ids.size(), 1u);
  EXPECT_EQ(cfg->end_ids[0], 1u);
  EXPECT_EQ(cfg->pad_id, 2u);
  EXPECT_EQ(cfg->image_token_id, 129264);
  EXPECT_TRUE(cfg->vision_enabled);
  EXPECT_EQ(cfg->mm_prefix_image_token_id, 129264);

  // model_type is normalized to the checkpoint's model_type (not text_config's)
  EXPECT_EQ(cfg->type, "deepseek_v41");

  // top-level quantization_config, including expert_dtype which V4.1 nests inside it
  ASSERT_NE(cfg->quant, nullptr);
  EXPECT_EQ(cfg->quant_config.method, QUANT_BLOCK_FP8_E4M3);
  EXPECT_TRUE(cfg->quant_config.is_fp8_blockwise);
  ASSERT_EQ(cfg->quant_config.weight_block_size.size(), 2u);
  EXPECT_EQ(cfg->quant_config.weight_block_size[0], 32u);
  EXPECT_EQ(cfg->quant_config.weight_block_size[1], 32u);
  EXPECT_EQ(cfg->quant_config.expert_dtype, "fp4");

  // DSpark keeps its own (smaller) MoE spec
  EXPECT_EQ(cfg->dspark_config.dspark_block_size, 5u);
  EXPECT_EQ(cfg->dspark_config.dspark_markov_rank, 256u);
  EXPECT_EQ(cfg->dspark_config.dspark_n_routed_experts, 128u);
  EXPECT_EQ(cfg->dspark_config.dspark_num_experts_per_tok, 3u);
  EXPECT_EQ(cfg->dspark_config.dspark_target_layer_ids.size(), 3u);
  EXPECT_EQ(cfg->num_nextn_predict_layers, 3u);
}

// Three V4 defaults must be overridden: no hash layers, the correction bias is live,
// and no qk_norm.
TEST_F(DeepSeekV41ConfigParserTest, OverridesV4HashLayerAndCorrectionBiasDefaults) {
  auto cfg = ParseConfig(CreateVlConfig());
  ASSERT_NE(cfg, nullptr);

  EXPECT_EQ(cfg->num_hash_layers, 0u);
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_TRUE(cfg->moe_config.use_e_score_correction_bias);
  EXPECT_FALSE(cfg->use_qk_norm);
}

// `kv_lora_rank > 0` is what keeps `dsv4_attn` bound in ConvertModelConfigToLayerCreateInfo now
// that num_hash_layers is forced to 0 (its condition is `num_hash_layers > 0 || kv_lora_rank > 0`).
// The parser asserts this invariant, so the test pins both the value and the binding.
TEST_F(DeepSeekV41ConfigParserTest, KeepsKvLoraRankPositiveToBindDsv4Attn) {
  auto cfg = ParseConfig(CreateVlConfig());
  ASSERT_NE(cfg, nullptr);

  EXPECT_EQ(cfg->num_hash_layers, 0u);
  EXPECT_GT(cfg->mla_config.kv_lora_rank, 0u);
  ASSERT_NE(cfg->mla, nullptr);
  EXPECT_EQ(cfg->mla_config.kv_lora_rank, cfg->mla->kv_lora_rank);

  // The same invariant the parser checks, evaluated through the production bridge function.
  const LayerCreateInfo layer_info = ConvertModelConfigToLayerCreateInfo(*cfg);
  EXPECT_NE(layer_info.dsv4_attn, nullptr);
}

// `dspark_n_routed_experts` is normalized at parse time (shared V4 parser): an absent key means
// "the DSpark stages reuse the backbone expert count", exactly like the reference
// `ModelArgs.get_moe_config`. Loading relies on it to size each MTP stage's expert tensors from the
// stage's own count, so leaving it at 0 would make the loader fall back per call site.
TEST_F(DeepSeekV41ConfigParserTest, DsparkExpertCountDefaultsToBackboneWhenAbsent) {
  nlohmann::json config = CreateVlConfig();
  config["text_config"].erase("dspark_n_routed_experts");

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe_config.num_experts, 384u);
  EXPECT_EQ(cfg->dspark_config.dspark_n_routed_experts, 384u);
  EXPECT_EQ(cfg->dspark_config.RoutedExperts(cfg->moe_config.num_experts), 384u);
}

// `dspark_num_experts_per_tok` is normalized at parse time the same way as the expert count: an
// absent key means the DSpark stages keep the backbone topk.
TEST_F(DeepSeekV41ConfigParserTest, DsparkExpertsPerTokDefaultsToBackboneWhenAbsent) {
  nlohmann::json config = CreateVlConfig();
  config["text_config"].erase("dspark_num_experts_per_tok");

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe_config.experts_topk, 6u);
  EXPECT_EQ(cfg->dspark_config.dspark_num_experts_per_tok, 6u);
  EXPECT_EQ(cfg->dspark_config.ExpertsPerTok(cfg->moe_config.experts_topk), 6u);
}

// The per-layer topk resolution used by the MoE layer factory: backbone layers keep the backbone
// topk, the DSpark stages (absolute layer index >= num_layer) route to their own smaller topk.
TEST_F(DeepSeekV41ConfigParserTest, NumExpertsPerTokForLayerSplitsBackboneAndDsparkStages) {
  auto cfg = ParseConfig(CreateVlConfig());
  ASSERT_NE(cfg, nullptr);
  ASSERT_NE(cfg->moe, nullptr);

  EXPECT_EQ(cfg->NumExpertsPerTokForLayer(0), 6u);
  EXPECT_EQ(cfg->NumExpertsPerTokForLayer(39), 6u);
  EXPECT_EQ(cfg->NumExpertsPerTokForLayer(40), 3u);
  EXPECT_EQ(cfg->NumExpertsPerTokForLayer(42), 3u);
}

// The V4 sub-configs must all be bound, otherwise the shared V4 loading path silently misbehaves.
TEST_F(DeepSeekV41ConfigParserTest, BindsV4SubConfigs) {
  auto cfg = ParseConfig(CreateVlConfig());
  ASSERT_NE(cfg, nullptr);

  ASSERT_NE(cfg->moe, nullptr);
  EXPECT_EQ(cfg->moe->num_experts, 384u);
  EXPECT_EQ(cfg->moe->moe_inter_size, 2304u);
  EXPECT_EQ(cfg->moe->experts_topk, 6u);
  EXPECT_EQ(cfg->moe->num_shared_experts, 1u);

  ASSERT_NE(cfg->mla, nullptr);
  EXPECT_EQ(cfg->mla->q_lora_rank, 1280u);
  EXPECT_EQ(cfg->mla->qk_rope_head_dim, 64u);

  ASSERT_NE(cfg->dsa, nullptr);
  EXPECT_EQ(cfg->dsa->index_n_heads, 32u);
  EXPECT_EQ(cfg->dsa->index_head_dim, 128u);
  EXPECT_EQ(cfg->dsa->index_topk, 512u);

  ASSERT_NE(cfg->dsv4_attn, nullptr);
  EXPECT_EQ(cfg->dsv4_attn->o_groups, 8u);
  EXPECT_EQ(cfg->dsv4_attn->o_lora_rank, 1024u);
  EXPECT_EQ(cfg->dsv4_attn->q_lora_rank, 1280u);
  EXPECT_EQ(cfg->dsv4_attn->qk_rope_head_dim, 64u);
  EXPECT_EQ(cfg->dsv4_attn->sliding_window, 128u);
  EXPECT_EQ(cfg->dsv4_attn->compress_ratios.size(), 43u);
  EXPECT_EQ(cfg->dsv4_attn->compress_ratios[20], 1u);
  EXPECT_EQ(cfg->dsv4_attn->compress_ratios[2], 2u);

  ASSERT_NE(cfg->mhc, nullptr);
  EXPECT_EQ(cfg->mhc->hc_mult, 4u);
  EXPECT_TRUE(cfg->mhc->hc_use_shift);
}

// The source-layer lists place the V4.1 CSA2 attention's per-layer roles. They are V4.1 only
// and cannot be derived from compress_ratios: layers 2..39 all carry a non-zero ratio, while
// only {2, 8, 14, 20} are real KV sources, so the parser has to read them.
TEST_F(DeepSeekV41ConfigParserTest, ParsesSourceLayerConfig) {
  auto cfg = ParseConfig(CreateVlConfig());
  ASSERT_NE(cfg, nullptr);

  const Dsv41AttnConfig& attn = cfg->dsv41_attn_config;
  EXPECT_EQ(attn.kv_source_layer_ids.size(), 4u);
  for (const uint32_t layer_id : {2u, 8u, 14u, 20u}) {
    EXPECT_TRUE(attn.IsKvSourceLayer(layer_id));
  }
  EXPECT_FALSE(attn.IsKvSourceLayer(21u));

  EXPECT_EQ(attn.index_source_layer_ids.size(), 8u);
  for (const uint32_t layer_id : {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u}) {
    EXPECT_TRUE(attn.IsIndexSourceLayer(layer_id));
  }
  EXPECT_FALSE(attn.IsIndexSourceLayer(21u));

  EXPECT_EQ(attn.candidate_source_layer_id, 20);
  EXPECT_TRUE(attn.IsCandidateSourceLayer(20u));
  EXPECT_TRUE(attn.UsesCandidates(21u));

  EXPECT_EQ(attn.candidate_topk_blocks, 2048u);
  EXPECT_EQ(attn.candidate_block_size, 8u);
#ifdef ENABLE_KUNLUN
  EXPECT_FALSE(attn.IsHierarchicalIndexerEnabled());
#else
  EXPECT_TRUE(attn.IsHierarchicalIndexerEnabled());
#endif

  // The dsv41_attn pointer is bound so the CSA2 paths activate for this config.
  EXPECT_EQ(cfg->dsv41_attn, &cfg->dsv41_attn_config);

  // Confirms the comment above: compress_ratios is non-zero well past layer 20.
  ASSERT_EQ(cfg->dsv4_attn_config.compress_ratios.size(), 43u);
  EXPECT_EQ(cfg->dsv4_attn_config.compress_ratios[21], 1u);
}

#ifndef ENABLE_KUNLUN
// The candidate source layer feeds both the KV and the indexer scores for the layers above it,
// so it must appear in both source-layer lists; a config that omits it from either must fail.
TEST_F(DeepSeekV41ConfigParserTest, CandidateLayerMustBeKvAndIndexSource) {
  nlohmann::json config = CreateVlConfig();
  config["text_config"]["kv_source_layer_ids"] = {2, 8, 14};
  EXPECT_THROW(ParseConfig(config), std::runtime_error);

  config = CreateVlConfig();
  config["text_config"]["index_source_layer_ids"] = {2, 8, 14, 24, 28, 32, 36};
  EXPECT_THROW(ParseConfig(config), std::runtime_error);
}

// The candidate source layer must keep its KV uncompressed: compress_ratios[id] exactly 1. A
// layer with a different ratio (layer 2 compresses by 2), or an id outside compress_ratios,
// must fail fast.
TEST_F(DeepSeekV41ConfigParserTest, CandidateSourceLayerMustHaveCompressRatioOne) {
  nlohmann::json config = CreateVlConfig();
  config["text_config"]["candidate_source_layer_id"] = 2;
  EXPECT_THROW(ParseConfig(config), std::runtime_error);

  config = CreateVlConfig();
  config["text_config"]["candidate_source_layer_id"] = 100;
  config["text_config"]["kv_source_layer_ids"] = {2, 8, 14, 20, 100};
  config["text_config"]["index_source_layer_ids"] = {2, 8, 14, 20, 24, 28, 32, 36, 100};
  EXPECT_THROW(ParseConfig(config), std::runtime_error);
}

// With the hierarchical indexer enabled, the candidate selection geometry is pinned to 2048
// top-k blocks of 8 tokens; anything else must fail fast.
TEST_F(DeepSeekV41ConfigParserTest, CandidateGeometryPinnedWhenEnabled) {
  nlohmann::json config = CreateVlConfig();
  config["text_config"]["candidate_topk_blocks"] = 1024;
  EXPECT_THROW(ParseConfig(config), std::runtime_error);

  config = CreateVlConfig();
  config["text_config"]["candidate_block_size"] = 16;
  EXPECT_THROW(ParseConfig(config), std::runtime_error);
}
#endif

// Candidate validations are skipped when disabled, including a configured source on Kunlun.
TEST_F(DeepSeekV41ConfigParserTest, CandidateValidationsSkippedWhenDisabled) {
  nlohmann::json config = CreateVlConfig();
#ifndef ENABLE_KUNLUN
  config["text_config"]["candidate_source_layer_id"] = -1;
#endif
  config["text_config"]["candidate_topk_blocks"] = 0;
  config["text_config"]["candidate_block_size"] = 0;
  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FALSE(cfg->dsv41_attn_config.IsHierarchicalIndexerEnabled());
}

// Engram is the only other config section V4.1 adds.
TEST_F(DeepSeekV41ConfigParserTest, ParsesEngramConfig) {
  auto cfg = ParseConfig(CreateVlConfig());
  ASSERT_NE(cfg, nullptr);

  const EngramConfig& engram = cfg->engram_config;
  EXPECT_TRUE(engram.Enabled());
  ASSERT_EQ(engram.engram_layer_ids.size(), 2u);
  EXPECT_EQ(engram.engram_layer_ids[0], 1);
  EXPECT_EQ(engram.engram_layer_ids[1], 14);
  ASSERT_EQ(engram.engram_num_embeddings.size(), 2u);
  EXPECT_EQ(engram.engram_num_embeddings[0], 384006168u);
  EXPECT_EQ(engram.engram_num_embeddings[1], 384016682u);
  EXPECT_EQ(engram.engram_max_ngram_size, 4u);
  EXPECT_EQ(engram.engram_n_heads, 8u);
  EXPECT_EQ(engram.engram_head_dim, 256u);
  EXPECT_EQ(engram.engram_pad_token_id, 2u);
  EXPECT_EQ(engram.engram_vocab_size, 16000000u);
  EXPECT_EQ(engram.engram_compressed_vocab_size, 99092u);

  // n_hash_cols = (max_ngram_size - 1) * n_heads = 3 * 8
  EXPECT_EQ(engram.NumHashCols(), 24u);
  EXPECT_TRUE(engram.HasLayer(1));
  EXPECT_TRUE(engram.HasLayer(14));
  EXPECT_FALSE(engram.HasLayer(2));
  EXPECT_EQ(engram.NumEmbeddingsForLayer(1), 384006168u);
  EXPECT_EQ(engram.NumEmbeddingsForLayer(14), 384016682u);
  EXPECT_EQ(engram.NumEmbeddingsForLayer(7), 0u);
}

// A checkpoint without engram_layer_ids simply has Engram disabled.
TEST_F(DeepSeekV41ConfigParserTest, EngramDisabledWhenAbsent) {
  nlohmann::json config = CreateVlConfig();
  config["text_config"].erase("engram_layer_ids");
  config["text_config"].erase("engram_num_embeddings");

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_FALSE(cfg->engram_config.Enabled());
  EXPECT_TRUE(cfg->engram_config.engram_layer_ids.empty());
}

// engram_num_embeddings is indexed by position, so a length mismatch must fail fast.
TEST_F(DeepSeekV41ConfigParserTest, EngramEmbeddingCountMismatchThrows) {
  nlohmann::json config = CreateVlConfig();
  config["text_config"]["engram_num_embeddings"] = {384006168};

  EXPECT_THROW(ParseConfig(config), std::runtime_error);
}

// A config that is already flat (no nested text_config) must keep working.
TEST_F(DeepSeekV41ConfigParserTest, AcceptsAlreadyFlatConfig) {
  nlohmann::json config = CreateTextConfig();
  config["model_type"] = "deepseek_v41";
  config["quantization_config"] = {{"quant_method", "fp8"},
                                   {"activation_scheme", "dynamic"},
                                   {"weight_block_size", {32, 32}},
                                   {"scale_fmt", "ue8m0"},
                                   {"expert_dtype", "fp4"}};

  auto cfg = ParseConfig(config);
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->num_layer, 40u);
  EXPECT_EQ(cfg->type, "deepseek_v41");
  EXPECT_EQ(cfg->quant_config.expert_dtype, "fp4");
  EXPECT_TRUE(cfg->engram_config.Enabled());
  EXPECT_FALSE(cfg->vision_enabled);
  EXPECT_EQ(cfg->mm_prefix_image_token_id, -1);
}

// The parser must be reachable through the registered architecture.
TEST(DeepSeekV41ModelArchTest, ModelTypeMapsToArch) {
  ModelArchitecture arch = ModelArchitecture::ARCH_UNKNOWN;
  ASSERT_TRUE(GetModelArchitectureFromString("deepseek_v41", arch).OK());
  EXPECT_EQ(arch, ModelArchitecture::ARCH_DEEPSEEK_V41);

  std::string model_type;
  ASSERT_TRUE(GetModelTypeFromArchitecture(ModelArchitecture::ARCH_DEEPSEEK_V41, model_type).OK());
  EXPECT_EQ(model_type, "deepseek_v41");
}
