/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_weight_utils.h"

#include <string>
#include <vector>

#include "configure/model_structures.h"
#include "test.h"

using namespace ksana_llm;

namespace {

// compress_ratios of the released DeepSeek-V4.1 checkpoint (40 main layers + 3 DSpark stages).
// Every KV compressor layer (2/8/14/20) is either ratio 2 (has a gate) or ratio 1 (wkv only).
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

// ---------------------------------------------------------------------------
// Python vision ownership and C++ routing-bias retention
// ---------------------------------------------------------------------------

TEST(V41VlmWeightFilterTest, DropsVisionAndAlignerTensors) {
  EXPECT_TRUE(IsV41VlmWeightName("vision.blocks.0.attn.wqkv.weight"));
  EXPECT_TRUE(IsV41VlmWeightName("vision.norm.weight"));
  EXPECT_TRUE(IsV41VlmWeightName("aligner.w1.weight"));
  EXPECT_TRUE(IsV41VlmWeightName("aligner.w2.bias"));
  EXPECT_TRUE(IsV41VlmWeightName("image_start"));
  EXPECT_TRUE(IsV41VlmWeightName("image_end"));
  EXPECT_TRUE(IsV41VlmWeightName("image_newline"));
}

TEST(V41VlmWeightFilterTest, KeepsRoutingBiases) {
  EXPECT_FALSE(IsV41VlmWeightName("layers.0.ffn.gate.bias_vl"));
  EXPECT_FALSE(IsV41VlmWeightName("mtp.2.ffn.gate.bias_vl"));
  EXPECT_FALSE(IsV41VlmWeightName("layers.0.ffn.gate.bias"));
}

TEST(V41VlmWeightFilterTest, KeepsTextWeights) {
  EXPECT_FALSE(IsV41VlmWeightName("model.layers.5.self_attn.wq_a.weight"));
  EXPECT_FALSE(IsV41VlmWeightName("model.embed_tokens.weight"));
  EXPECT_FALSE(IsV41VlmWeightName("lm_head.weight"));
  EXPECT_FALSE(IsV41VlmWeightName("model.layers.1.engram.embed.weight"));
}

// ---------------------------------------------------------------------------
// Engram classification
// ---------------------------------------------------------------------------

TEST(V41EngramWeightTest, DetectsEngramTensors) {
  EXPECT_TRUE(IsV41EngramWeightName("model.layers.1.engram.embed.weight"));
  EXPECT_TRUE(IsV41EngramWeightName("model.layers.1.engram.embed.weight_scale_inv"));
  EXPECT_TRUE(IsV41EngramWeightName("model.layers.14.engram.wkv.weight"));
  EXPECT_TRUE(IsV41EngramWeightName("model.layers.14.engram.q_weight"));
  EXPECT_TRUE(IsV41EngramWeightName("model.layers.14.engram.k_weight"));
}

TEST(V41EngramWeightTest, NonEngramWeightsAreNotDetected) {
  EXPECT_FALSE(IsV41EngramWeightName("model.layers.1.mlp.experts.up_gate_proj.weight"));
  EXPECT_FALSE(IsV41EngramWeightName("model.layers.1.self_attn.wq_a.weight"));
  EXPECT_FALSE(IsV41EngramWeightName("model.embed_tokens.weight"));
}

TEST(V41EngramWeightTest, OnlyTheEmbedTableStaysOnHost) {
  EXPECT_TRUE(IsV41EngramEmbedWeightName("model.layers.1.engram.embed.weight"));
  EXPECT_TRUE(IsV41EngramEmbedWeightName("model.layers.1.engram.embed.weight_scale_inv"));
  EXPECT_TRUE(IsV41EngramEmbedWeightName("layers.1.engram.embed.scale"));
  // The remaining Engram weights are replicated onto device, so they must not be dropped.
  EXPECT_FALSE(IsV41EngramEmbedWeightName("model.layers.1.engram.wkv.weight"));
  EXPECT_FALSE(IsV41EngramEmbedWeightName("model.layers.1.engram.wkv.weight_scale_inv"));
  EXPECT_FALSE(IsV41EngramEmbedWeightName("model.layers.1.engram.q_weight"));
  EXPECT_FALSE(IsV41EngramEmbedWeightName("model.layers.1.engram.k_weight"));
}

// ---------------------------------------------------------------------------
// Un-fused KV compressor (`wkv` without a companion `wgate`)
// ---------------------------------------------------------------------------

TEST(V41UnfusedCompressorTest, RatioOneLayerIsKeptStandalone) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // Layer 20 has ratio 1 and ships no wgate, so its wkv must not be fused into wkv_gate.
  EXPECT_TRUE(IsV41UnfusedCompressorWeightName("model.layers.20.self_attn.compressor.wkv.weight", ratios));
}

TEST(V41UnfusedCompressorTest, RatioGreaterThanOneLayerKeepsV4Fusion) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  for (int layer : {2, 8, 14}) {
    EXPECT_FALSE(IsV41UnfusedCompressorWeightName(
        "model.layers." + std::to_string(layer) + ".self_attn.compressor.wkv.weight", ratios));
  }
}

TEST(V41UnfusedCompressorTest, IgnoresNonWkvCompressorWeights) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // carrier / norm / gate are handled by the V4 loader either way.
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.20.self_attn.compressor.norm.weight", ratios));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.20.self_attn.compressor.wgate.weight", ratios));
}

TEST(V41UnfusedCompressorTest, IgnoresIndexerCompressor) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // The (V4-only) indexer compressor keeps the shared behaviour.
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.2.attn.indexer.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.2.self_attn.indexer.compressor.wkv.weight", ratios));
}

TEST(V41UnfusedCompressorTest, UnknownLayerOrMissingRatiosKeepsV4Fusion) {
  // No compress_ratios at all (e.g. a plain V4 checkpoint): never claim the weight.
  const std::vector<uint32_t> empty;
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.20.self_attn.compressor.wkv.weight", empty));

  // Layer index beyond the array.
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.layers.100.self_attn.compressor.wkv.weight", ratios));

  // Unparsable layer index.
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.compressor.wkv.weight", ratios));
}

TEST(V41UnfusedCompressorTest, NeverClaimsMtpNamespaceWeights) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();
  // `GetLayerIdxFromName` returns the relative stage index for `model.mtp.<K>.*`, which is not a
  // valid `compress_ratios` index. MTP stages ship no KV compressor, so nothing under `.mtp.` may be
  // claimed even when the stage index happens to point at a ratio<=1 backbone layer.
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.mtp.0.self_attn.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.mtp.1.self_attn.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41UnfusedCompressorWeightName("model.mtp.2.self_attn.compressor.wkv.weight", ratios));
}

// ---------------------------------------------------------------------------
// DSpark stage expert count (pure helper, no device needed)
// ---------------------------------------------------------------------------

TEST(V41DsparkRoutedExpertsTest, UsesStageExpertCountWhenDeclared) {
  DsparkConfig dspark;
  dspark.dspark_n_routed_experts = 128;
  // DeepSeek-V4.1: the DSpark stages route over 128 experts while the backbone has 384, so the
  // stage gate / expert tensors must be sized from 128 (not from the backbone count).
  EXPECT_EQ(dspark.RoutedExperts(384), 128u);
}

TEST(V41DsparkRoutedExpertsTest, FallsBackToBackboneWhenUnset) {
  // 0 still means "same as the main model": the parser normalizes an absent key, this covers
  // hand-built configs and keeps the loader's per-layer sizing safe either way.
  const DsparkConfig dspark;
  EXPECT_EQ(dspark.RoutedExperts(256), 256u);
  EXPECT_EQ(dspark.RoutedExperts(384), 384u);
}

TEST(V41DsparkExpertsPerTokTest, UsesStageTopkWhenDeclared) {
  DsparkConfig dspark;
  dspark.dspark_num_experts_per_tok = 3;
  // DeepSeek-V4.1: the DSpark stages route to 3 experts per token while the backbone selects 6,
  // so the stage's gating / workspace must be sized from 3 (not from the backbone topk).
  EXPECT_EQ(dspark.ExpertsPerTok(6), 3u);
}

TEST(V41DsparkExpertsPerTokTest, FallsBackToBackboneWhenUnset) {
  // 0 still means "same as the main model": the parser normalizes an absent key, this covers
  // hand-built configs and keeps the MoE layer factory's per-layer topk safe either way.
  const DsparkConfig dspark;
  EXPECT_EQ(dspark.ExpertsPerTok(6), 6u);
  EXPECT_EQ(dspark.ExpertsPerTok(8), 8u);
}

// ---------------------------------------------------------------------------
// Combined ownership decision
// ---------------------------------------------------------------------------

TEST(V41OwnedWeightTest, ClaimsEngramAndUnfusedCompressorOnly) {
  const std::vector<uint32_t> ratios = ReferenceCompressRatios();

  // Claimed by this loader.
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.1.engram.embed.weight", ratios));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.1.engram.embed.weight_scale_inv", ratios));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.14.engram.wkv.weight", ratios));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.14.engram.q_weight", ratios));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.14.engram.k_weight", ratios));
  EXPECT_TRUE(IsV41OwnedWeightName("model.layers.20.self_attn.compressor.wkv.weight", ratios));

  // Delegated to the V4 loader.
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.compressor.wgate.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.compressor.norm.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.indexer.wk.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.2.self_attn.indexer.k_norm.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.self_attn.wq_a.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.self_attn.wq_a.weight_scale_inv", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.self_attn.attn_sink", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.mlp.gate.e_score_correction_bias", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.mlp.gate.e_score_correction_bias_vl", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.mlp.experts.0.up_proj.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.layers.0.hc_attn_fn", ratios));
  // Real internal spellings of the DSpark stage weights (the weight map rewrites `mtp.N.*` into
  // `model.mtp.N.*`; the shared V4 loader only later maps them onto `model.layers.<num_layer+N>.*`).
  EXPECT_FALSE(IsV41OwnedWeightName("model.mtp.0.main_proj.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.mtp.2.markov_head.markov_w1.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.mtp.2.confidence_head.proj.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.mtp.0.self_attn.compressor.wkv.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("model.embed_tokens.weight", ratios));
  EXPECT_FALSE(IsV41OwnedWeightName("lm_head.weight", ratios));
}
