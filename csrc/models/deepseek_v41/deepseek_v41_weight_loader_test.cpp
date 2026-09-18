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
// Vision / aligner filtering (text-only adaptation)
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

TEST(V41VlmWeightFilterTest, DropsVisionRoutingBias) {
  EXPECT_TRUE(IsV41VlmWeightName("layers.0.ffn.gate.bias_vl"));
  EXPECT_TRUE(IsV41VlmWeightName("mtp.2.ffn.gate.bias_vl"));
  // The text routing bias must survive.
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

TEST(V41EngramWeightTest, OnlyTheEmbedTableIsSharded) {
  EXPECT_TRUE(IsV41EngramEmbedWeightName("model.layers.1.engram.embed.weight"));
  EXPECT_TRUE(IsV41EngramEmbedWeightName("model.layers.1.engram.embed.weight_scale_inv"));
  // The remaining Engram weights are replicated, so they must not be treated as the table.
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

// ---------------------------------------------------------------------------
// Engram row-range sharding math (pure helper, no device needed)
// ---------------------------------------------------------------------------

TEST(V41EngramRowShardTest, EvenSplit) {
  // 100 rows over 4 ranks: every rank stores 25 rows, no padding.
  for (size_t rank = 0; rank < 4; ++rank) {
    const RowShard shard = ComputeRowShard(100, 4, rank);
    EXPECT_EQ(shard.part_rows, 25u);
    EXPECT_EQ(shard.row_start, rank * 25u);
    EXPECT_EQ(shard.local_rows, 25u);
  }
}

TEST(V41EngramRowShardTest, UnevenSplitPadsTheLastRankTail) {
  // 10 rows over 4 ranks: part_rows = 3, so the last rank has 1 real row + 2 padding rows and
  // ranks 2 and 3 start at 6 and 9.
  const RowShard rank0 = ComputeRowShard(10, 4, 0);
  EXPECT_EQ(rank0.part_rows, 3u);
  EXPECT_EQ(rank0.row_start, 0u);
  EXPECT_EQ(rank0.local_rows, 3u);

  const RowShard rank2 = ComputeRowShard(10, 4, 2);
  EXPECT_EQ(rank2.part_rows, 3u);
  EXPECT_EQ(rank2.row_start, 6u);
  EXPECT_EQ(rank2.local_rows, 3u);

  const RowShard rank3 = ComputeRowShard(10, 4, 3);
  EXPECT_EQ(rank3.part_rows, 3u);
  EXPECT_EQ(rank3.row_start, 9u);
  EXPECT_EQ(rank3.local_rows, 1u);

  // Every source row is covered exactly once and the padding rows are never counted as real.
  size_t covered = 0;
  for (size_t rank = 0; rank < 4; ++rank) {
    covered += ComputeRowShard(10, 4, rank).local_rows;
  }
  EXPECT_EQ(covered, 10u);
}

TEST(V41EngramRowShardTest, TotalRowsSmallerThanPartRows) {
  // 2 rows over 8 ranks: part_rows = 1, so only ranks 0 and 1 hold data and the rest are pure
  // padding (row_start >= total_rows).
  EXPECT_EQ(ComputeRowShard(2, 8, 0).local_rows, 1u);
  EXPECT_EQ(ComputeRowShard(2, 8, 1).local_rows, 1u);
  for (size_t rank = 2; rank < 8; ++rank) {
    const RowShard shard = ComputeRowShard(2, 8, rank);
    EXPECT_EQ(shard.part_rows, 1u);
    EXPECT_EQ(shard.row_start, rank);
    EXPECT_EQ(shard.local_rows, 0u);
  }
}

TEST(V41EngramRowShardTest, RowStartBeyondTotalRowsIsFullyPadded) {
  const RowShard shard = ComputeRowShard(10, 4, 7);
  EXPECT_EQ(shard.part_rows, 3u);
  EXPECT_EQ(shard.row_start, 21u);
  EXPECT_EQ(shard.local_rows, 0u);
}

TEST(V41EngramRowShardTest, EdgeCases) {
  // A zero-row table still allocates `part_rows == 0` on every rank.
  const RowShard zero_rows = ComputeRowShard(0, 4, 2);
  EXPECT_EQ(zero_rows.part_rows, 0u);
  EXPECT_EQ(zero_rows.row_start, 0u);
  EXPECT_EQ(zero_rows.local_rows, 0u);

  // tp == 1 keeps the whole table on the single rank.
  const RowShard single = ComputeRowShard(100, 1, 0);
  EXPECT_EQ(single.part_rows, 100u);
  EXPECT_EQ(single.row_start, 0u);
  EXPECT_EQ(single.local_rows, 100u);

  // Defensive: a zero tp size must not divide by zero.
  const RowShard no_tp = ComputeRowShard(100, 0, 0);
  EXPECT_EQ(no_tp.part_rows, 0u);
  EXPECT_EQ(no_tp.row_start, 0u);
  EXPECT_EQ(no_tp.local_rows, 0u);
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
