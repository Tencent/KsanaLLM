/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Host-side checks of the W4A8_KLX expert name rules. These need no device: they pin which checkpoint tensors are
// routed INT4 experts (scale factor 7), which are true INT8 (factor 127), and that a per-row scale is never classified
// as the weight. The rules are the ones the V4 loader applies, via models/weight_method/w4a8_klx_expert_names.h.

#include "test.h"

#include "models/weight_method/w4a8_klx_expert_names.h"

namespace ksana_llm {

TEST(W4A8KlxExpertNames, RoutedExpertsGetFactorSeven) {
  // Per-expert names, as they appear after the V4 weight-map rename.
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.0.mlp.experts.0.gate_proj.weight"), 7.0f);
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"), 7.0f);
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.0.mlp.experts.255.down_proj.weight_scale_inv"), 7.0f);
  // MTP draft layer: its routed experts are rewritten to layers.40 before stacking, and must still get 7.
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.40.mlp.experts.0.gate_proj.weight"), 7.0f);
  // Stacked names, as they are after loading.
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.40.mlp.experts.up_gate_proj.weight_scale_inv"), 7.0f);
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.40.mlp.experts.down_proj.weight"), 7.0f);
}

TEST(W4A8KlxExpertNames, SharedAndDenseTensorsGetFactor127) {
  // Shared experts are true INT8 even though their names contain "experts".
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.1.mlp.shared_expert.gate_proj.weight_scale_inv"), 127.0f);
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.1.mlp.shared_expert.down_proj.weight"), 127.0f);
  // Attention: the fused wqkv_a projection and the output projection.
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.0.self_attn.wqkv_a.weight_scale_inv"), 127.0f);
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.0.self_attn.wo_b.weight_scale_inv"), 127.0f);
}

TEST(W4A8KlxExpertNames, ScaleIsNeverClassifiedAsWeight) {
  // The stored gate scale: it must land in the scale slot, not in up_gate_proj.weight.
  const W4A8KlxExpertSlot gate_scale =
      ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv");
  EXPECT_TRUE(gate_scale.is_scale);
  EXPECT_FALSE(gate_scale.is_weight);
  EXPECT_TRUE(gate_scale.is_up_gate);
  EXPECT_TRUE(gate_scale.is_gate);
  EXPECT_FALSE(gate_scale.is_down);

  // The gate weight: the packed weight, first half of up_gate_proj.
  const W4A8KlxExpertSlot gate_weight = ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.gate_proj.weight");
  EXPECT_TRUE(gate_weight.is_weight);
  EXPECT_FALSE(gate_weight.is_scale);
  EXPECT_TRUE(gate_weight.is_gate);

  // The up weight: second half of up_gate_proj, and not a gate.
  const W4A8KlxExpertSlot up_weight = ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.up_proj.weight");
  EXPECT_TRUE(up_weight.is_weight);
  EXPECT_TRUE(up_weight.is_up_gate);
  EXPECT_FALSE(up_weight.is_gate);

  // Down: its weight and its scale both go to down_proj, never to up_gate_proj.
  const W4A8KlxExpertSlot down_scale =
      ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.down_proj.weight_scale_inv");
  EXPECT_TRUE(down_scale.is_scale);
  EXPECT_TRUE(down_scale.is_down);
  EXPECT_FALSE(down_scale.is_up_gate);
}

TEST(W4A8KlxExpertNames, ScaleWithoutInvSuffixIsStillAScale) {
  // A checkpoint may name a per-row scale `weight_scale` instead of `weight_scale_inv`. Its name contains
  // ".weight", so classifying it as a weight would memcpy dequant scales into the INT4 weight slot -- silently,
  // since both are INT8/uint8 buffers of the same dtype. The scale marker therefore stops at ".weight_scale".
  const W4A8KlxExpertSlot bare_gate =
      ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.gate_proj.weight_scale");
  EXPECT_TRUE(bare_gate.is_scale);
  EXPECT_FALSE(bare_gate.is_weight);
  EXPECT_TRUE(bare_gate.is_up_gate);

  const W4A8KlxExpertSlot bare_down =
      ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.down_proj.weight_scale");
  EXPECT_TRUE(bare_down.is_scale);
  EXPECT_FALSE(bare_down.is_weight);
  EXPECT_TRUE(bare_down.is_down);

  // The suffix taken by the loader follows the classification: weight vs weight_scale_inv.
  EXPECT_FLOAT_EQ(W4A8KlxScaleFactor("model.layers.0.mlp.experts.0.gate_proj.weight_scale"), 7.0f);

  // The plain weight must keep classifying as a weight -- the hardening must not swallow it.
  const W4A8KlxExpertSlot weight = ClassifyW4A8KlxExpertTensor("model.layers.0.mlp.experts.0.gate_proj.weight");
  EXPECT_TRUE(weight.is_weight);
  EXPECT_FALSE(weight.is_scale);
}

TEST(W4A8KlxExpertNames, NonRoutedNamesAreNotClassified) {
  // Shared experts and attention carry no routed classification, so the loader's expert path never takes them.
  const W4A8KlxExpertSlot shared =
      ClassifyW4A8KlxExpertTensor("model.layers.1.mlp.shared_expert.gate_proj.weight_scale_inv");
  EXPECT_FALSE(shared.is_weight);
  EXPECT_FALSE(shared.is_scale);
  EXPECT_FALSE(shared.is_up_gate);
  EXPECT_FALSE(shared.is_down);
  const W4A8KlxExpertSlot attn = ClassifyW4A8KlxExpertTensor("model.layers.0.self_attn.wkv.weight");
  EXPECT_FALSE(attn.is_weight);
  EXPECT_FALSE(attn.is_scale);
}

}  // namespace ksana_llm
