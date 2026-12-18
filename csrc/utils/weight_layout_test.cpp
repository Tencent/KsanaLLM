// Copyright 2026 Tencent Inc.  All rights reserved.

#include <cstdlib>
#include <initializer_list>
#include <string>
#include <unordered_set>

#include "utils/weight_layout.h"

#include "test.h"

namespace ksana_llm {

namespace {

std::unordered_set<std::string> Ops(std::initializer_list<const char*> values) {
  std::unordered_set<std::string> ops;
  for (const char* value : values) {
    ops.insert(value);
  }
  return ops;
}

}  // namespace

TEST(WeightLayoutTest, ParseDisabledValues) {
  for (const char* spec : {"", "0", "off", "none"}) {
    EXPECT_TRUE(ParseUntransposedOps(spec).empty()) << "spec=" << spec;
  }
}

TEST(WeightLayoutTest, ParseAllValues) {
  const auto all = Ops({"qkv", "o", "gate_up", "down", "lm_head"});
  for (const char* spec : {"1", "all"}) {
    EXPECT_EQ(ParseUntransposedOps(spec), all) << "spec=" << spec;
  }
}

TEST(WeightLayoutTest, ParseCommaSeparatedSubset) {
  EXPECT_EQ(ParseUntransposedOps("o"), Ops({"o"}));
  EXPECT_EQ(ParseUntransposedOps("down,lm_head"), Ops({"down", "lm_head"}));
  EXPECT_EQ(ParseUntransposedOps("qkv,o,gate_up,down,lm_head"),
            Ops({"qkv", "o", "gate_up", "down", "lm_head"}));
}

TEST(WeightLayoutTest, ParseSkipsEmptyTokens) {
  EXPECT_TRUE(ParseUntransposedOps(",,").empty());
  EXPECT_EQ(ParseUntransposedOps("down,,lm_head,"), Ops({"down", "lm_head"}));
}

TEST(WeightLayoutTest, ParseIsCaseSensitiveAndKeepsUnknownTokens) {
  // The documented names are lower case; anything else is kept verbatim and never matches a real op.
  EXPECT_EQ(ParseUntransposedOps("DOWN"), Ops({"DOWN"}));
  EXPECT_EQ(ParseUntransposedOps("down,DOWN"), Ops({"down", "DOWN"}));
  EXPECT_EQ(ParseUntransposedOps("not_an_op"), Ops({"not_an_op"}));
}

TEST(WeightLayoutTest, LayoutSupportMatchesBuildConfiguration) {
#ifdef ENABLE_CUDA
  EXPECT_TRUE(IsUntransposedLayoutSupported());
#else
  EXPECT_FALSE(IsUntransposedLayoutSupported());
#endif
}

TEST(WeightLayoutTest, UntransposedOpsMatchesEnvironment) {
  const char* raw = std::getenv("KLLM_FC_TRANS_B");
  if (!IsUntransposedLayoutSupported() || raw == nullptr) {
    EXPECT_TRUE(UntransposedOps().empty());
  } else {
    EXPECT_EQ(UntransposedOps(), ParseUntransposedOps(raw));
  }
}

TEST(WeightLayoutTest, IsUntransposedOpEnabledMatchesEnabledSet) {
  for (const auto& op : UntransposedOps()) {
    EXPECT_TRUE(IsUntransposedOpEnabled(op)) << "op=" << op;
  }
  EXPECT_FALSE(IsUntransposedOpEnabled("__weight_layout_test_unknown_op__"));
  if (UntransposedOps().empty()) {
    EXPECT_FALSE(IsUntransposedOpEnabled("qkv"));
  }
}

TEST(WeightLayoutTest, WeightRegistryTracksMarkedWeights) {
  const std::string down_weight = "__weight_layout_test__.down_proj.weight";
  const std::string o_weight = "__weight_layout_test__.o_proj.weight";

  EXPECT_FALSE(IsUntransposedWeight(down_weight));
  EXPECT_FALSE(IsUntransposedWeight(o_weight));

  MarkUntransposedWeight(down_weight);
  EXPECT_TRUE(IsUntransposedWeight(down_weight));
  EXPECT_FALSE(IsUntransposedWeight(o_weight));

  MarkUntransposedWeight(o_weight);
  EXPECT_TRUE(IsUntransposedWeight(o_weight));

  // Re-marking a weight is harmless and stays registered.
  MarkUntransposedWeight(down_weight);
  EXPECT_TRUE(IsUntransposedWeight(down_weight));

  EXPECT_FALSE(IsUntransposedWeight(""));
}

}  // namespace ksana_llm
