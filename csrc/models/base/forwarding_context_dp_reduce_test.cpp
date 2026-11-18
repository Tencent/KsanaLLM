/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Unit tests for the attention-DP (ADP) reduce buffer geometry:
//   - AttentionDpGroupCount()          (pure function)
//   - ComputeDpReduceBufferElements()  (pure function)
//
// Why these exist: the predicate that decides whether `dp_reduce_buffer` is allocated and
// the predicate that decides whether it is used used to live in two different files with two
// different expressions (`parallel_basic_config.attn_data_parallel_size > 1` vs
// `ModelInput::attn_dp_group_size_ > 1`). They agree for plain ADP but diverge under add-card
// CP, where attn_data_parallel_size is pinned to 1 while the routing group count is cp_size.
// The divergence dereferenced a null TensorBuffer, so both sites now go through these helpers
// and these tests pin the contract.

#include <gtest/gtest.h>

#include <algorithm>

#include "models/base/forwarding_context.h"

namespace ksana_llm {
namespace {

// Typical node: 8 GPUs, H20/H800-class.
constexpr size_t kTp8 = 8;
constexpr size_t kHidden = 5120;
constexpr size_t kMaxStepTokens = 12288;

}  // namespace

// -----------------------------------------------------------------------------
// AttentionDpGroupCount：tp / attn_tp，下限 1
// -----------------------------------------------------------------------------

TEST(AttentionDpReduceBufferTest, GroupCount_AdpDisabled_IsOne) {
  // 纯 TP8：attn_tp == tp，没有数据并行。
  EXPECT_EQ(AttentionDpGroupCount(kTp8, kTp8), 1u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_Adp2_IsTwo) {
  // attn_data_para_size = 2 → attn_tp = 4 → 2 个路由组。
  EXPECT_EQ(AttentionDpGroupCount(kTp8, 4), 2u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_Adp4_IsFour) {
  EXPECT_EQ(AttentionDpGroupCount(8, 2), 4u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_Adp8_FullDataParallel) {
  EXPECT_EQ(AttentionDpGroupCount(8, 1), 8u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_Tp1_IsOne) {
  // 单卡退化：绝不能 floor-divide 成 0（历史 bug：tp < attn_tp 时清空 offsets）。
  EXPECT_EQ(AttentionDpGroupCount(1, 1), 1u);
  EXPECT_EQ(AttentionDpGroupCount(1, 8), 1u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_ZeroAttnTp_DoesNotDivideByZero) {
  EXPECT_EQ(AttentionDpGroupCount(kTp8, 0), 1u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_NonDivisibleTpAndAttnTp_FloorsWithMinOne) {
  // 不整除时安全整除并下限为 1（运行期会打告警）。
  EXPECT_EQ(AttentionDpGroupCount(8, 3), 2u);
  EXPECT_EQ(AttentionDpGroupCount(8, 6), 1u);
  EXPECT_EQ(AttentionDpGroupCount(4, 3), 1u);
}

TEST(AttentionDpReduceBufferTest, GroupCount_AddCardCp_MatchesRoutingGroups) {
  // add-card CP2, tp=8：attn_tp 仍是 tp（KV block allocator 保持节点级单组），
  // 但请求路由组数实际是 cp=2，因为 route_group_width = tp/cp = 4。
  // 用 attn_data_parallel_size(=1) 反推会得到 1，与这里不一致 —— 正是崩溃的根因。
  const size_t cp = 2;
  const size_t route_group_width = kTp8 / cp;
  EXPECT_EQ(AttentionDpGroupCount(kTp8, route_group_width), cp);
  EXPECT_EQ(AttentionDpGroupCount(kTp8, kTp8), 1u) << "attn_data_para_size=1 口径下会算成 1";
}

// -----------------------------------------------------------------------------
// ComputeDpReduceBufferElements：ADP 未开启必须返回 0（不分配）
// -----------------------------------------------------------------------------

TEST(AttentionDpReduceBufferTest, BufferSize_ZeroWhenAdpDisabled) {
  EXPECT_EQ(ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, kTp8, kTp8), 0u);
  EXPECT_EQ(ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, 1, 1), 0u);
}

TEST(AttentionDpReduceBufferTest, BufferSize_Adp2_CoversFullBatchPlusTpSlack) {
  const size_t expected = (kMaxStepTokens + kTp8) * kHidden;
  EXPECT_EQ(ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, kTp8, 4), expected);
}

TEST(AttentionDpReduceBufferTest, BufferSize_AlwaysExceedsAttentionRowBytes) {
  // Dsv41Mqa 会往这块 buffer 里写 [total_tokens, hidden_units]（全 packed batch，
  // 两个 DP 组加起来），所以容量必须 >= max_token_num * hidden_units。
  for (size_t attn_tp : {size_t{1}, size_t{2}, size_t{4}}) {
    const size_t elems = ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, kTp8, attn_tp);
    ASSERT_GT(elems, 0u) << "attn_tp=" << attn_tp;
    EXPECT_GE(elems, kMaxStepTokens * kHidden) << "attn_tp=" << attn_tp;
  }
}

TEST(AttentionDpReduceBufferTest, BufferSize_CoversTokenParallelGatherRounding) {
  // TokenParallelAllGather 需要 ceil(N/tp)*tp 行；最坏 N = max_token_num 时是
  // (max_token_num + tp - 1) 行，`+ tp` 的余量必须覆盖它。
  const size_t groups = AttentionDpGroupCount(kTp8, 4);
  ASSERT_GT(groups, 1u);
  const size_t elems = ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, kTp8, 4);
  const size_t gather_rows = ((kMaxStepTokens + kTp8 - 1) / kTp8) * kTp8;
  EXPECT_GE(elems, gather_rows * kHidden);
}

TEST(AttentionDpReduceBufferTest, BufferSize_IsSmallerThanSharedBufferUnitSized) {
  // 回归保护：dp_reduce_buffer 曾经直接复用 shared_buffer_size，
  // 而 shared_buffer_unit_size 被 hidden_units * hc_mult（mHC 多分支宽度）撑大。
  // ComputeDpReduceBufferElements 不含 hc_mult：只要 hc_mult >= 2，必须严格小于它。
  const size_t dp_reduce = ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, kTp8, 4);
  for (size_t hc_mult : {size_t{2}, size_t{4}, size_t{8}}) {
    const size_t shared_buffer_like = (kMaxStepTokens + kTp8) * (kHidden * hc_mult);
    EXPECT_LT(dp_reduce, shared_buffer_like) << "hc_mult=" << hc_mult;
    EXPECT_NE(dp_reduce, shared_buffer_like) << "hc_mult=" << hc_mult;
  }
}

// -----------------------------------------------------------------------------
// 两个函数的一致性契约：分配判据 ⇔ 非零尺寸
// -----------------------------------------------------------------------------

TEST(AttentionDpReduceBufferTest, AllocationPredicateMatchesGroupCount) {
  for (size_t tp : {size_t{1}, size_t{2}, size_t{4}, size_t{8}, size_t{16}}) {
    for (size_t attn_tp : {size_t{1}, size_t{2}, size_t{3}, size_t{4}, size_t{6}, size_t{8}, size_t{12}, size_t{16}}) {
      const bool adp_active = AttentionDpGroupCount(tp, attn_tp) > 1;
      const bool buffer_allocated = ComputeDpReduceBufferElements(kMaxStepTokens, kHidden, tp, attn_tp) > 0;
      EXPECT_EQ(adp_active, buffer_allocated) << "tp=" << tp << " attn_tp=" << attn_tp;
    }
  }
}

TEST(AttentionDpReduceBufferTest, GroupCountMatchesModelInputFormula) {
  // ModelInput::attn_dp_group_size_ = max(1, tp / attn_tensor_parallel_size)，
  // 其中 attn_tensor_parallel_size = tp / attn_data_parallel_size（非 add-card）。
  // 对 dp ∈ {1,2,4,8} 且 tp % dp == 0 的组合，两者必须给出同一个组数。
  for (size_t tp : {size_t{2}, size_t{4}, size_t{8}}) {
    for (size_t dp : {size_t{1}, size_t{2}, size_t{4}, size_t{8}}) {
      if (tp % dp != 0) continue;
      const size_t attn_tp = tp / dp;
      const size_t model_input_route_dp_size = std::max<size_t>(1, tp / attn_tp);
      EXPECT_EQ(AttentionDpGroupCount(tp, attn_tp), model_input_route_dp_size)
          << "tp=" << tp << " dp=" << dp;
    }
  }
}

}  // namespace ksana_llm
