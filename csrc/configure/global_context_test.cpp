/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "configure/global_context.h"

#include <gtest/gtest.h>

namespace ksana_llm {

// CP sizes default to 1 so the ~50 existing call sites keep compiling and behaving as before.
TEST(GlobalContextTest, CpSizesDefaultToOneWhenOmitted) {
  GlobalContext ctx(/*tensor_parallel_size=*/4, /*attn_data_parallel_size=*/1, /*max_multi_batch_size=*/1,
                    /*env=*/nullptr);
  EXPECT_EQ(ctx.GetTensorParallelSize(), 4u);
  EXPECT_EQ(ctx.GetAttentionDataParallelSize(), 1u);
  EXPECT_EQ(ctx.GetContextParallelSize(), 1u);
  EXPECT_EQ(ctx.GetDcpSize(), 1u);
}

// Callers that enable CP must pass both sizes explicitly; they are not derived from tp/dp.
TEST(GlobalContextTest, CpSizesComeFromConstructorArguments) {
  GlobalContext ctx(/*tensor_parallel_size=*/4, /*attn_data_parallel_size=*/1, /*max_multi_batch_size=*/1,
                    /*env=*/nullptr, /*attn_cp_size=*/2, /*dcp_size=*/2);
  EXPECT_EQ(ctx.GetContextParallelSize(), 2u);
  EXPECT_EQ(ctx.GetDcpSize(), 2u);
  // Enabling CP must not perturb the pre-existing tp/dp derived values.
  EXPECT_EQ(ctx.GetTensorParallelSize(), 4u);
  EXPECT_EQ(ctx.GetAttentionTensorParallelSize(), 4u);
}

// GetAttentionTensorParallelSize() is tp/dp, while the CP group topology needs tp/cp. Keep the two
// provably different: conflating them made every rank land in its own colour and produced
// degenerate size-1 CP groups.
TEST(GlobalContextTest, AttentionTpSizeIsTpOverDpNotTpOverCp) {
  GlobalContext ctx(/*tensor_parallel_size=*/4, /*attn_data_parallel_size=*/1, /*max_multi_batch_size=*/1,
                    /*env=*/nullptr, /*attn_cp_size=*/2, /*dcp_size=*/2);
  const size_t tp_over_dp = ctx.GetAttentionTensorParallelSize();
  const size_t tp_over_cp = ctx.GetAttentionTensorParallelSizeForCp();
  EXPECT_EQ(tp_over_dp, 4u);
  EXPECT_EQ(tp_over_cp, 2u);
  EXPECT_NE(tp_over_dp, tp_over_cp);
}

// With CP off the two attn_tp_size notions must coincide, so adopting the CP-specific getter in
// CP-unaware call sites cannot change their behaviour.
TEST(GlobalContextTest, AttentionTpSizeForCpEqualsTpWhenCpDisabled) {
  GlobalContext ctx(/*tensor_parallel_size=*/4, /*attn_data_parallel_size=*/1, /*max_multi_batch_size=*/1,
                    /*env=*/nullptr);
  EXPECT_EQ(ctx.GetAttentionTensorParallelSizeForCp(), 4u);
  EXPECT_EQ(ctx.GetAttentionTensorParallelSizeForCp(), ctx.GetAttentionTensorParallelSize());
}

// The getter is the single source of the CP topology width; a second (tp, cp) pair guards it
// against being re-derived as tp/dp.
TEST(GlobalContextTest, AttentionTpSizeForCpTracksCpNotDp) {
  GlobalContext ctx(/*tensor_parallel_size=*/8, /*attn_data_parallel_size=*/1, /*max_multi_batch_size=*/1,
                    /*env=*/nullptr, /*attn_cp_size=*/4, /*dcp_size=*/1);
  EXPECT_EQ(ctx.GetAttentionTensorParallelSizeForCp(), 2u);
}

}  // namespace ksana_llm
