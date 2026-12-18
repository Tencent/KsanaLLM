/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/

#include "kernels/hygon/aiter_moe_tuned_config.h"
#include <gtest/gtest.h>
#include <utility>

#include "kernels/hygon/w8a8_kernel_wrapper.h"
#include "kernels/hygon/w8a8_moe_workspace.h"

namespace ksana_llm {

TEST(AiterMoeTunedConfigTest, LoadsEmbeddedGfx936Fp16ShuffleTable) {
  std::string config_path;
  EXPECT_TRUE(LoadTunedConfig(&config_path));
  EXPECT_EQ(config_path, "<embedded:gfx936>");
}

TEST(AiterMoeTunedConfigTest, FixtureTestsExactNearestTieClampingAndShapeIsolation) {
  const std::string csv =
      "token,inter_dim,model_dim,expert,topk,stage1_solution,stage2_solution\n"
      "12,1024,512,8,2,10013,20000\n"
      "4,1024,512,8,2,10008,20000\n"
      "4,1536,768,8,2,11000,21001\n";
  for (const auto& counts : {std::pair<size_t, size_t>{1, 4}, {4, 4}, {8, 4}, {9, 12}, {100, 12}}) {
    AiterAsmMoeTuningConfig config{};
    ASSERT_TRUE(aiter_moe_detail::SelectTuningTable(csv, counts.first, 512, 1024, 8, 2, config));
    EXPECT_EQ(config.token_num, counts.second);
    EXPECT_EQ(config.stage1_solution, counts.second == 4 ? 10008 : 10013);
    EXPECT_GT(config.block_size, 0);
  }
  AiterAsmMoeTuningConfig config{};
  ASSERT_TRUE(aiter_moe_detail::SelectTuningTable(csv, 4, 768, 1536, 8, 2, config));
  EXPECT_EQ(config.stage1_solution, 11000);
  EXPECT_FALSE(aiter_moe_detail::SelectTuningTable(csv, 0, 512, 1024, 8, 2, config));
  EXPECT_FALSE(aiter_moe_detail::SelectTuningTable(csv, 4, 512, 2048, 8, 2, config));
  EXPECT_EQ(config.stage1_solution, 11000);  // failed lookup preserves caller value
}

TEST(AiterMoeTunedConfigTest, EmbeddedTableContainsBothGpt2MoeShapes) {
  for (size_t hidden : {512, 768}) {
    AiterAsmMoeTuningConfig config{};
    ASSERT_TRUE(GetTunedAiterMoeConfig(48, hidden, hidden * 2, 8, 2, config));
    EXPECT_EQ(config.token_num, 48u);
    EXPECT_GT(config.stage1_solution, 0);
    EXPECT_GT(config.stage2_solution, 0);
    EXPECT_GT(config.block_size, 0);
  }
}

TEST(AiterMoeTunedConfigTest, UsesFallbackForUnknownShape) {
  AiterAsmMoeTuningConfig config{/*token_num=*/7, /*stage1_solution=*/1,
                                 /*stage2_solution=*/2, /*block_size=*/3};
  EXPECT_FALSE(GetTunedAiterMoeConfig(/*token_num=*/32, /*hidden_size=*/1024,
                                      /*inter_size=*/4096, /*expert_num=*/8, /*topk=*/2, config));
  // A failed tuned lookup must not mutate the caller's value.
  EXPECT_EQ(config.token_num, 7u);
  EXPECT_EQ(config.stage1_solution, 1);

  const AiterAsmMoeTuningConfig fallback = GetAiterMoeConfig(
      /*token_num=*/32, /*hidden_size=*/1024, /*inter_size=*/4096, /*expert_num=*/8, /*topk=*/2);
  EXPECT_EQ(fallback.token_num, 0u);
  EXPECT_EQ(fallback.stage1_solution, 11000);
  EXPECT_EQ(fallback.stage2_solution, 21001);
  EXPECT_EQ(fallback.block_size, 32);
}

TEST(AiterMoeTunedConfigTest, RejectsMalformedTuningTables) {
  const std::string header = "token,inter_dim,model_dim,expert,topk,stage1_solution,stage2_solution\n";
  for (const std::string& row :
       {"1x,1536,768,8,2,10008,20000", "-1,1536,768,8,2,10008,20000", "+1,1536,768,8,2,10008,20000",
        "1,1536,768,8,2,10008,20000,", "184467440737095516160,1536,768,8,2,10008,20000", "1,1536,768,8,9,10008,20000",
        "1,1536,768,8,2,10008,-1", "1,1536,768,8,2,10008,2147483648"}) {
    std::string error;
    EXPECT_FALSE(aiter_moe_detail::ValidateTuningTable(header + row + "\n", &error)) << row;
    EXPECT_FALSE(error.empty()) << row;
  }
  EXPECT_FALSE(aiter_moe_detail::ValidateTuningTable("wrong-header\n1,1536,768,8,2,10008,20000\n"));
  EXPECT_FALSE(aiter_moe_detail::ValidateTuningTable(header));
  EXPECT_FALSE(
      aiter_moe_detail::ValidateTuningTable(header + "1,1536,768,8,2,10008,20000\n1,1536,768,8,2,10008,20000\n"));
}

TEST(AiterMoeTunedConfigTest, AcceptsFixtureAndWindowsLineEndings) {
  EXPECT_TRUE(
      aiter_moe_detail::ValidateTuningTable("token,inter_dim,model_dim,expert,topk,stage1_solution,stage2_solution\r\n"
                                            "2,1024,512,8,2,11000,21001\r\n"
                                            "1,1536,768,8,2,10008,20000\r\n"));
}

TEST(W8A8MoeWorkspaceTest, CapacityCoversTuningBucketTransitions) {
  for (size_t max_tokens : {4353u, 8192u}) {
    for (size_t intermediate : {64u, 128u, 256u, 512u}) {
      for (bool fused : {false, true}) {
        const size_t capacity = GetQwenW8A8MoeWorkspaceSize(max_tokens, intermediate, fused);
        for (size_t tokens : {1u, 31u, 32u, 33u, 4096u, 4352u, 4353u, 6144u, 8192u}) {
          if (tokens > max_tokens) continue;
          SCOPED_TRACE(::testing::Message() << max_tokens << ',' << tokens << ',' << intermediate << ',' << fused);
          AiterAsmMoeTuningConfig config{};
          ASSERT_TRUE(GetTunedAiterW8A8MoeConfig(tokens, 2048, intermediate, fused ? 257 : 256, fused ? 9 : 8, config));
          EXPECT_LE(W8A8MoeWorkspaceLayout(tokens, intermediate, config.block_size, fused).total_bytes, capacity);
          for (size_t block : {16u, 32u, 64u, 128u, 256u}) {
            EXPECT_LE(W8A8MoeWorkspaceLayout(tokens, intermediate, block, fused).total_bytes, capacity);
          }
        }
      }
    }
  }
}

}  // namespace ksana_llm
