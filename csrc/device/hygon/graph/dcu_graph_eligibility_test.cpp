/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "device/hygon/graph/dcu_graph_eligibility.h"

#include "gtest/gtest.h"
#include "models/gpt_moe/gpt_moe_config.h"

namespace ksana_llm {
namespace {
RuntimeConfig DenseRuntime() {
  RuntimeConfig config{};
  config.enable_cuda_graph = true;
  config.graph_execution.prefill_mode = GraphExecutionMode::PIECEWISE;
  config.attn_backend_config.prefill_attention_mode = PrefillAttentionMode::DENSE_VARLEN;
  return config;
}

TEST(DcuGraphEligibilityTest, CacheFreeStartupUsesTheSameGptContractAsTheModel) {
  GptMoeConfig model;
  model.model_arch = ModelArchitecture::ARCH_GPT_MOE;
  model.moe = &model.moe_config;
  auto runtime = DenseRuntime();
  ASSERT_TRUE(UsesCacheFreePrefillAttention(runtime));
  ASSERT_TRUE(ResolveDcuGraphEligibility(model, runtime, true).enabled);
  for (int feature = 0; feature < 12; ++feature) {
    auto changed = runtime;
    if (feature == 0) changed.enable_prefix_caching = true;
    if (feature == 1) changed.enable_flexible_caching = true;
    if (feature == 2) changed.separate_prefill_decode = true;
    if (feature == 3) changed.attn_backend_config.use_flashinfer_for_decode = true;
    if (feature == 4) changed.attn_backend_config.prefill_attention_mode = PrefillAttentionMode::PREFIX_VARLEN;
    if (feature == 5) changed.parallel_basic_config.tensor_parallel_size = 2;
    if (feature == 6) changed.parallel_basic_config.attn_data_parallel_size = 2;
    if (feature == 7) changed.parallel_basic_config.attn_cp_size = 2;
    if (feature == 8) changed.parallel_basic_config.dcp_size = 2;
    if (feature == 9) changed.mtp_step_num = 1;
    if (feature == 10) changed.enable_speculative_decoding = true;
    if (feature == 11) changed.linear_attn_snapshot_enabled = true;
    const auto result = ResolveDcuGraphEligibility(model, changed, true);
    EXPECT_TRUE(result.requested) << feature;
    EXPECT_FALSE(result.enabled) << feature;
    EXPECT_FALSE(result.reason.empty()) << feature;
  }
  EXPECT_FALSE(ResolveDcuGraphEligibility(model, runtime, false).enabled);
}

TEST(DcuGraphEligibilityTest, ExistingQwenAndOtherModelsStayOnTheirEagerPath) {
  BaseModelConfig model;
  model.model_arch = ModelArchitecture::ARCH_QWEN;
  for (const char* type : {"qwen", "qwen2", "qwen3"}) {
    model.type = type;
    EXPECT_FALSE(ResolveDcuGraphEligibility(model, DenseRuntime(), true).enabled);
    EXPECT_EQ(model.type, type);
  }
}

TEST(DcuGraphEligibilityTest, TheExistingMasterSwitchAndPrefillModeOwnActivation) {
  GptMoeConfig model;
  model.model_arch = ModelArchitecture::ARCH_GPT_MOE;
  model.moe = &model.moe_config;
  auto runtime = DenseRuntime();
  runtime.enable_cuda_graph = false;
  EXPECT_FALSE(ResolveDcuGraphEligibility(model, runtime, true).requested);
  runtime.enable_cuda_graph = true;
  runtime.graph_execution.prefill_mode = GraphExecutionMode::DISABLED;
  EXPECT_FALSE(ResolveDcuGraphEligibility(model, runtime, true).requested);
}

TEST(DcuGraphEligibilityTest, GraphBatchSharingIsRejectedAtConcreteInitialization) {
  auto runtime = DenseRuntime();
  runtime.enable_batch_shared = true;
  EXPECT_EQ(ValidateDcuGraphConfig(runtime).GetCode(), RET_INVALID_ARGUMENT);
  runtime.enable_cuda_graph = false;
  EXPECT_TRUE(ValidateDcuGraphConfig(runtime).OK());
}
}  // namespace
}  // namespace ksana_llm
