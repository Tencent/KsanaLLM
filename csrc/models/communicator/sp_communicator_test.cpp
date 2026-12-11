/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "models/communicator/sp_communicator.h"

#include <memory>

#include "test.h"
#include "utils/singleton.h"

namespace ksana_llm {

class SpCommunicatorTest : public testing::Test {
 protected:
  void SetUp() override {
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.parallel_basic_config.tensor_parallel_size = 4;
    mhc_config_.hc_use_shift = true;

    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(4, 1, 1, Singleton<Environment>::GetInstance());
    context_->device = std::make_shared<DeviceContext>(/*node_device_num=*/1);
    // Layout tests only need BKCL metadata; use a TP rank different from the device id.
    auto& bkcl = context_->device->ext->GetBKCLParam();
    bkcl.rank = 3;
    bkcl.world_size = 4;
    communicator_ = std::make_unique<SpCommunicator>(runtime_config_, mhc_config_, context_, /*min_tokens=*/4);
  }

  RuntimeConfig runtime_config_;
  MhcConfig mhc_config_;
  std::shared_ptr<Context> context_;
  std::unique_ptr<SpCommunicator> communicator_;
};

TEST_F(SpCommunicatorTest, DisabledWhenCommunicatorDoesNotCoverTpGroup) {
  context_->device->ext->GetBKCLParam().world_size = 2;
  SpCommunicator communicator(runtime_config_, mhc_config_, context_, 4);

  EXPECT_TRUE(communicator.Reserve(12, 8, 4).OK());
  EXPECT_FALSE(communicator.Active(12));
  EXPECT_FALSE(communicator.IsActive());
}

TEST_F(SpCommunicatorTest, ReserveRequiresTokensDivisibleByTp) {
  EXPECT_EQ(communicator_->Reserve(10, 8, 4).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_FALSE(communicator_->Active(4));
  ASSERT_TRUE(communicator_->Reserve(12, 8, 4).OK());
  EXPECT_TRUE(communicator_->Active(12));
}

TEST_F(SpCommunicatorTest, ActiveRequiresEligibleForward) {
  EXPECT_FALSE(communicator_->Active(4));
  ASSERT_TRUE(communicator_->Reserve(12, 8, 4).OK());

  EXPECT_FALSE(communicator_->Active(3));
  EXPECT_FALSE(communicator_->Active(13));
  EXPECT_FALSE(communicator_->Active(4, /*graph_capturing=*/true));
  EXPECT_FALSE(communicator_->IsActive());
  EXPECT_EQ(communicator_->Rows(), 0u);

  ASSERT_TRUE(communicator_->Active(4));
  EXPECT_FALSE(communicator_->Active(12));
  EXPECT_EQ(communicator_->Rows(), 4u);
}

TEST_F(SpCommunicatorTest, UnevenRowsUsePaddedBufferViews) {
  ASSERT_TRUE(communicator_->Reserve(12, 8, 4).OK());
  ASSERT_TRUE(communicator_->Active(10));

  EXPECT_EQ(communicator_->Rows(), 10u);
  EXPECT_EQ(communicator_->ShardRows(), 3u);
  EXPECT_EQ(communicator_->RowOffset(), 9u);
  EXPECT_EQ(communicator_->ValidRows(), 1u);
  EXPECT_EQ(communicator_->InputBuffer().shape, (std::vector<size_t>{3, 8}));
  EXPECT_EQ(communicator_->OutputBuffer().shape, (std::vector<size_t>{3, 4}));
  EXPECT_EQ(communicator_->InputBuffer(4).shape, (std::vector<size_t>{3, 4}));
  EXPECT_EQ(communicator_->OutputBuffer(2).shape, (std::vector<size_t>{3, 2}));
  EXPECT_EQ(communicator_->InputBuffer(4).GetPtr<void>(), communicator_->InputBuffer().GetPtr<void>());
  EXPECT_EQ(communicator_->OutputBuffer(2).GetPtr<void>(), communicator_->OutputBuffer().GetPtr<void>());
}

TEST_F(SpCommunicatorTest, EmptyTailRankStillHasPaddedRows) {
  ASSERT_TRUE(communicator_->Reserve(12, 8, 4).OK());
  ASSERT_TRUE(communicator_->Active(9));

  EXPECT_EQ(communicator_->ShardRows(), 3u);
  EXPECT_EQ(communicator_->RowOffset(), 9u);
  EXPECT_EQ(communicator_->ValidRows(), 0u);
  EXPECT_EQ(communicator_->InputBuffer().shape, (std::vector<size_t>{3, 8}));
  EXPECT_EQ(communicator_->OutputBuffer().shape, (std::vector<size_t>{3, 4}));
}

TEST_F(SpCommunicatorTest, StepScopeClearsLayoutAndAllowsNextForward) {
  ASSERT_TRUE(communicator_->Reserve(12, 8, 4).OK());
  {
    SpCommunicator::StepScope scope(communicator_.get());
    ASSERT_TRUE(communicator_->Active(10));
    EXPECT_TRUE(communicator_->IsActive());
  }

  EXPECT_FALSE(communicator_->IsActive());
  EXPECT_EQ(communicator_->Rows(), 0u);
  EXPECT_EQ(communicator_->ShardRows(), 0u);
  EXPECT_EQ(communicator_->ValidRows(), 0u);
  EXPECT_EQ(communicator_->RowOffset(), 0u);
  ASSERT_TRUE(communicator_->Active(12));
  EXPECT_EQ(communicator_->ValidRows(), 3u);
}

TEST_F(SpCommunicatorTest, PcpRequiresExplicitModelBridgeAndFullCpGroup) {
  runtime_config_.parallel_basic_config.attn_cp_size = 4;
  SpCommunicator legacy(runtime_config_, mhc_config_, context_, 4);
  ASSERT_TRUE(legacy.Reserve(12, 8, 4).OK());
  EXPECT_FALSE(legacy.Active(12));

  SpCommunicator pcp(runtime_config_, mhc_config_, context_, 4, true, true);
  ASSERT_TRUE(pcp.Reserve(12, 8, 4).OK());
  ASSERT_TRUE(pcp.Active(10));
  EXPECT_EQ(pcp.ValidRows(), 1u);
  pcp.End();
  ASSERT_TRUE(pcp.Active(9));
  EXPECT_EQ(pcp.ValidRows(), 0u);

  runtime_config_.parallel_basic_config.attn_cp_size = 2;
  SpCommunicator partial_cp(runtime_config_, mhc_config_, context_, 4, true, true);
  ASSERT_TRUE(partial_cp.Reserve(12, 8, 4).OK());
  EXPECT_FALSE(partial_cp.Active(12));
}

TEST_F(SpCommunicatorTest, PcpOptInRetainsTopologyDtypeAndMhcGuards) {
  runtime_config_.parallel_basic_config.attn_cp_size = 4;
  auto disabled = [&] {
    SpCommunicator pcp(runtime_config_, mhc_config_, context_, 4, true, true);
    ASSERT_TRUE(pcp.Reserve(12, 8, 4).OK());
    EXPECT_FALSE(pcp.Active(12));
  };
  runtime_config_.parallel_basic_config.attn_data_parallel_size = 2;
  disabled();
  runtime_config_.parallel_basic_config.attn_data_parallel_size = 1;
  runtime_config_.enable_full_shared_expert = true;
  disabled();
  runtime_config_.enable_full_shared_expert = false;
  runtime_config_.inter_data_type = TYPE_FP16;
  disabled();
  runtime_config_.inter_data_type = TYPE_BF16;
  mhc_config_.hc_use_shift = false;
  disabled();
  mhc_config_.hc_use_shift = true;
  context_->device->ext->GetBKCLParam().world_size = 2;
  disabled();
}

TEST_F(SpCommunicatorTest, PcpRoutedDecodeCannotUseReplicatedTokenDomain) {
  runtime_config_.parallel_basic_config.attn_cp_size = 4;
  runtime_config_.parallel_basic_config.decode_grouping = 1;
  SpCommunicator routed(runtime_config_, mhc_config_, context_, 4, true, true);
  ASSERT_TRUE(routed.Reserve(12, 8, 4).OK());
  EXPECT_FALSE(routed.Active(12));

  runtime_config_.parallel_basic_config.decode_grouping = 0;
  SpCommunicator replicated(runtime_config_, mhc_config_, context_, 4, true, true);
  ASSERT_TRUE(replicated.Reserve(12, 8, 4).OK());
  EXPECT_TRUE(replicated.Active(12));
}

TEST_F(SpCommunicatorTest, StandardMhcEnabledWhenShiftNotRequired) {
  MhcConfig std_mhc = mhc_config_;
  std_mhc.hc_use_shift = false;

  SpCommunicator shift_only(runtime_config_, std_mhc, context_, /*min_tokens=*/4);
  EXPECT_TRUE(shift_only.Reserve(12, 8, 4).OK());
  EXPECT_FALSE(shift_only.Active(12));

  SpCommunicator non_shift(runtime_config_, std_mhc, context_, /*min_tokens=*/4, /*require_shift_mhc=*/false);
  EXPECT_TRUE(non_shift.Reserve(12, 8, 4).OK());
  EXPECT_TRUE(non_shift.Active(12));
  EXPECT_EQ(non_shift.ValidRows(), 3u);
}

}  // namespace ksana_llm
