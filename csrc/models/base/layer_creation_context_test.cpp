/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/base/layer_creation_context.h"

#include "device/nvidia/cp_comm_group.h"
#include "test.h"

namespace ksana_llm {

// A layer shards tokens over the same groups its communicator gathers on, so the placement has to
// agree with the NCCL sub-group topology for every device.
TEST(LayerCpPlacementTest, MatchesCpGroupTopologyForEveryDevice) {
  constexpr int kTp = 4;
  constexpr int kCp = 2;
  constexpr int kDcp = 2;
  const size_t attn_tp_size_for_cp = kTp / kCp;

  for (int device_rank = 0; device_rank < kTp; ++device_rank) {
    const LayerCpPlacement placement = ComputeLayerCpPlacement(device_rank, attn_tp_size_for_cp, kCp, kDcp);
    const CpGroupTopology topo = ComputeCpGroupTopology(device_rank, attn_tp_size_for_cp, kCp, kDcp);
    EXPECT_EQ(placement.cp_size, topo.cp_size);
    EXPECT_EQ(placement.cp_rank, topo.cp_rank);
    EXPECT_EQ(placement.dcp_size, topo.dcp_size);
    EXPECT_EQ(placement.dcp_rank, topo.dcp_rank);
  }
}

// The Layer 0 4-device baseline: CP groups {0,2}{1,3} and DCP groups {0,1}{2,3}.
TEST(LayerCpPlacementTest, ReproducesFourDeviceBaselineTopology) {
  const size_t attn_tp_size_for_cp = 2;
  EXPECT_EQ(ComputeLayerCpPlacement(0, attn_tp_size_for_cp, 2, 2).cp_rank, 0);
  EXPECT_EQ(ComputeLayerCpPlacement(1, attn_tp_size_for_cp, 2, 2).cp_rank, 0);
  EXPECT_EQ(ComputeLayerCpPlacement(2, attn_tp_size_for_cp, 2, 2).cp_rank, 1);
  EXPECT_EQ(ComputeLayerCpPlacement(3, attn_tp_size_for_cp, 2, 2).cp_rank, 1);

  EXPECT_EQ(ComputeLayerCpPlacement(0, attn_tp_size_for_cp, 2, 2).dcp_rank, 0);
  EXPECT_EQ(ComputeLayerCpPlacement(1, attn_tp_size_for_cp, 2, 2).dcp_rank, 1);
  EXPECT_EQ(ComputeLayerCpPlacement(2, attn_tp_size_for_cp, 2, 2).dcp_rank, 0);
  EXPECT_EQ(ComputeLayerCpPlacement(3, attn_tp_size_for_cp, 2, 2).dcp_rank, 1);
}

// Deriving the placement from tp/dp instead of tp/cp is the mistake that produced size-1 groups.
// The two must not coincide, otherwise that mistake would pass unnoticed.
TEST(LayerCpPlacementTest, DiffersFromTpOverDpDerivation) {
  const LayerCpPlacement correct = ComputeLayerCpPlacement(2, /*attn_tp_size_for_cp=*/2, 2, 2);
  const LayerCpPlacement wrong = ComputeLayerCpPlacement(2, /*attn_tp_size_for_cp=*/4, 2, 2);
  EXPECT_EQ(correct.cp_rank, 1);
  EXPECT_EQ(wrong.cp_rank, 0);
}

// CP disabled: the placement is the identity, so CP-unaware backends see the values they expect.
TEST(LayerCpPlacementTest, IsIdentityWhenCpDisabled) {
  const LayerCpPlacement placement = ComputeLayerCpPlacement(3, /*attn_tp_size_for_cp=*/4, 1, 1);
  EXPECT_EQ(placement.cp_size, 1);
  EXPECT_EQ(placement.cp_rank, 0);
  EXPECT_EQ(placement.dcp_size, 1);
  EXPECT_EQ(placement.dcp_rank, 0);
}

}  // namespace ksana_llm
