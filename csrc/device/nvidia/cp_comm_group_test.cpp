/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "device/nvidia/cp_comm_group.h"

#include <gtest/gtest.h>

#include <vector>

namespace ksana_llm {

namespace {

// Returns every rank that shares a group color with `rank`, i.e. the members of its sub-group.
std::vector<int> GroupMembers(int rank, int attn_tp_size, int cp_size) {
  const CpGroupTopology self = ComputeCpGroupTopology(rank, attn_tp_size, cp_size);
  const int world_size = attn_tp_size * cp_size * 2;  // two blocks: enough to exercise the formula
  std::vector<int> members;
  for (int r = 0; r < world_size; ++r) {
    const CpGroupTopology other = ComputeCpGroupTopology(r, attn_tp_size, cp_size);
    if (self.cp_color == other.cp_color) {
      members.push_back(r);
    }
  }
  return members;
}

}  // namespace

// TP=4, CP=2 -> attn_tp_size=2. CP groups must pair ranks across ATTN_TP groups: {0,2} {1,3} ...
TEST(CpCommGroupTest, CpGroupTopologyTp4Cp2) {
  EXPECT_EQ(GroupMembers(0, 2, 2), (std::vector<int>{0, 2}));
  EXPECT_EQ(GroupMembers(1, 2, 2), (std::vector<int>{1, 3}));
  EXPECT_EQ(GroupMembers(4, 2, 2), (std::vector<int>{4, 6}));
  EXPECT_EQ(GroupMembers(5, 2, 2), (std::vector<int>{5, 7}));
}

// A second (attn_tp_size, cp_size) pair, as required by the CP design: TP=8, CP=4 -> attn_tp_size=2.
TEST(CpCommGroupTest, CpGroupTopologyTp8Cp4) {
  const CpGroupTopology rank0 = ComputeCpGroupTopology(0, 2, 4);
  const CpGroupTopology rank2 = ComputeCpGroupTopology(2, 2, 4);
  EXPECT_EQ(rank0.cp_color, rank2.cp_color);
  EXPECT_EQ(rank0.cp_rank, 0);
  EXPECT_EQ(rank2.cp_rank, 1);
  EXPECT_EQ(rank0.cp_size, 4);
}

// CP disabled: the sub-group is identity-sized, and the rank collapses to 0.
TEST(CpCommGroupTest, DisabledCpIsIdentity) {
  const CpGroupTopology topo = ComputeCpGroupTopology(5, 1, 1);
  EXPECT_EQ(topo.cp_size, 1);
  EXPECT_EQ(topo.cp_rank, 0);
}

}  // namespace ksana_llm
