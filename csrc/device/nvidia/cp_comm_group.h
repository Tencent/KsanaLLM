/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

namespace ksana_llm {

// Rank membership of the CP (context parallel) and DCP (decode context parallel) sub-groups
// derived from a node-local rank. See CP design §03 decision 1.
//
// CP group spans ATTN_TP groups: within one block of attn_tp_size * cp_size ranks, the ranks that
// hold the same offset inside their ATTN_TP group are grouped, so a sequence is sharded across
// them while head sharding stays orthogonal.
// DCP group stays inside one ATTN_TP group: consecutive dcp_size ranks share KV storage.
//
// KLLM_PCP_OPT_8CARD ("cp add-card"): this SAME formula, unmodified, also expresses the add-card
// topology -- the caller just passes a wider attn_tp_size (= tensor_parallel_size / cp_size, where
// tensor_parallel_size is now the full add-card device count) instead of the narrow "cp steals tp"
// width. E.g. attn_tp_size=4/cp_size=2 (8 add-card devices): cp_color = rank%4 groups cp_comm as
// {0,4}/{1,5}/{2,6}/{3,7} -- pairing same-head-shard ranks ACROSS the two CP groups, which is
// exactly what AllGatherKv needs to merge each CP group's distinct sequence half back together --
// while cp_key = rank/4 groups attn_tp_comm as {0,1,2,3}/{4,5,6,7}, giving each CP group's O_PROJ
// AllReduce the full 4-rank width it needs. No branching on the flag belongs in this function: an
// earlier attempt to special-case a "merged" cp_color=rank/tp formula here swapped cp_comm's and
// attn_tp_comm's roles (every rank in a would-be "merged group" got the SAME cp_rank, so
// AllGatherKv had nothing distinct left to merge and silently corrupted the sequence) -- see
// project_pcp_8card_addcard memory for the full incident writeup.
struct CpGroupTopology {
  int cp_rank{0};
  int cp_size{1};
  int cp_color{0};
  int cp_key{0};

  int dcp_rank{0};
  int dcp_size{1};
  int dcp_color{0};
  int dcp_key{0};
};

// Derives both sub-groups from a node-local rank:
//   block_size = attn_tp_size * cp_size
//   cp_color   = (rank / block_size) * attn_tp_size + (rank % attn_tp_size)
//   cp_key     = (rank % block_size) / attn_tp_size
//   dcp_color  = rank / dcp_size
//   dcp_key    = rank % dcp_size
// attn_tp_size/cp_size/dcp_size <= 0 are treated as 1, i.e. the sub-group is disabled.
CpGroupTopology ComputeCpGroupTopology(int rank, int attn_tp_size, int cp_size, int dcp_size);

}  // namespace ksana_llm
