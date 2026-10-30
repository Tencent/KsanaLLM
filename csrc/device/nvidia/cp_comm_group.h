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
