/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

// ComputeCpGroupTopology is pure integer arithmetic with no hardware dependency.
// Placed in csrc/device/ (not csrc/device/nvidia/) so it compiles on every backend
// (CUDA, Kunlun, Ascend, etc.) without duplication.
#include "device/nvidia/cp_comm_group.h"

namespace ksana_llm {

CpGroupTopology ComputeCpGroupTopology(int rank, int attn_tp_size, int cp_size, int dcp_size) {
  CpGroupTopology topo;
  topo.cp_size = cp_size > 0 ? cp_size : 1;
  topo.dcp_size = dcp_size > 0 ? dcp_size : 1;
  const int tp = attn_tp_size > 0 ? attn_tp_size : 1;

  const int block_size = tp * topo.cp_size;
  topo.cp_color = (rank / block_size) * tp + (rank % tp);
  topo.cp_key = (rank % block_size) / tp;
  topo.cp_rank = topo.cp_key;

  topo.dcp_color = rank / topo.dcp_size;
  topo.dcp_key = rank % topo.dcp_size;
  topo.dcp_rank = topo.dcp_key;

  return topo;
}

}  // namespace ksana_llm
