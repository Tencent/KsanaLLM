/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

#include <cstddef>

#include "utils/logger.h"

namespace ksana_llm {

// Attention uses the full TP group. Routed experts are partitioned first by EP,
// then by intermediate dimension: ranks r and r + EP own the same experts.
inline size_t ResolveMoeTensorParallelSize(size_t tp, size_t ep) {
  KLLM_CHECK_WITH_INFO(tp > 0 && ep > 0 && ep <= tp && tp % ep == 0,
                       fmt::format("Invalid MoE parallelism: tensor_para_size={}, expert_para_size={}; "
                                   "require TP > 0, EP > 0, EP <= TP and TP % EP == 0",
                                   tp, ep));
  return tp / ep;
}

inline size_t MoeGlobalExpertRank(size_t rank, size_t ep, size_t node_rank) {
  KLLM_CHECK_WITH_INFO(ep > 0, "expert_para_size must be positive");
  return node_rank * ep + rank % ep;
}

// FP4 packed columns and E8M0 scales must be sliced at complete quantization
// groups. Humming's GEMMs/repack additionally require the backend tile alignment.
inline void ValidateHummingMoeShape(size_t hidden, size_t intermediate, size_t experts, size_t topk, size_t tp,
                                    size_t ep, size_t ep_world, size_t alignment) {
  const size_t moe_tp = ResolveMoeTensorParallelSize(tp, ep);
  KLLM_CHECK_WITH_INFO(ep_world > 0 && experts > 0 && topk > 0 && topk <= experts && experts % (ep * ep_world) == 0 &&
                           intermediate > 0 && intermediate % moe_tp == 0 && hidden > 0 && alignment > 0 &&
                           hidden % alignment == 0 && (intermediate / moe_tp) % alignment == 0,
                       fmt::format("Unsupported Humming MoE shape: hidden={}, intermediate={}, experts={}, "
                                   "topk={}, TP={}, EP={}, expert_world_size={}, required alignment={}; "
                                   "expert and intermediate partitions must be exact and N/K tile aligned",
                                   hidden, intermediate, experts, topk, tp, ep, ep_world, alignment));
}

}  // namespace ksana_llm
