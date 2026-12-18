/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace ksana_llm {

// One layer's load-balance view for a single report period.
struct ExpertLoadLayerStats {
  // Routes counted in this period (sum of the per-expert deltas).
  int64_t total = 0;
  // Hottest EP rank of this layer.
  int64_t max_rank_load = 0;
  // Share of this layer's routes handled by the hottest EP rank (max_rank_load / total).
  double max_rank_share = 0.0;
  // Share of the layer's routes that went to its hottest min(top_n, experts).
  double topn_share = 0.0;
  // Number of experts actually ranked, i.e. min(top_n, experts).
  int top_n = 0;
};

// Computes one layer's period delta, per-EP-rank load and skew metrics from a
// cumulative histogram. `previous` is advanced in place; rank_load must be
// zeroed by the caller. Experts are sharded contiguously, matching ExpertMap:
// expert e is served by rank e / ceil(experts / ranks). Host-only, unit tested.
inline ExpertLoadLayerStats ComputeExpertLoadLayerStats(const uint64_t* current, int64_t* previous, int experts,
                                                        int ranks, int top_n, int64_t* rank_load,
                                                        std::vector<std::pair<int64_t, int>>& experts_sorted) {
  ExpertLoadLayerStats stats;
  experts_sorted.clear();
  if (current == nullptr || previous == nullptr || experts <= 0 || ranks <= 0) return stats;
  experts_sorted.reserve(experts);

  const int per_rank = (experts + ranks - 1) / ranks;
  for (int e = 0; e < experts; ++e) {
    const int64_t now = static_cast<int64_t>(current[e]);
    int64_t delta = now - previous[e];
    if (delta < 0) delta = 0;  // histogram reset
    previous[e] = now;
    experts_sorted.emplace_back(delta, e);
    stats.total += delta;
    const int rank = e / per_rank;
    if (rank < ranks) rank_load[rank] += delta;
  }

  stats.top_n = std::min(top_n, experts);
  if (stats.top_n < 1) stats.top_n = 1;
  std::partial_sort(experts_sorted.begin(), experts_sorted.begin() + stats.top_n, experts_sorted.end(),
                    std::greater<std::pair<int64_t, int>>());

  int64_t top_sum = 0;
  for (int i = 0; i < stats.top_n; ++i) top_sum += experts_sorted[i].first;

  for (int r = 0; r < ranks; ++r) stats.max_rank_load = std::max(stats.max_rank_load, rank_load[r]);
  if (stats.total > 0) {
    stats.max_rank_share = static_cast<double>(stats.max_rank_load) / static_cast<double>(stats.total);
    stats.topn_share = static_cast<double>(top_sum) / static_cast<double>(stats.total);
  }
  return stats;
}

}  // namespace ksana_llm
