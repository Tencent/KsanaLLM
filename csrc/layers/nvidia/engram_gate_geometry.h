/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <limits>

#include "layers/engram_kv_layout.h"

namespace ksana_llm {

constexpr int kEngramGateThreads = 256;
constexpr int kEngramGateWarpSize = 32;

inline bool SupportsCudaEngramKvLayout(EngramKvLayout layout, int hc_mult, int hidden_dim) {
  if (hc_mult <= 0 || hidden_dim <= 0 ||
      static_cast<int64_t>(hc_mult) * hidden_dim > std::numeric_limits<int>::max()) return false;
  if (layout.type == EngramKvLayoutType::kTokenMajor) return layout.rank_count == 1;
  return layout.type == EngramKvLayoutType::kRankMajor && layout.rank_count == 4 && hc_mult == 4 &&
         hidden_dim % 128 == 0;
}

inline bool IsCudaEngramGateGeometryValid(EngramKvLayout layout, int token_num, int hc_mult, int hidden_dim) {
  // This integer bound belongs to CUDA's warp-based grid arithmetic, not to other backends.
  return SupportsCudaEngramKvLayout(layout, hc_mult, hidden_dim) && token_num >= 0 &&
         static_cast<int64_t>(token_num) * hc_mult <=
             (std::numeric_limits<int>::max() - (kEngramGateThreads - 1)) / kEngramGateWarpSize;
}

}  // namespace ksana_llm
