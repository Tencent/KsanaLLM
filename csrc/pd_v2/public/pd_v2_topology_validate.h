/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Structural self-consistency check for a gathered decode PP topology.
//
// The Prefill dispatcher addresses a decode stage's KV pool with
//   target_va = kv_pool_base_va[tp] + block_id * stage.block_size
//               + stage.layer_offsets[local_layer]
// where local_layer is the stage-local index of the global layer (main range
// first, then nextn) and layer_offsets is a prefix sum over the stage's layers
// inside ONE block. Models whose per-layer KV size is uniform may publish no
// table; those fall back to the legacy scalar
//   ... + (global_layer - stage.layer_lo) * element_size
// (DeepSeek-V4 cannot: its per-layer size follows compress_ratios[global_layer],
// so no scalar stride exists — see pd_v2_types.h DecodeTopologyLite::element_size.)
//
// Load-bearing topology properties, none of them checked anywhere else on the path:
//   * layer_offsets, when present: size == node_layer_num + 1, [0] == 0,
//     monotonic non-decreasing, back() == block_size — otherwise a layer is
//     addressed outside its block or two layers overlap inside one.
//   * stage.block_size == element_size * stage.node_layer_num (legacy path only)
//     — otherwise the per-block stride is wrong and every block but the first
//     lands askew.
//   * stage.node_layer_num == its own [layer_lo,layer_hi] (+ nextn) span —
//     otherwise the stride/table length disagrees with the range used for the
//     layer offset.
//   * the stages' main layer ranges tile [0, max(layer_hi)] with no gap and no
//     overlap, and — when the caller passes expected_num_layer — end exactly at
//     expected_num_layer - 1. A gap (interior or a truncated tail) means no stage
//     owns that layer, so Prefill never writes it and Decode reads whatever was
//     in the pool before (stale KV → large output diff, no crash, no log); an
//     overlap means two stages claim one layer. nextn ranges are only checked
//     for overlap, not for coverage.
// A violation corrupts KV content silently, so this fails closed at topology
// parse time instead.
//
// Every check is skipped when its inputs are unset (0), so a pre-PP sender that
// omits block_size / node_layer_num still validates.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include "pd_v2/public/pd_v2_types.h"

namespace ksana_llm {
namespace pd_v2 {

namespace topology_validate_detail {

inline bool RangeValid(uint32_t lo, uint32_t hi) { return hi >= lo; }

inline uint32_t RangeSpan(uint32_t lo, uint32_t hi) { return RangeValid(lo, hi) ? (hi - lo + 1) : 0; }

inline bool RangesOverlap(uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi) {
  if (!RangeValid(a_lo, a_hi) || !RangeValid(b_lo, b_hi)) return false;
  return a_lo <= b_hi && b_lo <= a_hi;
}

inline std::string StageDesc(const DecodeStagePlacementLite& st) {
  return "stage " + std::to_string(st.stage_idx) + " (" + st.inference_addr + ") main=[" + std::to_string(st.layer_lo) +
         "," + std::to_string(st.layer_hi) + "] nextn=[" + std::to_string(st.nextn_lo) + "," +
         std::to_string(st.nextn_hi) + "] node_layer_num=" + std::to_string(st.node_layer_num) +
         " block_size=" + std::to_string(st.block_size);
}

}  // namespace topology_validate_detail

// The per-stage subset of ValidateDecodeTopologyLayerPlacement: everything that can
// be judged from one stage alone (stride / offset table vs. its own layer span, own
// main vs. nextn overlap). Cross-stage tiling is NOT checked, so this is what a node
// that only knows its own stage (no all-gather) can still fail closed on.
inline bool ValidateDecodeStagePlacement(const DecodeStagePlacementLite& st, uint64_t element_size, std::string* err) {
  using namespace topology_validate_detail;  // NOLINT(build/namespaces)
  auto fail = [err](const std::string& msg) {
    if (err != nullptr) *err = msg;
    return false;
  };

  {
    const uint32_t span = RangeSpan(st.layer_lo, st.layer_hi) + RangeSpan(st.nextn_lo, st.nextn_hi);
    if (st.node_layer_num != 0 && span != 0 && st.node_layer_num != span) {
      return fail("node_layer_num disagrees with its own layer span: " + StageDesc(st) +
                  " span=" + std::to_string(span));
    }
    // Per-layer offset table (non-uniform models). Empty = legacy scalar path.
    if (!st.layer_offsets.empty()) {
      const uint32_t expect_layers = st.node_layer_num != 0 ? st.node_layer_num : span;
      if (expect_layers != 0 && st.layer_offsets.size() != static_cast<size_t>(expect_layers) + 1) {
        return fail("layer_offsets has " + std::to_string(st.layer_offsets.size()) + " entries but the stage owns " +
                    std::to_string(expect_layers) + " layers (expected " + std::to_string(expect_layers + 1) +
                    "): " + StageDesc(st));
      }
      if (st.layer_offsets.front() != 0) {
        return fail("layer_offsets does not start at 0 (first=" + std::to_string(st.layer_offsets.front()) +
                    "): " + StageDesc(st));
      }
      for (size_t k = 1; k < st.layer_offsets.size(); ++k) {
        if (st.layer_offsets[k] < st.layer_offsets[k - 1]) {
          return fail("layer_offsets is not monotonic at index " + std::to_string(k) + " (" +
                      std::to_string(st.layer_offsets[k - 1]) + " -> " + std::to_string(st.layer_offsets[k]) +
                      "): " + StageDesc(st));
        }
      }
      if (st.block_size != 0 && st.layer_offsets.back() != st.block_size) {
        return fail("layer_offsets total " + std::to_string(st.layer_offsets.back()) +
                    " disagrees with the per-block stride: " + StageDesc(st));
      }
    }
    if (st.block_size != 0 && element_size != 0) {
      if (st.block_size % element_size != 0) {
        return fail("block_size is not a multiple of element_size=" + std::to_string(element_size) + ": " +
                    StageDesc(st));
      }
      const uint64_t layers_in_block = st.block_size / element_size;
      const uint32_t expect = st.node_layer_num != 0 ? st.node_layer_num : span;
      if (expect != 0 && layers_in_block != expect) {
        return fail("block_size implies " + std::to_string(layers_in_block) + " layers per block but the stage owns " +
                    std::to_string(expect) + ": " + StageDesc(st) + " element_size=" + std::to_string(element_size));
      }
    }
  }
  if (RangesOverlap(st.layer_lo, st.layer_hi, st.nextn_lo, st.nextn_hi)) {
    return fail("stage's own main and nextn ranges overlap: " + StageDesc(st));
  }
  return true;
}

// True when `topo`'s stage layer placement can address KV correctly. On false,
// *err (when non-null) carries a single-line diagnostic naming the stage(s).
// expected_num_layer is the model's main layer count; 0 skips the upper-bound check.
inline bool ValidateDecodeTopologyLayerPlacement(const DecodeTopologyLite& topo, std::string* err,
                                                 uint32_t expected_num_layer = 0) {
  using namespace topology_validate_detail;  // NOLINT(build/namespaces)
  auto fail = [err](const std::string& msg) {
    if (err != nullptr) *err = msg;
    return false;
  };

  for (const auto& st : topo.stages) {
    if (!ValidateDecodeStagePlacement(st, topo.element_size, err)) return false;
  }

  // Pairwise: no layer claimed twice (main vs main, nextn vs nextn, main vs nextn).
  for (size_t i = 0; i < topo.stages.size(); ++i) {
    const auto& a = topo.stages[i];
    for (size_t j = i + 1; j < topo.stages.size(); ++j) {
      const auto& b = topo.stages[j];
      if (RangesOverlap(a.layer_lo, a.layer_hi, b.layer_lo, b.layer_hi) ||
          RangesOverlap(a.nextn_lo, a.nextn_hi, b.nextn_lo, b.nextn_hi) ||
          RangesOverlap(a.layer_lo, a.layer_hi, b.nextn_lo, b.nextn_hi) ||
          RangesOverlap(a.nextn_lo, a.nextn_hi, b.layer_lo, b.layer_hi)) {
        return fail("two stages claim the same layer: " + StageDesc(a) + " vs " + StageDesc(b));
      }
    }
  }

  // Main ranges must tile [0, max] with no hole. Stages carrying only nextn
  // layers have no main range and are excluded (they tile nothing).
  uint32_t covered_lo = 0, covered_hi = 0;
  bool any_main = false;
  for (const auto& st : topo.stages) {
    if (!RangeValid(st.layer_lo, st.layer_hi)) continue;
    if (!any_main) {
      covered_lo = st.layer_lo;
      covered_hi = st.layer_hi;
      any_main = true;
      continue;
    }
    covered_lo = std::min(covered_lo, st.layer_lo);
    covered_hi = std::max(covered_hi, st.layer_hi);
  }
  if (!any_main) {
    if (expected_num_layer != 0) {
      return fail("no stage carries a main layer range but the model has " + std::to_string(expected_num_layer) +
                  " layers");
    }
    return true;
  }
  if (covered_lo != 0) {
    return fail("lowest stage does not start at layer 0: lowest layer_lo=" + std::to_string(covered_lo));
  }
  uint32_t total_span = 0;
  for (const auto& st : topo.stages) {
    total_span += RangeSpan(st.layer_lo, st.layer_hi);
  }
  // Overlap is already excluded above, so span-vs-extent is exactly a hole test.
  if (total_span != covered_hi - covered_lo + 1) {
    return fail("stage main ranges leave a hole in [0," + std::to_string(covered_hi) + "]: covered " +
                std::to_string(total_span) + " layers");
  }
  if (expected_num_layer != 0 && covered_hi + 1 != expected_num_layer) {
    return fail("stage main ranges stop at layer " + std::to_string(covered_hi) + " but the model has " +
                std::to_string(expected_num_layer) + " layers");
  }
  return true;
}

}  // namespace pd_v2
}  // namespace ksana_llm
