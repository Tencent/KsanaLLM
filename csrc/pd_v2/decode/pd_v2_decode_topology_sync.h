/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <string>

#include "pd_v2/public/pd_v2_types.h"
#include "utils/status.h"

namespace ksana_llm {

class DistributedControlCoordinator;

namespace pd_v2 {

// Always-on decode topology aggregation. world_size==1 (or no coordinator)
// short-circuits to a single local stage and never touches ControlChannel.
// world_size>1 gather/broadcast is the same function body (Phase B).
struct DecodeTopologySyncInput {
  DecodeStagePlacementLite local;
  uint32_t attn_tp_decode = 1;
  uint64_t element_size = 0;
  uint32_t world_size = 1;
  uint32_t node_rank = 0;
  // Model main layer count; the gathered stages must cover [0, num_layer). 0 skips that check.
  uint32_t num_layer = 0;
};

Status SynchronizeDecodeTopology(const DecodeTopologySyncInput& input, DistributedControlCoordinator* coordinator,
                                 DecodeTopologyLite* out);

// Parses the length-prefixed all-gather blob (per-rank: uint32 length + msgpack
// DecodeTopology). A 0-length entry or stage count != world_size (when
// world_size>1) is a hard error — incomplete topology must not be served.
Status ParseAggregatedDecodeTopology(const std::string& aggregated, const DecodeTopologySyncInput& input,
                                     DecodeTopologyLite* out);

}  // namespace pd_v2
}  // namespace ksana_llm
