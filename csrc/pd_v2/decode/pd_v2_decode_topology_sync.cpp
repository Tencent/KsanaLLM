/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "pd_v2/decode/pd_v2_decode_topology_sync.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "distributed/distributed_control_coordinator.h"
#include "pd_v2/public/pd_v2_topology_validate.h"
#include "pd_v2/wire/prefill_request_wire.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace pd_v2 {

namespace {

// Builds the topology from the local stage alone (no all-gather). Only the per-stage
// invariants are checked: cross-stage tiling cannot be judged from one stage, and a
// null-coordinator node with world_size > 1 legitimately holds a partial layer range.
Status FillSingleStage(const DecodeTopologySyncInput& input, DecodeTopologyLite* out) {
  out->attn_tp_decode = input.attn_tp_decode == 0 ? 1 : input.attn_tp_decode;
  out->element_size = input.element_size;
  out->stages = {input.local};
  if (out->stages[0].stage_idx == 0 && input.node_rank != 0) {
    out->stages[0].stage_idx = input.node_rank;
  }
  std::string placement_err;
  if (!ValidateDecodeStagePlacement(out->stages[0], out->element_size, &placement_err)) {
    KLLM_LOG_ERROR << "SynchronizeDecodeTopology invalid single-stage placement: " << placement_err;
    out->stages.clear();
    return Status(RET_RUNTIME_FAILED, "SynchronizeDecodeTopology invalid single-stage placement: " + placement_err);
  }
  return Status();
}

}  // namespace

Status SynchronizeDecodeTopology(const DecodeTopologySyncInput& input, DistributedControlCoordinator* coordinator,
                                 DecodeTopologyLite* out) {
  if (out == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "SynchronizeDecodeTopology out is null");
  }
  *out = DecodeTopologyLite{};
  if (input.world_size <= 1 || coordinator == nullptr) {
    return FillSingleStage(input, out);
  }

  DecodeTopology wire;
  wire.attn_tp_decode = input.attn_tp_decode;
  wire.element_size = input.element_size;
  wire.stages.push_back(DecodeTopology::FromLite([&]() {
                          DecodeTopologyLite lite;
                          lite.attn_tp_decode = input.attn_tp_decode;
                          lite.element_size = input.element_size;
                          lite.stages.push_back(input.local);
                          return lite;
                        }())
                            .stages.front());

  std::vector<uint8_t> local_bytes;
  SerializeMsg(wire, &local_bytes);
  std::string aggregated;
  Status s = coordinator->SynchronizeDecodeTopology(reinterpret_cast<const char*>(local_bytes.data()),
                                                    local_bytes.size(), &aggregated);
  if (!s.OK()) {
    KLLM_LOG_ERROR << "SynchronizeDecodeTopology all-gather failed: " << s.GetMessage();
    return s;
  }
  if (aggregated.empty()) {
    if (input.world_size > 1) {
      return Status(RET_RUNTIME_FAILED, "SynchronizeDecodeTopology aggregated payload empty");
    }
    return FillSingleStage(input, out);
  }

  return ParseAggregatedDecodeTopology(aggregated, input, out);
}

Status ParseAggregatedDecodeTopology(const std::string& aggregated, const DecodeTopologySyncInput& input,
                                     DecodeTopologyLite* out) {
  if (out == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "ParseAggregatedDecodeTopology out is null");
  }
  out->stages.clear();
  out->attn_tp_decode = input.attn_tp_decode == 0 ? 1 : input.attn_tp_decode;
  out->element_size = input.element_size;
  size_t off = 0;
  while (off + sizeof(uint32_t) <= aggregated.size()) {
    uint32_t n = 0;
    std::memcpy(&n, aggregated.data() + off, sizeof(n));
    off += sizeof(n);
    if (off + n > aggregated.size()) break;
    if (n == 0) {
      return Status(RET_RUNTIME_FAILED, "SynchronizeDecodeTopology missing stage in aggregate");
    }
    DecodeTopology part;
    if (DeserializeMsg(reinterpret_cast<const uint8_t*>(aggregated.data() + off), n, &part) == 0) {
      return Status(RET_RUNTIME_FAILED, "SynchronizeDecodeTopology deserialize failed");
    }
    off += n;
    if (part.element_size != 0 && input.element_size != 0 && part.element_size != input.element_size) {
      return Status(RET_RUNTIME_FAILED, "SynchronizeDecodeTopology element_size mismatch");
    }
    for (auto& st : part.stages) {
      out->stages.push_back(st.ToLite());
    }
  }
  if (input.world_size > 1 && out->stages.size() != input.world_size) {
    return Status(RET_RUNTIME_FAILED, "SynchronizeDecodeTopology incomplete stage count");
  }
  std::sort(
      out->stages.begin(), out->stages.end(),
      [](const DecodeStagePlacementLite& a, const DecodeStagePlacementLite& b) { return a.layer_lo < b.layer_lo; });
  // Fail closed on a structurally impossible placement (wrong per-block stride,
  // a layer owned by nobody, a layer owned twice). Serving such a topology does
  // not crash and does not log: Prefill just writes KV to the wrong offset or
  // not at all, and Decode generates from stale cache. See
  // pd_v2_topology_validate.h.
  std::string placement_err;
  if (!ValidateDecodeTopologyLayerPlacement(*out, &placement_err, input.num_layer)) {
    KLLM_LOG_ERROR << "SynchronizeDecodeTopology invalid stage placement: " << placement_err;
    out->stages.clear();
    return Status(RET_RUNTIME_FAILED, "SynchronizeDecodeTopology invalid stage placement: " + placement_err);
  }
  return Status();
}

}  // namespace pd_v2
}  // namespace ksana_llm
