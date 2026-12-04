/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "msgpack.hpp"

#include "pd_v2/public/pd_v2_types.h"
#include "pd_v2/wire/sampling_config_wire.h"

// Strong-typed enums are msgpack-friendly via MSGPACK_ADD_ENUM. Must be at
// global scope, before any MSGPACK_DEFINE_MAP that references the enum.
MSGPACK_ADD_ENUM(ksana_llm::pd_v2::PdCompleteStatus);

namespace ksana_llm {
namespace pd_v2 {

// All wire types use msgpack MAP encoding (field names as keys): unknown
// fields are dropped, missing fields fall back to the in-source default.
// Rolling-upgrade safety holds ONLY for append-only changes whose default
// means "feature off". Removing or renaming a field (e.g. the PP change that
// replaced PrefillRequest::decode_targets / decode_attn_dp_group_id with
// decode_topology) is breaking and requires upgrading both sides together;
// receivers must fail closed when a required field arrives as its default
// (see the empty-topology reject in PdV2PrefillEndpoint::OnIncoming).
// Frame envelope (u32 type + u32 body_len + body) is added by WrapFrame
// below; msgpack handles only the body bytes.

// One decode attn-TP rank's DeepSeek-V4 SWA + compressor-state (c128/c4/
// c4-indexer) transfer targets, msgpack MAP mirror of DecodeRankStateTargetLite.
// All default to "disabled" (0 / slot_id -1) so non-v4 senders emit zeros and
// the receiver behaves exactly as before — rolling-upgrade safe.
struct DecodeRankStateTarget {
  uint64_t swa_kv_pool_base_va = 0;
  uint64_t c128_state_base_va = 0;
  int32_t decode_compressor_slot_id = -1;
  uint64_t c128_slot_stride_bytes = 0;
  uint64_t c4_state_base_va = 0;
  uint64_t c4_slot_stride_bytes = 0;
  uint64_t c4_indexer_state_base_va = 0;
  uint64_t c4_indexer_slot_stride_bytes = 0;

  MSGPACK_DEFINE_MAP(swa_kv_pool_base_va, c128_state_base_va, decode_compressor_slot_id, c128_slot_stride_bytes,
                     c4_state_base_va, c4_slot_stride_bytes, c4_indexer_state_base_va, c4_indexer_slot_stride_bytes);

  DecodeRankStateTargetLite ToLite() const {
    DecodeRankStateTargetLite lite;
    lite.swa_kv_pool_base_va = swa_kv_pool_base_va;
    lite.c128_state_base_va = c128_state_base_va;
    lite.decode_compressor_slot_id = decode_compressor_slot_id;
    lite.c128_slot_stride_bytes = c128_slot_stride_bytes;
    lite.c4_state_base_va = c4_state_base_va;
    lite.c4_slot_stride_bytes = c4_slot_stride_bytes;
    lite.c4_indexer_state_base_va = c4_indexer_state_base_va;
    lite.c4_indexer_slot_stride_bytes = c4_indexer_slot_stride_bytes;
    return lite;
  }

  static DecodeRankStateTarget FromLite(const DecodeRankStateTargetLite& lite) {
    DecodeRankStateTarget t;
    t.swa_kv_pool_base_va = lite.swa_kv_pool_base_va;
    t.c128_state_base_va = lite.c128_state_base_va;
    t.decode_compressor_slot_id = lite.decode_compressor_slot_id;
    t.c128_slot_stride_bytes = lite.c128_slot_stride_bytes;
    t.c4_state_base_va = lite.c4_state_base_va;
    t.c4_slot_stride_bytes = lite.c4_slot_stride_bytes;
    t.c4_indexer_state_base_va = lite.c4_indexer_state_base_va;
    t.c4_indexer_slot_stride_bytes = lite.c4_indexer_slot_stride_bytes;
    return t;
  }
};

// One decode PP stage's KV placement. All attn-TP ranks of this stage
// share the same block ids (carried once in PrefillStagePayload).
struct DecodeStagePlacement {
  uint32_t stage_idx = 0;
  uint32_t layer_lo = 0;
  uint32_t layer_hi = 0;
  uint32_t nextn_lo = 1;  // lo>hi means no nextn on this stage
  uint32_t nextn_hi = 0;
  uint32_t node_layer_num = 0;
  std::string inference_addr;
  uint64_t block_size = 0;
  std::vector<uint64_t> kv_pool_base_va;
  // DeepSeek-V4 per-rank SWA/compressor-state targets, index parallel to
  // kv_pool_base_va. Empty for non-v4 requests → receiver skips SWA transfer.
  std::vector<DecodeRankStateTarget> state_targets;
  // Per-layer prefix-sum byte offsets of this stage's main KV inside one block
  // (size node_layer_num + 1, [0] == 0, back() == block_size). See
  // DecodeStagePlacementLite::layer_offsets. MAP-appended, so a peer running an
  // older build omits it and the reader takes the empty default → element_size
  // legacy path, wire-compatible in both directions.
  std::vector<uint64_t> layer_offsets;

  MSGPACK_DEFINE_MAP(stage_idx, layer_lo, layer_hi, nextn_lo, nextn_hi, node_layer_num, inference_addr, block_size,
                     kv_pool_base_va, state_targets, layer_offsets);

  DecodeStagePlacementLite ToLite() const {
    DecodeStagePlacementLite lite;
    lite.stage_idx = stage_idx;
    lite.layer_lo = layer_lo;
    lite.layer_hi = layer_hi;
    lite.nextn_lo = nextn_lo;
    lite.nextn_hi = nextn_hi;
    lite.node_layer_num = node_layer_num;
    lite.inference_addr = inference_addr;
    lite.block_size = block_size;
    lite.kv_pool_base_va = kv_pool_base_va;
    lite.state_targets.reserve(state_targets.size());
    for (const auto& st : state_targets) {
      lite.state_targets.push_back(st.ToLite());
    }
    lite.layer_offsets = layer_offsets;
    return lite;
  }
};

// Decode-cluster topology for one PrefillRequest. stages.size() equals
// decode PP world_size (1 in phase A).
struct DecodeTopology {
  uint32_t attn_tp_decode = 0;
  uint32_t attn_dp_group_id = 0;
  uint64_t element_size = 0;
  uint32_t cached_block_count = 0;
  uint32_t decode_prefix_cache_offset = 0;
  std::vector<DecodeStagePlacement> stages;

  // DeepSeek-V4 SWA prefix-cache skip count, shared across all attn-TP ranks
  // (symmetric with cached_block_count for the FA pool). The SWA logical block
  // ids ride on PrefillStagePayload.swa_kv_block_ids (may be long → keep off
  // the 64 KB notify body); per-rank physical SWA/compressor bases live in
  // DecodeStagePlacement::state_targets. 0 = no skip / no SWA transfer, so
  // non-v4 requests are wire-identical to before (rolling-upgrade safe).
  uint32_t swa_cached_block_count = 0;

  MSGPACK_DEFINE_MAP(attn_tp_decode, attn_dp_group_id, element_size, cached_block_count, decode_prefix_cache_offset,
                     stages, swa_cached_block_count);

  DecodeTopologyLite ToLite() const {
    DecodeTopologyLite lite;
    lite.attn_tp_decode = attn_tp_decode;
    lite.attn_dp_group_id = attn_dp_group_id;
    lite.element_size = element_size;
    lite.cached_block_count = cached_block_count;
    lite.decode_prefix_cache_offset = decode_prefix_cache_offset;
    lite.stages.reserve(stages.size());
    for (const auto& s : stages) {
      lite.stages.push_back(s.ToLite());
    }
    lite.swa_cached_block_count = swa_cached_block_count;
    return lite;
  }

  static DecodeTopology FromLite(const DecodeTopologyLite& lite) {
    DecodeTopology t;
    t.attn_tp_decode = lite.attn_tp_decode;
    t.attn_dp_group_id = lite.attn_dp_group_id;
    t.element_size = lite.element_size;
    t.cached_block_count = lite.cached_block_count;
    t.decode_prefix_cache_offset = lite.decode_prefix_cache_offset;
    t.swa_cached_block_count = lite.swa_cached_block_count;
    t.stages.reserve(lite.stages.size());
    for (const auto& s : lite.stages) {
      DecodeStagePlacement p;
      p.stage_idx = s.stage_idx;
      p.layer_lo = s.layer_lo;
      p.layer_hi = s.layer_hi;
      p.nextn_lo = s.nextn_lo;
      p.nextn_hi = s.nextn_hi;
      p.node_layer_num = s.node_layer_num;
      p.inference_addr = s.inference_addr;
      p.block_size = s.block_size;
      p.kv_pool_base_va = s.kv_pool_base_va;
      p.layer_offsets = s.layer_offsets;
      p.state_targets.reserve(s.state_targets.size());
      for (const auto& st : s.state_targets) {
        p.state_targets.push_back(DecodeRankStateTarget::FromLite(st));
      }
      t.stages.push_back(std::move(p));
    }
    return t;
  }
};

// Engine-to-engine PrefillRequest frame. Sent over the Mooncake notify
// control plane at admission time. Prefill receives it on its connector
// engine thread, reads the heavy stage payload (input_tokens) from the
// HostStagePool slot range referenced by stage_*, builds a minimal
// Prefill-side InferRequest (with sampling_config translated from
// sampling_config_wire and max_new_tokens already pinned to
// 1 by Decode), and submits it to EDS.
//
// v5.2 (control-stage): input_tokens are NOT carried inline — they live
// in the stage payload (PrefillStagePayload, msgpack), which Decode RDMA
// WRITEs into the slot range described by stage_start_slot /
// stage_n_slots / stage_payload_bytes. This keeps the notify body well
// under the 64 KB Tent notify limit even for 32K+ token prefills. See
// docs/technology/design/pd_v2_control_stage.md §5.1.
struct PrefillRequest {
  // Mooncake server_name of the Decode engine that sent this request.
  // Serves two purposes simultaneously: (1) the per-sender disambiguation
  // key for concurrent req_ids from different Decode nodes, and (2) the
  // reverse-route target for prefill_complete notifies sent back via
  // engine_mooncake.OpenPeer(decode_engine_inference_addr).
  std::string decode_engine_inference_addr;

  // Decode-side req_id (engine-local counter); not unique across Decode
  // nodes — paired with decode_engine_inference_addr to form a global key.
  uint64_t req_id = 0;

  // Stage payload location in the *Prefill-side* HostStagePool. The
  // partition base for this Decode peer is fixed at peer registration
  // time, so start_slot here is the absolute slot index (already
  // partition-base-added) for direct SlotPtr() lookup on the receiver.
  // n_slots = ceil(payload_bytes / kSlotSize); payload_bytes is the
  // exact byte length to feed into DeserializePrefillStagePayload — the
  // tail of the last slot is uninitialized/garbage.
  uint32_t stage_start_slot = 0;
  uint32_t stage_n_slots = 0;
  uint32_t stage_payload_bytes = 0;

  // Sampling intent (mirror of ksana_llm::SamplingConfig essential
  // fields). Decode hook pins max_new_tokens to 1 before sending; drafts
  // come back on PrefillRequestComplete::draft_tokens.
  SamplingConfigWire sampling_config;

  DecodeTopology decode_topology;

  MSGPACK_DEFINE_MAP(decode_engine_inference_addr, req_id, stage_start_slot, stage_n_slots, stage_payload_bytes,
                     sampling_config, decode_topology);
};

// Body written by Decode into the Prefill HostStagePool slot range
// described by PrefillRequest{stage_start_slot, stage_n_slots,
// stage_payload_bytes}. Standalone msgpack so the Prefill connector can
// decode it without parsing the full PrefillRequest envelope. Kept
// minimal on purpose: only fields heavy enough to risk crossing the 64
// KB notify limit go here. Today that's `input_tokens` (32K prompt =
// 128 KB int32s); other large fields (multimodal embeddings) will be
// added here when introduced rather than re-introducing a multi-channel
// path.
struct PrefillStagePayload {
  std::vector<int> input_tokens;
  std::vector<int> kv_block_ids;
  // DeepSeek-V4 SWA block ids (full request span). Like kv_block_ids, shared
  // across all attn-TP ranks (logical block ids are identical per rank), so a
  // single flat list — the Prefill receiver copies it into
  // DecodeTopologyLite::swa_kv_block_ids. Empty when no SWA transfer.
  std::vector<int> swa_kv_block_ids;
  // FA-global indexes corresponding one-to-one with swa_kv_block_ids.
  std::vector<uint32_t> swa_block_idx_offsets;

  MSGPACK_DEFINE_MAP(input_tokens, kv_block_ids, swa_kv_block_ids, swa_block_idx_offsets);
};

// Sent by Prefill to Decode after the stage payload has been consumed,
// releasing the slot range so Decode's PeerCredits ring can hand the
// slots back to the next request. Routed implicitly by the notify name
// (Decode receives only its own messages), so no decode_engine_inference_addr
// field is needed.
//
// err_code is opaque to the wire; 0 = success, non-zero values are
// listed in docs/technology/design/pd_v2_control_stage.md §6.2 (the
// only case Decode currently treats specially is "deserialization
// failed"; other errors fall through to the existing PrefillRequestComplete
// failure path).
struct StageAck {
  uint64_t req_id = 0;
  uint32_t start_slot = 0;
  uint32_t n_slots = 0;
  uint32_t err_code = 0;

  MSGPACK_DEFINE_MAP(req_id, start_slot, n_slots, err_code);
};

// Completion message sent by Prefill back to Decode after Prefill's
// first-step LM_head + sampler produced the requested tokens.
struct PrefillRequestComplete {
  // Decode-local req_id paired with the implicit notify route. Decode
  // engine receives only its own messages (notify is addressed by
  // Mooncake server_name), so req_id alone is enough to look up the
  // in-flight admission on the receiver side.
  uint64_t req_id = 0;
  PdCompleteStatus status = PdCompleteStatus::kOk;
  PeerHealth snapshot;

  // Token(s) sampled by Prefill's first-step LM_head + sampler (max_new_tokens,
  // pinned to 1 by Decode). Decode hook splices them into req->output_tokens.
  // Empty iff status != kOk.
  std::vector<int> generated_tokens;

  // Prefill-side metrics for the Decode access log (see PdPrefillMetrics). Durations are
  // Prefill-clock deltas (queue/compute/send-tail); prefix-cache is the Prefill hit count.
  int32_t pf_prefix_cache_hit_tokens = 0;
  uint64_t pf_queue_us = 0;
  uint64_t pf_compute_us = 0;
  uint64_t pf_send_us = 0;

  // MTP / DSpark draft tokens proposed by Prefill after generated_tokens (see
  // PdPrefillMetrics::draft_tokens). A map key: a peer that predates the field
  // leaves it empty and Decode simply starts speculation one step later.
  std::vector<int> draft_tokens;

  MSGPACK_DEFINE_MAP(req_id, status, snapshot, generated_tokens, pf_prefix_cache_hit_tokens, pf_queue_us, pf_compute_us,
                     pf_send_us, draft_tokens);
};

// Per-recipient HostStagePool partition assignment carried inside
// PrefillSnapshot. Each PrefillSnapshot is unicast (one per Decode peer),
// so the assignment is filled in by Prefill against that specific peer's
// pre-allocated stage partition before sending. Decode caches the
// assignment keyed by Prefill peer addr and feeds it into PeerCredits
// (base_slot / n_slots) to allocate stage slots before RDMA WRITE; the
// pool_base_va + slot_size pair lets Decode compute the absolute
// target_offset = pool_base_va + start_slot * slot_size.
//
// Default-zero values mean "no assignment yet" — Decode treats this as
// the peer not being ready for stage writes and refuses admission to
// that peer until a non-zero assignment arrives. This keeps the wire
// schema-evolution safe: a Prefill that hasn't been upgraded yet will
// emit zeros and Decode will simply not route to that peer (failing
// fast over silently writing to slot 0 of an unregistered partition).
struct StageAssignment {
  // Mooncake-registered base VA of the Prefill HostStagePool. Decode
  // writes to target_offset = pool_base_va + start_slot * slot_size.
  uint64_t pool_base_va = 0;

  // Slot granularity of the pool (= HostStagePool::kSlotSize, currently
  // 64 KiB). Carried so the wire stays decoupled from the in-source
  // constant — a future pool size tweak doesn't require Decode rebuild.
  uint32_t slot_size = 0;

  // Absolute first slot index this Decode peer owns inside the pool.
  // Slots [base_slot, base_slot + n_slots) are reserved exclusively for
  // this Decode peer; PeerCredits ring on the Decode side allocates
  // within this range and emits absolute slot indices on the wire.
  uint32_t base_slot = 0;

  // Number of slots this peer owns. Capacity in bytes = n_slots *
  // slot_size. With the default 16 GB pool / 64 KiB slot / 128 peer
  // partition, n_slots = 2048 per peer.
  uint32_t n_slots = 0;

  MSGPACK_DEFINE_MAP(pool_base_va, slot_size, base_slot, n_slots);
};

// Periodic snapshot push from Prefill to subscribed Decode peers, used
// as a backstop against stale health views during idle periods (when no
// PrefillRequest / Complete is flowing). Sent every
// EngineConfig::snapshot_push_interval_ms.
//
// PrefillSnapshot doubles as the carrier for each Decode peer's stage
// partition assignment (StageAssignment). Each unicast snapshot is
// addressed to one specific Decode peer, so Prefill fills `stage` with
// that peer's partition before serialization. Combining health + stage
// assignment into one message avoids a separate handshake — Decode's
// admission gate (healthy && stage.n_slots > 0) is satisfied by exactly
// the messages it already subscribes to.
struct PrefillSnapshot {
  PeerHealth snapshot;
  StageAssignment stage;

  MSGPACK_DEFINE_MAP(snapshot, stage);
};

// Discriminator for the wire envelope. Receivers read the type from the
// frame header and dispatch to the matching deserializer.
enum class PdV2WireMsgType : uint32_t {
  kPrefillRequest = 1,
  kStageAck = 2,
  kPrefillRequestComplete = 3,
  kPrefillSnapshot = 4,
};

// Wire envelope: [u32 msg_type LE][u32 body_len LE][msgpack body...].
// Two 32-bit LE fields keep the header naturally aligned and avoid mixing
// u16/u32 widths in the codec. The msgpack body is self-describing
// (length is implicit in the encoding) but we keep an explicit body_len
// so a stream-mode receiver can know how many bytes to buffer before
// handing to the msgpack parser.
constexpr size_t kPdV2WireHeaderSize = 8;  // u32 + u32.

// Body codec: thin wrappers over msgpack. Every wire struct above has
// MSGPACK_DEFINE_MAP so a single template handles both directions.
template <typename T>
inline void SerializeMsg(const T& msg, std::vector<uint8_t>* out) {
  msgpack::sbuffer sbuf;
  msgpack::pack(sbuf, msg);
  const auto* p = reinterpret_cast<const uint8_t*>(sbuf.data());
  out->assign(p, p + sbuf.size());
}

template <typename T>
inline size_t DeserializeMsg(const uint8_t* in, size_t len, T* out) {
  if (in == nullptr || out == nullptr) return 0;
  try {
    std::size_t off = 0;
    msgpack::object_handle h = msgpack::unpack(reinterpret_cast<const char*>(in), len, off);
    h.get().convert(*out);
    return off;
  } catch (const std::exception&) {
    return 0;
  }
}

// Convenience aliases keeping the per-type call sites stable across the
// rest of pd_v2/. New wire types only need to add MSGPACK_DEFINE_MAP on
// the struct; no codec function need be written by hand.
inline void SerializePrefillRequest(const PrefillRequest& req, std::vector<uint8_t>* out) { SerializeMsg(req, out); }
inline size_t DeserializePrefillRequest(const uint8_t* in, size_t len, PrefillRequest* out) {
  return DeserializeMsg(in, len, out);
}

inline void SerializePrefillRequestComplete(const PrefillRequestComplete& msg, std::vector<uint8_t>* out) {
  SerializeMsg(msg, out);
}
inline size_t DeserializePrefillRequestComplete(const uint8_t* in, size_t len, PrefillRequestComplete* out) {
  return DeserializeMsg(in, len, out);
}

inline void SerializePrefillSnapshot(const PrefillSnapshot& msg, std::vector<uint8_t>* out) { SerializeMsg(msg, out); }
inline size_t DeserializePrefillSnapshot(const uint8_t* in, size_t len, PrefillSnapshot* out) {
  return DeserializeMsg(in, len, out);
}

inline void SerializePrefillStagePayload(const PrefillStagePayload& msg, std::vector<uint8_t>* out) {
  SerializeMsg(msg, out);
}
inline size_t DeserializePrefillStagePayload(const uint8_t* in, size_t len, PrefillStagePayload* out) {
  return DeserializeMsg(in, len, out);
}

inline void SerializeStageAck(const StageAck& msg, std::vector<uint8_t>* out) { SerializeMsg(msg, out); }
inline size_t DeserializeStageAck(const uint8_t* in, size_t len, StageAck* out) { return DeserializeMsg(in, len, out); }

// Frame helpers (out-of-line in .cpp).
void WrapFrame(PdV2WireMsgType type, const std::vector<uint8_t>& body, std::vector<uint8_t>* out);
bool PeekFrameHeader(const uint8_t* in, size_t len, PdV2WireMsgType* type, uint32_t* body_len);

}  // namespace pd_v2
}  // namespace ksana_llm
