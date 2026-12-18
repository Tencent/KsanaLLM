/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "msgpack.hpp"

namespace ksana_llm {
namespace pd_v2 {

// Mirrors `mooncake::tent::Notification` structurally. Every cross-node
// message in pd_v2 (PrefillRequest / Complete / Snapshot / StageAck,
// and the EOP hidden_commit marker) rides on one of these as
// `{name = "pd_v2/<channel>", msg = <serialized payload>}`. The mock
// connector's local-IPC backend synthesizes the same struct; the real
// mooncake backend forwards to `tent::Notification` directly.
struct Notification {
  std::string name;  // channel, e.g. "pd_v2/prefill_req"
  std::string msg;   // opaque payload bytes (typically from
                     // wire/prefill_request_wire.h)
};

// Status reported from the connector executor side back up to the engine
// process via the on_complete callback (Decode side) or via PD_V2_COMPLETE
// IPC (Prefill side).
enum class PdCompleteStatus : uint8_t {
  kOk = 0,
  // Peer was healthy at admission but the in-flight transfer reported a CQE
  // error or the peer was marked unhealthy mid-flight (segment_id revoked).
  kFailed = 1,
  // Decode engine cancelled the request before completion (e.g. client
  // disconnect, abort_waiter signalled).
  kCancelled = 2,
};

// Snapshot of a single peer's resource state, exchanged on
// PrefillRequestComplete / periodic PrefillSnapshot.
// PeerSelector keeps these per peer and uses them as the sole input to
// Select() — there is no reservation counter or in-flight bookkeeping.
//
// Carried inline in several wire messages, so it's msgpack-serializable.
// MAP encoding (field name as key) lets new fields land without breaking
// rolling Prefill/Decode upgrades.
struct PeerHealth {
  uint64_t segment_id = 0;
  std::string server_name;
  uint32_t free_kv_blocks = 0;
  uint64_t last_snapshot_ms = 0;
  bool healthy = false;
  // Load features for snapshot-driven routing (LinUCB et al.). All MAP-encoded
  // so a peer running an older build simply omits them and the reader takes
  // the zero default — rolling upgrade safe.
  uint32_t future_free_kv_blocks = 0;   // freed-but-not-yet-merged blocks (swapout in flight)
  uint32_t waiting_reqs = 0;            // queued (prefilling) request count
  uint32_t running_reqs = 0;            // running (decoding) request count
  uint64_t pending_prefill_tokens = 0;  // sum of planning sequence lengths over waiting reqs
  uint32_t step_token_num = 0;          // EWMA of tokens processed per schedule step
  uint32_t step_latency_us = 0;         // EWMA of per-step wall time (microseconds)
  // Prefill PP group identity. MAP-appended so older senders omit them and
  // the reader takes 0 → treat the peer as a singleton PP=1 group.
  uint32_t pp_world_size = 0;
  uint32_t pp_stage_idx = 0;
  uint32_t pp_group_id = 0;

  MSGPACK_DEFINE_MAP(segment_id, server_name, free_kv_blocks, last_snapshot_ms, healthy, future_free_kv_blocks,
                     waiting_reqs, running_reqs, pending_prefill_tokens, step_token_num, step_latency_us, pp_world_size,
                     pp_stage_idx, pp_group_id);
};

// DeepSeek-V4 per-rank SWA + compressor-state (c128/c4/c4-indexer) transfer
// targets for one decode attn-TP rank of one PP stage (runtime, no msgpack).
// All default to "disabled" so non-v4 / non-SWA requests behave exactly as
// before (dispatcher skips empty/negative fields). Index in
// DecodeStagePlacementLite::state_targets == decode_attn_tp_rank_in_group,
// parallel to kv_pool_base_va.
struct DecodeRankStateTargetLite {
  // SWA pool (block-addressed, same shape model as the main KV pool):
  //   target_va = swa_kv_pool_base_va + swa_block_id * swa_block_size.
  // swa_block_id is taken from DecodeTopologyLite::swa_kv_block_ids (shared
  // across ranks, carried once — symmetric with kv_block_ids).
  uint64_t swa_kv_pool_base_va = 0;
  // c128 compressor-state pool (slot-addressed):
  //   target_va = c128_state_base_va + decode_compressor_slot_id * c128_slot_stride_bytes.
  //   decode_compressor_slot_id < 0 => no compressor-state transfer for this rank.
  uint64_t c128_state_base_va = 0;
  int32_t decode_compressor_slot_id = -1;
  uint64_t c128_slot_stride_bytes = 0;
  // c4 / c4-indexer compressor-state pools (slot-addressed, structurally
  // identical to c128; reuse the same decode_compressor_slot_id):
  //   target_va = c4_state_base_va + decode_compressor_slot_id * c4_slot_stride_bytes.
  //   target_va = c4_indexer_state_base_va + decode_compressor_slot_id * c4_indexer_slot_stride_bytes.
  uint64_t c4_state_base_va = 0;
  uint64_t c4_slot_stride_bytes = 0;
  uint64_t c4_indexer_state_base_va = 0;
  uint64_t c4_indexer_slot_stride_bytes = 0;
};

// One decode PP stage's KV placement (runtime, no msgpack).
struct DecodeStagePlacementLite {
  uint32_t stage_idx = 0;
  uint32_t layer_lo = 0;
  uint32_t layer_hi = 0;
  uint32_t nextn_lo = 1;  // lo>hi means this stage holds no nextn layers
  uint32_t nextn_hi = 0;
  uint32_t node_layer_num = 0;
  std::string inference_addr;
  uint64_t block_size = 0;
  std::vector<uint64_t> kv_pool_base_va;  // index = decode_attn_tp_rank_in_group
  // DeepSeek-V4 SWA/compressor-state targets, index = decode_attn_tp_rank_in_group
  // (parallel to kv_pool_base_va). Empty when the model has no SWA/compressor
  // state to transfer (all non-v4 requests) — dispatcher then skips it.
  std::vector<DecodeRankStateTargetLite> state_targets;
  // Per-layer byte offsets of this stage's main KV inside ONE block, as a prefix
  // sum: size == node_layer_num + 1, layer_offsets[0] == 0, layer_offsets.back()
  // == block_size, and layer_offsets[i+1] - layer_offsets[i] is the byte size of
  // this stage's i-th LOCAL layer. Layers are laid out contiguously inside the
  // block (deepseek_v4_cache_layout.h), so any run of consecutive local layers is
  // still one contiguous byte range.
  //
  // This replaces DecodeTopologyLite::element_size for non-uniform models. DSv4's
  // per-layer KV size is driven by compress_ratios[global_layer] and takes three
  // distinct values (0 / 1024 / 41216 B on V4-Flash), so no single scalar stride
  // exists — not even within one stage. Empty means "uniform model / pre-table
  // peer": the dispatcher falls back to element_size.
  std::vector<uint64_t> layer_offsets;
};

// Full decode-cluster topology for one request (runtime, no msgpack).
struct DecodeTopologyLite {
  uint32_t attn_tp_decode = 0;
  uint32_t attn_dp_group_id = 0;
  // Uniform per-layer KV stride (block_size / node_layer_num), LEGACY path only.
  // 0 means "do not use": every stage carries its own DecodeStagePlacementLite::
  // layer_offsets prefix-sum table instead. Senders that can build the tables set
  // this to 0 on purpose — all element_size consumers are `!= 0`-guarded, so
  // zeroing it disables the uniform-stride addressing and its validators
  // (block_size % element_size, layers_in_block, cross-stage equality) in one go.
  uint64_t element_size = 0;
  uint32_t cached_block_count = 0;
  uint32_t decode_prefix_cache_offset = 0;
  std::vector<int> kv_block_ids;
  std::vector<DecodeStagePlacementLite> stages;

  // DeepSeek-V4 SWA logical block ids, shared across all attn-TP ranks of the
  // request (symmetric with kv_block_ids — physical bases live per-rank in
  // DecodeStagePlacementLite::state_targets). Empty when no SWA transfer.
  std::vector<int> swa_kv_block_ids;
  // FA-global block indexes corresponding one-to-one with swa_kv_block_ids.
  // The Decode list is compact after window trimming, so dispatchers must
  // match by these indexes instead of indexing the list with an FA offset.
  std::vector<uint32_t> swa_block_idx_offsets;
  // Number of leading SWA blocks that hit the prefix cache on Decode (shared,
  // content-fixed). Prefill dispatcher skips writing these — symmetric with FA's
  // cached_block_count — so it doesn't overwrite SWA KV another request is
  // actively decoding from. 0 = no skip.
  uint32_t swa_cached_block_count = 0;

  // DeepSeek-V4 PP cross-stage compressor slot (chief-authority). The entry decode
  // node reserves ONE slot K per request on its local compressor pool and every PP
  // stage must ADOPT the same K (Prefill RDMA-writes each stage's compressor state to
  // slot K). This scalar carries K to the remote PP-worker decode executor via the
  // ScheduleOutput wire — it is the ONLY channel that reaches the worker, because the
  // per-stage state_targets slot lives in the Prefill-bound topology and is never
  // populated on the decode InferRequest's own topology. Stamped at kv-done
  // (PdV2DecodeHook::UpdateAsyncResult) once the async reserve has resolved K. -1 =
  // no compressor / non-pd_v2 → worker falls back to plain free-list Alloc.
  int32_t pd_v2_compressor_slot = -1;

  bool empty() const { return stages.empty(); }
};

// Node-local layer count: main [lower,upper] plus nextn when the range is valid.
inline uint32_t ComputeNodeLayerNum(int16_t lower, int16_t upper, int16_t nextn_lo, int16_t nextn_hi) {
  uint32_t n = 0;
  if (lower >= 0 && upper >= lower) {
    n += static_cast<uint32_t>(upper - lower + 1);
  }
  if (nextn_lo >= 0 && nextn_hi >= nextn_lo) {
    n += static_cast<uint32_t>(nextn_hi - nextn_lo + 1);
  }
  return n;
}

// Prefill-side per-request metrics shipped back to Decode on completion, so the Decode
// access log can attribute the disaggregation cost end-to-end without an offline join.
// All durations are computed on the Prefill node from its OWN monotonic clock (queue /
// compute / send-tail segments of Prefill residency) — they are deltas, never cross-node
// absolute timestamps, which would be meaningless given per-process clock epochs.
struct PdPrefillMetrics {
  int32_t prefix_cache_hit_tokens = 0;  // prefix cache hit on the Prefill node (the real one)
  uint64_t queue_us = 0;                // Prefill 排队: scheduled - arrive
  uint64_t compute_us = 0;              // Prefill 计算: finish - scheduled
  uint64_t send_us = 0;                 // Prefill 收尾: send - finish (barrier ack + sampler drain)

  // DeepSeek-V4 PP cross-stage: the chief-authority compressor slot reserved for this
  // request on the entry decode node (see DecodeTopologyLite::pd_v2_compressor_slot).
  // Piggy-backed on the completion metrics so the Decode hook can stamp it onto the
  // request's topology at kv-done, propagating K to the remote PP worker. -1 = none.
  int32_t decode_compressor_slot = -1;

  // MTP / DSpark draft tokens Prefill proposed after its first token (spec_state.draft_tokens.mtp
  // of the finishing step). Not a metric: it rides here, like decode_compressor_slot, so the
  // completion callback keeps its signature. The Decode hook verifies them on its first step
  // instead of starting speculation one step late. Empty when Prefill runs no draft head.
  std::vector<int> draft_tokens;
};

// Fired from the connector engine (Decode) side when a Submit'd request
// finishes. The callback receives the token(s) Prefill sampled (Decode pins
// max_new_tokens to 1, so normally exactly one) so the Decode hook can splice them
// into req->output_tokens before re-entering EDS; draft tokens ride on
// `prefill_metrics.draft_tokens`.
// `generated_tokens` is empty unless status == kOk.
// `prefill_metrics` carries Prefill-side timing/prefix-cache for the access log.
// `prefill_peer` is the selected peer Prefill engine's server_name (empty for local prefill).
// `ctx` is the opaque pointer passed to SubmitPrefillRequest.
using PdRequestCompleteCb = void (*)(uint64_t req_id, PdCompleteStatus status, const std::vector<int>& generated_tokens,
                                     const PdPrefillMetrics& prefill_metrics, const std::string& prefill_peer,
                                     void* ctx);

// Fired by the Prefill-side connector when a PrefillRequest is received
// from a Decode peer. The callback (PdV2PrefillIntakeWrapper) builds a
// minimal InferRequest from the carried sampling config + input_tokens
// and submits it to Prefill EDS with infer_stage=kContext and
// max_new_tokens = sampling.max_new_tokens (already pinned to 1 by the
// Decode hook).
//
// decode_engine_inference_addr is the per-node key the connector remembers
// for reverse-routing the eventual prefill_complete back. It's the only
// sender-identity field — no separate
// hash uint64 (server_name is already globally unique within a cluster).
struct IncomingPrefillRequest {
  // Mooncake server_name of the originating Decode engine; used both as
  // the per-sender disambiguation key for concurrent req_ids and as the
  // reverse-route target for replies.
  std::string decode_engine_inference_addr;
  uint64_t req_id;
  std::vector<int> input_tokens;
  // Pointer to the wire SamplingConfigWire owned by the connector for the
  // duration of the callback. PrefillIntakeWrapper casts and translates to
  // ksana_llm::SamplingConfig. Opaque to keep public/ free of wire/ deps.
  const void* sampling_config_wire = nullptr;
  // Pointer to the wire DecodeTopology owned by the connector for the
  // duration of the callback.
  const void* decode_topology_wire = nullptr;
  std::vector<int> kv_block_ids;
  // DeepSeek-V4 SWA block ids (full request span, shared across attn-TP ranks),
  // moved off PrefillStagePayload. Empty for non-v4 / non-SWA requests → the
  // Prefill hook skips SWA/compressor-state transfer. Per-rank physical SWA and
  // compressor bases live in the DecodeTopology stages' state_targets.
  std::vector<int> swa_kv_block_ids;
  std::vector<uint32_t> swa_block_idx_offsets;
};

using PdIncomingReqCb = void (*)(const IncomingPrefillRequest& req, void* ctx);

}  // namespace pd_v2
}  // namespace ksana_llm
