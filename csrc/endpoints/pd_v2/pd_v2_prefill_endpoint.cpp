/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "endpoints/pd_v2/pd_v2_prefill_endpoint.h"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "endpoints/local/local_endpoint.h"
#include "pd_v2/prefill/pd_v2_kv_dispatcher.h"
#include "pd_v2/public/pd_v2_debug_utils.h"
#include "pd_v2/wire/prefill_request_wire.h"
#include "pd_v2/wire/sampling_config_wire.h"
#include "utils/logger.h"
#include "utils/request.h"
#include "utils/waiter.h"

namespace ksana_llm {
namespace pd_v2 {

namespace {

SamplingConfig WireToSamplingConfig(const SamplingConfigWire& w) {
  SamplingConfig sc;
  sc.topk = w.topk;
  sc.topp = w.topp;
  sc.temperature = w.temperature;
  sc.repetition_penalty = w.repetition_penalty;
  sc.max_new_tokens = w.max_new_tokens;
  sc.stop_token_ids.assign(w.stop_token_ids.begin(), w.stop_token_ids.end());
  sc.stop_strings = w.stop_strings;
  // Prefill must return generated tokens intact to Decode; Decode owns stop trimming and matched_stop.
  sc.no_stop_trim = true;
  sc.include_stop_str_in_output = true;
  sc.ignore_eos = w.ignore_eos;
  sc.json_schema = w.json_schema;
  sc.regex = w.regex;
  sc.grammar = w.grammar;
  sc.structural_tag = w.structural_tag;
  sc.enable_structured_output = w.enable_structured_output;
  sc.enable_thinking = w.enable_thinking;
  sc.ptp_token_num = w.ptp_token_num;
  return sc;
}

}  // namespace

PdV2PrefillEndpoint::PdV2PrefillEndpoint(Deps deps) : deps_(std::move(deps)) {
  PdV2PrefillCompletion::Deps completion_deps;
  completion_deps.connector = deps_.connector;
  completion_deps.snapshot_fn = deps_.snapshot_fn;
  completion_deps.expected_local_barrier_reports = deps_.prefill_attn_tp == 0 ? 1 : deps_.prefill_attn_tp;
  completion_deps.overall_timeout = deps_.overall_timeout;
  completion_deps.on_kv_settled_fn = deps_.on_kv_settled_fn;
  completion_ = std::make_shared<PdV2PrefillCompletion>(std::move(completion_deps));

  if (deps_.local_endpoint == nullptr) {
    KLLM_LOG_ERROR << "PdV2PrefillEndpoint: local_endpoint is null";
  }
  if (deps_.connector == nullptr) {
    KLLM_LOG_ERROR << "PdV2PrefillEndpoint: connector is null";
  }
}

PdV2PrefillEndpoint::~PdV2PrefillEndpoint() = default;

void PdV2PrefillEndpoint::Register() {
  if (deps_.connector == nullptr) return;
  deps_.connector->RegisterIncomingHook(&PdV2PrefillEndpoint::OnIncomingTrampoline, this);
}

void PdV2PrefillEndpoint::OnIncomingTrampoline(const IncomingPrefillRequest& req, void* ctx) {
  auto* self = static_cast<PdV2PrefillEndpoint*>(ctx);
  if (self == nullptr) return;
  self->OnIncoming(req);
}

void PdV2PrefillEndpoint::OnIncoming(const IncomingPrefillRequest& req) {
  if (deps_.local_endpoint == nullptr || deps_.connector == nullptr) {
    KLLM_LOG_ERROR << "PdV2PrefillEndpoint::OnIncoming: missing deps, drop req_id=" << req.req_id;
    return;
  }

  auto reject = [this, &req]() {
    PeerHealth health;
    if (deps_.snapshot_fn) {
      health = deps_.snapshot_fn();
    } else {
      health.healthy = true;
    }
    deps_.connector->SendPrefillComplete(req.decode_engine_inference_addr, req.req_id, PdCompleteStatus::kFailed,
                                         /*generated_tokens=*/{}, health, /*prefill_metrics=*/{});
  };

  const DecodeTopology* topo_wire = static_cast<const DecodeTopology*>(req.decode_topology_wire);
  // Decode always sends at least one stage, so an empty topology means a
  // mixed-version peer (pre-PP frame without decode_topology) or a malformed
  // frame. Admitting it would prefill normally but write no KV, leaving Decode
  // to attend over stale pool bytes.
  if (topo_wire == nullptr || topo_wire->stages.empty()) {
    KLLM_LOG_ERROR << "PdV2PrefillEndpoint::OnIncoming: empty decode topology"
                   << " req_id=" << req.req_id << " peer=" << req.decode_engine_inference_addr
                   << " (mixed-version Decode or malformed PrefillRequest); rejecting with kFailed";
    reject();
    return;
  }

  const uint32_t attn_tp = topo_wire->attn_tp_decode != 0 ? topo_wire->attn_tp_decode : 1;
  const bool has_swa = !req.swa_kv_block_ids.empty();
  const bool has_state = std::any_of(topo_wire->stages.begin(), topo_wire->stages.end(), [](const auto& stage) {
    return std::any_of(stage.state_targets.begin(), stage.state_targets.end(), [](const auto& state) {
      return state.decode_compressor_slot_id >= 0;
    });
  });
  const bool use_replica_route = has_swa || has_state;
  if (!use_replica_route && deps_.prefill_attn_tp > 0 && attn_tp > deps_.prefill_attn_tp) {
    KLLM_LOG_ERROR << "PdV2PrefillEndpoint::OnIncoming: FA-only rank-sharded topology requires d_attn_tp <= p_attn_tp"
                   << " req_id=" << req.req_id << " d_attn_tp=" << attn_tp
                   << " p_attn_tp=" << deps_.prefill_attn_tp;
    reject();
    return;
  }

  if (req.sampling_config_wire == nullptr) {
    KLLM_LOG_ERROR << "PdV2PrefillEndpoint::OnIncoming: null sampling_config_wire, drop req_id=" << req.req_id;
    return;
  }
  const auto* wire_sc = static_cast<const SamplingConfigWire*>(req.sampling_config_wire);

  auto request =
      std::make_shared<Request>(static_cast<int64_t>(req.req_id), req.input_tokens, WireToSamplingConfig(*wire_sc));

  const std::string peer_addr = req.decode_engine_inference_addr;

  // 确认tokens已经全部返回后，调用回调函数
  request->waiter = std::make_shared<Waiter>(/*num_wait=*/1, completion_->MakeRequestFinishedCallback(req.req_id));

  // ===== PD 接收后 (P接收后 / Prefill 收到 PrefillRequest 并解析出 topology) 详细日志 =====
  KLLM_LOG_DEBUG << "[PD-DUMP][P接收后] req=" << req.req_id << " peer=" << peer_addr << " input_tokens("
                 << Vector2Str(req.input_tokens) << ") stages=" << topo_wire->stages.size()
                 << " attn_dp_group_id=" << topo_wire->attn_dp_group_id << " kv_block_ids=" << req.kv_block_ids.size()
                 << " swa_kv_block_ids=" << req.swa_kv_block_ids.size()
                 << " swa_cached_block_count=" << topo_wire->swa_cached_block_count
                 << " max_new_tokens=" << wire_sc->max_new_tokens;

  request->is_pd_v2_prefill = true;
  request->pd_v2_decode_topology = topo_wire->ToLite();
  request->pd_v2_decode_topology.kv_block_ids = req.kv_block_ids;
  // DeepSeek-V4 SWA block ids ride IncomingPrefillRequest (off the wire
  // DecodeTopology, which carries only per-rank state_targets + the shared
  // swa_cached_block_count). Fold onto the topology-lite for the dispatcher.
  request->pd_v2_decode_topology.swa_kv_block_ids = req.swa_kv_block_ids;
  request->pd_v2_decode_topology.swa_block_idx_offsets = req.swa_block_idx_offsets;

  if (deps_.connector != nullptr) {
    auto* connector_raw = deps_.connector.get();
    const uint64_t req_id_capture = req.req_id;
    request->pd_v2_on_destroy = [connector_raw, req_id_capture]() { connector_raw->Release(req_id_capture); };
  }

  // 在alive map 中绑定 Request 和 调用回调函数，回调函数会先查询请求是否活着然后
  // 调用回调
  const uint32_t pp_ws = deps_.prefill_pp_world_size == 0 ? 1 : deps_.prefill_pp_world_size;
  const uint32_t p_attn_tp = deps_.prefill_attn_tp == 0 ? 1 : deps_.prefill_attn_tp;
  const uint32_t expected_local_reports =
      use_replica_route ? ReplicaActiveSourceCount(p_attn_tp, attn_tp) : attn_tp;
  completion_->Admit(req.req_id, request, peer_addr, pp_ws, expected_local_reports);

  Status submit_status = deps_.local_endpoint->SubmitAsync(request);
  if (!submit_status.OK()) {
    KLLM_LOG_ERROR << "PdV2PrefillEndpoint::OnIncoming SubmitAsync failed req_id=" << req.req_id
                   << " err=" << submit_status.GetMessage();
    request->finish_status = submit_status;
    if (request->waiter) {
      request->waiter->Notify();
    }
    return;
  }

  KLLM_LOG_DEBUG << "PdV2PrefillEndpoint admitted req_id=" << req.req_id << " tokens=" << req.input_tokens.size()
                 << " max_new_tokens=" << wire_sc->max_new_tokens;
}

void PdV2PrefillEndpoint::OnBarrierDone(int64_t req_id, uint8_t status,
                                         uint32_t expected_local_barrier_reports) {
  completion_->OnBarrierDone(req_id, status, expected_local_barrier_reports);
}

void PdV2PrefillEndpoint::OnWorkerKvDone(uint64_t req_id, uint32_t node_rank, uint8_t status) {
  completion_->OnWorkerKvDone(req_id, node_rank, status);
}

size_t PdV2PrefillEndpoint::NumIncomingAdmittedForTest() const { return completion_->NumAdmittedForTest(); }

size_t PdV2PrefillEndpoint::NumCompletedForTest() const { return completion_->NumCompletedForTest(); }

size_t PdV2PrefillEndpoint::NumAliveForTest() const { return completion_->NumAliveForTest(); }

}  // namespace pd_v2
}  // namespace ksana_llm
