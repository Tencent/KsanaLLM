/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>

#include "endpoints/pd_v2/pd_v2_prefill_completion.h"
#include "pd_v2/public/pd_v2_connector.h"
#include "pd_v2/public/pd_v2_types.h"

namespace ksana_llm {

class LocalEndpoint;

namespace pd_v2 {

// Prefill-side admission: IncomingPrefillRequest → Request →
// LocalEndpoint::SubmitAsync → ModelDriver::Enqueue.
class PdV2PrefillEndpoint {
 public:
  struct Deps {
    std::shared_ptr<LocalEndpoint> local_endpoint = nullptr;
    std::shared_ptr<PdV2ConnectorInterface> connector = nullptr;
    std::function<PeerHealth()> snapshot_fn = {};
    // 本 P 部署每个 attention-DP 组内的 TP 大小。
    uint32_t prefill_attn_tp = 0;
    uint32_t prefill_pp_world_size = 1;
    std::chrono::milliseconds overall_timeout{std::chrono::milliseconds::max()};
    // Forwarded to PdV2PrefillCompletion::Deps::on_kv_settled_fn; same contract
    // (at most once as dedup only; an unknown req_id is allowed).
    std::function<void(uint64_t req_id)> on_kv_settled_fn = {};
  };

  explicit PdV2PrefillEndpoint(Deps deps);
  ~PdV2PrefillEndpoint();

  PdV2PrefillEndpoint(const PdV2PrefillEndpoint&) = delete;
  PdV2PrefillEndpoint& operator=(const PdV2PrefillEndpoint&) = delete;

  void Register();

  static void OnIncomingTrampoline(const IncomingPrefillRequest& req, void* ctx);
  void OnIncoming(const IncomingPrefillRequest& req);

  void OnBarrierDone(int64_t req_id, uint8_t status, uint32_t expected_local_barrier_reports = 0);
  void OnWorkerKvDone(uint64_t req_id, uint32_t node_rank, uint8_t status);

  size_t NumIncomingAdmittedForTest() const;
  size_t NumCompletedForTest() const;
  size_t NumAliveForTest() const;

 private:
  Deps deps_;
  std::shared_ptr<PdV2PrefillCompletion> completion_;
};

}  // namespace pd_v2
}  // namespace ksana_llm
