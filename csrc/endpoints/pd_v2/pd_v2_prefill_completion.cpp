/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "endpoints/pd_v2/pd_v2_prefill_completion.h"

#include <chrono>
#include <thread>

#include "profiler/reporter.h"
#include "profiler/timer.h"
#include "utils/logger.h"
#include "utils/request.h"
#include "utils/status.h"
#include "utils/waiter.h"

namespace ksana_llm {
namespace pd_v2 {

PdV2PrefillCompletion::PdV2PrefillCompletion(Deps deps)
    : deps_(std::move(deps)), state_(std::make_shared<SharedState>()) {
  running_.store(true, std::memory_order_release);
  timeout_thread_ = std::thread([this] {
    while (running_.load(std::memory_order_acquire)) {
      SweepTimeouts();
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  });
}

PdV2PrefillCompletion::~PdV2PrefillCompletion() {
  running_.store(false, std::memory_order_release);
  if (timeout_thread_.joinable()) timeout_thread_.join();
}

std::function<void()> PdV2PrefillCompletion::MakeRequestFinishedCallback(uint64_t req_id) const {
  std::weak_ptr<SharedState> state_weak = state_;
  std::shared_ptr<PdV2ConnectorInterface> connector = deps_.connector;
  std::function<PeerHealth()> snapshot_fn = deps_.snapshot_fn;
  return
      [state_weak, connector, snapshot_fn, req_id]() { OnRequestFinished(state_weak, connector, snapshot_fn, req_id); };
}

void PdV2PrefillCompletion::Admit(uint64_t req_id, const std::shared_ptr<Request>& request,
                                  const std::string& peer_addr, uint32_t expected_node_reports,
                                  uint32_t expected_local_barrier_reports) {
  std::lock_guard<std::mutex> lk(state_->mu);
  PendingEntry entry;
  entry.request = request;
  entry.peer_addr = peer_addr;
  entry.expected_node_reports = expected_node_reports == 0 ? 1 : expected_node_reports;
  entry.expected_local_barrier_reports = expected_local_barrier_reports == 0 ? 1 : expected_local_barrier_reports;
  entry.admit_time = std::chrono::steady_clock::now();
  if (deps_.is_entry && deps_.on_kv_settled_fn) {
    KvSettleEntry settle;
    settle.expected_local = entry.expected_local_barrier_reports;
    settle.expected_nodes = entry.expected_node_reports;
    settle.admit_time = entry.admit_time;
    state_->kv_settle[req_id] = std::move(settle);
  }
  state_->alive[req_id] = std::move(entry);
  ++state_->num_admitted;
}

bool PdV2PrefillCompletion::AdvanceKvSettleOnLocalBarrierUnlocked(uint64_t req_id) {
  auto it = state_->kv_settle.find(req_id);
  if (it == state_->kv_settle.end()) return false;
  auto& e = it->second;
  ++e.received_local;
  if (e.received_local >= e.expected_local) {
    e.reported_nodes.insert(kEntryNodeRank);
  }
  if (e.reported_nodes.size() < e.expected_nodes) return false;
  state_->kv_settle.erase(it);
  return true;
}

bool PdV2PrefillCompletion::AdvanceKvSettleOnWorkerUnlocked(uint64_t req_id, uint32_t node_rank) {
  auto it = state_->kv_settle.find(req_id);
  if (it == state_->kv_settle.end()) return false;
  auto& e = it->second;
  if (node_rank == kEntryNodeRank || node_rank >= e.expected_nodes) return false;
  if (!e.reported_nodes.insert(node_rank).second) return false;
  if (e.reported_nodes.size() < e.expected_nodes) return false;
  state_->kv_settle.erase(it);
  return true;
}

void PdV2PrefillCompletion::SweepKvSettleTimeouts() {
  struct TimedOut {
    uint64_t req_id;
    bool deadline_started;
    uint32_t local_received;
    uint32_t local_expected;
    uint32_t node_received;
    uint32_t node_expected;
  };
  std::vector<TimedOut> timed_out_entries;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    const auto now = std::chrono::steady_clock::now();
    const auto since = [now](std::chrono::steady_clock::time_point t) {
      return std::chrono::duration_cast<std::chrono::milliseconds>(now - t);
    };
    for (auto& [req_id, e] : state_->kv_settle) {
      const bool timed_out = e.deadline_started ? (since(e.deadline_time) >= deps_.kv_done_timeout)
                                                : (since(e.admit_time) >= deps_.overall_timeout);
      if (!timed_out || e.timeout_logged) continue;
      e.timeout_logged = true;
      timed_out_entries.push_back({req_id, e.deadline_started, e.received_local, e.expected_local,
                                   static_cast<uint32_t>(e.reported_nodes.size()), e.expected_nodes});
    }
  }
  for (const auto& entry : timed_out_entries) {
    REPORT_COUNTER(
        entry.deadline_started ? "pd_v2_kv_settle_timeout_kv_done_num" : "pd_v2_kv_settle_timeout_overall_num", 1);
    KLLM_LOG_ERROR << "PdV2PrefillCompletion: kv-settle " << (entry.deadline_started ? "kv-done" : "overall")
                   << " timeout req_id=" << entry.req_id << " local_barrier=" << entry.local_received << "/"
                   << entry.local_expected << " node_reports=" << entry.node_received << "/" << entry.node_expected
                   << ", retaining source resources until all transfer barriers settle";
  }
}

void PdV2PrefillCompletion::MaybeMarkNodeDone(PendingEntry* entry, uint8_t status) {
  if (status != 0) {
    entry->barrier_status = PdCompleteStatus::kFailed;
  }
  if (!entry->local_barrier_done) {
    entry->local_barrier_done = true;
    entry->reported_nodes.insert(kEntryNodeRank);
  }
  if (entry->reported_nodes.size() >= entry->expected_node_reports) {
    entry->barrier_done = true;
  }
}

void PdV2PrefillCompletion::OnBarrierDone(int64_t req_id, uint8_t status,
                                           uint32_t expected_local_barrier_reports) {
  if (deps_.is_entry && deps_.on_kv_settled_fn) {
    bool settled = false;
    {
      std::lock_guard<std::mutex> lk(state_->mu);
      settled = AdvanceKvSettleOnLocalBarrierUnlocked(static_cast<uint64_t>(req_id));
    }
    if (settled) deps_.on_kv_settled_fn(static_cast<uint64_t>(req_id));
  }

  std::shared_ptr<Request> request;
  std::string peer_addr;
  PdCompleteStatus final_status = PdCompleteStatus::kOk;
  std::vector<int> final_tokens;
  bool ready = false;
  bool report_worker = false;
  uint8_t worker_status = 0;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    auto it = state_->alive.find(static_cast<uint64_t>(req_id));
    if (it == state_->alive.end()) {
      if (!deps_.is_entry) {
        if (state_->reported_reqs.count(static_cast<uint64_t>(req_id)) != 0) {
          KLLM_LOG_WARNING << "PdV2PrefillCompletion::OnBarrierDone: req_id " << req_id
                           << " already reported to entry; dropping late barrier-done status="
                           << static_cast<int>(status);
          return;
        }
        PendingEntry entry;
        entry.expected_node_reports = 1;
        entry.expected_local_barrier_reports = expected_local_barrier_reports == 0
                                                   ? deps_.expected_local_barrier_reports
                                                   : expected_local_barrier_reports;
        entry.admit_time = std::chrono::steady_clock::now();
        // A worker has no sampler gate (no waiter), so its first local barrier report —
        // emitted at forward's last layer, i.e. compute-finish — arms the KV-done window.
        // Otherwise only overall_timeout would ever apply here.
        entry.kv_deadline_time = entry.admit_time;
        entry.kv_deadline_started = true;
        it = state_->alive.emplace(static_cast<uint64_t>(req_id), std::move(entry)).first;
        ++state_->num_admitted;
      } else {
        KLLM_LOG_WARNING << "PdV2PrefillCompletion::OnBarrierDone: req_id " << req_id
                         << " not in alive (already completed or never admitted)";
        return;
      }
    }
    auto& entry = it->second;
    if (expected_local_barrier_reports > 0 && entry.expected_local_barrier_reports != expected_local_barrier_reports) {
      KLLM_LOG_ERROR << "PdV2PrefillCompletion::OnBarrierDone: inconsistent local expected count req_id=" << req_id
                     << " current=" << entry.expected_local_barrier_reports
                     << " incoming=" << expected_local_barrier_reports;
      entry.barrier_status = PdCompleteStatus::kFailed;
    }
    ++entry.received_local_barrier_reports;
    if (status != 0) {
      entry.barrier_status = PdCompleteStatus::kFailed;
    }
    KLLM_LOG_INFO << "PdV2PrefillCompletion::OnBarrierDone: req_id=" << req_id
                  << " local_received=" << entry.received_local_barrier_reports
                  << " local_expected=" << entry.expected_local_barrier_reports
                  << " incoming_status=" << static_cast<int>(status);
    if (entry.received_local_barrier_reports >= entry.expected_local_barrier_reports) {
      if (!deps_.is_entry) {
        report_worker = MarkReportedUnlocked(state_.get(), static_cast<uint64_t>(req_id));
        worker_status = (entry.barrier_status == PdCompleteStatus::kOk) ? 0 : 1;
        entry.local_barrier_done = true;
        state_->alive.erase(it);
        ++state_->num_completed;
      } else {
        MaybeMarkNodeDone(&entry, status);
        ready = TryCompleteUnlocked(state_.get(), static_cast<uint64_t>(req_id), &request, &peer_addr, &final_status,
                                    &final_tokens);
      }
    }
  }
  if (report_worker && deps_.report_kv_done_fn) {
    deps_.report_kv_done_fn(static_cast<uint64_t>(req_id), worker_status);
  }
  if (ready) {
    DoSendPrefillComplete(deps_.connector, deps_.snapshot_fn, request, peer_addr, final_status, std::move(final_tokens),
                          static_cast<uint64_t>(req_id));
  }
}

void PdV2PrefillCompletion::OnWorkerKvDone(uint64_t req_id, uint32_t node_rank, uint8_t status) {
  if (deps_.is_entry && deps_.on_kv_settled_fn && status != kKvDoneFailedNotSettled) {
    bool settled = false;
    {
      std::lock_guard<std::mutex> lk(state_->mu);
      settled = AdvanceKvSettleOnWorkerUnlocked(req_id, node_rank);
    }
    if (settled) deps_.on_kv_settled_fn(req_id);
  }

  std::shared_ptr<Request> request;
  std::string peer_addr;
  PdCompleteStatus final_status = PdCompleteStatus::kOk;
  std::vector<int> final_tokens;
  bool ready = false;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    auto it = state_->alive.find(req_id);
    if (it == state_->alive.end()) {
      KLLM_LOG_WARNING << "PdV2PrefillCompletion::OnWorkerKvDone: req_id " << req_id << " from node_rank " << node_rank
                       << " not in alive";
      return;
    }
    auto& entry = it->second;
    if (node_rank == kEntryNodeRank || node_rank >= entry.expected_node_reports) {
      KLLM_LOG_ERROR << "PdV2PrefillCompletion::OnWorkerKvDone: req_id=" << req_id << " invalid node_rank " << node_rank
                     << " (expected 1.." << entry.expected_node_reports - 1 << "), ignored";
      return;
    }
    if (!entry.reported_nodes.insert(node_rank).second) {
      KLLM_LOG_WARNING << "PdV2PrefillCompletion::OnWorkerKvDone: duplicated kv-done req_id=" << req_id
                       << " node_rank=" << node_rank << " status=" << static_cast<int>(status) << ", ignored";
      return;
    }
    if (status != 0) {
      entry.barrier_status = PdCompleteStatus::kFailed;
    }
    if (entry.reported_nodes.size() >= entry.expected_node_reports) {
      entry.barrier_done = true;
    }
    ready = TryCompleteUnlocked(state_.get(), req_id, &request, &peer_addr, &final_status, &final_tokens);
  }
  if (ready) {
    DoSendPrefillComplete(deps_.connector, deps_.snapshot_fn, request, peer_addr, final_status, std::move(final_tokens),
                          req_id);
  }
}

void PdV2PrefillCompletion::SweepTimeouts() {
  if (deps_.is_entry && deps_.on_kv_settled_fn) {
    SweepKvSettleTimeouts();
  }
  std::vector<uint64_t> timed_out;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    const auto now = std::chrono::steady_clock::now();
    for (auto& kv : state_->alive) {
      const auto& e = kv.second;
      // Once compute has finished (tokens_ready), the KV-done aggregation window
      // runs from compute-finish. Before that, only the generous absolute
      // backstop from admit applies — so a long queue/compute does not get
      // spuriously failed while still legitimately in flight.
      // Compare in milliseconds: promoting a milliseconds::max() timeout to the
      // clock's nanoseconds overflows and would time every entry out at once.
      const auto since = [now](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(now - t);
      };
      const bool timed_out_flag = e.kv_deadline_started ? (since(e.kv_deadline_time) >= deps_.kv_done_timeout)
                                                        : (since(e.admit_time) >= deps_.overall_timeout);
      if (timed_out_flag && !e.timeout_reported) {
        timed_out.push_back(kv.first);
      }
    }
  }
  for (uint64_t req_id : timed_out) {
    std::shared_ptr<Request> request;
    std::string peer_addr;
    PdCompleteStatus final_status = PdCompleteStatus::kFailed;
    std::vector<int> final_tokens;
    bool ready = false;
    bool report_worker = false;
    bool kv_deadline_started = false;
    bool tokens_ready = false;
    uint32_t local_received = 0;
    uint32_t local_expected = 0;
    uint32_t node_received = 0;
    uint32_t node_expected = 0;
    std::string missing_nodes;
    {
      std::lock_guard<std::mutex> lk(state_->mu);
      auto it = state_->alive.find(req_id);
      if (it == state_->alive.end()) continue;
      auto& entry = it->second;
      kv_deadline_started = entry.kv_deadline_started;
      tokens_ready = entry.tokens_ready;
      local_received = entry.received_local_barrier_reports;
      local_expected = entry.expected_local_barrier_reports;
      node_received = static_cast<uint32_t>(entry.reported_nodes.size());
      node_expected = entry.expected_node_reports;
      for (uint32_t r = 0; r < node_expected; ++r) {
        if (entry.reported_nodes.count(r) == 0) {
          missing_nodes += (missing_nodes.empty() ? "" : ",") + std::to_string(r);
        }
      }
      entry.barrier_status = PdCompleteStatus::kFailed;
      entry.timeout_reported = true;
      if (!deps_.is_entry) {
        report_worker = true;
        ready = true;
      } else {
        entry.barrier_done = true;
        entry.tokens_ready = true;
        ready = TryCompleteUnlocked(state_.get(), req_id, &request, &peer_addr, &final_status, &final_tokens);
      }
    }
    if (!ready) continue;
    REPORT_COUNTER(kv_deadline_started ? "pd_v2_prefill_completion_timeout_kv_done_num"
                                       : "pd_v2_prefill_completion_timeout_overall_num",
                   1);
    KLLM_LOG_WARNING << "PdV2PrefillCompletion: " << (kv_deadline_started ? "kv-done" : "overall")
                     << " timeout req_id=" << req_id << " is_entry=" << deps_.is_entry
                     << " tokens_ready=" << tokens_ready << " local_barrier=" << local_received << "/" << local_expected
                     << " node_reports=" << node_received << "/" << node_expected << " missing_node_ranks=["
                     << missing_nodes << "]";
    if (deps_.is_entry) {
      DoSendPrefillComplete(deps_.connector, deps_.snapshot_fn, request, peer_addr, final_status,
                            std::move(final_tokens), req_id);
    } else if (report_worker && deps_.report_kv_done_fn) {
      deps_.report_kv_done_fn(req_id, kKvDoneFailedNotSettled);
    }
  }
}

bool PdV2PrefillCompletion::MarkReportedUnlocked(SharedState* state, uint64_t req_id) {
  if (!state->reported_reqs.insert(req_id).second) return false;
  state->reported_order.push_back(req_id);
  if (state->reported_order.size() > kMaxReportedReqs) {
    state->reported_reqs.erase(state->reported_order.front());
    state->reported_order.pop_front();
  }
  return true;
}

bool PdV2PrefillCompletion::TryCompleteUnlocked(SharedState* state, uint64_t req_id,
                                                std::shared_ptr<Request>* out_request, std::string* out_peer_addr,
                                                PdCompleteStatus* out_status, std::vector<int>* out_tokens) {
  auto it = state->alive.find(req_id);
  if (it == state->alive.end()) return false;
  auto& entry = it->second;
  if (!entry.tokens_ready || !entry.barrier_done) return false;
  *out_request = entry.request;
  *out_peer_addr = entry.peer_addr;
  if (entry.token_status != PdCompleteStatus::kOk || entry.barrier_status != PdCompleteStatus::kOk) {
    *out_status = PdCompleteStatus::kFailed;
  } else {
    *out_status = PdCompleteStatus::kOk;
  }
  *out_tokens = std::move(entry.tokens);
  state->alive.erase(it);
  ++state->num_completed;
  return true;
}

void PdV2PrefillCompletion::DoSendPrefillComplete(std::shared_ptr<PdV2ConnectorInterface> connector,
                                                  const std::function<PeerHealth()>& snapshot_fn,
                                                  const std::shared_ptr<Request>& request, const std::string& peer_addr,
                                                  PdCompleteStatus status, std::vector<int> tokens, uint64_t req_id) {
  // Prefill-side data shipped back to Decode with the completion. This is the single completion
  // chokepoint — OnRequestFinished and OnBarrierDone both funnel here once per request — so
  // everything read from the request is gathered in this one block.
  //
  // Failure policy: tokens and draft tokens only travel on kOk (Decode drops both otherwise).
  // Timing and prefix-cache numbers are sent for every status so Decode's access log can show
  // where a failed request spent its Prefill time; a stage that never started reports 0.
  // Durations are Prefill-clock deltas (no cross-node comparison): the three consecutive
  // segments of Prefill residency, arrive → scheduled → finish → send.
  PdPrefillMetrics prefill_metrics;
  if (request != nullptr) {
    if (status == PdCompleteStatus::kOk) {
      std::lock_guard<std::mutex> ol(request->output_mutex);
      if (tokens.empty()) {
        tokens = request->output_tokens;
      }
      prefill_metrics.draft_tokens = request->pd_v2_prefill_draft_tokens;
    }

    prefill_metrics.prefix_cache_hit_tokens = request->prefix_cache_hit_tokens;
    const uint64_t arrive = request->timestamp_in_us;
    const uint64_t scheduled = request->scheduled_time_us.load();
    const uint64_t finish = request->finish_time_us.load();
    const uint64_t now = ProfileTimer::GetCurrentTimeInUs();
    auto delta = [](uint64_t end, uint64_t start) -> uint64_t {
      return (end && start && end >= start) ? end - start : 0;
    };
    prefill_metrics.queue_us = delta(scheduled, arrive);    // 等待: 排队
    prefill_metrics.compute_us = delta(finish, scheduled);  // 计算: prefill forward
    prefill_metrics.send_us = delta(now, finish);           // 发送/收尾: barrier ack + sampler drain
  }

  PeerHealth health;
  if (snapshot_fn) {
    health = snapshot_fn();
  } else {
    health.healthy = (status == PdCompleteStatus::kOk);
  }
  if (connector != nullptr) {
    Status s = connector->SendPrefillComplete(peer_addr, req_id, status, tokens, health, prefill_metrics);
    if (!s.OK()) {
      KLLM_LOG_WARNING << "PdV2PrefillCompletion SendPrefillComplete failed req_id=" << req_id
                       << " err=" << s.GetMessage();
    } else {
      KLLM_LOG_DEBUG << "PdV2PrefillCompletion completed req_id=" << req_id << " status=" << static_cast<int>(status)
                     << " tokens=" << tokens.size();
    }
  }
}

void PdV2PrefillCompletion::OnRequestFinished(std::weak_ptr<SharedState> state_weak,
                                              std::shared_ptr<PdV2ConnectorInterface> connector,
                                              std::function<PeerHealth()> snapshot_fn, uint64_t req_id) {
  auto state = state_weak.lock();
  if (!state) {
    return;
  }
  std::shared_ptr<Request> request;
  std::string peer_addr;
  PdCompleteStatus final_status = PdCompleteStatus::kOk;
  std::vector<int> final_tokens;
  bool ready = false;
  {
    std::lock_guard<std::mutex> lk(state->mu);
    auto settle_it = state->kv_settle.find(req_id);
    if (settle_it != state->kv_settle.end() && !settle_it->second.deadline_started) {
      settle_it->second.deadline_time = std::chrono::steady_clock::now();
      settle_it->second.deadline_started = true;
    }
    auto it = state->alive.find(req_id);
    if (it == state->alive.end()) {
      KLLM_LOG_WARNING << "PdV2PrefillCompletion::OnRequestFinished: req_id " << req_id
                       << " not found in alive table; dropped";
      return;
    }
    auto& entry = it->second;
    if (entry.request) {
      if (!entry.request->finish_status.OK()) {
        entry.token_status = PdCompleteStatus::kFailed;
        entry.tokens_ready = true;
        entry.kv_deadline_time = std::chrono::steady_clock::now();  // compute-finish: start KV-done window
        entry.kv_deadline_started = true;
        entry.barrier_done = true;
        ready = TryCompleteUnlocked(state.get(), req_id, &request, &peer_addr, &final_status, &final_tokens);
      } else {
        std::lock_guard<std::mutex> ol(entry.request->output_mutex);
        const auto& full_output = entry.request->output_tokens;
        const size_t input_size = entry.request->input_tokens.size();
        if (full_output.size() > input_size) {
          entry.tokens.assign(full_output.begin() + input_size, full_output.end());
        } else {
          entry.tokens.clear();
        }
        entry.token_status = entry.tokens.empty() ? PdCompleteStatus::kFailed : PdCompleteStatus::kOk;
        entry.tokens_ready = true;
        entry.kv_deadline_time = std::chrono::steady_clock::now();  // compute-finish: start KV-done window
        entry.kv_deadline_started = true;
        ready = TryCompleteUnlocked(state.get(), req_id, &request, &peer_addr, &final_status, &final_tokens);
      }
    }
  }
  if (ready) {
    DoSendPrefillComplete(connector, snapshot_fn, request, peer_addr, final_status, std::move(final_tokens), req_id);
  }
}

size_t PdV2PrefillCompletion::NumAdmittedForTest() const {
  std::lock_guard<std::mutex> lk(state_->mu);
  return state_->num_admitted;
}

size_t PdV2PrefillCompletion::NumCompletedForTest() const {
  std::lock_guard<std::mutex> lk(state_->mu);
  return state_->num_completed;
}

size_t PdV2PrefillCompletion::NumAliveForTest() const {
  std::lock_guard<std::mutex> lk(state_->mu);
  return state_->alive.size();
}

bool PdV2PrefillCompletion::KvSettleTimedOutForTest(uint64_t req_id) const {
  std::lock_guard<std::mutex> lk(state_->mu);
  auto it = state_->kv_settle.find(req_id);
  return it != state_->kv_settle.end() && it->second.timeout_logged;
}

}  // namespace pd_v2
}  // namespace ksana_llm
