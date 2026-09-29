/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pd_v2/public/pd_v2_connector.h"
#include "pd_v2/public/pd_v2_types.h"

namespace ksana_llm {

class Request;

namespace pd_v2 {

// Tracks per-request barrier + sampler completion and sends
// SendPrefillComplete when both gates have fired.
//
// 生命周期：PD-V2 prefill 的 Request 没有 Python/StreamingIterator 兜底，其完整生命周期
// 由本类全程持有 —— Admit() 时把 shared_ptr<Request> 存入 alive 表，直到 barrier 与 sampler
// 两个 gate 都就绪后，在 TryCompleteUnlocked() 中连同发送一起 erase 释放。因此 InferRequest
// 不再需要额外 pin 住 Request（原 SetRequestOwner 已删除）。
//
// 释放时机的安全性：tokens_ready 由 request 的 waiter 回调触发，而 waiter->Notify 经
// 调度器 StopRequest 的 HasInflightTask 延迟，恒在 in-flight 执行任务（含 ModelDriver
// 的采样/IPC drain，如 UpdateSamplingOutput 写 logprobs）全部 drain 之后才触发；barrier
// gate 在 forward 末层即上报，必早于 tokens_ready。两 gate 取较晚者，故 erase（释放
// Request）恒晚于最后一次对 InferRequest 引用成员的访问，无 UAF。
class PdV2PrefillCompletion {
 public:
  struct Deps {
    std::shared_ptr<PdV2ConnectorInterface> connector = nullptr;
    std::function<PeerHealth()> snapshot_fn = {};
    bool is_entry = true;
    std::function<void(uint64_t req_id, uint8_t status)> report_kv_done_fn = {};
    uint32_t expected_local_barrier_reports = 1;
    // KV-done window measured from prefill compute-finish (tokens_ready), NOT
    // from Admit. This bounds only the post-compute barrier/worker-KV-done
    // aggregation, so a long-queued or slow-computing prefill is not spuriously
    // failed while it is still legitimately working. On a worker (is_entry=false,
    // no sampler gate) it runs from the first local barrier report instead, and
    // expiry reports kFailed to the entry via report_kv_done_fn.
    std::chrono::milliseconds kv_done_timeout{30 * 1000};
    // Injected from BatchSchedulerConfig::waiting_timeout_in_ms in production.
    std::chrono::milliseconds overall_timeout{std::chrono::milliseconds::max()};
  };

  explicit PdV2PrefillCompletion(Deps deps);
  ~PdV2PrefillCompletion();

  std::function<void()> MakeRequestFinishedCallback(uint64_t req_id) const;

  void Admit(uint64_t req_id, const std::shared_ptr<Request>& request, const std::string& peer_addr,
             uint32_t expected_node_reports, uint32_t expected_local_barrier_reports);

  void OnBarrierDone(int64_t req_id, uint8_t status);
  // A PP worker stage's KV-done report. node_rank must be in [1, expected_node_reports)
  // (rank 0 is the entry itself, reported via OnBarrierDone). Each stage counts once:
  // a repeated or out-of-range report is logged and ignored, so a replay cannot close
  // the barrier while another stage's KV is still in flight.
  void OnWorkerKvDone(uint64_t req_id, uint32_t node_rank, uint8_t status);

  size_t NumAdmittedForTest() const;
  size_t NumCompletedForTest() const;
  size_t NumAliveForTest() const;

 private:
  static constexpr uint32_t kEntryNodeRank = 0;

  struct PendingEntry {
    std::shared_ptr<Request> request;
    std::string peer_addr;
    bool tokens_ready = false;
    PdCompleteStatus token_status = PdCompleteStatus::kOk;
    std::vector<int> tokens;
    uint32_t expected_local_barrier_reports = 0;
    uint32_t received_local_barrier_reports = 0;
    uint32_t expected_node_reports = 0;
    // PP node ranks whose KV-done has been counted (entry = rank 0).
    std::set<uint32_t> reported_nodes;
    bool local_barrier_done = false;
    bool barrier_done = false;
    PdCompleteStatus barrier_status = PdCompleteStatus::kOk;
    std::chrono::steady_clock::time_point admit_time{};
    // Set to now() when tokens_ready flips true (prefill compute-finish), or on a
    // worker when its first local barrier report arrives; the KV-done timeout is
    // measured from here rather than from admit_time.
    std::chrono::steady_clock::time_point kv_deadline_time{};
    bool kv_deadline_started = false;
  };

  struct SharedState {
    mutable std::mutex mu;
    std::unordered_map<uint64_t, PendingEntry> alive;
    size_t num_admitted = 0;
    size_t num_completed = 0;
    // Worker only: req_ids already reported to the entry. Outlives the alive entry so a late
    // or repeated barrier-done cannot re-create it and report the same stage twice (the entry
    // counts reports without knowing which stage sent them). FIFO-bounded by kMaxReportedReqs.
    std::unordered_set<uint64_t> reported_reqs;
    std::deque<uint64_t> reported_order;
  };

  static constexpr size_t kMaxReportedReqs = 1 << 16;

  // worker：首次为 req_id 上报 kv-done 时登记并返回 true，重复则返回 false。调用方须持有 state->mu。
  static bool MarkReportedUnlocked(SharedState* state, uint64_t req_id);

  // sampler gate：request 计算结束时由 waiter 回调触发，置 tokens_ready 并开始 KV-done 计时。
  // 持 weak_ptr 且为 static，回调晚于本对象析构时安全退出。
  static void OnRequestFinished(std::weak_ptr<SharedState> state_weak,
                                std::shared_ptr<PdV2ConnectorInterface> connector,
                                std::function<PeerHealth()> snapshot_fn, uint64_t req_id);

  // 两个 gate 都就绪时取出结果并从 alive 中 erase，返回 true 表示调用方需发送。
  // 调用方须持有 state->mu。
  static bool TryCompleteUnlocked(SharedState* state, uint64_t req_id, std::shared_ptr<Request>* out_request,
                                  std::string* out_peer_addr, PdCompleteStatus* out_status,
                                  std::vector<int>* out_tokens);

  // 向 decode 发送 PrefillComplete（含 tokens、健康状态与 prefill 耗时指标）。须在锁外调用。
  static void DoSendPrefillComplete(std::shared_ptr<PdV2ConnectorInterface> connector,
                                    const std::function<PeerHealth()>& snapshot_fn,
                                    const std::shared_ptr<Request>& request, const std::string& peer_addr,
                                    PdCompleteStatus status, std::vector<int> tokens, uint64_t req_id);

  // entry 节点本地 barrier 收齐后，计为一次节点汇报；所有节点汇报齐则置 barrier_done。
  void MaybeMarkNodeDone(PendingEntry* entry, uint8_t status);
  // 兜底：汇报或回调丢失时条目永远凑不齐 gate，超时后强制按 kFailed 完成并清理，
  // 避免 decode 无限等待及 alive 表泄漏。
  void SweepTimeouts();

  Deps deps_;
  std::shared_ptr<SharedState> state_;
  std::atomic<bool> running_{false};
  // 周期性调用 SweepTimeouts() 的后台线程。
  std::thread timeout_thread_;
};

}  // namespace pd_v2
}  // namespace ksana_llm
