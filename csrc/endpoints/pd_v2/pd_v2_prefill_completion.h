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
// gate 要等 TENT 轮询到传输完成才上报，可早于也可晚于 tokens_ready。两 gate 取较晚者
// 才 erase；InferRequest 另持有 Request 的 shared_ptr，故 erase 不会造成 UAF。
//
// KV block 的释放不由 alive 表决定：alive 条目可能在 barrier 真正到齐前被失败分支或超时
// 提前删除。entry 节点另维护 kv_settle 表，仅在本地 barrier 与所有 PP 节点 KV-done 到齐后
// 经 on_kv_settled_fn 通知调度器释放该请求的本地 block。
class PdV2PrefillCompletion {
 public:
  static constexpr uint8_t kKvDoneOk = 0;
  static constexpr uint8_t kKvDoneFailed = 1;
  static constexpr uint8_t kKvDoneFailedNotSettled = 2;

  struct Deps {
    std::shared_ptr<PdV2ConnectorInterface> connector = nullptr;
    std::function<PeerHealth()> snapshot_fn = {};
    bool is_entry = true;
    std::function<void(uint64_t req_id, uint8_t status)> report_kv_done_fn = {};
    // Fallback used by PP worker stages that receive barrier reports before an
    // entry-side Admit. Request-specific counts are supplied by the topology
    // on the entry node; workers use the same P/D attention-TP formula injected
    // by InferenceEngine.
    uint32_t expected_local_barrier_reports = 1;
    // KV-done window measured from prefill compute-finish (tokens_ready), NOT
    // from Admit. This bounds only the post-compute barrier/worker-KV-done
    // aggregation, so a long-queued or slow-computing prefill is not spuriously
    // failed while it is still legitimately working. On a worker (is_entry=false,
    // no sampler gate) it runs from the first local barrier report instead, and
    // expiry reports kKvDoneFailedNotSettled to the entry; the terminal
    // barrier report follows later and is the only report that releases resources.
    std::chrono::milliseconds kv_done_timeout{30 * 1000};
    // Injected from BatchSchedulerConfig::waiting_timeout_in_ms in production.
    std::chrono::milliseconds overall_timeout{std::chrono::milliseconds::max()};
    // Entry only. Fired when this request's KV has left every rank, on an arbitrary
    // internal thread and outside the lock; implementations must not block.
    // At most once per req_id, and that bound is dedup only: kv_settle is erased
    // before the call (AdvanceKvSettleOnLocalBarrierUnlocked /
    // AdvanceKvSettleOnWorkerUnlocked), so a repeated barrier or worker report does
    // not fire again. Do not read the single delivery as any semantic beyond dedup,
    // including that the request is still tracked.
    // A miss is allowed. The scheduler may already have released the request, or the
    // request was never held. Implementations must tolerate an unknown req_id.
    std::function<void(uint64_t req_id)> on_kv_settled_fn = {};
  };

  explicit PdV2PrefillCompletion(Deps deps);
  ~PdV2PrefillCompletion();

  std::function<void()> MakeRequestFinishedCallback(uint64_t req_id) const;

  void Admit(uint64_t req_id, const std::shared_ptr<Request>& request, const std::string& peer_addr,
             uint32_t expected_node_reports, uint32_t expected_local_barrier_reports);

  void OnBarrierDone(int64_t req_id, uint8_t status, uint32_t expected_local_barrier_reports = 0);
  // A PP worker stage's KV-done report. node_rank must be in [1, expected_node_reports)
  // (rank 0 is the entry itself, reported via OnBarrierDone). Each stage counts once:
  // a repeated or out-of-range report is logged and ignored, so a replay cannot close
  // the barrier while another stage's KV is still in flight.
  void OnWorkerKvDone(uint64_t req_id, uint32_t node_rank, uint8_t status);

  size_t NumAdmittedForTest() const;
  size_t NumCompletedForTest() const;
  size_t NumAliveForTest() const;
  bool KvSettleTimedOutForTest(uint64_t req_id) const;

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
    bool timeout_reported = false;
  };

  // Entry-side KV-send settle tracking, independent of alive so that an early
  // alive erase (failure / timeout) never drops the release signal.
  struct KvSettleEntry {
    uint32_t expected_local = 1;
    uint32_t received_local = 0;
    uint32_t expected_nodes = 1;
    std::set<uint32_t> reported_nodes;
    std::chrono::steady_clock::time_point admit_time{};
    std::chrono::steady_clock::time_point deadline_time{};
    bool deadline_started = false;
    bool timeout_logged = false;
  };

  struct SharedState {
    mutable std::mutex mu;
    std::unordered_map<uint64_t, PendingEntry> alive;
    std::unordered_map<uint64_t, KvSettleEntry> kv_settle;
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

  // kv_settle 推进：返回 true 表示该请求刚好凑齐并已从表中删除，调用方须在锁外回调
  // on_kv_settled_fn。调用方须持有 state_->mu。
  bool AdvanceKvSettleOnLocalBarrierUnlocked(uint64_t req_id);
  bool AdvanceKvSettleOnWorkerUnlocked(uint64_t req_id, uint32_t node_rank);
  // 超时仅记录故障；未收到实际 settle 信号时不能释放传输源资源。
  void SweepKvSettleTimeouts();

  Deps deps_;
  std::shared_ptr<SharedState> state_;
  std::atomic<bool> running_{false};
  // 周期性调用 SweepTimeouts() 的后台线程。
  std::thread timeout_thread_;
};

}  // namespace pd_v2
}  // namespace ksana_llm
