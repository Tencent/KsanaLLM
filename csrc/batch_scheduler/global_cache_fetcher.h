/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "runtime/infer_request.h"
#include "runtime/threadpool.h"
#include "utils/status.h"

namespace ksana_llm {

class IpcFuncWrapper;

// 全局 cache 异步拉取的完成信息，由 executor 通过 IPC 报告给 engine。
struct GlobalCacheQueryResult {
  int64_t req_id = -1;
  // 本机 IPC 报的是本机卡号 0,1,2…；回 master 前要改成全局卡号。Fetcher 只认全局卡号。
  int device_id = -1;
  std::vector<int> matched_ranges;
  bool success = false;
  // 全局 cache 中缓存的生成 token(s)（含 generated + draft）
  std::vector<int> cached_tokens;
  bool has_cached_tokens = false;
  // 单卡阶段耗时（来自 executor），单位 us；未上报为 -1。
  int64_t wait_us = -1;        // enqueue → Call 开始（IPC/long-task 排队）
  int64_t qf_us = -1;          // QueryAndFetch
  int64_t token_us = -1;       // QueryFirstTokens（通常仅卡 0，其它为 0）
  int64_t report_us = -1;      // ReportGlobalCacheQueryDone Invoke（消息里常为 0，真值见 executor 日志）
  int64_t call_us = -1;        // Call 入口 → 发起 report 前
  int64_t report_wall_us = 0;  // 发起 report 时的 wall clock，engine 可算回报延迟
  // SWA 对齐后的命中 token 数；0 表示该卡没有给出 SWA 对齐结果。
  size_t swa_aligned_hit_len = 0;
  std::vector<size_t> swa_filled_block_idxs;
};

// Worker 收集本机各卡查询结果；回 master 前由 ModelDriver 把卡号换成全局编号。
// 本机没有 CacheManager。Wait 在收齐、超时或停服务时返回当前结果并清掉记录，避免再 Wait 一次卡死。
class GlobalCacheQueryCollector {
 public:
  // 同一 req_id 再次 Begin 会丢掉上一轮还没 Wait 完的记录。
  void Begin(int64_t req_id, int expected_devices);
  // 本机 IPC 仍报本机卡号；同一张卡报第二次忽略。Wait 已经返回后的迟到完成直接丢掉。
  void OnDeviceComplete(const GlobalCacheQueryResult& result);
  // 收齐、超时或停服务时返回当前结果并清掉记录。没见过的 req_id 返回空。
  std::vector<GlobalCacheQueryResult> Wait(int64_t req_id, int timeout_ms);
  // 析构或停服务前叫醒所有还在 Wait 的线程。
  void Stop();

 private:
  struct Pending {
    int expected = 0;
    std::vector<GlobalCacheQueryResult> results;
    // 本机卡号；同一张卡报第二次不计入 expected。
    std::unordered_set<int> completed_device_ids;
    std::condition_variable cv;
    bool done = false;
  };
  mutable std::mutex mutex_;
  std::unordered_map<int64_t, std::shared_ptr<Pending>> pending_;
  bool stopped_ = false;
};

// GlobalCacheFetcher 管理 PrepareRequest 之后的全局 cache 异步拉取生命周期。
//
// 流程:
//   1. PrepareRequest 完成后 SubmitRequest（要等齐的卡数 = 机器数 × 每机卡数）。
//   2. 本机只向自己的卡发 IPC；多机时再把同一套 block id 发给各 worker。
//   3. 每张卡完成时 OnDeviceComplete（多机时卡号必须是全局编号）。
//   4. 收齐后 Finalize（IPC/timeout）：只把 L 写到 req->global_swa_aligned_hit_len 并入队，不改 cache 池。
//   5. 调度线程 TakeCompletedRequests / TakeRejectedRequests：按 L-W drop unbacked SWA
//      （与 Put Drain 一样，须与 Allocate / UpdateRequestTokens 同持 infer_request_mutex_）。
class GlobalCacheFetcher {
 public:
  // role:
  //   ""               standalone (无 PD 分离)
  //   "prefill"        V1 PD Prefill 节点 (max_new_tokens=1)
  //   "decode"         V1 PD Decode 节点 (未覆盖满 seq + tokens 则 reject)
  //   "pd_v2_prefill"  pd_v2 Prefill (命中硬上限 seq-1，不 flip kDecode)
  //   "pd_v2_decode"   pd_v2 Decode (无 reject, 部分命中由 peer Prefill 兜底)
  // fetch_thread_num: 异步 dispatch 线程数，对应 yaml fetch_thread_num（至少为 1）
  // fetch_timeout_ms: 从 Submit 起超过该时间仍未收齐各卡 Done，则按失败收尾，避免 preprocessing 永久挂起
  GlobalCacheFetcher(int device_count, std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper, const std::string& role = "",
                     int fetch_thread_num = 4, int fetch_timeout_ms = 5000);
  ~GlobalCacheFetcher();

  void Start();
  void Stop();

  // 提交一个已完成 PrepareRequest 的请求，开始异步全局 cache 拉取。
  // 本地 prefix cache 匹配的 token 数从 req 的 workload 中获取。
  void SubmitRequest(std::shared_ptr<InferRequest> req);

  // IPC 或 worker 回包都会进这里。多机时卡号必须已是全局编号（节点×每机卡数+本机卡号）。
  // 非法或已经记过的卡号直接丢掉，避免先补了失败、后又收到成功而记两次。
  void OnDeviceComplete(const GlobalCacheQueryResult& result);

  // 调度器取出已完成请求。swap 后在 fetcher 锁外按 req 上的 L drop unbacked SWA。
  std::vector<std::shared_ptr<InferRequest>> TakeCompletedRequests();

  // 是否还有正在传输中的请求。
  bool HasPendingRequests() const;

  // 是否工作在异步模式（有 IPC 后端）。
  // 异步模式下请求完成通过 CompletionCallback + UpdateAsyncResult 传递，
  // 同步模式下通过 TakeCompletedRequests 在 Process 中直接取出。
  bool IsAsync() const;

  // PD role ("" / "prefill" / "decode" / "pd_v2_prefill" / "pd_v2_decode")。
  const std::string& GetRole() const { return role_; }

  // 请求完成时的回调类型：参数为 (req_id, success)
  // success=false 表示请求被拒绝（如 V1 decode 角色未覆盖满 seq + tokens）
  using CompletionCallback = std::function<void(int64_t req_id, bool success)>;

  // 设置请求完成时的回调（由 GlobalCacheQueryHook 调用，用于驱动事件驱动调度器）
  void SetCompletionCallback(CompletionCallback callback);

  // 告诉 Fetcher 本机有几张卡、一共几台机器。单机时即使设了远程回调也不会发到 worker。
  void SetPipelineShape(int tp_size, int world_size);

  // 多机时通过此回调把查询发到 worker。sent_node_ranks 记下发成功的节点；
  // 有的 worker 没发出去时，只给这些节点记失败，已经发出的仍等回包。
  using RemoteQueryFn =
      std::function<Status(int64_t req_id, const std::vector<int>& token_ids, size_t local_cached_len, int block_size,
                           const std::vector<int>& kv_cache_block_ids, const std::vector<int>& swa_kv_cache_block_ids,
                           const std::vector<size_t>& swa_block_idx_offsets, size_t swa_window_block_num,
                           size_t max_cached_len, std::vector<int>* sent_node_ranks)>;
  void SetRemoteQueryFn(RemoteQueryFn fn);

  // 调度器取出被拒绝的请求。若已写 L，同样在 fetcher 锁外 drop。
  std::vector<std::shared_ptr<InferRequest>> TakeRejectedRequests();

  // Exposed for unit tests.
  // SWA 滑窗大小（token 数），0 表示未启用 SWA。用于算窗口覆盖的 block 数 W，
  // 公式与 PrefixCacheManager 判本地命中时用的完全一致，保证两条路径的截断语义相同。
  void SetSlidingWindowSize(size_t sliding_window_size) { sliding_window_size_ = sliding_window_size; }

  // W = ceil(sliding_window_size / block_token_num)，与本地 prefix 命中判据同一公式。
  size_t SwaWindowBlockNum(size_t block_token_num) const;

  // swa_aligned_hit_len > 0 时 new_cached_len 来自 SWA 对齐边界：此时内部的 cap+floor
  // 只作兜底，一旦它改变了值就说明边界与 SWA 落点不再对应，整体放弃全局命中。
  void UpdateRequestWorkload(std::shared_ptr<InferRequest>& req, size_t new_cached_len,
                             const std::vector<int>& cached_tokens = {}, bool has_cached_tokens = false,
                             size_t swa_aligned_hit_len = 0);

 private:
  // 不走远端：仅用本地 prefix 命中更新 workload，然后把请求放进 completed/rejected 队列。
  // 两条路径共用：未配置 IPC 后端，或全局 cache 熔断窗口内跳过查询。
  // 异步模式（IsAsync()）下入队后还要在锁外补发 completion_callback_，与 OnDeviceComplete
  // 对齐：hook 只在同步模式 drain 队列，异步模式全靠这个回调唤醒，漏发会让请求永久挂起。
  // 同步模式不发回调（hook 直接 TakeCompletedRequests），避免重复唤醒。
  void CompleteWithLocalCache(std::shared_ptr<InferRequest> req, size_t local_cached_len);

  // 单个请求的异步拉取跟踪信息
  struct PendingRequest {
    std::shared_ptr<InferRequest> req;
    int devices_completed = 0;
    int total_devices = 0;
    // 每个设备返回的区间（闭区间，每两个元素一组 [start, end]）
    std::vector<std::vector<int>> per_device_ranges;
    bool all_success = true;
    // 来自全局 cache 的生成 token(s)（任一设备查到即可，含 generated + draft）
    std::vector<int> cached_tokens;
    bool has_cached_tokens = false;
    // SubmitRequest / 各卡完成相对 submit 的耗时
    int64_t submit_time_us = 0;
    int64_t last_done_us = -1;
    // device_id -> 相对 submit 的完成时刻(us)；-1 表示未完成
    std::vector<int64_t> device_done_us;

    // ========== SWA 一致性跟踪 ==========
    // 本请求是否启用 SWA（dispatch 时按 req->swa_kv_cache_blocks 是否为空判定）。
    bool swa_enabled = false;
    // 第一张卡报回的 SWA 对齐命中长度；后续卡必须完全一致。
    size_t swa_aligned_hit_len = 0;
    // 各卡 swa_aligned_hit_len 是否全部一致且非 0。
    // 不一致意味着有的卡缺 SWA 内容，此时整体放弃全局命中而不是取最小值——
    // 取最小值会让命中点落在某些卡没有拉 SWA 的位置上，产生静默的错误输出。
    bool swa_consistent = true;

    // Submit 时刻的序列长度快照，供异步 dispatch 计算 max_cached_len。
    // 线程池真正跑 Dispatch 时 GetPlanningSequenceLen() 可能已变 0（warmup 等），
    // 但 token 列表与 SWA block 仍有效，需用此处快照避免 SWA 上下文被误判 incomplete。
    size_t query_seq_len = 0;
  };

  // 本机只向自己的卡发 IPC；多机再走 remote_fn，block id 与 master 下发的相同。
  // 有的 worker 没发出去时，只给这些节点记失败，已经发出的仍等回包。
  void DispatchQueryToExecutors(const PendingRequest& pending);

  // 给没发成功的 worker 节点补查询失败。sent_node_ranks 为空时，所有 worker 都补失败。
  void CompleteUnsentWorkerDevices(int64_t req_id, const std::vector<int>& sent_node_ranks);

  // 从 local_cached_len 出发，在所有设备的区间中求最长连续前缀。
  // 逐 token 位置推进，任一设备不覆盖即终止。
  static size_t GetAllDevicesContiguousPrefixLen(const std::vector<std::vector<int>>& per_device_ranges,
                                                 size_t local_cached_len);

  // 收齐各卡（或超时强制失败）后更新 workload、把 L 记在 req 上、移出 pending，锁外触发 callback。
  // 不在此处 DropUnbacked：本函数跑在 IPC/timeout 线程，cache_manager 无锁。
  // 调用方持有 mutex_；本函数可能 unlock。
  void FinalizePendingLocked(std::unordered_map<int64_t, PendingRequest>::iterator it,
                             std::unique_lock<std::mutex>& lock);

  // 按 req->global_swa_aligned_hit_len 算 keep_start=hit_block_num-W 并 DropUnbackedSwaBlocks。
  // 仅 TakeCompletedRequests / TakeRejectedRequests 在 fetcher mutex_ 外调用。
  void DropUnbackedSwaAfterAdoptedHit(std::shared_ptr<InferRequest>& req);

  void TimeoutLoop();
  void SweepTimeouts();

  mutable std::mutex mutex_;
  std::unordered_map<int64_t, PendingRequest> pending_requests_;
  std::vector<std::shared_ptr<InferRequest>> completed_requests_;
  std::vector<std::shared_ptr<InferRequest>> rejected_requests_;


  int device_count_ = 1;
  // 0 表示还没告诉 Fetcher 本机有几张卡；这时按构造时的总卡数发 IPC（单机旧路径）。
  int tp_size_ = 0;
  int world_size_ = 1;
  RemoteQueryFn remote_query_fn_;
  size_t sliding_window_size_ = 0;
  std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper_;
  std::string role_;  // "" / "prefill" / "decode" / "pd_v2_prefill" / "pd_v2_decode"
  int fetch_timeout_ms_ = 5000;
  std::unique_ptr<ThreadPool> dispatch_thread_pool_;
  std::atomic<bool> terminated_{false};
  CompletionCallback completion_callback_;
  std::thread timeout_thread_;
  std::mutex timeout_wake_mutex_;
  std::condition_variable timeout_wake_cv_;
};

}  // namespace ksana_llm
