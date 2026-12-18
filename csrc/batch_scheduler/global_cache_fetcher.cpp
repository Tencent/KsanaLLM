/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "batch_scheduler/global_cache_fetcher.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <future>
#include <string>
#include <unordered_set>

#include "configure/environment.h"
#include "ipc/ipc_func_wrapper.h"
#include "profiler/reporter.h"
#include "profiler/timer.h"
#include "global_cache_connector/global_cache_circuit_breaker.h"
#include "utils/logger.h"
#include "utils/singleton.h"
#include "utils/string_utils.h"

namespace ksana_llm {

// encoder replay 仍会分配空 SWA 块，不能再用「有 SWA 块」推断要走 SWA 相位。
static bool IsSwaEncoderReplayEnabled() {
  CacheManagerConfig cfg;
  if (!Singleton<Environment>::GetInstance()->GetCacheManagerConfig(cfg).OK()) {
    return false;
  }
  return cfg.enable_swa_encoder_replay;
}

// 查询从已缓存 FA 的末端开始，而不是从本地 SWA replay 起点开始。
static size_t GetLocalCacheQueryOffset(const InferRequest& req) {
  const size_t offset = req.GetPlanningWorkload().prefill_start_offset;
  return req.encoder_replay_split_prefill ? std::max(offset, req.fa_cached_token_num) : offset;
}

GlobalCacheFetcher::GlobalCacheFetcher(int device_count, std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper,
                                       const std::string& role, int fetch_thread_num, int fetch_timeout_ms)
    : device_count_(device_count),
      ipc_func_wrapper_(ipc_func_wrapper),
      role_(role),
      fetch_timeout_ms_(std::max(1, fetch_timeout_ms)) {
  const size_t thread_num = static_cast<size_t>(std::max(1, fetch_thread_num));
  dispatch_thread_pool_ = std::make_unique<ThreadPool>(thread_num);
  KLLM_LOG_INFO << "created: device_count=" << device_count_ << ", fetch_thread_num=" << thread_num
                << ", fetch_timeout_ms=" << fetch_timeout_ms_ << ", role=" << (role_.empty() ? "(standalone)" : role_)
                << ", ipc_enabled=" << (ipc_func_wrapper_ != nullptr);
}

GlobalCacheFetcher::~GlobalCacheFetcher() { Stop(); }


void GlobalCacheFetcher::Start() {
  terminated_ = false;
  dispatch_thread_pool_->Start();
  // 仅异步 IPC 路径需要超时扫尾；无后端时 Submit 同步完成
  if (ipc_func_wrapper_ != nullptr) {
    timeout_thread_ = std::thread([this] { TimeoutLoop(); });
  }
}

void GlobalCacheFetcher::Stop() {
  terminated_ = true;
  timeout_wake_cv_.notify_all();
  if (timeout_thread_.joinable()) {
    timeout_thread_.join();
  }

  CompletionCallback cb;
  std::vector<int64_t> orphan_req_ids;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    cb = completion_callback_;
    for (auto& [req_id, pending] : pending_requests_) {
      orphan_req_ids.push_back(req_id);
    }
    pending_requests_.clear();
  }

  // 在锁外通知调用方这些请求已失败，避免请求永久挂起
  if (cb) {
    for (int64_t req_id : orphan_req_ids) {
      cb(req_id, false);
    }
  }

  if (dispatch_thread_pool_) {
    dispatch_thread_pool_->Stop();
  }
}

// 不走远端：仅用本地 prefix 命中更新 workload 后直接完成请求（无 IPC 后端，或熔断窗口内）。
void GlobalCacheFetcher::CompleteWithLocalCache(std::shared_ptr<InferRequest> req, size_t local_cached_len) {
  const size_t input_token_num = req->GetPrefillingTokens().size();
  const size_t seq_len = req->GetPlanningSequenceLen();
  KLLM_LOG_DEBUG << "GlobalCacheFetcher: req_id=" << req->req_id << ", input_tokens=" << input_token_num
                 << ", seq_len=" << seq_len << ", local_cache=" << local_cached_len
                 << ", global_cache=0, total_cached=" << local_cached_len
                 << ", remaining_prefill=" << (seq_len > local_cached_len ? seq_len - local_cached_len : 0)
                 << ", full_hit=" << (local_cached_len >= seq_len);
  UpdateRequestWorkload(req, local_cached_len);

  const int64_t req_id = req->req_id;
  const bool success = !req->finished;
  CompletionCallback cb;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (req->finished) {
      rejected_requests_.push_back(std::move(req));
    } else {
      completed_requests_.push_back(std::move(req));
    }
    cb = completion_callback_;
  }

  // 异步模式下 GlobalCacheQueryHook 不 drain completed_requests_，只靠完成回调唤醒调度器
  // （见 hook 的 Process 注释）。熔断跳过分支原本只入队不发回调，请求被标成
  // kWaitAsyncResult 后再没人取 → 熔断一打开，所有并发槽位永久挂在 preprocessing。
  // 这里与 OnDeviceComplete 对齐，在锁外补发同样的回调。
  // 同步模式不发：hook 会在 Process 里直接 TakeCompletedRequests，重复回调会多投一次
  // AsyncTaskFinished 事件（该请求已被消费，属无意义唤醒）。
  if (IsAsync() && cb) {
    cb(req_id, success);
  }
}

void GlobalCacheFetcher::SubmitRequest(std::shared_ptr<InferRequest> req) {
  // V1 prefill 角色: 只负责计算首 token, 调度前将 max_new_tokens 限制为 1.
  // pd_v2_prefill 不在此处限制 (pd_v2 自己控制 sampling).
  if (role_ == "prefill") {
    req->sampling_config.max_new_tokens = 1;
    KLLM_LOG_DEBUG << "GlobalCacheFetcher: prefill role, set max_new_tokens=1 for req_id=" << req->req_id;
  }

  const size_t local_cached_len = GetLocalCacheQueryOffset(*req);

  // 没有 ipc_func_wrapper_ 说明未配置全局 cache 后端，仅基于本地 cache 更新 workload 后直接完成。
  if (!ipc_func_wrapper_) {
    CompleteWithLocalCache(std::move(req), local_cached_len);
    return;
  }

  // 熔断窗口内直接按本地命中完成：不再发 IPC，避免查询任务在 long-task 队列里继续堆积。
  // 退避窗口到期后 ShouldSkip 会放行一个「探活」请求（单飞），成功即复位熔断。
  GlobalCacheCircuitBreaker& breaker = GlobalCacheCircuitBreaker::Instance(GlobalCacheCircuitBreaker::Op::kGet);
  if (breaker.ShouldSkip()) {
    KLLM_LOG_DEBUG << "GlobalCacheFetcher: skip global cache get, circuit open, remaining_ms="
                   << breaker.SkipRemainingMs() << ", req_id=" << req->req_id;
    CompleteWithLocalCache(std::move(req), local_cached_len);
    return;
  }

  PendingRequest pending;
  pending.req = req;
  pending.devices_completed = 0;
  pending.total_devices = device_count_;
  pending.submit_time_us = ProfileTimer::GetCurrentTimeInUs();
  const size_t device_slots = static_cast<size_t>(std::max(device_count_, 0));
  pending.device_done_us.assign(device_slots, -1);
  pending.swa_enabled = !req->swa_kv_cache_blocks.empty() &&
                        req->swa_kv_cache_blocks.size() == req->swa_kv_cache_block_idx_offsets.size() &&
                        !IsSwaEncoderReplayEnabled();
  {
    const size_t planning_seq_len = req->GetPlanningSequenceLen();
    const size_t token_seq_len = req->GetPrefillingTokens().size();
    pending.query_seq_len = std::max(planning_seq_len, token_seq_len);
  }

  int64_t req_id = req->req_id;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_requests_[req_id] = std::move(pending);
  }

  KLLM_LOG_SCHEDULER << "GlobalCacheFetcher: submit req_id=" << req_id << " to global cache fetch queue"
                     << ", local_cached_len=" << local_cached_len << ", device_count=" << device_count_;

  // 在线程池中异步发送 IPC 到所有 executor
  dispatch_thread_pool_->Submit([this, req_id]() {
    if (terminated_) {
      return;
    }

    PendingRequest pending_copy;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = pending_requests_.find(req_id);
      if (it == pending_requests_.end()) {
        return;
      }
      pending_copy = it->second;
    }
    DispatchQueryToExecutors(pending_copy);
  });
}

size_t GlobalCacheFetcher::SwaWindowBlockNum(size_t block_token_num) const {
  if (sliding_window_size_ == 0 || block_token_num == 0) {
    return 1;
  }
  return (sliding_window_size_ + block_token_num - 1) / block_token_num;
}

// 本机只向自己的卡发 IPC；多机再发给 worker。有的 worker 没发出去时，只给这些节点记失败。
void GlobalCacheFetcher::DispatchQueryToExecutors(const PendingRequest& pending) {
  // 先拷贝只读字段，再并行 Invoke：同一请求尽量同时发到各卡，避免串行发送拉开起点
  const int64_t req_id = pending.req->req_id;
  const std::vector<int> token_ids = pending.req->GetPrefillingTokens();
  const size_t local_cached_len = GetLocalCacheQueryOffset(*pending.req);
  const int block_size = static_cast<int>(pending.req->block_token_num);
  const std::vector<int> kv_cache_block_ids = pending.req->kv_cache_blocks;
  const int n = device_count_;

  // SWA：命中边界必须落在「末 W 个位置有 SWA」处，因此把本地 SWA 落点与命中上限一起发给
  // executor，让求边界与拉取在同一处完成。上限用 seq_len - 1，engine 侧的 cap 只作兜底。
  const std::vector<int> swa_kv_cache_block_ids =
      pending.swa_enabled ? pending.req->swa_kv_cache_blocks : std::vector<int>{};
  const std::vector<size_t> swa_block_idx_offsets =
      pending.swa_enabled ? pending.req->swa_kv_cache_block_idx_offsets : std::vector<size_t>{};
  const size_t swa_window_block_num = pending.swa_enabled ? SwaWindowBlockNum(pending.req->block_token_num) : 1;
  const size_t seq_len = pending.query_seq_len > 0 ? pending.query_seq_len : pending.req->GetPlanningSequenceLen();
  const size_t max_cached_len = pending.swa_enabled && seq_len > 0 ? seq_len - 1 : 0;

  std::vector<std::future<void>> futs;
  // 多机：本机 IPC 只发本机这几张卡；worker 的卡等对方回包，全局卡号从本机卡数起编。
  const int local_n = (world_size_ > 1 && tp_size_ > 0) ? tp_size_ : n;
  futs.reserve(static_cast<size_t>(std::max(local_n, 0)));

  for (int executor_id = 0; executor_id < local_n; ++executor_id) {
    futs.push_back(std::async(std::launch::async, [this, executor_id, req_id, &token_ids, local_cached_len, block_size,
                                                   &kv_cache_block_ids, &swa_kv_cache_block_ids, &swa_block_idx_offsets,
                                                   swa_window_block_num, max_cached_len]() {
      Status status = ipc_func_wrapper_->DispatchGlobalCacheQuery(
          executor_id, req_id, token_ids, local_cached_len, block_size, kv_cache_block_ids, swa_kv_cache_block_ids,
          swa_block_idx_offsets, swa_window_block_num, max_cached_len);
      if (!status.OK()) {
        KLLM_LOG_ERROR << "dispatch global cache query IPC failed, req_id=" << req_id << ", executor_id=" << executor_id
                       << ", error=" << status.GetMessage();
        GlobalCacheQueryResult result;
        result.req_id = req_id;
        result.device_id = executor_id;
        result.success = false;
        OnDeviceComplete(result);
      }
    }));
  }
  for (auto& fut : futs) {
    fut.wait();
  }

  if (world_size_ > 1 && remote_query_fn_) {
    std::vector<int> sent_node_ranks;
    Status remote_status =
        remote_query_fn_(req_id, token_ids, local_cached_len, block_size, kv_cache_block_ids, swa_kv_cache_block_ids,
                         swa_block_idx_offsets, swa_window_block_num, max_cached_len, &sent_node_ranks);
    if (!remote_status.OK()) {
      KLLM_LOG_ERROR << "broadcast global cache query failed, req_id=" << req_id
                     << ", sent_ranks=" << sent_node_ranks.size() << ", error=" << remote_status.GetMessage();
      // 只给没发出去的 worker 记失败；已经发出的仍会回包，不能先记失败。
      CompleteUnsentWorkerDevices(req_id, sent_node_ranks);
    } else {
      KLLM_LOG_INFO << "broadcast global cache query, req_id=" << req_id << ", sent_ranks=" << sent_node_ranks.size();
    }
  }
}

// 没发成功的 worker 节点补查询失败。sent 为空（含回调没填节点）时，所有 worker 都补失败。
void GlobalCacheFetcher::CompleteUnsentWorkerDevices(int64_t req_id, const std::vector<int>& sent_node_ranks) {
  const std::unordered_set<int> sent(sent_node_ranks.begin(), sent_node_ranks.end());
  const int local_tp = tp_size_ > 0 ? tp_size_ : 1;
  for (int pp = 1; pp < world_size_; ++pp) {
    if (sent.count(pp) != 0) {
      continue;
    }
    for (int local_id = 0; local_id < local_tp; ++local_id) {
      GlobalCacheQueryResult result;
      result.req_id = req_id;
      result.device_id = pp * local_tp + local_id;
      result.success = false;
      OnDeviceComplete(result);
    }
  }
}

// 多机时卡号必须已是全局编号（节点×每机卡数+本机卡号）；如果还是本机卡号，会把 worker 的卡当成 master 本机卡。
// 同一张卡已经记过完成：重复 IPC、或先补了失败后又收到成功，都不能再加一次。
void GlobalCacheFetcher::OnDeviceComplete(const GlobalCacheQueryResult& result) {
  std::unique_lock<std::mutex> lock(mutex_);

  auto it = pending_requests_.find(result.req_id);
  if (it == pending_requests_.end()) {
    KLLM_LOG_WARNING << "GlobalCacheFetcher: received completion for unknown req_id=" << result.req_id;
    return;
  }

  PendingRequest& pending = it->second;
  if (result.device_id < 0 || static_cast<size_t>(result.device_id) >= pending.device_done_us.size()) {
    KLLM_LOG_WARNING << "invalid device_id ignored, req_id=" << result.req_id << ", device_id=" << result.device_id
                     << ", slots=" << pending.device_done_us.size();
    return;
  }
  const size_t device_idx = static_cast<size_t>(result.device_id);
  if (pending.device_done_us[device_idx] >= 0) {
    KLLM_LOG_WARNING << "duplicate query done ignored, req_id=" << result.req_id << ", device_id=" << result.device_id;
    return;
  }
  pending.devices_completed++;
  const int64_t now_us = ProfileTimer::GetCurrentTimeInUs();
  const int64_t done_offset = now_us - pending.submit_time_us;
  pending.device_done_us[device_idx] = done_offset;
  pending.last_done_us = done_offset;

  if (result.success) {
    pending.per_device_ranges.push_back(result.matched_ranges);

    // SWA：各卡必须报回完全相同的对齐边界。不一致说明有的卡缺 SWA 内容，
    // 取最小值会让命中点落在那些卡没有拉 SWA 的位置上，只能整体放弃全局命中。
    if (pending.swa_enabled) {
      if (pending.swa_aligned_hit_len == 0) {
        pending.swa_aligned_hit_len = result.swa_aligned_hit_len;
      } else if (pending.swa_aligned_hit_len != result.swa_aligned_hit_len) {
        pending.swa_consistent = false;
      }
      if (result.swa_aligned_hit_len == 0) {
        pending.swa_consistent = false;
      }
    }

    // 任一设备查到 token(s) 即采用（token 与设备无关，所有设备的结果一致）
    if (result.has_cached_tokens && !pending.has_cached_tokens) {
      pending.cached_tokens = result.cached_tokens;
      pending.has_cached_tokens = true;
      KLLM_LOG_DEBUG << "GlobalCacheFetcher: req_id=" << result.req_id
                     << " cached_tokens collected from device_id=" << result.device_id
                     << ", token_count=" << pending.cached_tokens.size();
    }
  } else {
    pending.all_success = false;
    KLLM_LOG_DEBUG << "GlobalCacheFetcher: req_id=" << result.req_id << " device_id=" << result.device_id
                   << " reported failure";
  }

  KLLM_LOG_SCHEDULER << "GlobalCacheFetcher: req_id=" << result.req_id << " device_id=" << result.device_id << " done, "
                     << pending.devices_completed << "/" << pending.total_devices << ", success=" << result.success;

  if (pending.devices_completed >= pending.total_devices) {
    // 熔断只做在 engine 的查询入口上：这里只统计真实的远端失败。
    GlobalCacheCircuitBreaker& breaker = GlobalCacheCircuitBreaker::Instance(GlobalCacheCircuitBreaker::Op::kGet);
    if (!pending.all_success) {
      breaker.ReportFailure("get", "device query failed, req_id=" + std::to_string(result.req_id),
                            now_us - pending.submit_time_us);
    } else {
      // 成功立刻复位：探活成功或正常恢复时，下一个退避阶梯重新从 base 开始。
      breaker.ReportSuccess();
    }
    FinalizePendingLocked(it, lock);
  }
}

void GlobalCacheFetcher::FinalizePendingLocked(std::unordered_map<int64_t, PendingRequest>::iterator it,
                                               std::unique_lock<std::mutex>& lock) {
  PendingRequest& pending = it->second;
  const int64_t req_id = pending.req->req_id;

  const size_t local_cached_len = GetLocalCacheQueryOffset(*pending.req);
  size_t total_cached_len = local_cached_len;

  // 仅当各卡 L 一致且与主 KV 连续前缀对齐时非 0；只写到 req，改池推迟到调度器 Take*。
  size_t swa_aligned_hit_len = 0;

  if (pending.all_success && !pending.per_device_ranges.empty()) {
    size_t global_prefix_len = GetAllDevicesContiguousPrefixLen(pending.per_device_ranges, local_cached_len);
    total_cached_len += global_prefix_len;

    if (pending.swa_enabled) {
      // executor 侧保证：主 KV 没有完整覆盖 [local, L) 时会把 matched_ranges 一起清空，
      // 所以这里要求两个信号严格对齐；对不上就说明 L 与实际可用前缀不一致，放弃全局命中。
      if (!pending.swa_consistent || total_cached_len != pending.swa_aligned_hit_len) {
        if (global_prefix_len > 0) {
          KLLM_LOG_WARNING << "GlobalCacheFetcher: req_id=" << req_id
                           << " drop global hit, swa_consistent=" << pending.swa_consistent
                           << ", swa_aligned_hit_len=" << pending.swa_aligned_hit_len
                           << ", contiguous_total=" << total_cached_len << ", local=" << local_cached_len;
        } else {
          KLLM_LOG_DEBUG << "GlobalCacheFetcher: req_id=" << req_id
                         << " swa align unavailable, no global extension, swa_consistent=" << pending.swa_consistent
                         << ", swa_aligned_hit_len=" << pending.swa_aligned_hit_len << ", local=" << local_cached_len;
        }
        total_cached_len = local_cached_len;
        global_prefix_len = 0;
      } else {
        swa_aligned_hit_len = pending.swa_aligned_hit_len;
      }
    }

    if (global_prefix_len > 0) {
      KLLM_LOG_DEBUG << "GlobalCacheFetcher: req_id=" << req_id
                     << " global cache extended prefix, local=" << local_cached_len
                     << ", global_prefix=" << global_prefix_len << ", total_cached=" << total_cached_len
                     << ", swa_aligned=" << swa_aligned_hit_len;
    }
  }

  // get 耗时：相对 submit 的最晚一卡完成时刻（us）。无 IPC 的本地旁路路径保持 0。
  if (pending.last_done_us >= 0) {
    pending.req->global_cache_get_us.store(pending.last_done_us, std::memory_order_relaxed);
    REPORT_METRIC("global_cache_get_us", pending.last_done_us);
  }

  // 统一处理 workload 更新和全命中切换 decode（decode 角色不满足条件时会拒绝请求）
  UpdateRequestWorkload(pending.req, total_cached_len, pending.cached_tokens, pending.has_cached_tokens,
                        swa_aligned_hit_len);

  // 按实际采纳的 workload 记扩展长度（被放弃/截断后为 0）。
  {
    const size_t applied = pending.req->GetPlanningWorkload().prefill_start_offset;
    const int ext = (applied > local_cached_len) ? static_cast<int>(applied - local_cached_len) : 0;
    pending.req->global_cache_ext_tokens.store(ext, std::memory_order_relaxed);
    // 与 prefix_cache_hit_token_num（仅本地）对称：这里只记全局相对本地多出来的 token。
    if (ext > 0) {
      REPORT_METRIC("global_cache_hit_req_num", 1);
      REPORT_METRIC("global_cache_ext_token_num", ext);
    }
  }

  // UpdateRequestWorkload 可能因兜底截断放弃全局命中，此时 offset 不等于 L，不能按 L drop。
  pending.req->global_swa_aligned_hit_len =
      (swa_aligned_hit_len > 0 && pending.req->GetPlanningWorkload().prefill_start_offset == swa_aligned_hit_len)
          ? swa_aligned_hit_len
          : 0;

  bool success = !pending.req->finished;
  if (success) {
    KLLM_LOG_SCHEDULER << "GlobalCacheFetcher: req_id=" << req_id << " all devices done, moved to prepared queue";
    completed_requests_.push_back(std::move(pending.req));
  } else {
    KLLM_LOG_SCHEDULER << "GlobalCacheFetcher: req_id=" << req_id << " all devices done, request rejected";
    rejected_requests_.push_back(std::move(pending.req));
  }

  CompletionCallback cb = completion_callback_;
  pending_requests_.erase(it);

  if (cb) {
    // 回调在锁外执行，避免死锁（回调可能重新获取锁或操作调度器事件队列）
    lock.unlock();
    cb(req_id, success);
  }
}

// 仅由 Take* 在 fetcher mutex_ 外调用。失败 abort：留下错误绑定比静默继续更安全。
void GlobalCacheFetcher::DropUnbackedSwaAfterAdoptedHit(std::shared_ptr<InferRequest>& req) {
  // L=0 表示没有采纳全局 SWA 命中；无 cache_manager 时无法改池内绑定（单测旁路）。
  if (req->global_swa_aligned_hit_len == 0 || req->cache_manager == nullptr) {
    return;
  }
  const size_t block_token_num = req->block_token_num;
  if (block_token_num == 0) {
    return;
  }
  const size_t hit_block_num = req->global_swa_aligned_hit_len / block_token_num;
  const size_t window_blocks = SwaWindowBlockNum(block_token_num);
  const size_t keep_start = (hit_block_num > window_blocks) ? (hit_block_num - window_blocks) : 0;
  Status status = req->cache_manager->DropUnbackedSwaBlocks(req->req_id, keep_start, req->swa_kv_cache_blocks,
                                                            req->swa_kv_cache_block_idx_offsets);
  KLLM_CHECK_WITH_INFO(status.OK(), FormatStr("DropUnbackedSwaBlocks failed, req_id=%ld keep_start=%zu msg=%s",
                                              req->req_id, keep_start, status.GetMessage().c_str()));
  KLLM_LOG_SCHEDULER << "drop unbacked SWA, req_id=" << req->req_id << ", L=" << req->global_swa_aligned_hit_len
                     << ", keep_start=" << keep_start << ", kept=" << req->swa_kv_cache_blocks.size();
}

void GlobalCacheFetcher::TimeoutLoop() {
  while (!terminated_) {
    {
      std::unique_lock<std::mutex> wake_lock(timeout_wake_mutex_);
      timeout_wake_cv_.wait_for(wake_lock, std::chrono::milliseconds(100), [this] { return terminated_.load(); });
    }
    if (terminated_) {
      break;
    }
    SweepTimeouts();
  }
}

void GlobalCacheFetcher::SweepTimeouts() {
  const int64_t now_us = ProfileTimer::GetCurrentTimeInUs();
  const int64_t timeout_us = static_cast<int64_t>(fetch_timeout_ms_) * 1000;
  std::vector<int64_t> timed_out_ids;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    timed_out_ids.reserve(pending_requests_.size());
    for (const auto& [req_id, pending] : pending_requests_) {
      if (now_us - pending.submit_time_us >= timeout_us) {
        timed_out_ids.push_back(req_id);
      }
    }
  }

  for (int64_t req_id : timed_out_ids) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto it = pending_requests_.find(req_id);
    if (it == pending_requests_.end()) {
      continue;
    }

    PendingRequest& pending = it->second;
    // 再次确认仍超时（期间可能已正常完成）
    if (now_us - pending.submit_time_us < timeout_us) {
      continue;
    }

    std::vector<int> missing_devs;
    for (int d = 0; d < pending.total_devices; ++d) {
      if (static_cast<size_t>(d) >= pending.device_done_us.size() ||
          pending.device_done_us[static_cast<size_t>(d)] < 0) {
        missing_devs.push_back(d);
      }
    }

    KLLM_LOG_WARNING << "fetch timeout, req_id=" << req_id << " age_us=" << (now_us - pending.submit_time_us)
                     << " timeout_ms=" << fetch_timeout_ms_ << " done=" << pending.devices_completed << "/"
                     << pending.total_devices << " missing_dev=" << Vector2Str(missing_devs)
                     << " dev_us=" << Vector2Str(pending.device_done_us);

    // 强制按失败收尾：保留已收到的部分命中区间，但 all_success=false 不再扩展 global prefix
    pending.all_success = false;
    // 查询超时同样是链路不稳定的信号：计入熔断，避免后续请求继续排在队列里等超时。
    GlobalCacheCircuitBreaker::Instance(GlobalCacheCircuitBreaker::Op::kGet)
        .ReportFailure("get-timeout",
                       "devices done " + std::to_string(pending.devices_completed) + "/" +
                           std::to_string(pending.total_devices),
                       now_us - pending.submit_time_us);
    pending.devices_completed = pending.total_devices;
    if (pending.last_done_us < 0) {
      pending.last_done_us = now_us - pending.submit_time_us;
    }
    FinalizePendingLocked(it, lock);
  }
}

size_t GlobalCacheFetcher::GetAllDevicesContiguousPrefixLen(const std::vector<std::vector<int>>& per_device_ranges,
                                                            size_t local_cached_len) {
  if (per_device_ranges.empty()) return 0;

  // 每个设备维护一个区间索引，从 local_cached_len 开始逐步推进。
  // 对每个设备单独求从当前位置能连续覆盖到哪里，取所有设备的最小值作为实际推进位置。
  // 任一设备无法覆盖当前位置则立即终止。
  size_t num_devices = per_device_ranges.size();
  std::vector<size_t> cursors(num_devices, 0);  // 每个设备当前扫描到的区间索引

  for (size_t d = 0; d < num_devices; ++d) {
    KLLM_CHECK_WITH_INFO(per_device_ranges[d].size() % 2 == 0,
                         FormatStr("device %zu matched_ranges size %zu is not even", d, per_device_ranges[d].size()));
  }

  int pos = static_cast<int>(local_cached_len);

  while (true) {
    int min_end = INT_MAX;
    bool all_cover = true;

    for (size_t d = 0; d < num_devices; ++d) {
      const auto& ranges = per_device_ranges[d];

      // 跳过已经在 pos 左边的区间
      while (cursors[d] + 1 < ranges.size() && ranges[cursors[d] + 1] < pos) {
        cursors[d] += 2;
      }

      if (cursors[d] + 1 >= ranges.size() || ranges[cursors[d]] > pos) {
        // 该设备没有覆盖 pos 的区间
        all_cover = false;
        break;
      }

      // ranges[cursors[d]] <= pos <= ranges[cursors[d]+1]
      int end = ranges[cursors[d] + 1];
      if (end < min_end) {
        min_end = end;
      }
    }

    if (!all_cover) break;

    // 所有设备都覆盖 [pos, min_end]，推进到 min_end + 1
    pos = min_end + 1;
  }

  return static_cast<size_t>(pos) - local_cached_len;
}

void GlobalCacheFetcher::UpdateRequestWorkload(std::shared_ptr<InferRequest>& req, size_t new_cached_len,
                                               const std::vector<int>& cached_tokens, bool has_cached_tokens,
                                               size_t swa_aligned_hit_len) {
  // V1 decode 角色无论命中与否都要走完判定逻辑 (未全覆盖+tokens 需要 reject); 其它角色无命中直接返回.
  if (new_cached_len == 0 && role_ != "decode") {
    return;
  }

  size_t seq_token_num = req->GetPlanningSequenceLen();
  // pd_v2_decode 像 standalone：无 reject，partial 由 peer Prefill 兜底.
  bool is_decode_role = (role_ == "decode");
  bool is_pd_v2_prefill = (role_ == "pd_v2_prefill");
  // 远端已覆盖完整 prompt（用于 V1 decode 准入 / tokens_ready 短路）；本地算 Q 的命中仍硬上限 seq-1。
  bool remote_covers_full_seq = (new_cached_len >= seq_token_num);
  bool tokens_ready = has_cached_tokens && !cached_tokens.empty();
  const bool replay_prefill = req->encoder_replay_split_prefill;
  const size_t max_cached_len = (seq_token_num > 0) ? (seq_token_num - 1) : 0;
  size_t usable_cached_len = std::min(new_cached_len, max_cached_len);
  // SWA 要求整块边界；延迟绑定的 replay 此时还没有 SWA 块，也要对齐。
  if ((!req->swa_kv_cache_blocks.empty() || replay_prefill) && req->block_token_num > 0) {
    usable_cached_len = (usable_cached_len / req->block_token_num) * req->block_token_num;
  }

  // 命中长度来自 SWA 对齐边界时，executor 已经把 seq-1 上限和 block 对齐算进边界里了，
  // 上面这两步只该是恒等变换。真被改动说明边界与「有 SWA 的位置」不再对应：
  // 命中点会退到没拉 SWA 的 block 上，恢复计算读到垃圾，因此整体放弃全局命中。
  if (swa_aligned_hit_len > 0 && usable_cached_len != new_cached_len) {
    KLLM_LOG_WARNING << "swa-aligned hit truncated by cap/floor, abandon global hit: req_id=" << req->req_id
                     << ", new_cached_len=" << new_cached_len << ", usable_cached_len=" << usable_cached_len
                     << ", seq_token_num=" << seq_token_num << ", block_token_num=" << req->block_token_num;
    return;
  }

  KLLM_LOG_DEBUG << "UpdateRequestWorkload: req_id=" << req->req_id
                 << ", role=" << (role_.empty() ? "standalone" : role_) << ", new_cached_len=" << new_cached_len
                 << ", usable_cached_len=" << usable_cached_len << ", seq_token_num=" << seq_token_num
                 << ", remote_covers_full_seq=" << remote_covers_full_seq << ", tokens_ready=" << tokens_ready
                 << ", cached_token_count=" << cached_tokens.size()
                 << ", infer_stage=" << static_cast<int>(req->infer_stage);

  // V1 decode 角色: 必须 KV 覆盖满 seq + token(s) 就绪, 否则拒绝 (V1 Decode 节点无法 prefill).
  // pd_v2_decode 用独立 role 字符串走过这条守卫 (peer Prefill 通过 RDMA 兜底 partial hit).
  if (is_decode_role && !(remote_covers_full_seq && tokens_ready)) {
    KLLM_LOG_WARNING << "decode role reject: remote_covers_full_seq=" << remote_covers_full_seq
                     << ", tokens_ready=" << tokens_ready << ", cached=" << new_cached_len << ", seq=" << seq_token_num
                     << ", req_id=" << req->req_id;
    REPORT_COUNTER("decode_role_reject_req_num", static_cast<size_t>(1));

    req->finish_status =
        Status(RET_RUNTIME_FAILED, "Decode node failed to fetch complete KV cache and tokens from global cache.");
    req->finished = true;
    req->Notify();
    return;
  }

  // 远端已算完 prompt 并带出 generated tokens：本地不再算 Q，直接 decode 短路。
  // PD v2 Prefill 和 encoder replay 仍需本地 forward，走下方 seq-1 partial。
  if (remote_covers_full_seq && tokens_ready && !is_pd_v2_prefill && !replay_prefill) {
    KLLM_LOG_SCHEDULER << "req_id=" << req->req_id
                       << " remote full cover with cached_tokens(count=" << cached_tokens.size()
                       << "), switch to decode";
    REPORT_COUNTER("full_prompt_matched_req_num", static_cast<size_t>(1));
    REPORT_COUNTER("first_token_cache_hit_req_num", static_cast<size_t>(1));

    req->infer_stage = InferStage::kDecode;
    req->AppendCachedTokens(cached_tokens);
    req->NotifyStep();

    ScheduleTaskWorkload planning_workload = req->GetPlanningWorkload();
    planning_workload.prefill_start_offset = seq_token_num;
    planning_workload.prefill_token_num = static_cast<int>(cached_tokens.size());
    req->SetPlanningWorkload(planning_workload);
    req->SetRemainingWorkload(planning_workload);
    return;
  }
  if (remote_covers_full_seq && tokens_ready && is_pd_v2_prefill) {
    // pd_v2_prefill 自行算 Q/写 KV，不消费远端 generated tokens；丢弃是刻意行为。
    KLLM_LOG_DEBUG << "req_id=" << req->req_id << " pd_v2_prefill: discarding " << cached_tokens.size()
                   << " remote tokens, will prefill locally from offset " << usable_cached_len;
  }

  // 命中硬上限 seq-1：无 tokens 的「假全命中」与 partial 统一走此路径，不再 FullHit 回退。
  if (usable_cached_len == 0) {
    return;
  }
  if (remote_covers_full_seq) {
    REPORT_COUNTER("full_prompt_matched_req_num", static_cast<size_t>(1));
  }

  ScheduleTaskWorkload planning_workload = req->GetPlanningWorkload();
  size_t old_total = planning_workload.prefill_token_num + planning_workload.prefill_start_offset;
  planning_workload.prefill_start_offset = usable_cached_len;
  planning_workload.prefill_token_num = old_total - usable_cached_len;
  req->SetPlanningWorkload(planning_workload);

  ScheduleTaskWorkload remaining_workload = req->GetRemainingWorkload();
  size_t remaining_total = remaining_workload.prefill_token_num + remaining_workload.prefill_start_offset;
  remaining_workload.prefill_start_offset = usable_cached_len;
  remaining_workload.prefill_token_num = remaining_total - usable_cached_len;
  req->SetRemainingWorkload(remaining_workload);

  KLLM_LOG_DEBUG << "workload set (capped hit): req_id=" << req->req_id
                 << ", prefill_start_offset=" << planning_workload.prefill_start_offset
                 << ", prefill_token_num=" << planning_workload.prefill_token_num;
}

// swap 后锁外 drop：L 已在 req 上；改 SWA 池必须与 Allocate / UpdateRequestTokens 同线程。
std::vector<std::shared_ptr<InferRequest>> GlobalCacheFetcher::TakeCompletedRequests() {
  std::vector<std::shared_ptr<InferRequest>> result;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    result.swap(completed_requests_);
  }
  for (auto& req : result) {
    DropUnbackedSwaAfterAdoptedHit(req);
  }
  return result;
}

bool GlobalCacheFetcher::HasPendingRequests() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return !pending_requests_.empty() || !completed_requests_.empty();
}

bool GlobalCacheFetcher::IsAsync() const { return ipc_func_wrapper_ != nullptr; }

// NOTE: SetCompletionCallback must only be called during initialization (before Start()),
// not at runtime. OnDeviceComplete copies the callback under lock then invokes it
// outside the lock to avoid deadlocks.
void GlobalCacheFetcher::SetCompletionCallback(CompletionCallback callback) {
  std::lock_guard<std::mutex> lock(mutex_);
  completion_callback_ = std::move(callback);
}

// 只改本机发 IPC 的卡数；要等齐的总卡数在构造时已按「机器数×每机卡数」传入。
void GlobalCacheFetcher::SetPipelineShape(int tp_size, int world_size) {
  // 至少为 1，否则本机卡数会被当成 0，一张 IPC 都不发。
  tp_size_ = std::max(1, tp_size);
  world_size_ = std::max(1, world_size);
  KLLM_LOG_INFO << "pipeline shape, tp_size=" << tp_size_ << ", world_size=" << world_size_
                << ", device_count=" << device_count_;
}

// 未设置时多机也只完成本机卡。单机时即使设置了也不会调用。
void GlobalCacheFetcher::SetRemoteQueryFn(RemoteQueryFn fn) { remote_query_fn_ = std::move(fn); }

// 同一 req_id 再次 Begin 会丢掉上一轮还没 Wait 完的记录。
void GlobalCacheQueryCollector::Begin(int64_t req_id, int expected_devices) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto pending = std::make_shared<Pending>();
  pending->expected = std::max(0, expected_devices);
  pending_[req_id] = std::move(pending);
}

// 本机 IPC 仍报本机卡号；同一张卡报第二次忽略。Wait 已经返回后的迟到完成直接丢掉。
void GlobalCacheQueryCollector::OnDeviceComplete(const GlobalCacheQueryResult& result) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = pending_.find(result.req_id);
  // Wait 超时已清掉记录：迟到的 IPC 丢掉，避免塞进下一轮同一个 req_id。
  if (it == pending_.end()) {
    KLLM_LOG_WARNING << "query collector unknown req_id=" << result.req_id << ", device_id=" << result.device_id;
    return;
  }
  if (!it->second->completed_device_ids.insert(result.device_id).second) {
    KLLM_LOG_WARNING << "duplicate query collector done ignored, req_id=" << result.req_id
                     << ", device_id=" << result.device_id;
    return;
  }
  it->second->results.push_back(result);
  if (static_cast<int>(it->second->results.size()) >= it->second->expected) {
    it->second->done = true;
    it->second->cv.notify_all();
  }
}

// 超时也带走已到的部分结果并清掉记录；缺的卡由 master 超时收尾，这里不等到齐。
std::vector<GlobalCacheQueryResult> GlobalCacheQueryCollector::Wait(int64_t req_id, int timeout_ms) {
  std::unique_lock<std::mutex> lock(mutex_);
  auto it = pending_.find(req_id);
  if (it == pending_.end()) {
    return {};
  }
  auto pending = it->second;
  // 超时也带走已到的部分结果；缺的卡由 master 超时收尾，这里不等到齐。
  pending->cv.wait_for(lock, std::chrono::milliseconds(std::max(1, timeout_ms)),
                       [this, pending] { return pending->done || stopped_; });
  auto results = std::move(pending->results);
  pending_.erase(req_id);
  return results;
}

// 叫醒所有还在 Wait 的线程；记录仍由 Wait 侧清掉。
void GlobalCacheQueryCollector::Stop() {
  std::lock_guard<std::mutex> lock(mutex_);
  stopped_ = true;
  for (auto& [id, pending] : pending_) {
    pending->cv.notify_all();
  }
}

// 与 TakeCompletedRequests 相同：rejected 若已写 L，也必须在锁外 drop。
std::vector<std::shared_ptr<InferRequest>> GlobalCacheFetcher::TakeRejectedRequests() {
  std::vector<std::shared_ptr<InferRequest>> result;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    result.swap(rejected_requests_);
  }
  for (auto& req : result) {
    DropUnbackedSwaAfterAdoptedHit(req);
  }
  return result;
}

}  // namespace ksana_llm
