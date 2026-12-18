/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "batch_scheduler/global_cache_fetcher.h"
#include "ipc/core/ipc_func_types.h"

namespace ksana_llm {

class GlobalCacheFetcher;
class GlobalCacheQueryCollector;

// Executor → Engine: 报告某个设备上全局 cache 查询和拉取完成。
class GlobalCacheQueryDoneRequest : public IpcRequest {
 public:
  virtual ~GlobalCacheQueryDoneRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  int64_t req_id = -1;
  int device_id = -1;
  std::vector<int> matched_ranges;
  bool success = false;
  // 全局 cache 中缓存的生成 token(s)（全命中时有效，含 generated + draft）
  std::vector<int> cached_tokens;
  bool has_cached_tokens = false;
  // 单卡各阶段耗时（us），供 engine 在 fetch_e2e 对齐多卡
  int64_t wait_us = -1;        // enqueue → Call 开始（IPC/long-task 排队）
  int64_t qf_us = -1;          // QueryAndFetch
  int64_t token_us = -1;       // QueryFirstTokens（仅卡 0，其它为 0）
  int64_t report_us = -1;      // ReportGlobalCacheQueryDone Invoke
  int64_t call_us = -1;        // Call 入口 → report 前
  int64_t report_wall_us = 0;  // 发起 report 时的 wall clock，engine 算回报延迟

  // SWA 对齐后的命中 token 数；0 表示无 SWA 对齐结果（未启用 SWA，或没找到合法边界）。
  size_t swa_aligned_hit_len = 0;

  // 实际写入了全局 SWA 内容的 FA block 索引。
  std::vector<size_t> swa_filled_block_idxs;
};

class GlobalCacheQueryDoneResponse : public IpcResponse {
 public:
  virtual ~GlobalCacheQueryDoneResponse() {}
};

// Engine 端：master 有 fetcher 优先；worker 无 CacheManager，只走 collector。
class GlobalCacheQueryDoneCallable : public IpcCallable {
 public:
  virtual ~GlobalCacheQueryDoneCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetGlobalCacheFetcher(std::shared_ptr<GlobalCacheFetcher> fetcher);
  // worker 没有 Fetcher，完成通知写进 collector；卡号仍是本机卡号。
  void SetGlobalCacheQueryCollector(std::shared_ptr<GlobalCacheQueryCollector> collector);

 private:
  std::shared_ptr<GlobalCacheFetcher> fetcher_;
  std::shared_ptr<GlobalCacheQueryCollector> collector_;
};

class GlobalCacheQueryDoneCallback : public IpcCallback {
 public:
  virtual ~GlobalCacheQueryDoneCallback() {}
};

// worker 回包里结果条数上限。解包时拿不到集群卡数，没法按实际卡数设上限；
// 超过此值直接失败，避免包头条数被写很大导致解析死循环。
constexpr size_t kMaxGlobalCacheQueryResults = 256;

// 把各卡查询结果打成 worker→master 回包。卡号须已换成全局编号（节点×每机卡数+本机卡号）。
Status SerializeGlobalCacheQueryResults(const std::vector<GlobalCacheQueryResult>& results, std::vector<uint8_t>* out);
// 解析 worker 回包。size 为 body 字节数；入参非法、截断或条数超上限返回错误。
Status DeserializeGlobalCacheQueryResults(const void* ptr, size_t size, std::vector<GlobalCacheQueryResult>* results);

}  // namespace ksana_llm
