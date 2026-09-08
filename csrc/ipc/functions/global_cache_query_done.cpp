/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/global_cache_query_done.h"

#include <utility>

#include "batch_scheduler/global_cache_fetcher.h"
#include "ipc/core/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {

Status GlobalCacheQueryDoneRequest::Serialize(void* ptr, size_t* bytes) const {
  size_t offset = 0;
  SerializePod<int64_t>(req_id, ptr, offset);
  SerializePod<int>(device_id, ptr, offset);
  SerializeVector<int>(matched_ranges, ptr, offset);
  SerializePod<bool>(success, ptr, offset);
  SerializeVector<int>(cached_tokens, ptr, offset);
  SerializePod<bool>(has_cached_tokens, ptr, offset);
  SerializePod<int64_t>(wait_us, ptr, offset);
  SerializePod<int64_t>(qf_us, ptr, offset);
  SerializePod<int64_t>(token_us, ptr, offset);
  SerializePod<int64_t>(report_us, ptr, offset);
  SerializePod<int64_t>(call_us, ptr, offset);
  SerializePod<int64_t>(report_wall_us, ptr, offset);
  SerializePod<size_t>(swa_aligned_hit_len, ptr, offset);
  SerializeVector<size_t>(swa_filled_block_idxs, ptr, offset);
  *bytes = offset;
  return Status();
}

Status GlobalCacheQueryDoneRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
  req_id = DeserializePod<int64_t>(ptr, offset);
  device_id = DeserializePod<int>(ptr, offset);
  DeserializeVector<int>(matched_ranges, ptr, offset);
  success = DeserializePod<bool>(ptr, offset);
  DeserializeVector<int>(cached_tokens, ptr, offset);
  has_cached_tokens = DeserializePod<bool>(ptr, offset);
  wait_us = DeserializePod<int64_t>(ptr, offset);
  qf_us = DeserializePod<int64_t>(ptr, offset);
  token_us = DeserializePod<int64_t>(ptr, offset);
  report_us = DeserializePod<int64_t>(ptr, offset);
  call_us = DeserializePod<int64_t>(ptr, offset);
  report_wall_us = DeserializePod<int64_t>(ptr, offset);
  swa_aligned_hit_len = DeserializePod<size_t>(ptr, offset);
  DeserializeVector<size_t>(swa_filled_block_idxs, ptr, offset);
  return Status();
}

Status GlobalCacheQueryDoneCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const GlobalCacheQueryDoneRequest* real_req = reinterpret_cast<const GlobalCacheQueryDoneRequest*>(request);

  KLLM_LOG_SCHEDULER << "received done notification, req_id=" << real_req->req_id
                     << ", device_id=" << real_req->device_id << ", success=" << real_req->success
                     << ", matched_ranges_size=" << real_req->matched_ranges.size();

  // master 有 Fetcher：卡号已是全局编号。worker 走 collector：卡号仍是本机卡号。
  if (fetcher_) {
    GlobalCacheQueryResult result;
    result.req_id = real_req->req_id;
    result.device_id = real_req->device_id;
    result.matched_ranges = real_req->matched_ranges;
    result.success = real_req->success;
    result.cached_tokens = real_req->cached_tokens;
    result.has_cached_tokens = real_req->has_cached_tokens;
    result.wait_us = real_req->wait_us;
    result.qf_us = real_req->qf_us;
    result.token_us = real_req->token_us;
    result.report_us = real_req->report_us;
    result.call_us = real_req->call_us;
    result.report_wall_us = real_req->report_wall_us;
    result.swa_aligned_hit_len = real_req->swa_aligned_hit_len;
    result.swa_filled_block_idxs = real_req->swa_filled_block_idxs;
    fetcher_->OnDeviceComplete(result);
  } else if (collector_) {
    GlobalCacheQueryResult result;
    result.req_id = real_req->req_id;
    result.device_id = real_req->device_id;
    result.matched_ranges = real_req->matched_ranges;
    result.success = real_req->success;
    result.cached_tokens = real_req->cached_tokens;
    result.has_cached_tokens = real_req->has_cached_tokens;
    result.wait_us = real_req->wait_us;
    result.qf_us = real_req->qf_us;
    result.token_us = real_req->token_us;
    result.report_us = real_req->report_us;
    result.call_us = real_req->call_us;
    result.report_wall_us = real_req->report_wall_us;
    result.swa_aligned_hit_len = real_req->swa_aligned_hit_len;
    result.swa_filled_block_idxs = real_req->swa_filled_block_idxs;
    collector_->OnDeviceComplete(result);
  } else {
    KLLM_LOG_WARNING << "fetcher not set";
  }

  return Status();
}

void GlobalCacheQueryDoneCallable::SetGlobalCacheFetcher(std::shared_ptr<GlobalCacheFetcher> fetcher) {
  fetcher_ = fetcher;
}

// worker 没有 Fetcher，完成通知写进 collector。
void GlobalCacheQueryDoneCallable::SetGlobalCacheQueryCollector(std::shared_ptr<GlobalCacheQueryCollector> collector) {
  collector_ = collector;
}

// 字段顺序与 IPC QueryDone 一致。调用方须已把卡号换成全局编号。
static void SerializeOneQueryResult(const GlobalCacheQueryResult& result, void* ptr, size_t& offset) {
  SerializePod<int64_t>(result.req_id, ptr, offset);
  SerializePod<int>(result.device_id, ptr, offset);
  SerializeVector<int>(result.matched_ranges, ptr, offset);
  SerializePod<bool>(result.success, ptr, offset);
  SerializeVector<int>(result.cached_tokens, ptr, offset);
  SerializePod<bool>(result.has_cached_tokens, ptr, offset);
  SerializePod<int64_t>(result.wait_us, ptr, offset);
  SerializePod<int64_t>(result.qf_us, ptr, offset);
  SerializePod<int64_t>(result.token_us, ptr, offset);
  SerializePod<int64_t>(result.report_us, ptr, offset);
  SerializePod<int64_t>(result.call_us, ptr, offset);
  SerializePod<int64_t>(result.report_wall_us, ptr, offset);
  SerializePod<size_t>(result.swa_aligned_hit_len, ptr, offset);
  SerializeVector<size_t>(result.swa_filled_block_idxs, ptr, offset);
}

// 读一个 POD；剩余长度不够则失败，不推进 offset。
template <typename T>
static Status DeserializePodBounded(const void* ptr, size_t size, size_t& offset, T* out) {
  if (out == nullptr || offset + sizeof(T) > size) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "DeserializePodBounded truncated");
  }
  *out = DeserializePod<T>(ptr, offset);
  return Status();
}

// 读长度头和元素；n 超过剩余字节则失败，避免按损坏长度 memcpy。
template <typename T>
static Status DeserializeVectorBounded(const void* ptr, size_t size, size_t& offset, std::vector<T>* out) {
  if (out == nullptr) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "DeserializeVectorBounded null out");
  }
  size_t n = 0;
  Status st = DeserializePodBounded<size_t>(ptr, size, offset, &n);
  if (!st.OK()) {
    return st;
  }
  if (n > (size - offset) / sizeof(T)) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "DeserializeVectorBounded truncated");
  }
  out->clear();
  out->reserve(n);
  for (size_t i = 0; i < n; ++i) {
    T v{};
    st = DeserializePodBounded<T>(ptr, size, offset, &v);
    if (!st.OK()) {
      return st;
    }
    out->push_back(std::move(v));
  }
  return Status();
}

// 与 SerializeOneQueryResult 字段顺序必须一致；任一字段截断则整条失败。
static Status DeserializeOneQueryResult(const void* ptr, size_t size, size_t& offset, GlobalCacheQueryResult* result) {
  if (result == nullptr) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "DeserializeOneQueryResult null result");
  }
  Status st = DeserializePodBounded<int64_t>(ptr, size, offset, &result->req_id);
  if (!st.OK()) {
    return st;
  }
  st = DeserializePodBounded<int>(ptr, size, offset, &result->device_id);
  if (!st.OK()) {
    return st;
  }
  st = DeserializeVectorBounded<int>(ptr, size, offset, &result->matched_ranges);
  if (!st.OK()) {
    return st;
  }
  st = DeserializePodBounded<bool>(ptr, size, offset, &result->success);
  if (!st.OK()) {
    return st;
  }
  st = DeserializeVectorBounded<int>(ptr, size, offset, &result->cached_tokens);
  if (!st.OK()) {
    return st;
  }
  st = DeserializePodBounded<bool>(ptr, size, offset, &result->has_cached_tokens);
  if (!st.OK()) {
    return st;
  }
  st = DeserializePodBounded<int64_t>(ptr, size, offset, &result->wait_us);
  if (!st.OK()) {
    return st;
  }
  st = DeserializePodBounded<int64_t>(ptr, size, offset, &result->qf_us);
  if (!st.OK()) {
    return st;
  }
  st = DeserializePodBounded<int64_t>(ptr, size, offset, &result->token_us);
  if (!st.OK()) {
    return st;
  }
  st = DeserializePodBounded<int64_t>(ptr, size, offset, &result->report_us);
  if (!st.OK()) {
    return st;
  }
  st = DeserializePodBounded<int64_t>(ptr, size, offset, &result->call_us);
  if (!st.OK()) {
    return st;
  }
  st = DeserializePodBounded<int64_t>(ptr, size, offset, &result->report_wall_us);
  if (!st.OK()) {
    return st;
  }
  st = DeserializePodBounded<size_t>(ptr, size, offset, &result->swa_aligned_hit_len);
  if (!st.OK()) {
    return st;
  }
  return DeserializeVectorBounded<size_t>(ptr, size, offset, &result->swa_filled_block_idxs);
}

// 把各卡查询结果打成 worker→master 回包。卡号须已换成全局编号。
Status SerializeGlobalCacheQueryResults(const std::vector<GlobalCacheQueryResult>& results, std::vector<uint8_t>* out) {
  if (out == nullptr) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "SerializeGlobalCacheQueryResults out is null");
  }
  size_t estimate = sizeof(size_t) + 256;
  for (const auto& result : results) {
    estimate += 128 + result.matched_ranges.size() * sizeof(int) + result.cached_tokens.size() * sizeof(int) +
                result.swa_filled_block_idxs.size() * sizeof(size_t);
  }
  out->assign(estimate, 0);
  size_t offset = 0;
  SerializePod<size_t>(results.size(), out->data(), offset);
  for (const auto& result : results) {
    SerializeOneQueryResult(result, out->data(), offset);
    if (offset > out->size()) {
      return Status(RetCode::RET_RUNTIME_FAILED, "SerializeGlobalCacheQueryResults overflow");
    }
  }
  out->resize(offset);
  return Status();
}

// 解析 worker 回包。先拦条数上限，再按 size 校验每条 vector，截断直接失败。
Status DeserializeGlobalCacheQueryResults(const void* ptr, size_t size, std::vector<GlobalCacheQueryResult>* results) {
  if (ptr == nullptr || results == nullptr) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "DeserializeGlobalCacheQueryResults null arg");
  }
  size_t offset = 0;
  size_t n = 0;
  Status st = DeserializePodBounded<size_t>(ptr, size, offset, &n);
  if (!st.OK()) {
    return st;
  }
  if (n > kMaxGlobalCacheQueryResults) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "DeserializeGlobalCacheQueryResults too many results");
  }
  results->clear();
  results->reserve(n);
  for (size_t i = 0; i < n; ++i) {
    GlobalCacheQueryResult result;
    st = DeserializeOneQueryResult(ptr, size, offset, &result);
    if (!st.OK()) {
      results->clear();
      return st;
    }
    results->push_back(std::move(result));
  }
  return Status();
}

}  // namespace ksana_llm
