/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "ipc/core/ipc_func_types.h"

namespace ksana_llm {

class GlobalCachePutTracker;

// worker 没有 tracker 时转到 master；这里的卡号仍是本机卡号。
using GlobalCachePutDoneForwarder =
    std::function<void(int device_id, int64_t req_id, int fa_put_blocks, int swa_put_blocks)>;

// Executor → Engine: 报告某个设备上单个请求的 KV cache put 完成。
class GlobalCachePutDoneRequest : public IpcRequest {
 public:
  virtual ~GlobalCachePutDoneRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  int device_id = -1;
  int64_t req_id = -1;
  int fa_put_blocks = 0;
  int swa_put_blocks = 0;
};

class GlobalCachePutDoneResponse : public IpcResponse {
 public:
  virtual ~GlobalCachePutDoneResponse() {}
};

// master 有 tracker 优先；worker 无 tracker 时走 forwarder 回 master。
class GlobalCachePutDoneCallable : public IpcCallable {
 public:
  virtual ~GlobalCachePutDoneCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetGlobalCachePutTracker(std::shared_ptr<GlobalCachePutTracker> tracker);
  // worker 没有 tracker 时注入；卡号仍是本机卡号。
  void SetPutDoneForwarder(GlobalCachePutDoneForwarder forwarder);

 private:
  std::shared_ptr<GlobalCachePutTracker> tracker_;
  GlobalCachePutDoneForwarder forwarder_;
};

class GlobalCachePutDoneCallback : public IpcCallback {
 public:
  virtual ~GlobalCachePutDoneCallback() {}
};

}  // namespace ksana_llm
