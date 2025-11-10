/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "configure/environment.h"
#include "ipc/ipc_func_types.h"
#include "ipc/ipc_func_utils.h"
#include "runtime/executor_runtime.h"
#include "utils/waiter.h"

namespace ksana_llm {

class BroadcastCreateExecutorRuntimeRequest : public IpcRequest {
 public:
  virtual ~BroadcastCreateExecutorRuntimeRequest() {}
};

class BroadcastCreateExecutorRuntimeResponse : public IpcResponse {
 public:
  virtual ~BroadcastCreateExecutorRuntimeResponse() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // The loading result, succ or failure.
  Status result_status;
};

class BroadcastCreateExecutorRuntimeCallable : public IpcCallable {
 public:
  virtual ~BroadcastCreateExecutorRuntimeCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime);

 private:
  std::shared_ptr<ExecutorRuntime> executor_runtime_ = nullptr;
};

class BroadcastCreateExecutorRuntimeCallback : public IpcCallback, public IpcWaiter {
 public:
  virtual ~BroadcastCreateExecutorRuntimeCallback() {}
  virtual Status Call(const IpcResponse* response, IpcContext* context) override;

  // The final result status of creating llm runtime.
  Status create_status;
};

}  // namespace ksana_llm
