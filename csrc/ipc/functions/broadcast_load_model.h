/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ipc/ipc_func_types.h"
#include "ipc/ipc_func_utils.h"
#include "runtime/model_instance.h"
#include "utils/waiter.h"

namespace ksana_llm {

class BroadcastLoadModelRequest : public IpcRequest {
 public:
  virtual ~BroadcastLoadModelRequest() {}
};

class BroadcastLoadModelResponse : public IpcResponse {
 public:
  virtual ~BroadcastLoadModelResponse() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // The loading result, succ or failure.
  Status result_status;
};

class BroadcastLoadModelCallable : public IpcCallable {
 public:
  virtual ~BroadcastLoadModelCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetModelInstance(std::shared_ptr<ModelInstance> model_instance);

 private:
  std::shared_ptr<ModelInstance> model_instance_ = nullptr;
};

class BroadcastLoadModelCallback : public IpcCallback, public IpcWaiter {
 public:
  virtual ~BroadcastLoadModelCallback() {}
  virtual Status Call(const IpcResponse* response, IpcContext* context) override;

  // The final result stat of loading model.
  Status load_status;
};

}  // namespace ksana_llm
