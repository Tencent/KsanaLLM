/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ipc/ipc_func_types.h"
#include "ipc/ipc_func_utils.h"
#include "runtime/weight_instance_inferface.h"

namespace ksana_llm {

class BroadcastLoadWeightRequest : public IpcRequest {
 public:
  virtual ~BroadcastLoadWeightRequest() {}
};

class BroadcastLoadWeightResponse : public IpcResponse {
 public:
  virtual ~BroadcastLoadWeightResponse() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // The loading result, succ or failure.
  Status result_status;
};

class BroadcastLoadWeightCallable : public IpcCallable {
 public:
  virtual ~BroadcastLoadWeightCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetWeightInstance(std::shared_ptr<WeightInstanceInterface> model_weight);

 private:
  std::shared_ptr<WeightInstanceInterface> model_weight_ = nullptr;
};

class BroadcastLoadWeightCallback : public IpcCallback, public IpcWaiter {
 public:
  virtual ~BroadcastLoadWeightCallback() {}
  virtual Status Call(const IpcResponse* response, IpcContext* context) override;

  // The final result stat of loading weight.
  Status load_status;
};

}  // namespace ksana_llm
