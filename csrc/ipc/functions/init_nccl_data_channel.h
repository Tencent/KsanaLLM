/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "configure/environment.h"
#include "distributed/distributed_data_coordinator.h"
#include "ipc/ipc_func_types.h"
#include "ipc/ipc_func_utils.h"
#include "utils/waiter.h"

namespace ksana_llm {

class InitNcclDataChannelRequest : public IpcRequest {
 public:
  virtual ~InitNcclDataChannelRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  ncclUniqueId nccl_unique_id;
};

class InitNcclDataChannelResponse : public IpcResponse {
 public:
  virtual ~InitNcclDataChannelResponse() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // The loading result, succ or failure.
  Status result_status;
};

class InitNcclDataChannelCallable : public IpcCallable {
 public:
  virtual ~InitNcclDataChannelCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetDistributedDataCoordinator(std::shared_ptr<DistributedDataCoordinator> distributed_data_coordinator);

 private:
  std::shared_ptr<DistributedDataCoordinator> distributed_data_coordinator_ = nullptr;
};

class InitNcclDataChannelCallback : public IpcCallback, public IpcWaiter {
 public:
  virtual ~InitNcclDataChannelCallback() {}
  virtual Status Call(const IpcResponse* response, IpcContext* context) override;

  // The final result stat of loading weight.
  Status load_status;
};

}  // namespace ksana_llm
