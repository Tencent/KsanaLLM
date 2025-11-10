/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "cache_manager/block_allocator/block_allocator_manager.h"

#include "configure/environment.h"
#include "ipc/ipc_func_types.h"
#include "ipc/ipc_func_utils.h"
#include "utils/waiter.h"

namespace ksana_llm {

class BroadcastCreateBlockManagerRequest : public IpcRequest {
 public:
  virtual ~BroadcastCreateBlockManagerRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  BlockAllocatorManagerConfig block_allocator_manager_config;
};

class BroadcastCreateBlockManagerResponse : public IpcResponse {
 public:
  virtual ~BroadcastCreateBlockManagerResponse() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // The loading result, succ or failure.
  Status result_status;
};

class BroadcastCreateBlockManagerCallable : public IpcCallable {
 public:
  virtual ~BroadcastCreateBlockManagerCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager);

 private:
  std::shared_ptr<BlockAllocatorManager> block_allocator_manager_ = nullptr;
};

class BroadcastCreateBlockManagerCallback : public IpcCallback, public IpcWaiter {
 public:
  virtual ~BroadcastCreateBlockManagerCallback() {}
  virtual Status Call(const IpcResponse* response, IpcContext* context) override;

  // The final result stat of loading weight.
  Status load_status;
};

}  // namespace ksana_llm
