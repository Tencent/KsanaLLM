/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ipc/core/ipc_func_types.h"
#include "ipc/core/ipc_func_utils.h"

namespace ksana_llm {

class SyncCostTableRequest : public IpcRequest {
 public:
  virtual ~SyncCostTableRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  std::vector<size_t> keys;
  std::vector<int64_t> values;
};

class SyncCostTableResponse : public IpcResponse {
 public:
  virtual ~SyncCostTableResponse() {}
};

class SyncCostTableCallable : public IpcCallable {
 public:
  virtual ~SyncCostTableCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;
};

class SyncCostTableCallback : public IpcCallback, public IpcWaiter {
 public:
  virtual ~SyncCostTableCallback() {}
  virtual Status Call(const IpcResponse* response, IpcContext* context) override;
};

}  // namespace ksana_llm
