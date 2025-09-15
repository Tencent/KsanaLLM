/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ipc/ipc_func_types.h"
#include "ipc/ipc_func_utils.h"
#include "utils/waiter.h"

namespace ksana_llm {

class AddIpcExecutorRequest : public IpcRequest {
 public:
  virtual ~AddIpcExecutorRequest() {}
};

class AddIpcExecutorResponse : public IpcResponse {
 public:
  virtual ~AddIpcExecutorResponse() {}
};

class AddIpcExecutorCallable : public IpcCallable, public IpcWaiter {
 public:
  virtual ~AddIpcExecutorCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;
};

class AddIpcExecutorCallback : public IpcCallback {
 public:
  virtual ~AddIpcExecutorCallback() {}
};

}  // namespace ksana_llm
