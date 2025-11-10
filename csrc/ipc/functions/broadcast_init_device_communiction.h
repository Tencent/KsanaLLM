/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ipc/ipc_func_types.h"
#include "ipc/ipc_func_utils.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "utils/waiter.h"

namespace ksana_llm {

class BroadcastInitDeviceCommunicationRequest : public IpcRequest {
 public:
  virtual ~BroadcastInitDeviceCommunicationRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

#ifdef ENABLE_CUDA
  ncclUniqueId nccl_uid;
#endif
};

class BroadcastInitDeviceCommunicationResponse : public IpcResponse {
 public:
  virtual ~BroadcastInitDeviceCommunicationResponse() {}
};

class BroadcastInitDeviceCommunicationCallable : public IpcCallable {
 public:
  virtual ~BroadcastInitDeviceCommunicationCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetContext(std::shared_ptr<Context> context);

 private:
  std::shared_ptr<Context> context_ = nullptr;
};

class BroadcastInitDeviceCommunicationCallback : public IpcCallback, public IpcWaiter {
 public:
  virtual ~BroadcastInitDeviceCommunicationCallback() {}
  virtual Status Call(const IpcResponse* response, IpcContext* context) override;
};

}  // namespace ksana_llm
