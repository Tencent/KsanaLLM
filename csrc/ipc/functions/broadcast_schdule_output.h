/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "data_hub/schedule_output.h"
#include "ipc/ipc_func_types.h"

namespace ksana_llm {

class BroadcastScheduleOutputRequest : public IpcRequest {
 public:
  virtual ~BroadcastScheduleOutputRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // The schdule result.
  std::shared_ptr<ScheduleOutput> schedule_output = nullptr;
};

class BroadcastScheduleOutputResponse : public IpcResponse {
 public:
  virtual ~BroadcastScheduleOutputResponse() {}
};

class BroadcastScheduleOutputCallable : public IpcCallable {
 public:
  virtual ~BroadcastScheduleOutputCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetRecvQueue(std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> schedule_output_queue);

 private:
  // Store received schdule output.
  std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> schedule_output_queue_;
};

class BroadcastScheduleOutputCallback : public IpcCallback {
 public:
  virtual ~BroadcastScheduleOutputCallback() {}
};

}  // namespace ksana_llm
