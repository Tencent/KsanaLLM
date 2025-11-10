/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "configure/environment.h"
#include "configure/schedule_config_parser.h"
#include "ipc/ipc_func_types.h"
#include "ipc/ipc_func_utils.h"
#include "utils/waiter.h"

namespace ksana_llm {

class BroadcastResetPipelineConfigRequest : public IpcRequest {
 public:
  virtual ~BroadcastResetPipelineConfigRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // The pipeline config.
  PipelineConfig pipeline_config;
};

class BroadcastResetPipelineConfigResponse : public IpcResponse {
 public:
  virtual ~BroadcastResetPipelineConfigResponse() {}
};

class BroadcastResetPipelineConfigCallable : public IpcCallable {
 public:
  virtual ~BroadcastResetPipelineConfigCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetEnvironment(std::shared_ptr<Environment> env);

 private:
  std::shared_ptr<Environment> env_ = nullptr;
};

class BroadcastResetPipelineConfigCallback : public IpcCallback, public IpcWaiter {
 public:
  virtual ~BroadcastResetPipelineConfigCallback() {}
  virtual Status Call(const IpcResponse* response, IpcContext* context) override;
};

}  // namespace ksana_llm
