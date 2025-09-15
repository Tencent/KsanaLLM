/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/broadcast_create_executor_runtime.h"

#include "ipc/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/memory_allocator.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status BroadcastCreateExecutorRuntimeResponse::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeStatus(result_status, ptr, *bytes);
  return Status();
}

Status BroadcastCreateExecutorRuntimeResponse::Deserialize(const void* ptr) {
  size_t offset = 0;
  result_status = DeserializeStatus(ptr, offset);
  return Status();
}

void BroadcastCreateExecutorRuntimeCallable::SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime) {
  executor_runtime_ = executor_runtime;
}

Status BroadcastCreateExecutorRuntimeCallable::Call(const IpcRequest* request, IpcResponse* response,
                                                    IpcContext* context) {
  executor_runtime_->Initialize();
  return Status();
}

Status BroadcastCreateExecutorRuntimeCallback::Call(const IpcResponse* response, IpcContext* context) {
  const BroadcastCreateExecutorRuntimeResponse* rsp =
      reinterpret_cast<const BroadcastCreateExecutorRuntimeResponse*>(response);
  if (!rsp->result_status.OK()) {
    KLLM_LOG_ERROR << "Create executor failed, info: " << rsp->result_status.GetMessage();
    create_status = rsp->result_status;
  }
  Notify();
  return Status();
}

}  // namespace ksana_llm
