/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/create_executor_runtime.h"

#include "ipc/core/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/memory_allocator.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status CreateExecutorRuntimeResponse::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeStatus(result_status, ptr, *bytes);
  return Status();
}

Status CreateExecutorRuntimeResponse::Deserialize(const void* ptr) {
  size_t offset = 0;
  result_status = DeserializeStatus(ptr, offset);
  return Status();
}

void CreateExecutorRuntimeCallable::SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime) {
  executor_runtime_ = executor_runtime;
}

Status CreateExecutorRuntimeCallable::Call(const IpcRequest* request, IpcResponse* response,
                                                    IpcContext* context) {
  executor_runtime_->Initialize();
  return Status();
}

Status CreateExecutorRuntimeCallback::Call(const IpcResponse* response, IpcContext* context) {
  const CreateExecutorRuntimeResponse* rsp =
      reinterpret_cast<const CreateExecutorRuntimeResponse*>(response);
  if (!rsp->result_status.OK()) {
    KLLM_LOG_ERROR << "Create executor runtime error: " << rsp->result_status.GetMessage();
    create_status = rsp->result_status;
  }
  Notify();
  return Status();
}

}  // namespace ksana_llm
