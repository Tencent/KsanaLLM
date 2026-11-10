/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/load_model.h"

#include <exception>

#include "ipc/core/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status LoadModelResponse::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeStatus(result_status, ptr, *bytes);
  return Status();
}

Status LoadModelResponse::Deserialize(const void* ptr) {
  size_t offset = 0;
  result_status = DeserializeStatus(ptr, offset);
  return Status();
}

void LoadModelCallable::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  model_instance_ = model_instance;
}

Status LoadModelCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  auto* result = static_cast<LoadModelResponse*>(response);
  result->result_status = Status();
  try {
    model_instance_->Load();
  } catch (const std::exception& error) {
    result->result_status = Status(RET_RUNTIME_FAILED, error.what());
  } catch (...) {
    result->result_status = Status(RET_RUNTIME_FAILED, "Unknown exception during load_model.");
  }
  // Return a normal response even on failure so the async callback always notifies its waiter.
  return Status();
}

Status LoadModelCallback::Call(const IpcResponse* response, IpcContext* context) {
  const LoadModelResponse* rsp = reinterpret_cast<const LoadModelResponse*>(response);
  if (!rsp->result_status.OK()) {
    KLLM_LOG_ERROR << "Load model instance error: " << rsp->result_status.GetMessage();
    load_status = rsp->result_status;
  }
  Notify();
  return Status();
}

}  // namespace ksana_llm
