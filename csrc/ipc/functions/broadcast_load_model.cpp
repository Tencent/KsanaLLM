/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/broadcast_load_model.h"
#include "ipc/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status BroadcastLoadModelResponse::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeStatus(result_status, ptr, *bytes);
  return Status();
}

Status BroadcastLoadModelResponse::Deserialize(const void* ptr) {
  size_t offset = 0;
  result_status = DeserializeStatus(ptr, offset);
  return Status();
}

void BroadcastLoadModelCallable::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  model_instance_ = model_instance;
}

Status BroadcastLoadModelCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  model_instance_->Load();
  return Status();
}

Status BroadcastLoadModelCallback::Call(const IpcResponse* response, IpcContext* context) {
  const BroadcastLoadModelResponse* rsp = reinterpret_cast<const BroadcastLoadModelResponse*>(response);
  if (!rsp->result_status.OK()) {
    KLLM_LOG_ERROR << "Load model instance failed, info: " << rsp->result_status.GetMessage();
    load_status = rsp->result_status;
  }
  Notify();
  return Status();
}

}  // namespace ksana_llm
