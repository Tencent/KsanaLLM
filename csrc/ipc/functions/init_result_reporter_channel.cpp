/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/init_result_reporter_channel.h"

#include "ipc/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/memory_allocator.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status InitResultReporterChannelResponse::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeStatus(result_status, ptr, *bytes);
  return Status();
}

Status InitResultReporterChannelResponse::Deserialize(const void* ptr) {
  size_t offset = 0;
  result_status = DeserializeStatus(ptr, offset);
  return Status();
}

void InitResultReporterChannelCallable::SetDistributedControlCoordinator(
    std::shared_ptr<DistributedControlCoordinator> distributed_control_coordinator) {
  distributed_control_coordinator_ = distributed_control_coordinator;
}

Status InitResultReporterChannelCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const InitResultReporterChannelRequest* real_req = reinterpret_cast<const InitResultReporterChannelRequest*>(request);

  KLLM_LOG_INFO << "Init result reporter.";
  STATUS_CHECK_RETURN(distributed_control_coordinator_->InitializeResultReporter());
  
  return Status();
}

Status InitResultReporterChannelCallback::Call(const IpcResponse* response, IpcContext* context) {
  const InitResultReporterChannelResponse* rsp = reinterpret_cast<const InitResultReporterChannelResponse*>(response);
  if (!rsp->result_status.OK()) {
    KLLM_LOG_ERROR << "Init result reporter channel failed, info: " << rsp->result_status.GetMessage();
    status = rsp->result_status;
  }
  Notify();
  return Status();
}

}  // namespace ksana_llm
