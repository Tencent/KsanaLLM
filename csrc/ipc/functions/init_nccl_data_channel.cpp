/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/init_nccl_data_channel.h"

#include "ipc/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/memory_allocator.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status InitNcclDataChannelRequest::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  return Status();
}

Status InitNcclDataChannelRequest::Deserialize(const void* ptr) { return Status(); }

Status InitNcclDataChannelResponse::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeStatus(result_status, ptr, *bytes);
  return Status();
}

Status InitNcclDataChannelResponse::Deserialize(const void* ptr) {
  size_t offset = 0;
  result_status = DeserializeStatus(ptr, offset);
  return Status();
}

void InitNcclDataChannelCallable::SetDistributedDataCoordinator(
    std::shared_ptr<DistributedDataCoordinator> distributed_data_coordinator) {
  distributed_data_coordinator_ = distributed_data_coordinator;
}

Status InitNcclDataChannelCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const InitNcclDataChannelRequest* real_req = reinterpret_cast<const InitNcclDataChannelRequest*>(request);

  return Status();
}

Status InitNcclDataChannelCallback::Call(const IpcResponse* response, IpcContext* context) {
  const InitNcclDataChannelResponse* rsp = reinterpret_cast<const InitNcclDataChannelResponse*>(response);
  if (!rsp->result_status.OK()) {
    KLLM_LOG_ERROR << "Init nccl data channel failed, info: " << rsp->result_status.GetMessage();
    load_status = rsp->result_status;
  }
  Notify();
  return Status();
}

}  // namespace ksana_llm
