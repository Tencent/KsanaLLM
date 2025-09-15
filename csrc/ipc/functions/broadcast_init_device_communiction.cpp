/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/broadcast_init_device_communiction.h"
#include "ipc/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status BroadcastInitDeviceCommunicationRequest::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
#ifdef ENABLE_CUDA
  SerializeArray<char>(nccl_uid.internal, NCCL_UNIQUE_ID_BYTES, ptr, *bytes);
#endif

  return Status();
}

Status BroadcastInitDeviceCommunicationRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
#ifdef ENABLE_CUDA
  DeserializeArray<char>(nccl_uid.internal, ptr, offset);
#endif

  return Status();
}

void BroadcastInitDeviceCommunicationCallable::SetContext(std::shared_ptr<Context> context) { context_ = context; }

Status BroadcastInitDeviceCommunicationCallable::Call(const IpcRequest* request, IpcResponse* response,
                                                      IpcContext* context) {
  const BroadcastInitDeviceCommunicationRequest* real_req =
      reinterpret_cast<const BroadcastInitDeviceCommunicationRequest*>(request);
  context_->device->ext->InitNcclParam(real_req->nccl_uid);
  return Status();
}

Status BroadcastInitDeviceCommunicationCallback::Call(const IpcResponse* response, IpcContext* context) {
  Notify();
  return Status();
}

}  // namespace ksana_llm
