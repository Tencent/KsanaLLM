/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/init_device_communication.h"

#include <exception>

#include "ipc/core/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status InitDeviceCommunicationRequest::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  // CUDA's ncclUniqueId and HIP's ncclUniqueId (RCCL) are layout-compatible —
  // both wrap NCCL_UNIQUE_ID_BYTES of opaque bytes.
  SerializeArray<char>(nccl_uid.internal, NCCL_UNIQUE_ID_BYTES, ptr, *bytes);
#elif defined(ENABLE_KUNLUN)
  SerializeArray<char>(bkcl_uid.id, 128, ptr, *bytes);
#endif

  return Status();
}

Status InitDeviceCommunicationRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  DeserializeArray<char>(nccl_uid.internal, ptr, offset);
#elif defined(ENABLE_KUNLUN)
  DeserializeArray<char>(bkcl_uid.id, ptr, offset);
#endif

  return Status();
}

Status InitDeviceCommunicationResponse::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeStatus(result_status, ptr, *bytes);
  return Status();
}

Status InitDeviceCommunicationResponse::Deserialize(const void* ptr) {
  size_t offset = 0;
  result_status = DeserializeStatus(ptr, offset);
  return Status();
}

void InitDeviceCommunicationCallable::SetContext(std::shared_ptr<Context> context) { context_ = context; }

Status InitDeviceCommunicationCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  auto* real_rsp = static_cast<InitDeviceCommunicationResponse*>(response);
  real_rsp->result_status = Status();
  try {
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
    const InitDeviceCommunicationRequest* real_req = static_cast<const InitDeviceCommunicationRequest*>(request);
    // CP/DCP sub-groups are derived by the selected communication implementation.
    // Both sizes default to one, so ordinary TP creates no extra communicator.
    context_->device->ext->InitNcclParam(
        real_req->nccl_uid, static_cast<int>(context_->global->GetAttentionTensorParallelSizeForCp()),
        static_cast<int>(context_->global->GetContextParallelSize()), static_cast<int>(context_->global->GetDcpSize()));
#elif defined(ENABLE_KUNLUN)
    const InitDeviceCommunicationRequest* real_req = static_cast<const InitDeviceCommunicationRequest*>(request);
    context_->device->ext->SetBKCLUniqueId(real_req->bkcl_uid);
    int tp_size = context_->global->GetTensorParallelSize();
    int device_id = context_->device->GetDeviceId();
    context_->device->ext->InitBkcl(device_id, tp_size);
#endif
  } catch (const std::exception& error) {
    real_rsp->result_status = Status(RET_RUNTIME_FAILED, error.what());
  } catch (...) {
    real_rsp->result_status = Status(RET_RUNTIME_FAILED, "Unknown device communication initialization exception.");
  }
  // This invocation is asynchronous and its caller waits for every callback.
  // Return initialization failures in the normal response so the callback can
  // always notify that waiter instead of being skipped by the IPC error path.
  return Status();
}

Status InitDeviceCommunicationCallback::Call(const IpcResponse* response, IpcContext* context) {
  const auto* real_rsp = static_cast<const InitDeviceCommunicationResponse*>(response);
  if (init_status.OK() && !real_rsp->result_status.OK()) {
    init_status = real_rsp->result_status;
  }
  Notify();
  return Status();
}

}  // namespace ksana_llm
