/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/global_cache_put_done.h"

#include "batch_scheduler/global_cache_put_tracker.h"
#include "ipc/core/ipc_func_serialization.h"
#include "utils/logger.h"

namespace ksana_llm {

Status GlobalCachePutDoneRequest::Serialize(void* ptr, size_t* bytes) const {
  size_t offset = 0;
  SerializePod<int>(device_id, ptr, offset);
  SerializePod<int64_t>(req_id, ptr, offset);
  SerializePod<int>(fa_put_blocks, ptr, offset);
  SerializePod<int>(swa_put_blocks, ptr, offset);
  *bytes = offset;
  return Status();
}

Status GlobalCachePutDoneRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
  device_id = DeserializePod<int>(ptr, offset);
  req_id = DeserializePod<int64_t>(ptr, offset);
  fa_put_blocks = DeserializePod<int>(ptr, offset);
  swa_put_blocks = DeserializePod<int>(ptr, offset);
  return Status();
}

Status GlobalCachePutDoneCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const GlobalCachePutDoneRequest* real_req = reinterpret_cast<const GlobalCachePutDoneRequest*>(request);

  KLLM_LOG_SCHEDULER << "received put done notification, device_id=" << real_req->device_id
                     << ", req_id=" << real_req->req_id << ", fa_put_blocks=" << real_req->fa_put_blocks
                     << ", swa_put_blocks=" << real_req->swa_put_blocks;

  // tracker 只在 master。worker 没有 tracker，把本机卡号交给 forwarder 回传。
  if (tracker_) {
    tracker_->OnDevicePutDone(real_req->device_id, real_req->req_id, real_req->fa_put_blocks, real_req->swa_put_blocks);
  } else if (forwarder_) {
    forwarder_(real_req->device_id, real_req->req_id, real_req->fa_put_blocks, real_req->swa_put_blocks);
  } else {
    KLLM_LOG_WARNING << "tracker not set";
  }

  return Status();
}

void GlobalCachePutDoneCallable::SetGlobalCachePutTracker(std::shared_ptr<GlobalCachePutTracker> tracker) {
  tracker_ = tracker;
}

// worker 没有 tracker 时注入；卡号仍是本机卡号。
void GlobalCachePutDoneCallable::SetPutDoneForwarder(GlobalCachePutDoneForwarder forwarder) {
  forwarder_ = std::move(forwarder);
}

}  // namespace ksana_llm
