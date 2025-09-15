/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/broadcast_schdule_output.h"

#include "ipc/ipc_func_serialization.h"

namespace ksana_llm {

Status BroadcastScheduleOutputRequest::Serialize(void* ptr, size_t* bytes) const {
  return ScheduleOutputParser::SerializeScheduleOutput(schedule_output.get(), ptr, bytes);
}

Status BroadcastScheduleOutputRequest::Deserialize(const void* ptr) {
  schedule_output = std::make_shared<ScheduleOutput>();
  return ScheduleOutputParser::DeserializeScheduleOutput(ptr, schedule_output.get());
}

Status BroadcastScheduleOutputCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const BroadcastScheduleOutputRequest* real_req = reinterpret_cast<const BroadcastScheduleOutputRequest*>(request);
  schedule_output_queue_->Put(real_req->schedule_output);
  return Status();
}

void BroadcastScheduleOutputCallable::SetRecvQueue(
    std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> schedule_output_queue) {
  schedule_output_queue_ = schedule_output_queue;
}

}  // namespace ksana_llm
