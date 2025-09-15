/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/report_sampling_output.h"

#include "ipc/ipc_func_serialization.h"

namespace ksana_llm {

Status ReportSamplingOutputRequest::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);

  std::unordered_map<int64_t, std::vector<int>> result;
  for (const auto& sampling_req : sampling_output->sampling_reqs) {
    int64_t req_id = sampling_req.req_id;
    std::vector<int> sampling_result_tokens = *sampling_req.sampling_result_tokens;
    result[req_id] = sampling_result_tokens;
  }

  SerializeKeyToVector<int64_t, int>(result, ptr, *bytes);

  return Status();
}

Status ReportSamplingOutputRequest::Deserialize(const void* ptr) {
  sampling_output = std::make_shared<SamplingOutput>();

  size_t offset = 0;
  DeserializeKeyToVector<int64_t, int>(sampling_output->sampling_result, ptr, offset);

  return Status();
}

Status ReportSamplingOutputCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const ReportSamplingOutputRequest* real_req = reinterpret_cast<const ReportSamplingOutputRequest*>(request);
  schedule_output_queue_->Put(real_req->sampling_output);
  return Status();
}

void ReportSamplingOutputCallable::SetRecvQueue(
    std::shared_ptr<BlockingQueue<std::shared_ptr<SamplingOutput>>> schedule_output_queue) {
  schedule_output_queue_ = schedule_output_queue;
}

}  // namespace ksana_llm
