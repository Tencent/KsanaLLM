/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/dispatch_schdule_output.h"

#include "ipc/core/ipc_func_serialization.h"
#include "multimodal/embedding_store.h"
#include "runtime/executor_infer_request.h"
#include "utils/logger.h"
#include "utils/tensor.h"

namespace ksana_llm {

Status DispatchScheduleOutputRequest::Serialize(void* ptr, size_t* bytes) const {
  if (schedule_output) {
    return ScheduleOutputParser::SerializeScheduleOutput(schedule_output.get(), ptr, bytes);
  }

  if (serialized_packet) {
    memcpy(ptr, serialized_packet->body, serialized_packet->size);
    *bytes = serialized_packet->size;
  }

  return Status();
}

Status DispatchScheduleOutputRequest::Deserialize(const void* ptr) {
  schedule_output = std::make_shared<ScheduleOutput>();
  return ScheduleOutputParser::DeserializeScheduleOutput(ptr, schedule_output.get());
}

Status DispatchScheduleOutputCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const auto* real_req = static_cast<const DispatchScheduleOutputRequest*>(request);
#ifdef ENABLE_CUDA
  // Only newly deserialized requests need registration confirmation; patches reuse their tensors.
  const auto register_embeddings = [](const std::vector<Tensor>& tensors) {
    for (const auto& tensor : tensors) {
      if (const auto& reference = tensor.GetEmbeddingReference()) EmbeddingStore::Map(*reference, true);
    }
  };
  for (const auto& req : real_req->schedule_output->executor_running_reqs) {
    register_embeddings(req->input_refit_embedding.embedding_tensors);
    register_embeddings(req->input_refit_embedding.additional_tensors);
  }
#endif
  if (!real_req->schedule_output->build_ahead_tokens.empty()) {
    token_handoff_queue_->Put(real_req->schedule_output);
  } else {
    schedule_output_queue_->Put(real_req->schedule_output);
  }
  return Status();
}

void DispatchScheduleOutputCallable::SetRecvQueues(
    std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> schedule_output_queue,
    std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> token_handoff_queue) {
  schedule_output_queue_ = schedule_output_queue;
  token_handoff_queue_ = token_handoff_queue;
}

}  // namespace ksana_llm
