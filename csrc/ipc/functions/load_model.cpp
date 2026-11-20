/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/load_model.h"

#include <exception>

#include "ipc/core/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status LoadModelRequest::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  const bool has_embedding_store = !embedding_store.name.empty();
  SerializePod<bool>(has_embedding_store, ptr, *bytes);
  if (has_embedding_store) {
    SerializeString(embedding_store.embedding_store_id, ptr, *bytes);
    SerializeString(embedding_store.name, ptr, *bytes);
    SerializePod<uint64_t>(embedding_store.capacity, ptr, *bytes);
    SerializePod<uint64_t>(embedding_store.generation, ptr, *bytes);
    SerializePod<uint64_t>(embedding_store.offset, ptr, *bytes);
    SerializePod<uint64_t>(embedding_store.bytes, ptr, *bytes);
  }
  return Status();
}

Status LoadModelRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
  embedding_store = {};
  if (DeserializePod<bool>(ptr, offset)) {
    embedding_store.embedding_store_id = DeserializeString(ptr, offset);
    embedding_store.name = DeserializeString(ptr, offset);
    embedding_store.capacity = DeserializePod<uint64_t>(ptr, offset);
    embedding_store.generation = DeserializePod<uint64_t>(ptr, offset);
    embedding_store.offset = DeserializePod<uint64_t>(ptr, offset);
    embedding_store.bytes = DeserializePod<uint64_t>(ptr, offset);
  }
  return Status();
}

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
  const auto* req = static_cast<const LoadModelRequest*>(request);
  auto* rsp = static_cast<LoadModelResponse*>(response);
  try {
    model_instance_->Load();
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
    if (!req->embedding_store.name.empty()) {
      // embedding_mappings_ retains this registration until the Executor shuts down.
      EmbeddingStore::Map(req->embedding_store, true);
    }
#endif
    rsp->result_status = Status();
  } catch (const std::exception& error) {
    rsp->result_status = Status(RET_RUNTIME_FAILED, error.what());
  } catch (...) {
    rsp->result_status = Status(RET_RUNTIME_FAILED, "Unknown exception during load_model.");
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
