/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/broadcast_create_block_manager.h"

#include "ipc/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/memory_allocator.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status BroadcastCreateBlockManagerRequest::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  size_t group_size = block_allocator_manager_config.size();
  SerializePod<size_t>(group_size, ptr, *bytes);

  for (const auto& [dp_id, config] : block_allocator_manager_config) {
    SerializePod<int>(dp_id, ptr, *bytes);

    SerializeVector<int>(config.devices, ptr, *bytes);
    SerializePod<size_t>(config.device_block_num, ptr, *bytes);
    SerializePod<size_t>(config.host_block_num, ptr, *bytes);
    SerializePod<size_t>(config.block_size, ptr, *bytes);
  }
  return Status();
}

Status BroadcastCreateBlockManagerRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
  size_t group_size = DeserializePod<size_t>(ptr, offset);

  for (size_t i = 0; i < group_size; ++i) {
    int dp_id = DeserializePod<int>(ptr, offset);
    BlockAllocatorGroupConfig config;

    DeserializeVector<int>(config.devices, ptr, offset);
    config.device_block_num = DeserializePod<size_t>(ptr, offset);
    config.host_block_num = DeserializePod<size_t>(ptr, offset);
    config.block_size = DeserializePod<size_t>(ptr, offset);

    block_allocator_manager_config[dp_id] = config;
  }
  return Status();
}

Status BroadcastCreateBlockManagerResponse::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeStatus(result_status, ptr, *bytes);
  return Status();
}

Status BroadcastCreateBlockManagerResponse::Deserialize(const void* ptr) {
  size_t offset = 0;
  result_status = DeserializeStatus(ptr, offset);
  return Status();
}

void BroadcastCreateBlockManagerCallable::SetBlockAllocatorManager(
    std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  block_allocator_manager_ = block_allocator_manager;
}

Status BroadcastCreateBlockManagerCallable::Call(const IpcRequest* request, IpcResponse* response,
                                                 IpcContext* context) {
  const BroadcastCreateBlockManagerRequest* real_req =
      reinterpret_cast<const BroadcastCreateBlockManagerRequest*>(request);

  block_allocator_manager_->Initialize(real_req->block_allocator_manager_config);
  return Status();
}

Status BroadcastCreateBlockManagerCallback::Call(const IpcResponse* response, IpcContext* context) {
  const BroadcastCreateBlockManagerResponse* rsp =
      reinterpret_cast<const BroadcastCreateBlockManagerResponse*>(response);
  if (!rsp->result_status.OK()) {
    KLLM_LOG_ERROR << "Create block manager failed, info: " << rsp->result_status.GetMessage();
    load_status = rsp->result_status;
  }
  Notify();
  return Status();
}

}  // namespace ksana_llm
