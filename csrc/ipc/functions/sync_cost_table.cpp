/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/sync_cost_table.h"

#include "ipc/core/ipc_func_serialization.h"
#include "runtime/cost_table.h"
#include "utils/status.h"

namespace ksana_llm {

Status SyncCostTableRequest::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeVector<size_t>(keys, ptr, *bytes);
  SerializeVector<int64_t>(values, ptr, *bytes);
  return Status();
}

Status SyncCostTableRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
  DeserializeVector<size_t>(keys, ptr, offset);
  DeserializeVector<int64_t>(values, ptr, offset);
  return Status();
}

Status SyncCostTableCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const SyncCostTableRequest* real_req = reinterpret_cast<const SyncCostTableRequest*>(request);
  if (real_req->keys.size() != real_req->values.size()) {
    const Status status(RET_INVALID_ARGUMENT, "DSpark cost table key/value count mismatch");
    KLLM_LOG_WARNING << "SyncCostTableCallable: discarding cost table sync; keeping previous table: "
                     << status.GetMessage();
    return status;
  }
  CostTable table;
  for (size_t i = 0; i < real_req->keys.size(); ++i) {
    const Status status = table.PutEncoded(real_req->keys[i], real_req->values[i]);
    if (!status.OK()) {
      KLLM_LOG_WARNING << "SyncCostTableCallable: discarding cost table sync; keeping previous table: entry=" << i
                       << ", key=" << real_req->keys[i] << ", elapsed_ns=" << real_req->values[i] << ", "
                       << status.GetMessage();
      return status;
    }
  }
  DSparkCostTableStore::Publish(std::move(table));
  return Status();
}

Status SyncCostTableCallback::Call(const IpcResponse* response, IpcContext* context) {
  Notify();
  return Status();
}

}  // namespace ksana_llm
