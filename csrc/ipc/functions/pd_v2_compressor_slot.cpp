/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/pd_v2_compressor_slot.h"

#include <utility>

#include "ipc/core/ipc_func_serialization.h"
#include "utils/status.h"

namespace ksana_llm {

Status PdV2CompressorSlotRequest::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializePod<uint32_t>(op, ptr, *bytes);
  SerializePod<uint64_t>(req_id, ptr, *bytes);
  return Status();
}

Status PdV2CompressorSlotRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
  op = DeserializePod<uint32_t>(ptr, offset);
  req_id = DeserializePod<uint64_t>(ptr, offset);
  return Status();
}

Status PdV2CompressorSlotResponse::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializePod<uint8_t>(finished ? 1 : 0, ptr, *bytes);
  SerializePod<int64_t>(slot_id, ptr, *bytes);
  return Status();
}

Status PdV2CompressorSlotResponse::Deserialize(const void* ptr) {
  size_t offset = 0;
  finished = DeserializePod<uint8_t>(ptr, offset) != 0;
  slot_id = DeserializePod<int64_t>(ptr, offset);
  return Status();
}

void PdV2CompressorSlotCallable::SetSlotFn(PdV2CompressorSlotFn fn) { slot_fn_ = std::move(fn); }

Status PdV2CompressorSlotCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* /*context*/) {
  const PdV2CompressorSlotRequest* real_req = reinterpret_cast<const PdV2CompressorSlotRequest*>(request);
  PdV2CompressorSlotResponse* real_rsp = reinterpret_cast<PdV2CompressorSlotResponse*>(response);
  if (!slot_fn_ || real_req == nullptr) {
    real_rsp->finished = false;
    real_rsp->slot_id = -1;
    return Status();
  }
  int64_t slot_id = -1;
  real_rsp->finished = slot_fn_(real_req->op, real_req->req_id, &slot_id);
  real_rsp->slot_id = slot_id;
  return Status();
}

}  // namespace ksana_llm
