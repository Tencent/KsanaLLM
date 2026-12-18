/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <functional>

#include "ipc/core/ipc_func_types.h"

namespace ksana_llm {

// Engine → Executor synchronous request to reserve/release a per-request
// compressor slot (pd_v2 M1 mechanism). The c128/c4 compressor state is
// slot-addressed on the Decode executor (base + slot_id * stride); the slot
// is reserved up-front by the Decode engine at SubmitPrefillRequest time so
// the peer Prefill can RDMA-write the compressor state during prefill, before
// the request reaches the decode step.
//
//   op = 0 (reserve): executor calls CompressorSlotResource::Alloc(req_id)
//                     (idempotent — the later ProcessScheduleOutput reuses it)
//                     and returns the slot id.
//   op = 1 (release): executor calls CompressorSlotResource::Free(req_id) when
//                     the request fails before reaching the decode step.
class PdV2CompressorSlotRequest : public IpcRequest {
 public:
  virtual ~PdV2CompressorSlotRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  uint32_t op = 0;      // 0 = reserve, 1 = release
  uint64_t req_id = 0;
};

class PdV2CompressorSlotResponse : public IpcResponse {
 public:
  virtual ~PdV2CompressorSlotResponse() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // Whether the executor finished applying the op: it had the
  // CompressorSlotResource bound and Alloc/Free ran.
  bool finished = false;
  // Reserved slot id for a reserve op; -1 for release / failure / no resource.
  int64_t slot_id = -1;
};

// Type-erased answerer bound by ksana_executor boot. reserve → Alloc + Get,
// release → Free. Returns true when the CompressorSlotResource was present.
using PdV2CompressorSlotFn = std::function<bool(uint32_t /*op*/, uint64_t /*req_id*/, int64_t* /*out_slot_id*/)>;

class PdV2CompressorSlotCallable : public IpcCallable {
 public:
  virtual ~PdV2CompressorSlotCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  // Bound by ksana_executor boot (InferenceExecutor::BootstrapPdV2Connector).
  // The callable invokes this fn to reserve/release slots; it returns false
  // (ok=false) until the executor's InflightResourceManager has the resource.
  void SetSlotFn(PdV2CompressorSlotFn fn);

 private:
  PdV2CompressorSlotFn slot_fn_;
};

class PdV2CompressorSlotCallback : public IpcCallback {
 public:
  virtual ~PdV2CompressorSlotCallback() {}
};

}  // namespace ksana_llm
