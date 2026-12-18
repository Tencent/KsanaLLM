/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "ipc/core/ipc_func_types.h"

namespace ksana_llm {

// Engine → Executor query for the pd_v2 KV pool base VA and shape that
// the executor process registered with Mooncake at boot. The engine
// connector uses this to fill DecodeTarget.kv_pool_base_va in outbound
// PrefillRequest frames; the value lives in the executor process address
// space, but Mooncake only needs the VA + segment_id to RDMA-write into
// it (the remote engine's openSegment resolves the SegmentID separately,
// the VA is just a passive offset on the remote side).
class GetKvPoolBaseVaRequest : public IpcRequest {
 public:
  virtual ~GetKvPoolBaseVaRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // Which pool the engine is querying. 0 = main KV (legacy default), 1 = SWA,
  // 2 = c128 compressor-state, 3 = c4 compressor-state, 4 = c4-indexer
  // compressor-state (values mirror pd_v2::PdV2PoolType). The executor-side
  // query fn dispatches on this. Response field meanings vary by pool type
  // (see GetKvPoolBaseVaResponse).
  uint32_t pool_type = 0;
};

class GetKvPoolBaseVaResponse : public IpcResponse {
 public:
  virtual ~GetKvPoolBaseVaResponse() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // OK when the executor has called RegisterKvPool already; if the
  // engine queries too early the executor responds with registered=false
  // and the engine retries (the executor publishes via RegisterKvPool
  // synchronously during boot, so post-boot calls always succeed).
  bool registered = false;
  uint64_t kv_pool_base_va = 0;
  uint64_t total_bytes = 0;
  // Field meaning by pool_type:
  //   main KV     : block_size / num_blocks / num_layers
  //   SWA         : swa_block_size / num_blocks / (unused)
  //   c128 / c4 / c4-indexer : slot_stride_bytes / slot_num / (unused)
  uint64_t block_size = 0;
  uint64_t num_blocks = 0;
  uint64_t num_layers = 0;
  // main KV only: per-layer prefix-sum byte offsets inside one block
  // (size num_layers + 1, [0] == 0, back() == block_size). Empty for every other
  // pool type, and for a model whose cache layout publishes no table — the reader
  // then falls back to the uniform block_size / num_layers stride.
  std::vector<uint64_t> layer_offsets;
};

// Type-erased query function bound by the executor-side pd_v2 connector
// (signature mirrors PdV2ConnectorInterface — backend lives in a .so).
// pool_type selects the pool (0=main KV, 1=SWA, 2=c128 state, 3=c4 state,
// 4=c4-indexer state; values mirror pd_v2::PdV2PoolType). Out params:
// base_va, total_bytes, block_size/stride, num_blocks/slot_num, num_layers.
// Returns true if the requested pool is registered. The last out param receives
// the main-KV per-layer offset table when one is published (left untouched
// otherwise, and always for non-main pools); it may be null.
using GetKvPoolBaseVaQueryFn = std::function<bool(
    uint32_t /*pool_type*/, uint64_t* /*base_va*/, uint64_t* /*total_bytes*/, uint64_t* /*block_size_or_stride*/,
    uint64_t* /*num_blocks_or_slots*/, uint64_t* /*num_layers*/, std::vector<uint64_t>* /*layer_offsets*/)>;

class GetKvPoolBaseVaCallable : public IpcCallable {
 public:
  virtual ~GetKvPoolBaseVaCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  // Bound by ksana_executor boot after the pd_v2 executor connector is
  // constructed. The callable invokes this fn to answer engine queries;
  // it returns false (registered=false) until RegisterKvPool runs.
  void SetQueryFn(GetKvPoolBaseVaQueryFn fn);

 private:
  GetKvPoolBaseVaQueryFn query_fn_;
};

class GetKvPoolBaseVaCallback : public IpcCallback {
 public:
  virtual ~GetKvPoolBaseVaCallback() {}
};

}  // namespace ksana_llm
