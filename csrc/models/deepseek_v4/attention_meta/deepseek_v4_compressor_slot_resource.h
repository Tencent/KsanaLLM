/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "executor/inflight_resource.h"

namespace ksana_llm {

// Manages the lifecycle of compressor state slots for DeepSeek V4.
// Each in-flight request that requires compressor attention gets assigned a
// unique slot index (int). Slots are recycled when the request finishes or is
// recomputed. The pool capacity is RuntimeConfig::SlotPoolCapacity()
// (max_batch_size * max(max_pp_batch_num, 1)) so that all concurrently
// in-flight requests across PP batches can be accommodated.
//
// Thread safety: Alloc/Free (called from the preprocess thread) acquire a
// unique_lock via LockForWrite(); Get/Has (called from the execute thread via
// PrepareCompressor) acquire a shared_lock via LockForRead().
class CompressorSlotResource : public BaseInflightResource<int> {
 public:
  CompressorSlotResource() = default;
  ~CompressorSlotResource() override;

  // ---- InflightResourceInterface overrides ----

  void Init(const RuntimeConfig& runtime_config) override;

  void Alloc(int64_t req_id) override;
  void Free(int64_t req_id) override;
  bool Has(int64_t req_id) override;

  // Non-throwing Alloc. Returns true when req_id holds a slot afterwards (idempotent
  // when it already did), false when the pool is exhausted — after bumping
  // AllocExhaustedCount(). Unlike Alloc, which KLLM_CHECKs (throws) on exhaustion.
  //
  // Required by the pd_v2 reserve path: the decode chief reserves a slot over IPC
  // (PdV2CompressorSlotCallable::Call ← IpcFuncProxy::ExecuteIpcPacketsImpl), and that
  // dispatch chain has no try/catch, so throwing there aborts the whole executor
  // process over one request that could not get a slot. Returning false instead makes
  // the IPC report reserve-failed, which SubmitPrefillRequest already handles by
  // failing that single request. Same reasoning as AllocWithSlot below.
  [[nodiscard]] bool TryAlloc(int64_t req_id);

  // pd_v2 PP cross-stage compressor transfer: adopt an EXPLICIT slot chosen by the
  // decode chief (authority) rather than popping this node's own free-list. Idempotent
  // per req_id. The chief reserves one slot per attn-TP rank on its local stage and
  // advertises the same slot to every PP stage; each remote decode executor adopts it
  // here so the slot it later reads (Get) matches the slot Prefill RDMA-wrote to. Every
  // compressor request holds its slot on every stage for its whole lifetime and frees it
  // everywhere on completion, so the free-sets stay identical across stages ⇒ the
  // chief-chosen slot is always free on the remote. Removes `slot` from free_slot_ so a
  // later plain Alloc on this node cannot hand out the same index.
  //
  // Returns true when req_id holds exactly `slot` afterwards. Returns false — after
  // logging the full context at ERROR and bumping AdoptConflictCount() — when the adopt
  // is refused, i.e. the cross-stage free-set invariant is already broken:
  //   * `slot` out of [0, capacity)               → capacity/config mismatch across stages
  //   * `slot` not in this node's free-list       → another request took it (free-sets diverged)
  //   * req_id already mapped to a DIFFERENT slot → this node self-allocated before K arrived
  // NEVER throws: the only caller runs in the preprocess thread
  // (InflightResourceManager::ProcessScheduleOutput ← model_runner.cpp, which has no
  // try/catch), so an exception here would kill the executor over one bookkeeping
  // divergence. The caller decides the degraded behaviour instead.
  [[nodiscard]] bool AllocWithSlot(int64_t req_id, int slot);

  // Number of refused AllocWithSlot calls (see above). Non-zero means the compressor
  // free-sets diverged across PP stages at least once — the affected requests read
  // compressor state Prefill wrote somewhere else. Exposed for tests / metrics.
  uint64_t AdoptConflictCount() const;

  // Number of TryAlloc calls that found the pool exhausted (see above). Non-zero means
  // concurrent compressor requests exceeded slot_pool_capacity_ at least once and the
  // affected requests were rejected. Exposed for tests / metrics.
  uint64_t AllocExhaustedCount() const;

  // Number of slots reclaimed by SweepStale since Init. Exposed for tests / metrics.
  uint64_t SweptStaleCount() const;

  // Self-healing reconciliation: reclaim slots held by req_ids absent from the engine's full live
  // request set; absence from one schedule output alone is not death.
  void SweepStale(const LiveRequestSet& live_reqs) override;

 protected:
  // ---- BaseInflightResource<int> override ----
  // Called by Get() under shared_lock (via LockForRead).
  int DoGetUnderLock(int64_t req_id) override;

 private:
  // Shared body of Alloc / TryAlloc / AllocWithSlot. The write lock must already be held.
  // Returns false only when the pool is exhausted; idempotent per req_id.
  bool DoAllocUnderLock(int64_t req_id);

  // Called under the write lock: every holder and its slot, for the sweep / exhaustion dump.
  std::string DescribeHoldersUnderLock() const;

  // Map from request id to allocated slot index.
  std::unordered_map<int64_t, int> req_to_slot_;

  // Pool of available (free) slot indices, used as a stack (LIFO).
  // Vector provides contiguous storage and better cache behaviour than std::queue/deque.
  // LIFO order means recently freed slots are reused first, improving GPU state cache locality.
  std::vector<int> free_slot_;

  // Total number of slots (= max_batch_size * max_pp_batch_num), set by Init.
  size_t slot_pool_capacity_ = 0;

  // Count of refused AllocWithSlot calls (cross-stage free-set divergence).
  // Written under LockForWrite, read under LockForRead.
  uint64_t adopt_conflict_count_ = 0;

  // Count of TryAlloc calls refused because free_slot_ was empty.
  // Written under LockForWrite, read under LockForRead.
  uint64_t alloc_exhausted_count_ = 0;

  // pd_v2 decode chief's IPC reserve: the slot is held before the request appears in any schedule
  // output, so the sweep must not treat that absence as staleness. Guarded by the same mutex.
  std::unordered_set<int64_t> externally_held_;

  // Slots reclaimed by SweepStale since Init.
  uint64_t swept_stale_count_ = 0;
};

}  // namespace ksana_llm
