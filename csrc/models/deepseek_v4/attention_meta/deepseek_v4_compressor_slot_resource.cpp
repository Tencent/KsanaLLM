/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"

#include <algorithm>

namespace ksana_llm {

// The explicitly-defined destructor serves as the key function for vtable emission.
// It must be non-inline and defined in this translation unit.
CompressorSlotResource::~CompressorSlotResource() = default;

void CompressorSlotResource::Init(const RuntimeConfig& runtime_config) {
  slot_pool_capacity_ = runtime_config.SlotPoolCapacity();

  KLLM_LOG_INFO << "CompressorSlotResource init: slot_pool_capacity=" << slot_pool_capacity_
                << " (= max_batch_size=" << runtime_config.max_batch_size
                << " * max_pp_batch_num=" << runtime_config.max_pp_batch_num << ")";

  // The pool is initially full: all indices are free.
  free_slot_.reserve(slot_pool_capacity_);
  for (size_t i = 0; i < slot_pool_capacity_; ++i) {
    free_slot_.push_back(static_cast<int>(i));
  }
}

bool CompressorSlotResource::DoAllocUnderLock(int64_t req_id) {
  if (req_to_slot_.find(req_id) != req_to_slot_.end()) {
    return true;  // Already allocated.
  }
  if (free_slot_.empty()) {
    return false;
  }
  req_to_slot_.emplace(req_id, free_slot_.back());
  free_slot_.pop_back();
  return true;
}

void CompressorSlotResource::Alloc(int64_t req_id) {
  auto lock = LockForWrite();
  KLLM_CHECK_WITH_INFO(DoAllocUnderLock(req_id),
                       fmt::format("CompressorSlotResource: free_slot pool exhausted (in-flight={}). "
                                   "Total concurrent compressor requests across all PP batches exceeded the slot pool "
                                   "capacity (max_batch_size * max_pp_batch_num = {}). This usually means "
                                   "Free was not called for some finished or recomputed requests.",
                                   req_to_slot_.size(), slot_pool_capacity_));
}

bool CompressorSlotResource::TryAlloc(int64_t req_id) {
  auto lock = LockForWrite();
  if (DoAllocUnderLock(req_id)) {
    return true;
  }
  ++alloc_exhausted_count_;
  // Deliberately NOT an error here. The only caller is the PD reserve IPC answerer
  // (InferenceExecutor's PdV2ReserveCompressorSlot handler), whose caller
  // MooncakeEngineConnector::ReserveCompressorSlot retries this up to 8 times at 20ms
  // spacing precisely because the admission gate's release and this pool's Free run one
  // dispatch round apart (see the comment on kReserveMaxAttempts). The overwhelmingly
  // common case is therefore a transient that attempt 2 wins: a 12k-request run showed
  // 1972 exhaustions here, 2347 attempt-2 recoveries and exactly ONE request that
  // actually died. Logging ERROR per attempt made the executor log look like a fault
  // storm and hid the one real failure. The retry loop already logs WARNING per failed
  // attempt with the request id, and returns the Status so the caller owns the ERROR on
  // final give-up. Keep the counter (AllocExhaustedCount / the DEBUG line below) as the
  // only signal from this layer.
  KLLM_LOG_DEBUG << "CompressorSlotResource::TryAlloc: free_slot pool exhausted (in-flight=" << req_to_slot_.size()
                 << ") for req " << req_id << " of " << slot_pool_capacity_
                 << " slots; reporting failure so the caller can retry after the executor-side Free "
                    "catches up. exhausted="
                 << alloc_exhausted_count_;
  return false;
}

bool CompressorSlotResource::AllocWithSlot(int64_t req_id, int slot) {
  auto lock = LockForWrite();
  auto existing = req_to_slot_.find(req_id);
  if (existing != req_to_slot_.end()) {
    if (existing->second == slot) {
      return true;  // Idempotent re-adopt (e.g. across PP micro-batches).
    }
    // The exact corruption the chief-authority design exists to prevent: this node
    // already handed req_id a DIFFERENT slot (it self-allocated before K arrived), so
    // its Get() would read slot `existing->second` while Prefill RDMA-wrote to `slot`.
    // Accepting this silently means garbled output with zero log evidence.
    ++adopt_conflict_count_;
    KLLM_LOG_ERROR << "CompressorSlotResource::AllocWithSlot: req " << req_id << " already holds slot "
                   << existing->second << " but the decode chief advertised slot " << slot
                   << ". The PP stages' compressor free-sets diverged (this node self-allocated instead of "
                      "adopting). Compressor state for this request is NOT the state Prefill transferred. "
                      "conflicts="
                   << adopt_conflict_count_;
    return false;
  }
  if (slot < 0 || static_cast<size_t>(slot) >= slot_pool_capacity_) {
    ++adopt_conflict_count_;
    KLLM_LOG_ERROR << "CompressorSlotResource::AllocWithSlot: slot " << slot << " out of range [0,"
                   << slot_pool_capacity_ << ") for req " << req_id
                   << ". The decode chief advertised a slot outside this node's pool — a capacity/config "
                      "mismatch across PP stages. conflicts="
                   << adopt_conflict_count_;
    return false;
  }
  // Remove `slot` from the free-list so a later plain Alloc on this node cannot reuse it.
  // It MUST be present: under the chief-authority design every request adopts its
  // chief-chosen slot and never self-allocates, so the free-sets mirror the authority.
  auto it = std::find(free_slot_.begin(), free_slot_.end(), slot);
  if (it == free_slot_.end()) {
    ++adopt_conflict_count_;
    KLLM_LOG_ERROR << "CompressorSlotResource::AllocWithSlot: chief-chosen slot " << slot
                   << " not free on this node for req " << req_id << " (in-flight=" << req_to_slot_.size()
                   << "). The PP stages' compressor free-sets diverged — a request self-allocated instead of "
                      "adopting its chief slot, or Free was missed. conflicts="
                   << adopt_conflict_count_;
    return false;
  }
  free_slot_.erase(it);
  req_to_slot_.emplace(req_id, slot);
  return true;
}

uint64_t CompressorSlotResource::AdoptConflictCount() const {
  auto lock = LockForRead();
  return adopt_conflict_count_;
}

uint64_t CompressorSlotResource::AllocExhaustedCount() const {
  auto lock = LockForRead();
  return alloc_exhausted_count_;
}

void CompressorSlotResource::Free(int64_t req_id) {
  auto lock = LockForWrite();
  auto it = req_to_slot_.find(req_id);
  if (it == req_to_slot_.end()) {
    return;  // Not in map; nothing to free.
  }
  free_slot_.push_back(it->second);
  req_to_slot_.erase(it);
}

void CompressorSlotResource::SweepStale(const LiveRequestSet& live_reqs) {
  auto lock = LockForWrite();
  // 只在空闲槽位接近耗尽时对账（< 1/8 容量）：正常水位直接返回，不构造 live 集合；
  // 阈值内对账也不会误伤仍在上一个 schedule output 里执行 in-flight forward 的请求。
  if (free_slot_.size() * 8 >= slot_pool_capacity_) {
    return;
  }
  uint64_t reclaimed = 0;
  for (auto it = req_to_slot_.begin(); it != req_to_slot_.end();) {
    if (!live_reqs.Contains(it->first)) {
      free_slot_.push_back(it->second);
      it = req_to_slot_.erase(it);
      ++reclaimed;
    } else {
      ++it;
    }
  }
  if (reclaimed > 0) {
    KLLM_LOG_WARNING << "CompressorSlotResource: reclaimed " << reclaimed
                     << " stale slot(s) not present in the current schedule output, in-flight="
                     << req_to_slot_.size() << ", free=" << free_slot_.size();
  }
}

bool CompressorSlotResource::Has(int64_t req_id) {
  auto lock = LockForRead();
  return req_to_slot_.find(req_id) != req_to_slot_.end();
}

int CompressorSlotResource::DoGetUnderLock(int64_t req_id) {
  // Called under shared_lock held by BaseInflightResource::Get().
  return req_to_slot_.at(req_id);
}

}  // namespace ksana_llm
