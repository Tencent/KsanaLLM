/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"

#include <algorithm>
#include <sstream>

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
  // The scheduler now owns this request's slot, so it is no longer an external (pd_v2) reserve.
  externally_held_.erase(req_id);
  KLLM_CHECK_WITH_INFO(DoAllocUnderLock(req_id),
                       fmt::format("CompressorSlotResource: free_slot pool exhausted (in-flight={}). "
                                   "Total concurrent compressor requests across all PP batches exceeded the slot pool "
                                   "capacity (max_batch_size * max_pp_batch_num = {}). This usually means "
                                   "Free was not called for some finished or recomputed requests. holders=[{}]",
                                   req_to_slot_.size(), slot_pool_capacity_, DescribeHoldersUnderLock()));
}

bool CompressorSlotResource::TryAlloc(int64_t req_id) {
  auto lock = LockForWrite();
  if (DoAllocUnderLock(req_id)) {
    // Reserved by the pd_v2 decode chief before the request exists in any schedule output; mark
    // it so SweepStale never mistakes that absence for staleness.
    externally_held_.insert(req_id);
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
  externally_held_.erase(req_id);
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
  externally_held_.erase(req_id);
  auto it = req_to_slot_.find(req_id);
  if (it == req_to_slot_.end()) {
    return;  // Not in map; nothing to free.
  }
  free_slot_.push_back(it->second);
  req_to_slot_.erase(it);
}

std::string CompressorSlotResource::DescribeHoldersUnderLock() const {
  std::ostringstream oss;
  for (const auto& entry : req_to_slot_) {
    oss << "req=" << entry.first << " slot=" << entry.second
        << (externally_held_.count(entry.first) != 0 ? " pd_reserved" : "") << "; ";
  }
  return oss.str();
}

void CompressorSlotResource::SweepStale(const LiveRequestSet& live_reqs) {
  std::vector<int64_t> stale;
  std::string holders_desc;
  {
    auto lock = LockForWrite();
    // Only reconcile when free slots are close to exhaustion (< 1/8 capacity); at normal
    // watermark this stays a single size check.
    if (free_slot_.size() * 8 >= slot_pool_capacity_) {
      return;
    }
    stale.reserve(req_to_slot_.size());
    for (const auto& entry : req_to_slot_) {
      if (live_reqs.Contains(entry.first)) {
        continue;
      }
      // pd_v2 reserve: the slot is about to be RDMA-written by Prefill, never reclaim it.
      if (externally_held_.count(entry.first) != 0) {
        continue;
      }
      stale.push_back(entry.first);
    }
    if (!stale.empty()) {
      holders_desc = DescribeHoldersUnderLock();
    }
  }

  if (stale.empty()) {
    return;
  }

  // Free() must run with the write lock RELEASED: it re-acquires that non-recursive mutex and is
  // virtual, so subclasses do their own cleanup there (e.g. Qwen35 re-arms first_forward_).
  for (const int64_t req_id : stale) {
    Free(req_id);
  }

  auto lock = LockForWrite();
  swept_stale_count_ += stale.size();
  std::ostringstream reclaimed_ids;
  for (size_t i = 0; i < stale.size(); ++i) {
    reclaimed_ids << (i == 0 ? "" : ",") << stale[i];
  }
  KLLM_LOG_WARNING << "CompressorSlotResource: reclaimed " << stale.size()
                   << " slot(s) of requests absent from the engine's live request set, req_ids=[" << reclaimed_ids.str()
                   << "], in-flight=" << req_to_slot_.size() << ", free=" << free_slot_.size()
                   << ", capacity=" << slot_pool_capacity_ << ", swept_total=" << swept_stale_count_
                   << ", holders_before=[" << holders_desc << "]";
}

uint64_t CompressorSlotResource::SweptStaleCount() const {
  auto lock = LockForRead();
  return swept_stale_count_;
}

bool CompressorSlotResource::Has(int64_t req_id) {
  auto lock = LockForRead();
  return req_to_slot_.find(req_id) != req_to_slot_.end();
}

int CompressorSlotResource::DoGetUnderLock(int64_t req_id) {
  // Called under shared_lock held by BaseInflightResource::Get().
  auto it = req_to_slot_.find(req_id);
  KLLM_CHECK_WITH_INFO(it != req_to_slot_.end(),
                       fmt::format("COMPRESSOR SLOT LOST: req {} holds no compressor slot (reclaimed while live or "
                                   "never allocated), in-flight={}",
                                   req_id, req_to_slot_.size()));
  return it->second;
}

}  // namespace ksana_llm
