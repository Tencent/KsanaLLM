/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/inflight_resource.h"

#include <algorithm>

#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "runtime/executor_infer_request.h"

namespace ksana_llm {

namespace {
// Extract the chief-chosen compressor slot advertised for this request in its pd_v2
// decode topology. Under the chief-authority cross-stage design (BuildPrefillRequest)
// every PP stage that carries a compressor pool advertises the SAME slot K, so the
// first state_targets entry with slot >= 0 is authoritative. Returns -1 when no stage
// advertises a slot (non-pd_v2, non-compressor, or SWA-only model) → plain Alloc.
int ExtractPdV2CompressorSlot(const std::shared_ptr<ExecutorInferRequest>& req) {
  // PP cross-stage: the entry decode node stamps the chief-chosen slot onto the topology
  // header (pd_v2_compressor_slot) at kv-done. On a remote PP worker this scalar is the
  // ONLY carrier of K — the per-stage state_targets slot is populated only in the
  // Prefill-bound topology, never in the topology forwarded to the worker. Prefer it.
  if (req->pd_v2_decode_topology.pd_v2_compressor_slot >= 0) {
    return req->pd_v2_decode_topology.pd_v2_compressor_slot;
  }
  // Fallback (entry/local stage, or older wire): scan per-stage state_targets. Under the
  // chief-authority design every stage that carries a compressor pool advertises the SAME
  // slot K, so the first entry with slot >= 0 is authoritative. -1 → plain Alloc.
  for (const auto& stage : req->pd_v2_decode_topology.stages) {
    for (const auto& tgt : stage.state_targets) {
      if (tgt.decode_compressor_slot_id >= 0) {
        return tgt.decode_compressor_slot_id;
      }
    }
  }
  return -1;
}
}  // namespace


void LiveRequestSet::Build() const {
  ids_.reserve(std::max<size_t>(schedule_output_.executor_running_reqs.size(), 16));
  for (const auto& req : schedule_output_.executor_running_reqs) {
    if (req != nullptr) {
      ids_.insert(req->req_id);
    }
  }
  for (const auto& per_dp_vec : schedule_output_.finish_req_ids) {
    ids_.insert(per_dp_vec.begin(), per_dp_vec.end());
  }
  for (const auto& per_dp_vec : schedule_output_.recompute_req_ids) {
    ids_.insert(per_dp_vec.begin(), per_dp_vec.end());
  }
  built_ = true;
}

void InflightResourceManager::RegisterResource(const std::string& name,
                                               std::shared_ptr<InflightResourceInterface> resource) {
  if (!resource) {
    KLLM_LOG_WARNING << "InflightResourceManager: ignoring null registration for name '" << name << "'";
    return;
  }
  KLLM_CHECK_WITH_INFO(resources_.find(name) == resources_.end(),
                       fmt::format("InflightResourceManager: resource '{}' is already registered. "
                                   "Double-registration would silently replace the existing resource and "
                                   "leave any cached raw pointers (e.g. slot_resource_) dangling.",
                                   name));
  resources_[name] = std::move(resource);
}

void InflightResourceManager::ProcessScheduleOutput(const ScheduleOutput& schedule_output) {
  if (resources_.empty()) {
    return;
  }

  // Thread-safety note: Alloc and Free below run in the preprocess thread, while
  // CompressorSlotResource::Get() runs in the execute thread (single H2D stream path)
  // or in the preprocess thread (dual H2D stream path, where PrepareCompressor is called
  // from PrepareModelInputGpu before the model_input is queued).  The two threads can
  // run concurrently, so one might ask whether Free() here can race with a concurrent
  // Get() in the execute thread.
  //
  // It cannot, because of the following cross-component invariant:
  //
  //   finish_req_ids / recompute_req_ids in schedule_output are populated by the
  //   scheduler (SyncStopRequest in continuous_batching.cpp) only AFTER the scheduler
  //   receives the generation result for those requests.  That result is produced by
  //   the sampling stage, which runs only AFTER the execute thread's Forward() for the
  //   corresponding step has completed.  Therefore, by the time this ScheduleOutput
  //   arrives at the preprocess thread and Free() is called for req X, the execute
  //   thread has already finished every Forward() step that used X's slot.
  //
  //   In async-scheduling mode (enable_async_) the scheduler pre-generates SOs, but
  //   TryToLaunchPlannedScheduleOutput and the HasInflightTask guard in
  //   ProcessAsyncStoppedRequest prevent any SO from being dispatched while a request
  //   still has in-flight forward steps.
  //
  // This invariant is NOT enforced by code in this file.  If the scheduler is ever
  // changed to emit finish_req_ids speculatively (before results return), the Free/Get
  // race would become real.  Any such change must be reviewed against this assumption.

  // ---- Free first: release resources held by finished or recomputed requests ----
  // Free must run before Alloc.  When the slot pool is at capacity (all
  // max_batch_size * max_pp_batch_num slots in use) and a schedule output
  // simultaneously marks some requests finished and adds new ones, Alloc for
  // the new requests would exhaust the pool before the finished slots are
  // returned.  Free-first mirrors the original design (EvictCompletedCompressorSlots
  // before Forward → PrepareCompressor) and ensures freed slots are available when
  // Alloc runs.
  // Free() is idempotent (returns early if not in map), so no Has() guard needed.
  // A req appearing in both finish_req_ids and recompute_req_ids is handled safely.
  for (auto& [name, resource] : resources_) {
    for (const auto& per_dp_vec : schedule_output.finish_req_ids) {
      for (const auto req_id : per_dp_vec) resource->Free(req_id);
    }
    for (const auto& per_dp_vec : schedule_output.recompute_req_ids) {
      for (const auto req_id : per_dp_vec) resource->Free(req_id);
    }
  }

  // ---- Reconcile stale holders before allocating new ones ----
  // A request can leave `running` through paths other than finish/recompute (block
  // allocation failure, transfer failure, global-cache admission drop). Its per-request
  // resource would otherwise leak until the pool is exhausted and Alloc aborts. Each
  // resource decides whether it needs reconciliation; LiveRequestSet is built lazily,
  // so in steady state this costs one short check per resource per schedule output.
  {
    LiveRequestSet live_reqs(schedule_output);
    for (auto& [name, resource] : resources_) {
      resource->SweepStale(live_reqs);
    }
  }

  // ---- Alloc second: ensure every running request owns each registered resource ----
  // Alloc() is idempotent (returns early if already allocated), so no Has() guard needed.
  //
  // pd_v2 PP cross-stage compressor: the resource named exactly "compressor_slot"
  // (DeepSeek-V4) must ADOPT the chief-chosen slot advertised in the request's decode
  // topology instead of popping this node's own free-list — otherwise a remote decode
  // executor would pick a different slot than the one Prefill RDMA-wrote to. The reused
  // CompressorSlotResource registered as "mamba_slot" (qwen3_5 / kimi) is NOT pd_v2 and
  // keeps plain free-list Alloc. On the chief/stage-0 node AllocWithSlot is an idempotent
  // no-op (the slot is already reserved by BuildPrefillRequest).
  for (auto& [name, resource] : resources_) {
    // Resolve the name guard + concrete type ONCE per resource, not per request.
    auto* compressor = (name == "compressor_slot") ? dynamic_cast<CompressorSlotResource*>(resource.get()) : nullptr;
    for (const auto& req : schedule_output.executor_running_reqs) {
      if (compressor != nullptr) {
        const int compressor_slot = ExtractPdV2CompressorSlot(req);
        if (compressor_slot >= 0) {
          if (compressor->AllocWithSlot(req->req_id, compressor_slot)) {
            continue;
          }
          // Adopt refused ⇒ the free-sets already diverged (AllocWithSlot logged why and
          // bumped AdoptConflictCount). Refusal alone must not kill the executor: this runs
          // in the preprocess thread, whose caller (model_runner.cpp) has no try/catch. Fall
          // through to a plain Alloc so the request still owns an in-range slot and the
          // downstream Get()/addressing stays memory-safe; its compressor state is already
          // wrong regardless, and that is now on the record. Pool exhaustion is NOT covered:
          // Alloc still KLLM_CHECKs, same as for every non-pd_v2 request below — skipping the
          // req instead would only move the crash to Get() in PrepareCompressor.
          KLLM_LOG_ERROR << "InflightResourceManager: req " << req->req_id
                         << " could not adopt the chief compressor slot " << compressor_slot
                         << "; falling back to a local slot. This request's compressor state is NOT the state "
                            "Prefill transferred (expect garbled output for it).";
        }
      }
      resource->Alloc(req->req_id);
    }
  }
}


}  // namespace ksana_llm
