/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pd_v2/public/pd_v2_connector.h"
#include "utils/blocking_queue.h"

namespace ksana_llm {

class ExecutorRequestManager;
class ExecutorInferRequest;
class InflightResourceManager;

namespace pd_v2 {

class PdV2KvBarrier;

inline bool IsReplicaTargetOwnedBySource(uint32_t decode_rank_in_group, uint32_t source_rank_in_group,
                                         uint32_t prefill_attn_tp) {
  return prefill_attn_tp > 0 && decode_rank_in_group % prefill_attn_tp == source_rank_in_group;
}

inline uint32_t ReplicaActiveSourceCount(uint32_t prefill_attn_tp, uint32_t decode_attn_tp) {
  return std::min(prefill_attn_tp, decode_attn_tp);
}

// Per-rank KV-write dispatcher. OnLayerComplete enqueues chunk-end work to a
// submit worker; OnEpochEnd enqueues kSeal for ordered reclaim.
class PdV2KvDispatcher {
 public:
  // Post-PP-sync layer bounds for THIS node. Resolved lazily on first
  // OnLayerComplete (real inference time, well after ResetPipelineConfig), so
  // the dispatcher never captures the stale pre-sync pipeline_config that
  // SetupPdV2PrefillKvWrite sees at t=9s. All indices are GLOBAL.
  struct LayerConfig {
    uint32_t num_layers = 0;  // node_layer_num (main + local nextn), node-local count
    uint32_t pf_lower_layer_idx = 0;
    uint32_t pf_upper_layer_idx = 0;
    uint32_t pf_nextn_lo = 1;  // lo>hi means no nextn on this node
    uint32_t pf_nextn_hi = 0;
    bool valid = false;  // false → provider unset/invalid; keep eager Deps values
  };

  struct Deps {
    PdV2ConnectorInterface* connector = nullptr;
    ExecutorRequestManager* request_manager = nullptr;
    // 0: transfer all at final layer; N>0: every N layers one batch.
    uint32_t transfer_layer_chunk_size = 1;
    uint32_t num_layers = 0;  // node_layer_num (main + local nextn)
    uint32_t pf_lower_layer_idx = 0;
    uint32_t pf_upper_layer_idx = 0;
    uint32_t pf_nextn_lo = 1;  // lo>hi means no nextn on this node
    uint32_t pf_nextn_hi = 0;
    uint32_t pf_pp_rank = 0;
    uint32_t pf_pp_world_size = 1;
    uint32_t prefill_tp = 1;
    // attn_TP per Prefill DP group; local BlockAllocatorGroup index =
    // my_rank % prefill_attn_tp_per_dp.
    uint32_t prefill_attn_tp_per_dp = 1;
    // Deprecated: kept for boot-time logging. Routing uses device_id mapping.
    bool use_mla = false;
    // Optional; nullptr in tests / when unwired.
    PdV2KvBarrier* barrier = nullptr;

    // DeepSeek-V4: inflight resource manager on this Prefill executor, used to
    // resolve the request's local compressor slot id (source) for the
    // c128_state RDMA write. nullptr disables c128 transfer (non-DSv4 / tests).
    InflightResourceManager* inflight_resource_mgr = nullptr;

    // Optional post-sync layer-bounds provider. When set, the dispatcher calls
    // it once on first OnLayerComplete to obtain THIS node's real PP layer
    // range (num_layers/pf_lower/pf_upper/nextn), overriding the eager fields
    // above (which are captured pre-sync and are wrong under PP). When unset or
    // returning valid=false, the eager Deps fields are used as-is.
    std::function<LayerConfig()> layer_config_provider = nullptr;
  };

  explicit PdV2KvDispatcher(Deps deps);
  ~PdV2KvDispatcher();

  PdV2KvDispatcher(const PdV2KvDispatcher&) = delete;
  PdV2KvDispatcher& operator=(const PdV2KvDispatcher&) = delete;

  // Tracker monitor thread: cheap chunk-end filter, then enqueue kChunkEnd.
  void OnLayerComplete(int rank, uint64_t epoch_id, int layer_index);

  void OnEpochEnd(int rank, uint64_t epoch_id);

  // Pin this batch's reqs for BuildDispatchPlans (keyed by epoch_id).
  void CaptureEpochReqs(uint64_t epoch_id, const std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs);

  // Test-only: epochs with unreclaimed dispatch plans.
  size_t PendingEpochCountForTest() const;

  bool WaitUntilIdleForTest(int timeout_ms = 3000);

 private:
  // Cache KV pool shape from connector; false until registered.
  bool TryGetKvShape(size_t* out_block_size, size_t* out_element_size);

  // This node's LOCAL per-layer main-KV offset table (prefix sum over one block,
  // size local_num_layers + 1, [0] == 0, back() == block_size), cached once like
  // the shape. Returns null when the local cache layout publishes no table, i.e.
  // the per-layer KV size is uniform and the cached_element_size_ stride is
  // correct — callers must treat null as "fall back", not as an error. The
  // returned pointer stays valid for the dispatcher's lifetime (the table is
  // written once under kv_shape_mu_ and never mutated afterwards).
  const std::vector<uint64_t>* TryGetKvLayerOffsets();

  // Per-req plan resolved once per epoch (routing + blocks + prefix skip).
  struct StageTarget {
    const DecodeStagePlacementLite* stage = nullptr;
    uint32_t decode_rank_in_group = 0;
    uint64_t kv_pool_base_va = 0;
    uint64_t block_size = 0;
    std::string target_server_name;
    // DeepSeek-V4: this Decode rank's SWA/compressor-state transfer targets for
    // this stage (points into stage->state_targets[tp_rank]). nullptr when the
    // stage carries no per-rank state target (non-DSv4 / non-SWA request).
    const DecodeRankStateTargetLite* state = nullptr;
  };

  struct ReqDispatchPlan {
    std::shared_ptr<ExecutorInferRequest> req;
    std::vector<StageTarget> stages;
    std::vector<void*> block_ptrs;
    uint32_t decode_rank_in_group = 0;
    uint32_t cached = 0;

    // DeepSeek-V4 SWA source block pointers (this Prefill rank's own SWA blocks),
    // parallel to picked->swa_kv_block_ids. Empty when no SWA transfer.
    std::vector<void*> swa_block_ptrs;
    // Set when this rank's SWA source data is self-inconsistent (swa_block_ptrs and
    // swa_kv_cache_block_idx_offsets disagree in length), which forced swa_block_ptrs to be
    // cleared. Distinct from "empty because this stage carries no SWA": the latter is legal.
    // EmitStateTransfers converts this into any_failed AFTER the layer-range gate, so a stage that
    // legitimately holds no SWA layers is not failed by it.
    bool swa_broken = false;
    // DeepSeek-V4 c128_state source: this Prefill rank's local c128 slot pointer
    // (c128_base + prefill_slot_id * slot_stride) and the per-slot byte length.
    // c128_src == nullptr when no c128 transfer for this req/rank.
    void* c128_src = nullptr;
    size_t c128_len = 0;
    // DeepSeek-V4 c4 / c4-indexer_state sources: same structure as c128
    // (base + prefill_slot_id * slot_stride) and per-slot byte length.
    // nullptr when no transfer for this req/rank.
    // Prefill-local compressor slot id (the source of the state pools). The
    // peer's slot (decode_compressor_slot_id) is usually a DIFFERENT index, so
    // diagnostics must print both to compare a write-side and a read-side digest.
    int prefill_slot = -1;
    void* c4_src = nullptr;
    size_t c4_len = 0;
    void* c4_indexer_src = nullptr;
    size_t c4_indexer_len = 0;
  };

  std::vector<ReqDispatchPlan> BuildDispatchPlans(int rank, uint64_t epoch_id) const;

  // One contiguous run of a chunk's layers: [glo, ghi] are GLOBAL layer indices,
  // local_lo is the run's first layer as a node-local offset into the KV block.
  struct GlobalSpan {
    uint32_t glo = 0;
    uint32_t ghi = 0;
    uint32_t local_lo = 0;
  };

  // Build this epoch's plans on its first chunk, reuse them on later chunks.
  std::shared_ptr<std::vector<ReqDispatchPlan>> GetOrBuildEpochPlans(int rank, uint64_t epoch_id);

  // Split node-local chunk [chunk_start, chunk_start + chunk_size) into its main
  // and nextn global-layer runs.
  std::vector<GlobalSpan> BuildChunkSpans(uint32_t chunk_start, uint32_t chunk_size) const;

  // Main (FA) KV of one chunk for one request, across all decode stages. Returns
  // true on any submit or addressing failure; *submitted counts accepted entries.
  bool EmitMainKv(const ReqDispatchPlan& plan, const std::vector<GlobalSpan>& chunk_spans,
                  const std::vector<uint64_t>* src_tbl, uint64_t used_elem, size_t* submitted);
  bool EmitMainKvToStage(const ReqDispatchPlan& plan, const StageTarget& tgt,
                         const std::vector<GlobalSpan>& chunk_spans, const std::vector<uint64_t>* src_tbl,
                         uint64_t used_elem, size_t* submitted);

  // DeepSeek-V4 SWA blocks + compressor-state slots, whole-transferred once at
  // the node's final layer. Each returns true on any failure.
  bool EmitStateTransfers(const ReqDispatchPlan& plan);
  bool EmitSwaBlocks(const ReqDispatchPlan& plan, const DecodeRankStateTargetLite& state, const std::string& peer);
  bool EmitCompressorStates(const ReqDispatchPlan& plan, const DecodeRankStateTargetLite& state,
                            const std::string& peer);

  // Node's final layer for one request: send SWA/state, then hand the request to
  // the barrier with its accumulated dispatch-failed flag.
  void FinishRequestOnNodeLast(int rank, const ReqDispatchPlan& plan);

  void ReclaimEpoch(uint64_t epoch_id);

  // Lazily resolve THIS node's post-PP-sync layer bounds (once). Thread-safe;
  // idempotent. After the first call, resolved_config_ is immutable and both
  // the tracker-monitor thread (OnLayerComplete) and the submit worker
  // (DispatchChunkEnd) read it without further locking.
  const LayerConfig& ResolveConfig();

  // Chunk helpers operate on LOCAL 0-based offsets and use resolved_config_.
  // The attention layer reports node-local indices, so no global→local mapping
  // is needed: the incoming layer_index is already the local offset.
  bool IsChunkEndLayer(uint32_t local_offset) const;
  uint32_t ChunkStartOffset(uint32_t local_offset) const;
  uint32_t ChunkSize(uint32_t local_offset) const;

  struct SubmitTask {
    enum class Kind { kChunkEnd, kSeal };
    Kind kind = Kind::kChunkEnd;
    int rank = 0;
    uint64_t epoch_id = 0;
    int layer_index = 0;
  };

  void WorkerLoop();

  // Submit Mooncake batches; on final layer notify barrier and reclaim.
  void DispatchChunkEnd(int rank, uint64_t epoch_id, int layer_index);

  // Reclaim when final layer never fired.
  void SealEpoch(int rank, uint64_t epoch_id);

  Deps deps_;

  // Post-PP-sync layer bounds, resolved once on first OnLayerComplete via
  // deps_.layer_config_provider (falls back to the eager Deps fields when the
  // provider is unset or returns valid=false). config_resolved_ latches true
  // after the first resolution; thereafter resolved_config_ is read-only.
  mutable std::mutex config_mu_;
  std::atomic<bool> config_resolved_{false};
  LayerConfig resolved_config_;

  // Single submit worker; submitted/processed counters for WaitUntilIdleForTest.
  std::atomic<bool> running_{false};
  BlockingQueue<SubmitTask> submit_queue_;
  std::thread submit_worker_;
  std::atomic<uint64_t> submitted_tasks_{0};
  std::atomic<uint64_t> processed_tasks_{0};

  mutable std::mutex kv_shape_mu_;
  bool kv_shape_cached_ = false;
  size_t cached_block_size_ = 0;
  size_t cached_element_size_ = 0;
  // Local per-layer offset table; empty means "no table" (uniform model). Written
  // once inside TryGetKvShape and then read-only, so TryGetKvLayerOffsets can hand
  // out a raw pointer into it.
  std::vector<uint64_t> cached_layer_offsets_;

  // Submit failures; final-layer barrier notify reports kFailed if set.
  mutable std::mutex dispatch_failed_mu_;
  std::unordered_set<uint64_t> dispatch_failed_reqs_;

  // Epoch-keyed plans (strong refs); not the live manager. Erased on final
  // layer / SealEpoch. shared_ptr: copy under lock, submit outside.
  mutable std::mutex batch_reqs_mu_;
  std::unordered_map<uint64_t, std::shared_ptr<std::vector<ReqDispatchPlan>>> dispatch_plans_by_epoch_;

  // BeginBatch capture; erased with dispatch_plans_by_epoch_.
  std::unordered_map<uint64_t, std::vector<std::shared_ptr<ExecutorInferRequest>>> reqs_by_epoch_;

  bool TakeDispatchFailed(uint64_t req_id);
  void MarkDispatchFailed(uint64_t req_id);

  friend class PdV2KvDispatcherEpochTestPeer;
};

}  // namespace pd_v2
}  // namespace ksana_llm
