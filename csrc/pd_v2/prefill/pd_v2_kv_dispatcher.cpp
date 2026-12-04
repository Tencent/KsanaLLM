/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "pd_v2/prefill/pd_v2_kv_dispatcher.h"

#ifdef ENABLE_CUDA
#  include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "executor/executor_request_manager.h"
#include "executor/inflight_resource.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "pd_v2/prefill/pd_v2_kv_barrier.h"
#include "pd_v2/public/pd_v2_debug_utils.h"
#include "pd_v2/public/pd_v2_device_checksum.h"
#include "pd_v2/public/pd_v2_model_traits.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_stage.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace pd_v2 {

namespace {

// Number of leading / trailing entries kept when eliding a long index array.
constexpr size_t kLogArrayEdgeEntries = 8;

// Bounded rendering of a block-index array for a single log line.
//
// The shared Vector2Str() prints the whole array. That is fine for the DEBUG dumps it
// was written for, but the SWA `missing > 0` ERROR below prints TWO full offset arrays
// whose length grows with the request length, and its trigger (the two ends' SWA config
// or version disagreeing) is systemic — once hit it fires for every request, on every
// layer-range-matching stage. Cap the rendered size instead: head/tail entries are what
// diagnosis actually needs, and the elided count keeps the line honest.
//
// Deliberately local to this TU: utils/string_utils.h's Vector2Str has ~20 unrelated
// call sites (batch_scheduler/, cache_manager/, engine/, utils/tensor.cpp) that must
// keep printing in full.
template <typename T>
std::string VectorHeadTailStr(const std::vector<T>& vec) {
  if (vec.size() <= 2 * kLogArrayEdgeEntries) {
    return Vector2Str(vec);
  }
  std::stringstream ss;
  ss << "(";
  for (size_t i = 0; i < kLogArrayEdgeEntries; ++i) {
    ss << vec[i] << ", ";
  }
  ss << "...(" << vec.size() << " total)";
  for (size_t i = vec.size() - kLogArrayEdgeEntries; i < vec.size(); ++i) {
    ss << ", " << vec[i];
  }
  ss << ")";
  return ss.str();
}

constexpr size_t kMaxEntriesPerBatch = 256;

uint32_t ExpectedLocalBarrierReports(const DecodeTopologyLite& topo, uint32_t prefill_attn_tp) {
  const uint32_t p_attn_tp = prefill_attn_tp == 0 ? 1 : prefill_attn_tp;
  const uint32_t d_attn_tp = topo.attn_tp_decode == 0 ? 1 : topo.attn_tp_decode;
  const bool use_replica_route = !topo.swa_kv_block_ids.empty() ||
                                 std::any_of(topo.stages.begin(), topo.stages.end(), [](const auto& stage) {
                                   return std::any_of(stage.state_targets.begin(), stage.state_targets.end(),
                                                      [](const auto& state) {
                                                        return state.decode_compressor_slot_id >= 0;
                                                      });
                                 });
  return use_replica_route ? ReplicaActiveSourceCount(p_attn_tp, d_attn_tp) : d_attn_tp;
}

// Offset of GLOBAL layer global_l inside decode stage st's KV block; nextn layers
// sit after the stage's main layers.
uint32_t DecodeStageLocalOffset(const DecodeStagePlacementLite& st, uint32_t global_l) {
  if (global_l >= st.layer_lo && global_l <= st.layer_hi) {
    return global_l - st.layer_lo;
  }
  if (st.nextn_lo <= st.nextn_hi && global_l >= st.nextn_lo && global_l <= st.nextn_hi) {
    const uint32_t main_n = (st.layer_hi >= st.layer_lo) ? (st.layer_hi - st.layer_lo + 1) : 0;
    return main_n + (global_l - st.nextn_lo);
  }
  return 0;
}

// Intersection of closed ranges [a0, a1] and [b0, b1]; b0 > b1 means b is empty.
bool IntersectLayerRange(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, uint32_t* o0, uint32_t* o1) {
  if (b0 > b1) return false;
  const uint32_t lo = std::max(a0, b0);
  const uint32_t hi = std::min(a1, b1);
  if (lo > hi) return false;
  *o0 = lo;
  *o1 = hi;
  return true;
}

}  // namespace

PdV2KvDispatcher::PdV2KvDispatcher(Deps deps) : deps_(std::move(deps)) {
  if (deps_.connector == nullptr) {
    KLLM_LOG_ERROR << "PdV2KvDispatcher: connector is null";
  }
  if (deps_.request_manager == nullptr) {
    KLLM_LOG_ERROR << "PdV2KvDispatcher: request_manager is null";
  }
  if (deps_.num_layers == 0) {
    KLLM_LOG_ERROR << "PdV2KvDispatcher: num_layers=0; chunk math is invalid";
  }
  running_.store(true, std::memory_order_release);
  submit_worker_ = std::thread([this] { WorkerLoop(); });
  KLLM_LOG_DEBUG << "PdV2KvDispatcher initialized num_layers=" << deps_.num_layers << " prefill_tp=" << deps_.prefill_tp
                 << " transfer_layer_chunk_size=" << deps_.transfer_layer_chunk_size << " use_mla=" << deps_.use_mla;
}

PdV2KvDispatcher::~PdV2KvDispatcher() {
  // Stop worker before deps_ / members are destroyed; queued tasks are dropped.
  running_.store(false, std::memory_order_release);
  submit_queue_.Stop();
  if (submit_worker_.joinable()) submit_worker_.join();
}

void PdV2KvDispatcher::WorkerLoop() {
  while (running_.load(std::memory_order_acquire)) {
    SubmitTask task = submit_queue_.Get();
    if (!running_.load(std::memory_order_acquire)) break;  // queue stopped
    switch (task.kind) {
      case SubmitTask::Kind::kChunkEnd:
        DispatchChunkEnd(task.rank, task.epoch_id, task.layer_index);
        break;
      case SubmitTask::Kind::kSeal:
        SealEpoch(task.rank, task.epoch_id);
        break;
    }
    // After side effects land (WaitUntilIdleForTest relies on this).
    processed_tasks_.fetch_add(1, std::memory_order_release);
  }
}

const PdV2KvDispatcher::LayerConfig& PdV2KvDispatcher::ResolveConfig() {
  if (config_resolved_.load(std::memory_order_acquire)) return resolved_config_;
  std::lock_guard<std::mutex> lk(config_mu_);
  if (config_resolved_.load(std::memory_order_relaxed)) return resolved_config_;

  LayerConfig cfg;
  if (deps_.layer_config_provider) {
    cfg = deps_.layer_config_provider();
  }
  if (!cfg.valid || cfg.num_layers == 0) {
    // Provider unset/invalid (standalone/tests): keep eager Deps values.
    cfg.num_layers = deps_.num_layers;
    cfg.pf_lower_layer_idx = deps_.pf_lower_layer_idx;
    cfg.pf_upper_layer_idx = deps_.pf_upper_layer_idx;
    cfg.pf_nextn_lo = deps_.pf_nextn_lo;
    cfg.pf_nextn_hi = deps_.pf_nextn_hi;
    cfg.valid = true;
  }
  resolved_config_ = cfg;
  config_resolved_.store(true, std::memory_order_release);
  KLLM_LOG_INFO << "PdV2KvDispatcher: resolved layer config num_layers=" << cfg.num_layers
                << " pf_lower=" << cfg.pf_lower_layer_idx << " pf_upper=" << cfg.pf_upper_layer_idx << " nextn=["
                << cfg.pf_nextn_lo << "," << cfg.pf_nextn_hi << "]";
  return resolved_config_;
}

bool PdV2KvDispatcher::IsChunkEndLayer(uint32_t local_offset) const {
  const uint32_t num_layers = resolved_config_.num_layers;
  if (num_layers == 0) return false;
  const uint32_t last_layer = num_layers - 1;
  if (local_offset == last_layer) return true;
  // chunk_size == 0 → "transfer once at final layer only"
  if (deps_.transfer_layer_chunk_size == 0) return false;
  // (local_offset + 1) % chunk_size == 0 means we just finished a chunk
  return ((local_offset + 1) % deps_.transfer_layer_chunk_size) == 0;
}

uint32_t PdV2KvDispatcher::ChunkStartOffset(uint32_t local_offset) const {
  if (deps_.transfer_layer_chunk_size == 0) return 0;
  return (local_offset / deps_.transfer_layer_chunk_size) * deps_.transfer_layer_chunk_size;
}

uint32_t PdV2KvDispatcher::ChunkSize(uint32_t local_offset) const {
  const uint32_t start = ChunkStartOffset(local_offset);
  const uint32_t num_layers = resolved_config_.num_layers;
  if (deps_.transfer_layer_chunk_size == 0) {
    // Whole-model in one shot at final layer
    return num_layers;
  }
  return std::min(deps_.transfer_layer_chunk_size, num_layers - start);
}

bool PdV2KvDispatcher::TryGetKvShape(size_t* out_block_size, size_t* out_element_size) {
  std::lock_guard<std::mutex> lk(kv_shape_mu_);
  if (!kv_shape_cached_) {
    uint64_t base_va = 0, total_bytes = 0;
    size_t block_size = 0, num_blocks = 0, num_layers_local = 0;
    if (!deps_.connector->GetLocalKvPoolShape(&base_va, &total_bytes, &block_size, &num_blocks, &num_layers_local)) {
      return false;  // KV pool not registered yet — caller skips + retries.
    }
    if (block_size == 0 || num_layers_local == 0) {
      return false;
    }
    cached_block_size_ = block_size;
    cached_element_size_ = block_size / num_layers_local;
    // Non-uniform models (DeepSeek-V4: per-layer KV size follows
    // compress_ratios[global_layer]) publish an explicit per-layer prefix-sum
    // table; cached_element_size_ is meaningless for them. An absent table is the
    // normal answer for a uniform model, so this is best-effort. Validate against
    // the shape we just read and drop a table that does not match rather than
    // misaddress every layer.
    std::vector<uint64_t> offsets;
    if (deps_.connector->GetLocalKvLayerOffsets(&offsets) && !offsets.empty()) {
      if (offsets.size() == num_layers_local + 1 && offsets.front() == 0 && offsets.back() == block_size) {
        cached_layer_offsets_ = std::move(offsets);
        KLLM_LOG_INFO << "PdV2KvDispatcher: local per-layer KV offset table entries=" << cached_layer_offsets_.size()
                      << " block_size=" << block_size;
      } else {
        KLLM_LOG_ERROR << "PdV2KvDispatcher: local per-layer KV offset table inconsistent with the pool shape "
                          "(entries="
                       << offsets.size() << " num_layers=" << num_layers_local << " front=" << offsets.front()
                       << " back=" << offsets.back() << " block_size=" << block_size
                       << ") — ignoring it and using the uniform stride";
      }
    }
    kv_shape_cached_ = true;
  }
  if (out_block_size) *out_block_size = cached_block_size_;
  if (out_element_size) *out_element_size = cached_element_size_;
  return true;
}

const std::vector<uint64_t>* PdV2KvDispatcher::TryGetKvLayerOffsets() {
  // Populate the cache (and validate the table) through the shape path so the two
  // never disagree; a shape that is not ready yet means no table either.
  if (!TryGetKvShape(nullptr, nullptr)) return nullptr;
  std::lock_guard<std::mutex> lk(kv_shape_mu_);
  return cached_layer_offsets_.empty() ? nullptr : &cached_layer_offsets_;
}

std::vector<PdV2KvDispatcher::ReqDispatchPlan> PdV2KvDispatcher::BuildDispatchPlans(int rank, uint64_t epoch_id) const {
  std::vector<ReqDispatchPlan> plans;
  const std::vector<std::shared_ptr<ExecutorInferRequest>>* live_reqs_ptr = nullptr;
  auto reqs_it = reqs_by_epoch_.find(epoch_id);
  if (reqs_it != reqs_by_epoch_.end()) live_reqs_ptr = &reqs_it->second;
  if (live_reqs_ptr == nullptr) return plans;
  for (auto& req : *live_reqs_ptr) {
    if (req == nullptr) continue;
    const auto& topo = req->pd_v2_decode_topology;
    if (topo.empty()) continue;
    if (req->infer_stage != InferStage::kContext && req->step != 0) continue;
    if (!req->is_last_prefill_step) {
      KLLM_LOG_DEBUG << "PdV2KvDispatcher[split_fuse_defer] req=" << req->req_id << " my_rank=" << rank
                     << " non-final prefill chunk — deferring KV write to last chunk";
      continue;
    }

    const uint32_t d_attn_tp = topo.attn_tp_decode == 0 ? 1 : topo.attn_tp_decode;
    const uint32_t p_attn_tp = deps_.prefill_attn_tp_per_dp;
    if (p_attn_tp == 0) {
      KLLM_LOG_ERROR << "PdV2KvDispatcher: prefill_attn_tp_per_dp=0 req=" << req->req_id;
      continue;
    }
    const uint32_t source_dp_group = static_cast<uint32_t>(rank) / p_attn_tp;
    const uint32_t source_rank_in_group = static_cast<uint32_t>(rank) % p_attn_tp;
    const bool needs_swa_transfer = !topo.swa_kv_block_ids.empty();
    const bool needs_state_transfer = std::any_of(topo.stages.begin(), topo.stages.end(), [](const auto& stage) {
      return std::any_of(stage.state_targets.begin(), stage.state_targets.end(), [](const auto& state) {
        return state.decode_compressor_slot_id >= 0;
      });
    });
    const bool use_replica_route = needs_swa_transfer || needs_state_transfer;
    if (use_replica_route && source_dp_group != req->attn_dp_group_id) {
      continue;
    }

    std::vector<uint32_t> owned_decode_ranks;
    for (uint32_t d_rank = 0; d_rank < d_attn_tp; ++d_rank) {
      const uint32_t target_device_id = topo.attn_dp_group_id * d_attn_tp + d_rank;
      const bool owned = use_replica_route
                             ? IsReplicaTargetOwnedBySource(d_rank, source_rank_in_group, p_attn_tp)
                             : static_cast<int>(target_device_id) == rank;
      if (owned) owned_decode_ranks.push_back(d_rank);
    }
    if (owned_decode_ranks.empty()) {
      KLLM_LOG_DEBUG << "PdV2KvDispatcher[skip] req=" << req->req_id << " my_rank=" << rank
                     << " p_gid=" << source_dp_group << " p_rank=" << source_rank_in_group
                     << " d_gid=" << topo.attn_dp_group_id << " d_attn_tp=" << d_attn_tp;
      continue;
    }

    ReqDispatchPlan plan;
    plan.req = req;
    plan.cached = topo.cached_block_count;
    plan.decode_rank_in_group = owned_decode_ranks.front();
    plan.block_ptrs = req->GetBlockPtrs(static_cast<int>(source_rank_in_group));
    if (plan.block_ptrs.size() < topo.kv_block_ids.size()) {
      KLLM_LOG_ERROR << "PdV2KvDispatcher: kv_cache_blocks size " << plan.block_ptrs.size()
                     << " < topology.kv_block_ids size " << topo.kv_block_ids.size() << " for req " << req->req_id;
      continue;
    }
    // Build the cartesian product of PP stages and this source's owned Decode
    // attention ranks. PP chooses the remote layer slice; ADP ownership is
    // evaluated independently inside every stage.
    for (const auto& st : topo.stages) {
      for (uint32_t d_rank : owned_decode_ranks) {
        if (d_rank >= st.kv_pool_base_va.size()) {
          KLLM_LOG_ERROR << "PdV2KvDispatcher: stage " << st.stage_idx << " kv_pool_base_va size "
                         << st.kv_pool_base_va.size() << " <= decode rank " << d_rank;
          continue;
        }
        if (st.block_size == 0 || st.kv_pool_base_va[d_rank] == 0) {
          KLLM_LOG_ERROR << "PdV2KvDispatcher: stage " << st.stage_idx << " unaddressable for req " << req->req_id
                         << " (block_size=" << st.block_size << " kv_pool_base_va[" << d_rank
                         << "]=" << Hex(st.kv_pool_base_va[d_rank]) << "); dropping target";
          continue;
        }
        const uint32_t target_device_id = topo.attn_dp_group_id * d_attn_tp + d_rank;
        StageTarget tgt;
        tgt.stage = &st;
        tgt.decode_rank_in_group = d_rank;
        tgt.kv_pool_base_va = st.kv_pool_base_va[d_rank];
        tgt.block_size = st.block_size;
        tgt.target_server_name = st.inference_addr + ".exec.r" + std::to_string(target_device_id);
        tgt.state = d_rank < st.state_targets.size() ? &st.state_targets[d_rank] : nullptr;
        plan.stages.push_back(std::move(tgt));
      }
    }
    if (plan.stages.empty()) continue;

    // DeepSeek-V4 SWA source pointers: this Prefill rank's own SWA blocks.
    // 注意：P 与 D **各自**复用自己的 prefix cache（上游 MR !2036 起 D 也自查 prefix cache），
    // 因此两端持有的 SWA block 集合在【数量和位置上都可能不同】：P 侧受自身滑窗有效性截断，
    // D 侧则跳过了 swa_cached_block_count 个共享前缀块。所以不能按数组下标或尾部对齐，
    // EmitStateTransfers 一律按 FA 全局 block 索引配对（p_offsets ↔ d_offsets），D 侧配不上的位置
    // 计入 missing 并让请求显式失败。
    // 这里只校验 swa_block_ptrs 与 P 自身的 offset 数组长度一致（二者同源于 swa_kv_cache_blocks，
    // GetSWABlockPtrs 逐块解析）。不一致说明本 rank 的 SWA 源数据自相矛盾，是真正的异常：
    // 清空指针数组并置 swa_broken，由 EmitStateTransfers 在层区间 gate 通过后判请求失败
    // （不能在这里直接判失败——本 stage 可能本就不该收 SWA，那是合法情形）。
    // swa_kv_block_ids 现为 topology 级字段（所有 attn-TP rank 共享同一逻辑块布局）。
    if (!topo.swa_kv_block_ids.empty()) {
      plan.swa_block_ptrs = req->GetSWABlockPtrs(static_cast<int>(source_rank_in_group));
      if (plan.swa_block_ptrs.size() != req->swa_kv_cache_block_idx_offsets.size()) {
        KLLM_LOG_ERROR << "PdV2KvDispatcher: swa_block_ptrs size " << plan.swa_block_ptrs.size()
                       << " != swa_kv_cache_block_idx_offsets size " << req->swa_kv_cache_block_idx_offsets.size()
                       << " for req " << req->req_id << " — SWA source is inconsistent, request will fail";
        plan.swa_block_ptrs.clear();
        plan.swa_broken = true;  // EmitStateTransfers turns this into any_failed after the layer-range gate
      }
    }

    // DeepSeek-V4 c128/c4/c4-indexer_state SOURCE (this Prefill executor's local
    // slot pointers). Gated on the Decode side having reserved a compressor slot
    // — i.e. some stage's per-rank state target carries decode_compressor_slot_id
    // >= 0. The physical target (Decode slot VA) lives in that state target and
    // is consumed by EmitStateTransfers.
    bool decode_reserved_slot = false;
    for (const auto& tgt : plan.stages) {
      if (tgt.state != nullptr && tgt.state->decode_compressor_slot_id >= 0) {
        decode_reserved_slot = true;
        break;
      }
    }
    if (decode_reserved_slot && deps_.inflight_resource_mgr != nullptr && deps_.connector != nullptr) {
      auto* slot_res = deps_.inflight_resource_mgr->GetTypedResource<CompressorSlotResource>("compressor_slot");
      const bool slot_ready = slot_res != nullptr && slot_res->Has(static_cast<int64_t>(req->req_id));
      // Under-scheduler-invariant read is safe here: the executor is still
      // inside Forward for this batch, so no concurrent Free can run. The
      // three state pools share this same prefill_slot.
      const int prefill_slot = slot_ready ? slot_res->Get(static_cast<int64_t>(req->req_id)) : -1;
      plan.prefill_slot = prefill_slot;

      uint64_t c128_base = 0, c128_total = 0;
      size_t c128_stride = 0, c128_slots = 0;
      if (deps_.connector->GetLocalC128StateShape(&c128_base, &c128_total, &c128_stride, &c128_slots) &&
          c128_stride > 0) {
        if (slot_ready) {
          if (prefill_slot >= 0) {
            plan.c128_src = reinterpret_cast<void*>(c128_base + static_cast<uint64_t>(prefill_slot) *
                                                                    static_cast<uint64_t>(c128_stride));
            plan.c128_len = c128_stride;
          }
        } else {
          KLLM_LOG_WARNING << "PdV2KvDispatcher: c128 slot not allocated on Prefill executor for req " << req->req_id
                           << " — skipping c128_state transfer";
        }
      }

      // DeepSeek-V4 c4_state source (same prefill_slot; independent stride).
      if (slot_ready && prefill_slot >= 0) {
        uint64_t c4_base = 0, c4_total = 0;
        size_t c4_stride = 0, c4_slots = 0;
        if (deps_.connector->GetLocalC4StateShape(&c4_base, &c4_total, &c4_stride, &c4_slots) && c4_stride > 0) {
          plan.c4_src =
              reinterpret_cast<void*>(c4_base + static_cast<uint64_t>(prefill_slot) * static_cast<uint64_t>(c4_stride));
          plan.c4_len = c4_stride;
        }
        // DeepSeek-V4 c4-indexer_state source (same prefill_slot; independent stride).
        uint64_t c4i_base = 0, c4i_total = 0;
        size_t c4i_stride = 0, c4i_slots = 0;
        if (deps_.connector->GetLocalC4IndexerStateShape(&c4i_base, &c4i_total, &c4i_stride, &c4i_slots) &&
            c4i_stride > 0) {
          plan.c4_indexer_src = reinterpret_cast<void*>(c4i_base + static_cast<uint64_t>(prefill_slot) *
                                                                       static_cast<uint64_t>(c4i_stride));
          plan.c4_indexer_len = c4i_stride;
        }
      }
    }

    // ===== PD 传输前 (P传输前 / Prefill 侧解析出的传输计划) 详细日志 =====
    // 每个 epoch 每个 req 每个 source rank 打一次；targets 包含 PP stage × owned D rank。
    const DecodeRankStateTargetLite* dbg_state = plan.stages.front().state;
    KLLM_LOG_DEBUG << "[PD-DUMP][P传输前] rank=" << rank << " req=" << req->req_id
                   << " peer=" << plan.stages.front().target_server_name << " owned_targets=" << plan.stages.size()
                   << " first_decode_rank=" << plan.stages.front().decode_rank_in_group
                   << " | FA: local_block_ptrs=" << plan.block_ptrs.size() << " kv_block_ids("
                   << Vector2Str(topo.kv_block_ids) << ") cached_block_count=" << plan.cached
                   << " decode_prefix_cache_offset=" << topo.decode_prefix_cache_offset << " will_write_blocks="
                   << (topo.kv_block_ids.size() > plan.cached ? topo.kv_block_ids.size() - plan.cached : 0)
                   << " | SWA: local_swa_block_ptrs=" << plan.swa_block_ptrs.size() << " swa_kv_block_ids("
                   << Vector2Str(topo.swa_kv_block_ids) << ") swa_cached_block_count=" << topo.swa_cached_block_count
                   << " swa_kv_pool_base_va=" << Hex(dbg_state ? dbg_state->swa_kv_pool_base_va : 0)
                   << " | STATE: decode_compressor_slot_id=" << (dbg_state ? dbg_state->decode_compressor_slot_id : -1)
                   << " prefill_slot=" << plan.prefill_slot
                   << " c128_src=" << (plan.c128_src ? "Y" : "N") << " c128_len=" << plan.c128_len
                   << " c4_src=" << (plan.c4_src ? "Y" : "N") << " c4_len=" << plan.c4_len
                   << " c4i_src=" << (plan.c4_indexer_src ? "Y" : "N") << " c4i_len=" << plan.c4_indexer_len;

    plans.push_back(std::move(plan));
  }
  return plans;
}

void PdV2KvDispatcher::OnLayerComplete(int rank, uint64_t epoch_id, int layer_index) {
  if (deps_.connector == nullptr || deps_.request_manager == nullptr) return;
  if (layer_index < 0) return;
  // Resolve THIS node's post-PP-sync layer bounds once (real inference time is
  // well after ResetPipelineConfig, so the provider now sees the synced range).
  ResolveConfig();
  // The attention layer reports a NODE-LOCAL 0-based layer index (flash_mla uses
  // layer_index_ as a per-node KV-pool offset), so treat it as local directly.
  // Under PP each stage records only its own [0, num_layers) slice; ignore any
  // index outside this node's local range.
  const uint32_t local_off = static_cast<uint32_t>(layer_index);
  if (local_off >= resolved_config_.num_layers) return;
  if (!IsChunkEndLayer(local_off)) return;

  KLLM_LOG_DEBUG << "PdV2KvDispatcher::OnLayerComplete rank=" << rank << " epoch=" << epoch_id
                 << " local_layer=" << local_off << " chunk-end -> enqueue";
  submitted_tasks_.fetch_add(1, std::memory_order_relaxed);
  // Queue payload carries the LOCAL index; DispatchChunkEnd consumes it as-is.
  submit_queue_.Put(SubmitTask{SubmitTask::Kind::kChunkEnd, rank, epoch_id, layer_index});
}

void PdV2KvDispatcher::DispatchChunkEnd(int rank, uint64_t epoch_id, int layer_index) {
  const LayerConfig& cfg = resolved_config_;
  const uint32_t li = static_cast<uint32_t>(layer_index);  // node-local 0-based offset
  if (li >= cfg.num_layers) return;
  // Each PP stage fires the KV-done barrier at ITS OWN last local layer; the
  // entry's expected_node_reports == pp_world_size is only satisfied when every
  // stage reports, so gate on the resolved node-local count (not a global idx).
  const bool is_node_last = (li == cfg.num_layers - 1);
  size_t element_size = 0;
  if (!TryGetKvShape(nullptr, &element_size)) {
    KLLM_LOG_WARNING << "PdV2KvDispatcher: KV pool shape unavailable, skipping layer " << layer_index;
    return;
  }
  // This node's per-layer main-KV offset table, or null for a uniform model. Paired
  // per stage with the peer's table; the uniform element_size stride is used only
  // when BOTH sides lack a table.
  const std::vector<uint64_t>* src_tbl = TryGetKvLayerOffsets();
  const uint32_t chunk_start = ChunkStartOffset(li);
  const uint32_t chunk_size = ChunkSize(li);
  const std::vector<GlobalSpan> chunk_spans = BuildChunkSpans(chunk_start, chunk_size);
  const std::shared_ptr<std::vector<ReqDispatchPlan>> plans = GetOrBuildEpochPlans(rank, epoch_id);

  for (const auto& plan : *plans) {
    const auto& req = plan.req;
    const uint64_t req_id = static_cast<uint64_t>(req->req_id);
    const auto& topo = req->pd_v2_decode_topology;

    if (topo.element_size != 0 && topo.element_size != static_cast<uint64_t>(element_size)) {
      KLLM_LOG_ERROR << "PdV2KvDispatcher: element_size mismatch req=" << req->req_id
                     << " topology=" << topo.element_size << " local=" << element_size;
      MarkDispatchFailed(req_id);
      if (is_node_last && deps_.barrier != nullptr) {
        deps_.barrier->WaitAndNotify(
            req_id, /*dispatch_failed=*/true,
            ExpectedLocalBarrierReports(topo, deps_.prefill_attn_tp_per_dp));
      }
      continue;
    }
    const uint64_t used_elem = topo.element_size != 0 ? topo.element_size : static_cast<uint64_t>(element_size);

    // pd_v2 prefix-cache aware: the leading `cached` blocks are skipped (Decode
    // already has valid K/V there). On a full FA prefix hit there is no FA block
    // to write, but SWA/state still goes out and the barrier is still notified.
    if (plan.cached < topo.kv_block_ids.size()) {
      size_t submitted = 0;
      if (EmitMainKv(plan, chunk_spans, src_tbl, used_elem, &submitted)) {
        MarkDispatchFailed(req_id);
      }
      KLLM_LOG_DEBUG << "PdV2KvDispatcher: req=" << req->req_id << " layer=" << layer_index
                     << " chunk_start=" << chunk_start << " chunk_size=" << chunk_size << " submitted=" << submitted
                     << "/" << topo.kv_block_ids.size();
    }

    if (is_node_last) {
      FinishRequestOnNodeLast(rank, plan);
    }
  }

  if (is_node_last) {
    ReclaimEpoch(epoch_id);
  }
}

std::shared_ptr<std::vector<PdV2KvDispatcher::ReqDispatchPlan>> PdV2KvDispatcher::GetOrBuildEpochPlans(
    int rank, uint64_t epoch_id) {
  // Routing/blocks are forward-invariant; strong refs keep reqs alive after
  // EraseRequest. Erased on final layer / SealEpoch.
  std::lock_guard<std::mutex> lk(batch_reqs_mu_);
  auto it = dispatch_plans_by_epoch_.find(epoch_id);
  if (it == dispatch_plans_by_epoch_.end()) {
    auto built = std::make_shared<std::vector<ReqDispatchPlan>>(BuildDispatchPlans(rank, epoch_id));
    it = dispatch_plans_by_epoch_.emplace(epoch_id, std::move(built)).first;
    constexpr size_t kPendingEpochWarnThreshold = 64;
    if (dispatch_plans_by_epoch_.size() >= kPendingEpochWarnThreshold) {
      KLLM_LOG_WARNING << "PdV2KvDispatcher: dispatch_plans_by_epoch_ size=" << dispatch_plans_by_epoch_.size()
                       << " exceeds threshold; epochs may be leaking (OnEpochEnd not firing?)";
    }
  }
  return it->second;  // caller submits outside the lock
}

std::vector<PdV2KvDispatcher::GlobalSpan> PdV2KvDispatcher::BuildChunkSpans(uint32_t chunk_start,
                                                                            uint32_t chunk_size) const {
  const LayerConfig& cfg = resolved_config_;
  const uint32_t main_count =
      (cfg.pf_upper_layer_idx >= cfg.pf_lower_layer_idx) ? (cfg.pf_upper_layer_idx - cfg.pf_lower_layer_idx + 1) : 0;
  const uint32_t chunk_end = chunk_start + chunk_size;
  std::vector<GlobalSpan> spans;
  if (main_count > 0) {
    const uint32_t a = chunk_start;
    const uint32_t b = std::min(chunk_end, main_count);
    if (a < b) {
      spans.push_back({cfg.pf_lower_layer_idx + a, cfg.pf_lower_layer_idx + b - 1, a});
    }
  }
  if (cfg.pf_nextn_lo <= cfg.pf_nextn_hi) {
    const uint32_t a = std::max(chunk_start, main_count);
    const uint32_t b = std::min(chunk_end, cfg.num_layers);
    if (a < b) {
      spans.push_back({cfg.pf_nextn_lo + (a - main_count), cfg.pf_nextn_lo + (b - main_count) - 1, a});
    }
  }
  return spans;
}

bool PdV2KvDispatcher::EmitMainKv(const ReqDispatchPlan& plan, const std::vector<GlobalSpan>& chunk_spans,
                                  const std::vector<uint64_t>* src_tbl, uint64_t used_elem, size_t* submitted) {
  bool any_failed = false;
  for (const auto& tgt : plan.stages) {
    if (tgt.stage == nullptr) continue;
    if (EmitMainKvToStage(plan, tgt, chunk_spans, src_tbl, used_elem, submitted)) {
      any_failed = true;
    }
  }
  return any_failed;
}

bool PdV2KvDispatcher::EmitMainKvToStage(const ReqDispatchPlan& plan, const StageTarget& tgt,
                                         const std::vector<GlobalSpan>& chunk_spans,
                                         const std::vector<uint64_t>* src_tbl, uint64_t used_elem, size_t* submitted) {
  const auto& req = plan.req;
  const auto& kv_block_ids = req->pd_v2_decode_topology.kv_block_ids;
  const auto& st = *tgt.stage;
  // Peer stage's per-layer table. Present ⇔ the decode node published one
  // (non-uniform model, e.g. DeepSeek-V4 whose per-layer KV bytes follow
  // compress_ratios[global_layer]). Table addressing needs BOTH sides: the
  // source offset comes from our table, the destination from theirs.
  const std::vector<uint64_t>* dst_tbl = st.layer_offsets.empty() ? nullptr : &st.layer_offsets;
  const bool use_tables = (src_tbl != nullptr && dst_tbl != nullptr);
  if ((src_tbl != nullptr) != (dst_tbl != nullptr)) {
    // One side non-uniform, the other not: no addressing scheme is valid for
    // both, and the uniform stride would misplace every layer. Fail closed.
    KLLM_LOG_ERROR << "PdV2KvDispatcher: per-layer offset table present on only one side for req=" << req->req_id
                   << " stage=" << st.stage_idx << " (local=" << (src_tbl != nullptr)
                   << " peer=" << (dst_tbl != nullptr) << ") — cannot address this stage's KV";
    return true;
  }

  bool submit_failed = false;
  // Set when THIS stage cannot be addressed; its queued entries are dropped and
  // the request is failed, but the remaining stages still get their (correct)
  // writes — the barrier reports the failure either way.
  bool addr_failed = false;
  std::vector<PdV2ConnectorInterface::KvWriteEntry> entries;
  entries.reserve(kMaxEntriesPerBatch);
  auto flush_entries = [&]() {
    if (entries.empty()) return;
    uint64_t batch_id = 0;
    Status s = deps_.connector->SubmitWriteBatchAsyncForRequest(tgt.target_server_name, entries,
                                                                static_cast<uint64_t>(req->req_id), &batch_id);
    if (!s.OK()) {
      KLLM_LOG_WARNING << "PdV2KvDispatcher: SubmitWriteBatchAsync failed req=" << req->req_id
                       << " blocks=" << entries.size() << " err=" << s.GetMessage();
      submit_failed = true;
    } else {
      *submitted += entries.size();
    }
    entries.clear();
  };

  auto emit_range = [&](const GlobalSpan& span, uint32_t glo, uint32_t ghi) {
    if (addr_failed) return;  // stage already unaddressable: emit nothing more for it
    const uint32_t n = ghi - glo + 1;
    const uint32_t local_sub = span.local_lo + (glo - span.glo);
    const uint32_t dst_sub = DecodeStageLocalOffset(st, glo);
    uint64_t src_off = 0, dst_layer_off = 0, len = 0;
    if (use_tables) {
      // Layers are laid out contiguously inside a block, so a run of
      // consecutive layers is still ONE contiguous byte range on both sides:
      // one RDMA entry per block, exactly as with the uniform stride.
      if (static_cast<size_t>(local_sub) + n >= src_tbl->size() ||
          static_cast<size_t>(dst_sub) + n >= dst_tbl->size()) {
        KLLM_LOG_ERROR << "PdV2KvDispatcher: layer range [" << glo << "," << ghi
                       << "] out of table bounds req=" << req->req_id << " stage=" << st.stage_idx
                       << " (local_sub=" << local_sub << " src_entries=" << src_tbl->size() << " dst_sub=" << dst_sub
                       << " dst_entries=" << dst_tbl->size() << ")";
        addr_failed = true;
        return;
      }
      src_off = (*src_tbl)[local_sub];
      dst_layer_off = (*dst_tbl)[dst_sub];
      len = (*src_tbl)[local_sub + n] - src_off;
      const uint64_t dst_len = (*dst_tbl)[dst_sub + n] - dst_layer_off;
      if (len != dst_len) {
        // Both sides derive a layer's KV size from compress_ratios[global_layer],
        // so the same global layers must span the same byte count. A mismatch
        // means the two nodes disagree on the model config: writing anyway would
        // either truncate or overrun the peer's layer.
        KLLM_LOG_ERROR << "PdV2KvDispatcher: layer range [" << glo << "," << ghi
                       << "] byte length differs across nodes req=" << req->req_id << " stage=" << st.stage_idx
                       << " src_len=" << len << " dst_len=" << dst_len;
        addr_failed = true;
        return;
      }
      if (len == 0) return;  // e.g. a compress_ratio == 0 layer: nothing to send
    } else {
      src_off = static_cast<uint64_t>(local_sub) * used_elem;
      dst_layer_off = static_cast<uint64_t>(dst_sub) * used_elem;
      len = static_cast<uint64_t>(n) * used_elem;
    }
    for (size_t i = static_cast<size_t>(plan.cached); i < kv_block_ids.size(); ++i) {
      void* source = static_cast<uint8_t*>(plan.block_ptrs[i]) + src_off;
      const uint64_t target_offset =
          tgt.kv_pool_base_va + static_cast<uint64_t>(kv_block_ids[i]) * tgt.block_size + dst_layer_off;
      entries.push_back({target_offset, source, static_cast<size_t>(len)});
      if (entries.size() >= kMaxEntriesPerBatch) flush_entries();
    }
  };

  for (const auto& span : chunk_spans) {
    uint32_t mlo = 0, mhi = 0;
    if (IntersectLayerRange(span.glo, span.ghi, st.layer_lo, st.layer_hi, &mlo, &mhi)) {
      emit_range(span, mlo, mhi);
    }
    uint32_t nlo = 0, nhi = 0;
    if (IntersectLayerRange(span.glo, span.ghi, st.nextn_lo, st.nextn_hi, &nlo, &nhi)) {
      emit_range(span, nlo, nhi);
    }
  }
  if (addr_failed) {
    // Discard this stage's queued writes: a partially-written stage is no
    // better than an unwritten one, and the request is failed either way.
    entries.clear();
    return true;
  }
  flush_entries();
  return submit_failed;
}

void PdV2KvDispatcher::FinishRequestOnNodeLast(int rank, const ReqDispatchPlan& plan) {
  if (deps_.barrier == nullptr) return;
  const uint64_t req_id = static_cast<uint64_t>(plan.req->req_id);
  // SWA / compressor state are full-transferred regardless of FA prefix hit,
  // tracked into the same barrier batch set as FA.
  if (EmitStateTransfers(plan)) MarkDispatchFailed(req_id);
  const bool dispatch_failed = TakeDispatchFailed(req_id);
  if (dispatch_failed) {
    KLLM_LOG_WARNING << "PdV2KvDispatcher: WaitAndNotify with dispatch_failed=true rank=" << rank << " req=" << req_id;
  }
  const uint32_t expected_local_reports =
      ExpectedLocalBarrierReports(plan.req->pd_v2_decode_topology, deps_.prefill_attn_tp_per_dp);
  deps_.barrier->WaitAndNotify(req_id, dispatch_failed, expected_local_reports);
}

void PdV2KvDispatcher::ReclaimEpoch(uint64_t epoch_id) {
  std::lock_guard<std::mutex> lk(batch_reqs_mu_);
  dispatch_plans_by_epoch_.erase(epoch_id);
  reqs_by_epoch_.erase(epoch_id);
}

// DeepSeek-V4: whole-transfer the request's SWA blocks (src = local SWA block
// ptrs, dst = each decode stage's per-rank SWA pool) and its compressor-state
// slots (c128 / c4 / c4-indexer). No prefix-cache skip this phase. No-op when the
// plan carries no SWA / state source (non-DSv4 request).
bool PdV2KvDispatcher::EmitStateTransfers(const ReqDispatchPlan& p) {
  const LayerConfig& cfg = resolved_config_;
  const uint64_t rid = static_cast<uint64_t>(p.req->req_id);
  const std::vector<int>& d_swa_ids = p.req->pd_v2_decode_topology.swa_kv_block_ids;
  bool any_failed = false;

  // Layer-range gate bookkeeping (see the gate itself below). `state_capable_stages`
  // counts the decode stages that advertise a per-rank state target at all;
  // `matched_layer_range` records whether at least one of them covers exactly this
  // prefill node's layer range. If this node holds SWA / compressor state but nothing
  // matched, the state is silently dropped — that must be reported, not swallowed.
  size_t state_capable_stages = 0;
  bool matched_layer_range = false;
  // Set when a layer-range-matching decode stage allocated SWA blocks for this request —
  // i.e. it IS expecting SWA blocks from this node. Deliberately ignores the peer's SWA
  // base VA and swa_block_ptrs, so it stays true when either is missing (EmitSwaBlocks
  // fails a zero base itself). Used to fail the request on inconsistent SWA source data
  // without misfiring on requests that carry no SWA.
  bool peer_expects_swa = false;
  std::string decode_ranges;

  // SWA + compressor state are whole-request attention state (not layer-
  // sliced within a node), but under PP they ARE partitioned across nodes:
  // this prefill node computed layers [pf_lower, pf_upper], so its local SWA
  // block and compressor slots are laid out for exactly those layers. Write
  // state ONLY to the decode stage covering the same layer range. A stage
  // with a different layer set has an incompatible SWA block layout (its
  // block spans a different number of layers → different stride), so writing
  // this node's block there scatters garbage into that pool. Compressor pools
  // already self-gate on base_va (a stage without a c128/c4 layer advertises a
  // zero base), but the SWA base is non-zero on EVERY stage, so this explicit
  // layer-range gate is what prevents cross-stage SWA corruption. (MTP/nextn
  // layers are matched by the main [layer_lo, layer_hi] range here; a stage
  // that holds only nextn layers is out of scope for this phase.)
  for (const auto& tgt : p.stages) {
    const DecodeRankStateTargetLite* pk = tgt.state;
    if (pk == nullptr) continue;
    ++state_capable_stages;
    if (tgt.stage == nullptr || tgt.stage->layer_lo != cfg.pf_lower_layer_idx ||
        tgt.stage->layer_hi != cfg.pf_upper_layer_idx) {
      if (tgt.stage != nullptr) {
        decode_ranges += "[" + std::to_string(tgt.stage->layer_lo) + "," + std::to_string(tgt.stage->layer_hi) + "]";
      }
      continue;
    }
    matched_layer_range = true;
    if (!d_swa_ids.empty()) peer_expects_swa = true;

    if (EmitSwaBlocks(p, *pk, tgt.target_server_name)) any_failed = true;
    if (EmitCompressorStates(p, *pk, tgt.target_server_name)) any_failed = true;
  }

  // No decode stage covers this prefill node's layer range, yet this node holds SWA
  // and/or compressor state for the request. The gate above dropped ALL of it. Fail
  // the request loudly instead of letting decode read uninitialised state and emit
  // garbage with a fully green log: SWA blocks and compressor slots are laid out for
  // exactly [pf_lower, pf_upper], so there is no correct place to write them here.
  // (Main KV is unaffected — it uses the global addressing formula and supports
  // asymmetric P/D PP splits. SWA + compressor do not; see 0-context-snapshot §D.)
  // `swa_broken` counts as state to send: BuildDispatchPlans already cleared
  // swa_block_ptrs, so without it a request whose SWA source array was
  // self-inconsistent AND whose layer range matches no stage AND that carries no
  // compressor source slips through both gates (this one reads false, the
  // swa_broken gate below needs matched_layer_range) and finishes green with no
  // SWA sent at all.
  const bool has_state_to_send = !p.swa_block_ptrs.empty() || p.swa_broken ||
                                 (p.c128_src != nullptr && p.c128_len > 0) || (p.c4_src != nullptr && p.c4_len > 0) ||
                                 (p.c4_indexer_src != nullptr && p.c4_indexer_len > 0);
  // Deliberately NOT conditioned on state_capable_stages > 0: a peer whose stages carry no
  // state_targets at all (e.g. the PP all-gather missed a remote stage) is the worse
  // variant of the same drop, not a reason to let the request finish green.
  if (!matched_layer_range && has_state_to_send) {
    any_failed = true;
    // ERROR, not WARNING: all three failure sources of the state transfer (layer-range
    // mismatch, SWA missing>0, swa_broken) end in the same outcome — the request is
    // failed — so they must all be visible under the same log-level filter.
    KLLM_LOG_ERROR << "PdV2KvDispatcher: no decode stage matches this prefill node's layer range req=" << rid
                   << " prefill=[" << cfg.pf_lower_layer_idx << "," << cfg.pf_upper_layer_idx
                   << "] state_capable_stages=" << state_capable_stages << "/" << p.stages.size()
                   << " decode_stages=" << (decode_ranges.empty() ? "(none)" : decode_ranges)
                   << " — SWA + compressor state dropped, marking the request failed. SWA/compressor transfer "
                      "requires the Prefill and Decode PP layer splits to match exactly.";
  }

  // This rank's SWA source data was self-inconsistent, so BuildDispatchPlans cleared
  // swa_block_ptrs (see plan.swa_broken). The clear alone is invisible: the SWA write gate
  // skips on an empty array, `has_state_to_send` reads false, and the request would
  // finish green while Decode reads SWA blocks that were never written. Fail it — but only
  // when a layer-range-matching decode stage actually expects SWA from us, so a stage that
  // legitimately carries no SWA layers is not failed by a source array it never needed.
  if (p.swa_broken && matched_layer_range && peer_expects_swa) {
    any_failed = true;
    KLLM_LOG_ERROR << "PdV2KvDispatcher: SWA source inconsistent for req=" << rid
                   << " (swa_block_ptrs vs swa_kv_cache_block_idx_offsets length mismatch, see the earlier ERROR "
                      "for both lengths); a decode stage covering prefill=["
                   << cfg.pf_lower_layer_idx << "," << cfg.pf_upper_layer_idx << "] expects " << d_swa_ids.size()
                   << " SWA blocks but none were sent — marking the request failed instead of letting decode read "
                      "uninitialised SWA blocks.";
  }
  return any_failed;
}

bool PdV2KvDispatcher::EmitSwaBlocks(const ReqDispatchPlan& p, const DecodeRankStateTargetLite& state,
                                     const std::string& peer) {
  const uint64_t rid = static_cast<uint64_t>(p.req->req_id);
  const std::vector<int>& d_swa_ids = p.req->pd_v2_decode_topology.swa_kv_block_ids;
  if (p.swa_block_ptrs.empty() || d_swa_ids.empty()) return false;
  if (state.swa_kv_pool_base_va == 0) {
    const LayerConfig& cfg = resolved_config_;
    KLLM_LOG_ERROR << "PdV2KvDispatcher: decode stage [" << cfg.pf_lower_layer_idx << "," << cfg.pf_upper_layer_idx
                   << "] peer=" << peer << " expects " << d_swa_ids.size()
                   << " SWA blocks but advertises no SWA pool base (0) req=" << rid
                   << " — SWA cannot be written; failing the request";
    return true;
  }

  uint64_t swa_base = 0, swa_total = 0;
  size_t swa_block_size = 0, swa_num = 0;
  if (!deps_.connector->GetLocalSwaPoolShape(&swa_base, &swa_total, &swa_block_size, &swa_num) || swa_block_size == 0) {
    KLLM_LOG_ERROR << "PdV2KvDispatcher: SWA pool shape unavailable, skipping SWA write req=" << rid;
    return true;
  }

  // Match compact Decode SWA targets to Prefill sources by FA-global
  // block index. Array positions can differ after prefix reuse and
  // Decode-side window trimming.
  const auto& p_offsets = p.req->swa_kv_cache_block_idx_offsets;
  const auto& d_offsets = p.req->pd_v2_decode_topology.swa_block_idx_offsets;
  const size_t p_n = std::min(p.swa_block_ptrs.size(), p_offsets.size());
  const size_t d_n = d_swa_ids.size();
  const size_t d_begin = std::min(static_cast<size_t>(p.req->pd_v2_decode_topology.swa_cached_block_count), d_n);
  const size_t d_writable = d_n - d_begin;
  const size_t window = SwaWindowBlockNum();
  const size_t d_want = window > 0 ? std::min(d_writable, window) : d_writable;

  std::unordered_map<uint32_t, size_t> p_offset_to_idx;
  p_offset_to_idx.reserve(p_n);
  for (size_t i = 0; i < p_n; ++i) {
    p_offset_to_idx.emplace(static_cast<uint32_t>(p_offsets[i]), i);
  }

  bool any_failed = false;
  std::vector<PdV2ConnectorInterface::KvWriteEntry> sw_entries;
  sw_entries.reserve(std::min(kMaxEntriesPerBatch, d_want));
  auto flush_sw = [&]() {
    if (sw_entries.empty()) return;
    uint64_t batch_id = 0;
    Status s = deps_.connector->SubmitWriteBatchAsyncForRequest(peer, sw_entries, rid, &batch_id);
    if (!s.OK()) {
      any_failed = true;
      KLLM_LOG_WARNING << "PdV2KvDispatcher: SWA SubmitWriteBatchAsync failed req=" << rid
                       << " blocks=" << sw_entries.size() << " err=" << s.GetMessage();
    }
    sw_entries.clear();
  };

  size_t wrote = 0;
  size_t missing = 0;
  for (size_t k = 0; k < d_want; ++k) {
    const size_t di = d_n - 1 - k;
    if (di >= d_offsets.size()) {
      ++missing;
      continue;
    }
    const auto it = p_offset_to_idx.find(d_offsets[di]);
    if (it == p_offset_to_idx.end()) {
      ++missing;
      continue;
    }
    void* source = p.swa_block_ptrs[it->second];
    const uint64_t target =
        state.swa_kv_pool_base_va + static_cast<uint64_t>(d_swa_ids[di]) * static_cast<uint64_t>(swa_block_size);
    sw_entries.push_back({target, source, swa_block_size});
    ++wrote;
    if (sw_entries.size() >= kMaxEntriesPerBatch) flush_sw();
  }
  flush_sw();
  if (missing > 0) {
    any_failed = true;
    // This is the only line visible in production (the DEBUG dump below is normally
    // off), and it fails the request — so it must carry everything needed to
    // diagnose the mismatch on the spot. Both offset arrays go through
    // VectorHeadTailStr: this ERROR is systemic once triggered, so the line has to
    // stay bounded no matter how long the request is.
    KLLM_LOG_ERROR << "PdV2KvDispatcher: SWA offset match missing req=" << rid << " missing=" << missing
                   << " wrote=" << wrote << " p_swa=" << p_n << " d_swa=" << d_n << " d_want=" << d_want
                   << " swa_cached=" << d_begin << " W=" << window << " p_offsets(" << VectorHeadTailStr(p_offsets)
                   << ") d_offsets(" << VectorHeadTailStr(d_offsets)
                   << ") — Decode 侧有 SWA 位置未收到 KV，本次传输标记失败；请检查两端 SWA 配置/版本是否"
                      "一致（PD 双端需同版本升级）";
  }
  KLLM_LOG_DEBUG << "[PD-DUMP][P传输前-SWA] req=" << rid << " peer=" << peer << " wrote_blocks=" << wrote
                 << " missing=" << missing << " p_swa=" << p_n << " d_swa=" << d_n
                 << " swa_block_size=" << swa_block_size << " swa_kv_pool_base_va=" << Hex(state.swa_kv_pool_base_va)
                 << " p_offsets(" << VectorHeadTailStr(p_offsets) << ") d_offsets(" << VectorHeadTailStr(d_offsets)
                 << ") target_swa_block_ids(" << VectorHeadTailStr(d_swa_ids) << ")";
  return any_failed;
}

bool PdV2KvDispatcher::EmitCompressorStates(const ReqDispatchPlan& p, const DecodeRankStateTargetLite& state,
                                            const std::string& peer) {
  const uint64_t rid = static_cast<uint64_t>(p.req->req_id);
  const int slot = state.decode_compressor_slot_id;
  bool any_failed = false;

  // Whole-slot write of one compressor-state pool (c128 / c4 / c4-indexer share the
  // slot id but have independent base/stride). No-op when either side lacks the pool.
  auto emit_slot = [&](const char* name, void* src, size_t src_len, uint64_t dst_base, uint64_t dst_stride) {
    if (src == nullptr || src_len == 0 || slot < 0 || dst_base == 0 || dst_stride == 0) return;
    if (src_len != dst_stride) {
      // Both sides size a slot from the same model config, so a mismatch means the
      // nodes disagree on it. Writing min(len) would leave stale tail bytes in the
      // peer slot (or drop ours) and Decode would run on a half-old state.
      any_failed = true;
      KLLM_LOG_ERROR << "PdV2KvDispatcher: " << name << " slot stride differs across nodes req=" << rid
                     << " peer=" << peer << " src_len=" << src_len << " dst_stride=" << dst_stride
                     << " — refusing to write a partial compressor state";
      return;
    }
    const uint64_t target = dst_base + static_cast<uint64_t>(slot) * dst_stride;
    std::vector<PdV2ConnectorInterface::KvWriteEntry> entries;
    entries.push_back({target, src, src_len});
    uint64_t batch_id = 0;
    Status s = deps_.connector->SubmitWriteBatchAsyncForRequest(peer, entries, rid, &batch_id);
    if (!s.OK()) {
      any_failed = true;
      KLLM_LOG_WARNING << "PdV2KvDispatcher: " << name << " SubmitWriteBatchAsync failed req=" << rid
                       << " err=" << s.GetMessage();
      return;
    }
    KLLM_LOG_DEBUG << "[PD-DUMP][P传输前-" << name << "] req=" << rid << " peer=" << peer << " slot=" << slot
                   << " len=" << src_len << " target_va=" << Hex(target) << " base=" << Hex(dst_base)
                   << " stride=" << dst_stride;
    if (PdKvChecksumEnabled()) {
      KLLM_LOG_DEBUG << "[PD-CHK][P-" << name << "] req=" << rid << " peer=" << peer << " slot=" << slot
                     << " prefill_slot=" << p.prefill_slot << " len=" << src_len
                     << " chk=" << Hex(DeviceChecksumFNV(src, src_len));
    }
  };

  emit_slot("c128", p.c128_src, p.c128_len, state.c128_state_base_va, state.c128_slot_stride_bytes);
  emit_slot("c4", p.c4_src, p.c4_len, state.c4_state_base_va, state.c4_slot_stride_bytes);
  emit_slot("c4i", p.c4_indexer_src, p.c4_indexer_len, state.c4_indexer_state_base_va,
            state.c4_indexer_slot_stride_bytes);
  return any_failed;
}

void PdV2KvDispatcher::OnEpochEnd(int rank, uint64_t epoch_id) {
  // kSeal after any queued chunk-end tasks for this epoch (FIFO).
  submitted_tasks_.fetch_add(1, std::memory_order_relaxed);
  submit_queue_.Put(SubmitTask{SubmitTask::Kind::kSeal, rank, epoch_id, -1});
}

void PdV2KvDispatcher::SealEpoch(int rank, uint64_t epoch_id) {
  std::shared_ptr<std::vector<ReqDispatchPlan>> plans;
  {
    std::lock_guard<std::mutex> lk(batch_reqs_mu_);
    reqs_by_epoch_.erase(epoch_id);  // always; OnEpochEnd fires once per BeginBatch
    auto it = dispatch_plans_by_epoch_.find(epoch_id);
    if (it == dispatch_plans_by_epoch_.end()) {
      return;  // already reclaimed on final layer
    }
    plans = std::move(it->second);
    dispatch_plans_by_epoch_.erase(it);
  }

  if (plans->empty()) {
    KLLM_LOG_DEBUG << "PdV2KvDispatcher::OnEpochEnd: epoch=" << epoch_id << " rank=" << rank
                   << " had no dispatch plans to reclaim (non-dispatching or non-final split-fuse chunk) — no-op";
    return;
  }
  // Sealed without final layer — reclaim leftover plans.
  KLLM_LOG_WARNING << "PdV2KvDispatcher::OnEpochEnd reclaiming uncompleted epoch=" << epoch_id << " rank=" << rank
                   << " plans=" << plans->size();
  for (auto& plan : *plans) {
    if (plan.req == nullptr) continue;
    const uint64_t req_id = static_cast<uint64_t>(plan.req->req_id);
    TakeDispatchFailed(req_id);
    // The epoch ended before its final layer fired (forward abort /
    // executor short-circuit), so the barrier's WaitAndNotify at the final
    // layer will never arrive. Notify the barrier here with
    // dispatch_failed=true so the Decode side learns the Prefill gave up
    // instead of blocking forever on the completion signal.
    if (deps_.barrier != nullptr) {
      deps_.barrier->WaitAndNotify(
          req_id, /*dispatch_failed=*/true,
          ExpectedLocalBarrierReports(plan.req->pd_v2_decode_topology, deps_.prefill_attn_tp_per_dp));
    }
  }
}

void PdV2KvDispatcher::CaptureEpochReqs(uint64_t epoch_id,
                                        const std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs) {
  if (epoch_id == 0) return;  // non-pd_v2 / BeginBatch no-op
  std::lock_guard<std::mutex> lk(batch_reqs_mu_);
  reqs_by_epoch_[epoch_id] = reqs;  // pin this batch (shared_ptr copy)
}

size_t PdV2KvDispatcher::PendingEpochCountForTest() const {
  std::lock_guard<std::mutex> lk(batch_reqs_mu_);
  return dispatch_plans_by_epoch_.size();
}

bool PdV2KvDispatcher::WaitUntilIdleForTest(int timeout_ms) {
  // submitted_ bumped before Put; processed_ after side effects.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (processed_tasks_.load(std::memory_order_acquire) == submitted_tasks_.load(std::memory_order_relaxed)) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return processed_tasks_.load(std::memory_order_acquire) == submitted_tasks_.load(std::memory_order_relaxed);
}

void PdV2KvDispatcher::MarkDispatchFailed(uint64_t req_id) {
  std::lock_guard<std::mutex> lk(dispatch_failed_mu_);
  dispatch_failed_reqs_.insert(req_id);
}

bool PdV2KvDispatcher::TakeDispatchFailed(uint64_t req_id) {
  std::lock_guard<std::mutex> lk(dispatch_failed_mu_);
  auto it = dispatch_failed_reqs_.find(req_id);
  if (it == dispatch_failed_reqs_.end()) {
    return false;
  }
  dispatch_failed_reqs_.erase(it);
  return true;
}

}  // namespace pd_v2
}  // namespace ksana_llm
