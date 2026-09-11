/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "pd_v2/prefill/pd_v2_kv_dispatcher.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unordered_map>

#include "executor/executor_request_manager.h"
#include "executor/inflight_resource.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "pd_v2/prefill/pd_v2_kv_barrier.h"
#include "pd_v2/public/pd_v2_debug_utils.h"
#include "pd_v2/public/pd_v2_model_traits.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_stage.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace pd_v2 {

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

bool PdV2KvDispatcher::IsChunkEndLayer(uint32_t layer_index) const {
  if (deps_.num_layers == 0) return false;
  const uint32_t last_layer = deps_.num_layers - 1;
  if (layer_index == last_layer) return true;
  // chunk_size == 0 → "transfer once at final layer only"
  if (deps_.transfer_layer_chunk_size == 0) return false;
  // (layer_index + 1) % chunk_size == 0 means we just finished a chunk
  return ((layer_index + 1) % deps_.transfer_layer_chunk_size) == 0;
}

uint32_t PdV2KvDispatcher::ChunkStartOffset(uint32_t layer_index) const {
  if (deps_.transfer_layer_chunk_size == 0) return 0;
  return (layer_index / deps_.transfer_layer_chunk_size) * deps_.transfer_layer_chunk_size;
}

uint32_t PdV2KvDispatcher::ChunkSize(uint32_t layer_index) const {
  const uint32_t start = ChunkStartOffset(layer_index);
  if (deps_.transfer_layer_chunk_size == 0) {
    // Whole-model in one shot at final layer
    return deps_.num_layers;
  }
  return std::min(deps_.transfer_layer_chunk_size, deps_.num_layers - start);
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
    kv_shape_cached_ = true;
  }
  if (out_block_size) *out_block_size = cached_block_size_;
  if (out_element_size) *out_element_size = cached_element_size_;
  return true;
}

std::vector<PdV2KvDispatcher::ReqDispatchPlan> PdV2KvDispatcher::BuildDispatchPlans(int rank, uint64_t epoch_id) const {
  std::vector<ReqDispatchPlan> plans;
  const std::vector<std::shared_ptr<ExecutorInferRequest>>* live_reqs_ptr = nullptr;
  auto reqs_it = reqs_by_epoch_.find(epoch_id);
  if (reqs_it != reqs_by_epoch_.end()) live_reqs_ptr = &reqs_it->second;
  if (live_reqs_ptr == nullptr) return plans;  // batch not captured / already cleaned
  for (auto& req : *live_reqs_ptr) {
    if (req == nullptr) continue;
    if (req->pd_v2_decode_targets.empty()) continue;
    if (req->infer_stage != InferStage::kContext && req->step != 0) continue;
    if (!req->is_last_prefill_step) {
      KLLM_LOG_DEBUG << "PdV2KvDispatcher[split_fuse_defer] req=" << req->req_id << " my_rank=" << rank
                     << " non-final prefill chunk — deferring KV write to last chunk";
      continue;
    }

    const uint32_t d_attn_tp = static_cast<uint32_t>(req->pd_v2_decode_targets.size());
    const DecodeTargetLite* picked = nullptr;
    uint32_t target_device_id = 0;
    for (const auto& t : req->pd_v2_decode_targets) {
      const uint32_t did = req->pd_v2_decode_attn_dp_group_id * d_attn_tp + t.decode_attn_tp_rank_in_group;
      if (static_cast<int>(did) == rank) {
        picked = &t;
        target_device_id = did;
        break;
      }
    }
    if (picked == nullptr) {
      // Not this Prefill rank's DecodeTarget.
      KLLM_LOG_DEBUG << "PdV2KvDispatcher[skip] req=" << req->req_id << " my_rank=" << rank
                     << " d_gid=" << req->pd_v2_decode_attn_dp_group_id << " d_attn_tp=" << d_attn_tp
                     << " prefill_tp=" << deps_.prefill_tp;
      continue;
    }
    KLLM_LOG_DEBUG << "PdV2KvDispatcher[route] req=" << req->req_id << " my_rank=" << rank
                   << " d_gid=" << req->pd_v2_decode_attn_dp_group_id << " d_attn_tp=" << d_attn_tp
                   << " r=" << picked->decode_attn_tp_rank_in_group << " target_device_id=" << target_device_id;

    ReqDispatchPlan plan;
    plan.req = req;
    plan.picked = picked;
    plan.target_server_name = req->pd_v2_decode_engine_inference_addr + ".exec.r" + std::to_string(target_device_id);
    const int attn_dp_rank_id =
        deps_.prefill_attn_tp_per_dp == 0 ? 0 : (rank % static_cast<int>(deps_.prefill_attn_tp_per_dp));
    plan.block_ptrs = req->GetBlockPtrs(attn_dp_rank_id);
    plan.cached = picked->cached_block_count;
    if (plan.cached > 0) {
      KLLM_LOG_DEBUG << "PdV2KvDispatcher[prefix_cache_skip] req=" << req->req_id
                     << " cached_block_count=" << plan.cached
                     << " (decode_prefix_cache_offset_tokens=" << picked->decode_prefix_cache_offset
                     << ") total_blocks=" << picked->kv_block_ids.size() << " writing_from=" << plan.cached;
    }
    if (plan.block_ptrs.size() < picked->kv_block_ids.size()) {
      KLLM_LOG_ERROR << "PdV2KvDispatcher: kv_cache_blocks size " << plan.block_ptrs.size()
                     << " < target.kv_block_ids size " << picked->kv_block_ids.size() << " for req " << req->req_id;
      continue;  // malformed — skip (matches prior per-layer behavior)
    }

    // DeepSeek-V4 SWA source pointers: this Prefill rank's own SWA blocks.
    // 注意：Prefill 侧的 SWA 块数/覆盖区间与 Decode 侧【可以不同】—— Decode 已把目标收敛为 decode
    // 滑窗需要的尾部 W 块，而 Prefill 侧持有自己完整的 SWA 窗口，两端 prefix 命中范围与预留块数
    // 也未必一致。emit_swa_c128 按 FA 全局索引【语义配对】写入，数量/位置不等是正常情形，绝不能
    // "数量不等就整段丢弃"（那会让 Decode 的滑窗 SWA 全为脏数据 → decode 乱码）。
    // 这里只校验 swa_block_ptrs 与 Prefill【自身】的 offset 数组长度一致（二者同源于
    // swa_kv_cache_blocks，GetSWABlockPtrs 逐块解析），不一致才是真正的内部异常并丢弃。
    if (!picked->swa_kv_block_ids.empty()) {
      plan.swa_block_ptrs = req->GetSWABlockPtrs(attn_dp_rank_id);
      if (plan.swa_block_ptrs.size() != req->swa_kv_cache_block_idx_offsets.size()) {
        KLLM_LOG_ERROR << "PdV2KvDispatcher: swa_block_ptrs size " << plan.swa_block_ptrs.size()
                       << " != swa_kv_cache_block_idx_offsets size " << req->swa_kv_cache_block_idx_offsets.size()
                       << " for req " << req->req_id << " — skipping SWA transfer for this req";
        plan.swa_block_ptrs.clear();  // fail-safe: drop SWA (barrier still fires on FA)
      }
    }

    // DeepSeek-V4 c128_state source: resolve this Prefill executor's local c128
    // slot pointer for the request (base + prefill_slot_id * slot_stride).
    if (picked->decode_compressor_slot_id >= 0 && deps_.inflight_resource_mgr != nullptr &&
        deps_.connector != nullptr) {
      auto* slot_res = deps_.inflight_resource_mgr->GetTypedResource<CompressorSlotResource>("compressor_slot");
      const bool slot_ready = slot_res != nullptr && slot_res->Has(static_cast<int64_t>(req->req_id));
      // Under-scheduler-invariant read is safe here: the executor is still
      // inside Forward for this batch, so no concurrent Free can run. The
      // three state pools share this same prefill_slot.
      const int prefill_slot = slot_ready ? slot_res->Get(static_cast<int64_t>(req->req_id)) : -1;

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
    // 每个 epoch 每个 req 每个 rank 打一次，汇总本 rank 将要 RDMA 写给 Decode 的全部内容。
    KLLM_LOG_DEBUG << "[PD-DUMP][P传输前] rank=" << rank << " req=" << req->req_id
                   << " peer=" << plan.target_server_name << " | FA: local_block_ptrs=" << plan.block_ptrs.size()
                   << " kv_block_ids(" << Vector2Str(picked->kv_block_ids) << ") cached_block_count=" << plan.cached
                   << " decode_prefix_cache_offset=" << picked->decode_prefix_cache_offset << " will_write_blocks="
                   << (picked->kv_block_ids.size() > plan.cached ? picked->kv_block_ids.size() - plan.cached : 0)
                   << " kv_pool_base_va=" << Hex(picked->kv_pool_base_va)
                   << " | SWA: local_swa_block_ptrs=" << plan.swa_block_ptrs.size() << " swa_kv_block_ids("
                   << Vector2Str(picked->swa_kv_block_ids)
                   << ") swa_cached_block_count=" << picked->swa_cached_block_count
                   << " swa_kv_pool_base_va=" << Hex(picked->swa_kv_pool_base_va)
                   << " | STATE: decode_compressor_slot_id=" << picked->decode_compressor_slot_id
                   << " c128_src=" << (plan.c128_src ? "Y" : "N") << " c128_len=" << plan.c128_len
                   << " c128_base=" << Hex(picked->c128_state_base_va)
                   << " c128_stride=" << picked->c128_slot_stride_bytes << " c4_src=" << (plan.c4_src ? "Y" : "N")
                   << " c4_len=" << plan.c4_len << " c4_base=" << Hex(picked->c4_state_base_va)
                   << " c4_stride=" << picked->c4_slot_stride_bytes << " c4i_src=" << (plan.c4_indexer_src ? "Y" : "N")
                   << " c4i_len=" << plan.c4_indexer_len << " c4i_base=" << Hex(picked->c4_indexer_state_base_va)
                   << " c4i_stride=" << picked->c4_indexer_slot_stride_bytes;

    plans.push_back(std::move(plan));
  }
  return plans;
}

void PdV2KvDispatcher::OnLayerComplete(int rank, uint64_t epoch_id, int layer_index) {
  if (deps_.connector == nullptr || deps_.request_manager == nullptr) return;
  if (layer_index < 0 || static_cast<uint32_t>(layer_index) >= deps_.num_layers) return;
  const uint32_t li = static_cast<uint32_t>(layer_index);
  if (!IsChunkEndLayer(li)) return;

  KLLM_LOG_DEBUG << "PdV2KvDispatcher::OnLayerComplete rank=" << rank << " epoch=" << epoch_id
                 << " layer=" << layer_index << " chunk-end -> enqueue";
  submitted_tasks_.fetch_add(1, std::memory_order_relaxed);
  submit_queue_.Put(SubmitTask{SubmitTask::Kind::kChunkEnd, rank, epoch_id, layer_index});
}

void PdV2KvDispatcher::DispatchChunkEnd(int rank, uint64_t epoch_id, int layer_index) {
  const uint32_t li = static_cast<uint32_t>(layer_index);
  size_t block_size = 0, element_size = 0;
  if (!TryGetKvShape(&block_size, &element_size)) {
    KLLM_LOG_WARNING << "PdV2KvDispatcher: KV pool shape unavailable, skipping layer " << layer_index;
    return;
  }
  const uint32_t chunk_start = ChunkStartOffset(li);
  const uint32_t chunk_size = ChunkSize(li);
  const size_t chunk_bytes = element_size * static_cast<size_t>(chunk_size);
  const size_t chunk_byte_offset = element_size * static_cast<size_t>(chunk_start);

  // Build plans once per epoch (routing/blocks are forward-invariant); strong
  // refs keep reqs alive after EraseRequest. Erased on final layer.
  std::shared_ptr<std::vector<ReqDispatchPlan>> plans;
  {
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
    plans = it->second;  // copy shared_ptr; submit outside lock
  }
  for (auto& plan : *plans) {
    const auto& req = plan.req;
    const DecodeTargetLite* picked = plan.picked;
    const std::string& target_server_name = plan.target_server_name;
    const std::vector<void*>& block_ptrs = plan.block_ptrs;
    const uint32_t cached = plan.cached;

    // 在模型最后一层，写入本请求的 SWA block（源 = 本地 SWA block 指针，
    // 目标 = Decode SWA pool）以及 c128 / c4 / c4-indexer state slot（源 = 本地 slot，
    // 目标 = Decode slot）。
    // SWA 按 FA 全局索引语义配对、至多 W 块（decode 滑窗所需），并跳过 Decode 已命中的共享块；
    // 三份 compressor state 仍整 slot 直传。该段在最终层触发一次，与 FA 的 prefix-cache
    // 跳过分支相互独立。返回 true 表示存在提交失败的写入。
    // 当 plan 未携带 SWA / c128 源（非 DSv4 请求）时为空操作。
    auto emit_swa_c128 = [&](const ReqDispatchPlan& p) -> bool {
      constexpr size_t kMaxSwaEntriesPerBatch = 256;
      const DecodeTargetLite* pk = p.picked;
      const uint64_t rid = static_cast<uint64_t>(p.req->req_id);
      bool any_failed = false;

      // ---- SWA 整块写入：按 FA 全局索引精确配对，至多写 W 块 ----
      if (!p.swa_block_ptrs.empty() && pk->swa_kv_pool_base_va != 0) {
        uint64_t swa_base = 0, swa_total = 0;
        size_t swa_block_size = 0, swa_num = 0;
        if (deps_.connector->GetLocalSwaPoolShape(&swa_base, &swa_total, &swa_block_size, &swa_num) &&
            swa_block_size > 0) {
          // 【寻址方式：按 FA 全局 block 索引精确配对】
          // Decode 侧在派发前已把 SWA 收敛为 decode 滑窗真正需要的尾部 W 块（见 pd_v2_decode_hook.cpp
          // 的 DropUnbackedSwaBlocks 调用），并把每块的 FA 全局索引随 stage payload 一并送来
          // （pk->swa_block_idx_offsets，与 pk->swa_kv_block_ids 一一对应）。本地侧
          // p.req->swa_kv_cache_block_idx_offsets 是同一语义的 FA 全局索引，故按【索引相等】配对。
          //
          // 【为什么不能按数组尾部对齐 —— 已实测的乱码根因】
          // 两端 SWA 窗口覆盖的 FA 区间【不保证相同】：各自的 prefix 命中范围、为将生成 token 预留
          // 的块数都可能不同（mtp/DSpark 开启时尤其明显）。实测 input=1014 时 Prefill 侧
          // offsets={0,1,2,3,4}、Decode 目标 offsets={2,3}：尾部对齐会把 Prefill 的 offset 4 写进
          // Decode 的 offset 3（decode 首步滑窗最关键的块），SWA KV 整体错位一块 → 从第二个 token
          // 起乱码。按 FA 索引配对与两端块数/位置关系完全解耦，是唯一稳妥的语义。
          // 【也不能用 offset 直接索引 Decode 数组】：pk->swa_kv_block_ids 是紧凑数组（下标 0..d_n-1），
          // 用 FA offset 索引必然越界（历史上导致 SWA 一块都没传出去）。
          //
          // 【必须跳过头部 swa_cached 个共享块】它们是 Decode prefix cache 命中的块，内容有效且与
          // 其它请求【物理共享】(content_fixed)。整块重写会覆盖别人正在 decode 的滑窗 KV，立即乱码。
          const std::vector<size_t>& p_offsets = p.req->swa_kv_cache_block_idx_offsets;
          const size_t p_n = std::min(p.swa_block_ptrs.size(), p_offsets.size());
          const size_t d_n = pk->swa_kv_block_ids.size();
          const size_t d_off_n = pk->swa_block_idx_offsets.size();
          const size_t swa_cached = static_cast<size_t>(pk->swa_cached_block_count);
          const size_t swa_window_block_num = SwaWindowBlockNum();

          // 本地 FA 索引 → swa_block_ptrs 下标，供按语义查找。规模 ≤ 本地 SWA 窗口块数。
          std::unordered_map<uint32_t, size_t> p_offset_to_idx;
          p_offset_to_idx.reserve(p_n);
          for (size_t i = 0; i < p_n; ++i) {
            p_offset_to_idx.emplace(static_cast<uint32_t>(p_offsets[i]), i);
          }

          // 目标数组按 FA 索引升序：头部 swa_cached 个是 Decode 命中的共享块，不可覆写；
          // 其余从尾部往前取 decode 滑窗真正需要的最近 W 块。
          const size_t d_begin = std::min(swa_cached, d_n);
          const size_t d_writable = d_n - d_begin;
          const size_t d_want = (swa_window_block_num > 0) ? std::min(d_writable, swa_window_block_num) : d_writable;

          std::vector<PdV2ConnectorInterface::KvWriteEntry> sw_entries;
          sw_entries.reserve(std::min(kMaxSwaEntriesPerBatch, d_want));
          auto flush_sw = [&]() {
            if (sw_entries.empty()) return;
            uint64_t batch_id = 0;
            Status s =
                deps_.connector->SubmitWriteBatchAsyncForRequest(p.target_server_name, sw_entries, rid, &batch_id);
            if (!s.OK()) {
              any_failed = true;
              KLLM_LOG_WARNING << "PdV2KvDispatcher: SWA SubmitWriteBatchAsync failed req=" << rid
                               << " blocks=" << sw_entries.size() << " err=" << s.GetMessage();
            }
            sw_entries.clear();
          };

          size_t wrote = 0, missing = 0;
          for (size_t k = 0; k < d_want; ++k) {
            const size_t di = d_n - 1 - k;  // 目标下标：从最新块往前
            if (di >= d_off_n) {
              // Decode 未提供该块的 FA 索引（对端版本过旧 / payload 异常）：无法安全配对，跳过而
              // 不是猜一个位置写 —— 写错块会立刻造成乱码，留空则由 content_fixed 机制兜住。
              ++missing;
              continue;
            }
            const auto it = p_offset_to_idx.find(pk->swa_block_idx_offsets[di]);
            if (it == p_offset_to_idx.end()) {
              // 本地没有该 FA 索引对应的 SWA block（Decode 需要但 Prefill 侧窗口未覆盖）。
              ++missing;
              continue;
            }
            void* source = p.swa_block_ptrs[it->second];
            const uint64_t target = pk->swa_kv_pool_base_va + static_cast<uint64_t>(pk->swa_kv_block_ids[di]) *
                                                                  static_cast<uint64_t>(swa_block_size);
            sw_entries.push_back({target, source, swa_block_size});
            ++wrote;
            if (sw_entries.size() >= kMaxSwaEntriesPerBatch) flush_sw();
          }
          flush_sw();
          // 正常路径下 missing 恒为 0：Decode 需要的每个 FA 索引，Prefill 都算过并持有对应 SWA block。
          // 非 0 说明 Decode 有滑窗位置拿不到 KV（留下从未写入的脏 SWA）——这是功能性错误而非可
          // 忽略的降级：decode 下一步滑窗读到空块就是乱码。典型诱因：两端 sliding_window /
          // block_token_num 配置不一致、对端为旧版本未携带 swa_block_idx_offsets（d_off_n==0 ⇒
          // 全部 missing，混部升级场景）、或本地 SWA 指针被 fail-safe 清空。
          // 因此必须计入 any_failed（barrier 会带 dispatch_failed 上报，Decode 端收到 kFailed、
          // 请求显式失败并可重试），而不是静默留脏块等乱码。
          if (missing > 0) {
            any_failed = true;
            KLLM_LOG_ERROR << "PdV2KvDispatcher: SWA offset match missing req=" << rid << " missing=" << missing
                           << " wrote=" << wrote << " p_swa=" << p_n << " d_swa=" << d_n
                           << " swa_cached=" << swa_cached << " d_want=" << d_want
                           << " W=" << swa_window_block_num << " p_offsets(" << Vector2Str(p_offsets)
                           << ") d_offsets(" << Vector2Str(pk->swa_block_idx_offsets)
                           << ") → Decode 侧有 SWA 位置未收到 KV，本次传输标记失败；"
                              "请检查两端 SWA 配置/版本是否一致（PD 双端需同版本升级）";
          }
          KLLM_LOG_DEBUG << "[PD-DUMP][P传输前-SWA] req=" << rid << " peer=" << p.target_server_name
                         << " wrote_blocks=" << wrote << " missing=" << missing << " p_swa=" << p_n
                         << " d_swa=" << d_n << " swa_cached=" << swa_cached << " d_want=" << d_want
                         << " W=" << swa_window_block_num << " swa_block_size=" << swa_block_size
                         << " swa_kv_pool_base_va=" << Hex(pk->swa_kv_pool_base_va) << " p_offsets("
                         << Vector2Str(p_offsets) << ") d_offsets(" << Vector2Str(pk->swa_block_idx_offsets)
                         << ") target_swa_block_ids(" << Vector2Str(pk->swa_kv_block_ids) << ")";
        } else {
          any_failed = true;
          KLLM_LOG_WARNING << "PdV2KvDispatcher: SWA pool shape unavailable, skipping SWA write req=" << rid;
        }
      }

      // ---- c128_state whole-slot write ----
      if (p.c128_src != nullptr && p.c128_len > 0 && pk->decode_compressor_slot_id >= 0 &&
          pk->c128_state_base_va != 0 && pk->c128_slot_stride_bytes > 0) {
        const uint64_t target =
            pk->c128_state_base_va + static_cast<uint64_t>(pk->decode_compressor_slot_id) * pk->c128_slot_stride_bytes;
        const size_t len = std::min(p.c128_len, static_cast<size_t>(pk->c128_slot_stride_bytes));
        std::vector<PdV2ConnectorInterface::KvWriteEntry> c128_entries;
        c128_entries.push_back({target, p.c128_src, len});
        uint64_t batch_id = 0;
        Status s = deps_.connector->SubmitWriteBatchAsyncForRequest(p.target_server_name, c128_entries, rid, &batch_id);
        if (!s.OK()) {
          any_failed = true;
          KLLM_LOG_WARNING << "PdV2KvDispatcher: c128 SubmitWriteBatchAsync failed req=" << rid
                           << " err=" << s.GetMessage();
        } else {
          KLLM_LOG_DEBUG << "[PD-DUMP][P传输前-c128] req=" << rid << " peer=" << p.target_server_name
                         << " slot=" << pk->decode_compressor_slot_id << " len=" << len << " src_len=" << p.c128_len
                         << " target_va=" << Hex(target) << " base=" << Hex(pk->c128_state_base_va)
                         << " stride=" << pk->c128_slot_stride_bytes;
        }
      }

      // ---- c4_state whole-slot write (same slot id; independent base/stride) ----
      if (p.c4_src != nullptr && p.c4_len > 0 && pk->decode_compressor_slot_id >= 0 && pk->c4_state_base_va != 0 &&
          pk->c4_slot_stride_bytes > 0) {
        const uint64_t target =
            pk->c4_state_base_va + static_cast<uint64_t>(pk->decode_compressor_slot_id) * pk->c4_slot_stride_bytes;
        const size_t len = std::min(p.c4_len, static_cast<size_t>(pk->c4_slot_stride_bytes));
        std::vector<PdV2ConnectorInterface::KvWriteEntry> c4_entries;
        c4_entries.push_back({target, p.c4_src, len});
        uint64_t batch_id = 0;
        Status s = deps_.connector->SubmitWriteBatchAsyncForRequest(p.target_server_name, c4_entries, rid, &batch_id);
        if (!s.OK()) {
          any_failed = true;
          KLLM_LOG_WARNING << "PdV2KvDispatcher: c4 SubmitWriteBatchAsync failed req=" << rid
                           << " err=" << s.GetMessage();
        } else {
          KLLM_LOG_DEBUG << "[PD-DUMP][P传输前-c4] req=" << rid << " peer=" << p.target_server_name
                         << " slot=" << pk->decode_compressor_slot_id << " len=" << len << " src_len=" << p.c4_len
                         << " target_va=" << Hex(target) << " base=" << Hex(pk->c4_state_base_va)
                         << " stride=" << pk->c4_slot_stride_bytes;
        }
      }

      // ---- c4-indexer_state whole-slot write (same slot id; independent base/stride) ----
      if (p.c4_indexer_src != nullptr && p.c4_indexer_len > 0 && pk->decode_compressor_slot_id >= 0 &&
          pk->c4_indexer_state_base_va != 0 && pk->c4_indexer_slot_stride_bytes > 0) {
        const uint64_t target = pk->c4_indexer_state_base_va +
                                static_cast<uint64_t>(pk->decode_compressor_slot_id) * pk->c4_indexer_slot_stride_bytes;
        const size_t len = std::min(p.c4_indexer_len, static_cast<size_t>(pk->c4_indexer_slot_stride_bytes));
        std::vector<PdV2ConnectorInterface::KvWriteEntry> c4i_entries;
        c4i_entries.push_back({target, p.c4_indexer_src, len});
        uint64_t batch_id = 0;
        Status s = deps_.connector->SubmitWriteBatchAsyncForRequest(p.target_server_name, c4i_entries, rid, &batch_id);
        if (!s.OK()) {
          any_failed = true;
          KLLM_LOG_WARNING << "PdV2KvDispatcher: c4-indexer SubmitWriteBatchAsync failed req=" << rid
                           << " err=" << s.GetMessage();
        } else {
          KLLM_LOG_DEBUG << "[PD-DUMP][P传输前-c4indexer] req=" << rid << " peer=" << p.target_server_name
                         << " slot=" << pk->decode_compressor_slot_id << " len=" << len
                         << " src_len=" << p.c4_indexer_len << " target_va=" << Hex(target)
                         << " base=" << Hex(pk->c4_indexer_state_base_va)
                         << " stride=" << pk->c4_indexer_slot_stride_bytes;
        }
      }
      return any_failed;
    };

    // pd_v2 prefix-cache aware: skip the leading `cached` blocks (Decode
    // already has valid K/V there from a shared-prefix request). Source
    // (Prefill local pool) and target (Decode pool) indices advance in
    // lockstep, so iteration starts at `cached` instead of 0.
    if (cached >= picked->kv_block_ids.size()) {
      // Full prefix hit: nothing to write; still notify barrier on final layer.
      if (li == deps_.num_layers - 1 && deps_.barrier != nullptr) {
        // SWA / c128 are full-transferred regardless of FA prefix-cache hit.
        if (emit_swa_c128(plan)) MarkDispatchFailed(static_cast<uint64_t>(req->req_id));
        const bool dispatch_failed = TakeDispatchFailed(static_cast<uint64_t>(req->req_id));
        deps_.barrier->WaitAndNotify(static_cast<uint64_t>(req->req_id), dispatch_failed);
      }
      continue;
    }
    // Coalesce blocks into Mooncake batches (bounded by kMaxEntriesPerBatch).
    constexpr size_t kMaxEntriesPerBatch = 256;
    const size_t to_write = picked->kv_block_ids.size() - static_cast<size_t>(cached);
    std::vector<PdV2ConnectorInterface::KvWriteEntry> entries;
    entries.reserve(std::min(kMaxEntriesPerBatch, to_write));
    size_t submitted = 0;
    bool any_submit_failed = false;

    auto flush_entries = [&]() {
      if (entries.empty()) return;
      uint64_t batch_id = 0;
      Status s = deps_.connector->SubmitWriteBatchAsyncForRequest(target_server_name, entries,
                                                                  static_cast<uint64_t>(req->req_id), &batch_id);
      if (!s.OK()) {
        KLLM_LOG_WARNING << "PdV2KvDispatcher: SubmitWriteBatchAsync failed req=" << req->req_id
                         << " blocks=" << entries.size() << " err=" << s.GetMessage();
        // 任一 sub-batch 提交失败都标记整个请求 dispatch_failed，避免 Decode 读取半写入的 KV。
        any_submit_failed = true;
      } else {
        submitted += entries.size();
      }
      entries.clear();
    };

    for (size_t i = static_cast<size_t>(cached); i < picked->kv_block_ids.size(); ++i) {
      void* source = static_cast<uint8_t*>(block_ptrs[i]) + chunk_byte_offset;
      // Same in-block offset on both sides (identical KV layout).
      const uint64_t target_offset =
          picked->kv_pool_base_va + static_cast<uint64_t>(picked->kv_block_ids[i]) * static_cast<uint64_t>(block_size) +
          static_cast<uint64_t>(chunk_byte_offset);

      entries.push_back({target_offset, source, chunk_bytes});
      if (entries.size() >= kMaxEntriesPerBatch) flush_entries();
    }
    flush_entries();

    if (any_submit_failed) {
      MarkDispatchFailed(static_cast<uint64_t>(req->req_id));
    }
    if (layer_index == 0) {
      KLLM_LOG_DEBUG << "PdV2KvDispatcher[send] req=" << req->req_id << " peer_segment=" << target_server_name
                     << " submitted_blocks=" << submitted << "/" << to_write
                     << " first_dst_block_id=" << picked->kv_block_ids[cached] << " chunk_bytes=" << chunk_bytes;
    }
    KLLM_LOG_DEBUG << "PdV2KvDispatcher: req=" << req->req_id << " layer=" << layer_index
                   << " chunk_start=" << chunk_start << " chunk_size=" << chunk_size << " submitted=" << submitted
                   << "/" << picked->kv_block_ids.size();

    // Final layer: notify barrier (with dispatch_failed if any submit failed).
    if (li == deps_.num_layers - 1 && deps_.barrier != nullptr) {
      // DeepSeek-V4: whole-transfer SWA blocks + c128_state slot at the final
      // layer (once), tracked into the same barrier batch set as FA.
      if (emit_swa_c128(plan)) MarkDispatchFailed(static_cast<uint64_t>(req->req_id));
      const bool dispatch_failed = TakeDispatchFailed(static_cast<uint64_t>(req->req_id));
      if (dispatch_failed) {
        KLLM_LOG_WARNING << "PdV2KvDispatcher: WaitAndNotify with dispatch_failed=true rank=" << rank
                         << " req=" << req->req_id;
      }
      deps_.barrier->WaitAndNotify(static_cast<uint64_t>(req->req_id), dispatch_failed);
    }
  }
  // Final layer: reclaim after all WaitAndNotify calls.
  if (li == deps_.num_layers - 1) {
    std::lock_guard<std::mutex> lk(batch_reqs_mu_);
    dispatch_plans_by_epoch_.erase(epoch_id);
    reqs_by_epoch_.erase(epoch_id);
  }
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
      deps_.barrier->WaitAndNotify(req_id, /*dispatch_failed=*/true);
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
