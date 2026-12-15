/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "cache_manager/prefix_cache_manager.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>

#include "cache_manager/base_cache_manager.h"
#include "cache_manager/cache_event_ring.h"
#include "configure/environment.h"
#include "runtime/request_state.h"
#include "utils/memory_utils.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

// skip = align_down(FA命中token − window, block)。FA 不足 window 时为 0。
static size_t AlignDownSwaEncoderReplaySkip(size_t fa_tokens, size_t sliding_window_size, size_t block_token_num) {
  if (block_token_num == 0 || fa_tokens <= sliding_window_size) {
    return 0;
  }
  return ((fa_tokens - sliding_window_size) / block_token_num) * block_token_num;
}

// 现网空 mask=全入库。encoder replay 空 mask=不入库，避免漏打标把近似 SWA 写进共享池。
static bool ShouldPersistSwaBlock(const PrefixCachedRequest* request, size_t block_index, bool encoder_replay) {
  if (request->swa_block_persist.empty()) {
    return !encoder_replay;
  }
  if (block_index >= request->swa_block_persist.size()) {
    return false;
  }
  return request->swa_block_persist[block_index] != 0;
}

// persist=false 时不得 SetSWABlockContentFixed，否则后续查询会把 SWA 当命中终点。
// Returns whether the block's state was actually marked persisted. Callers must key endpoint flags off this
// value: the function silently skips in request-private mode and when the encoder-replay mask says 0.
static bool MaybePersistSwaBlock(SWACacheManager* swa_cache_manager, PrefixCachedRequest* request, size_t block_index,
                                 size_t fa_block_id, bool encoder_replay) {
  if (swa_cache_manager == nullptr) {
    return false;
  }
  const bool persist =
      !swa_cache_manager->IsRequestPrivateMode() && ShouldPersistSwaBlock(request, block_index, encoder_replay);
  KLLM_LOG_DEBUG << "SWA persist decision req_id=" << request->req_id << " block_index=" << block_index
                 << " persist_len=" << request->swa_block_persist.size() << " persist=" << persist
                 << " fa_block_id=" << fa_block_id;
  if (persist) {
    swa_cache_manager->SetSWABlockContentFixed(fa_block_id);
  }
  return persist;
}

bool PrefixCacheManager::IsKdaSnapshotPool() const {
  return swa_cache_manager_ != nullptr && cache_manager_config_.sliding_window_size == 1;
}

PrefixCacheManager::PrefixCacheManager(const CacheManagerConfig& cache_manager_config,
                                       std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group,
                                       std::shared_ptr<BlockAllocatorGroupInterface> swa_block_allocator_group)
    : BaseCacheManager<PrefixCachedBlock, PrefixCachedRequest>(cache_manager_config, block_allocator_group) {
  cache_manager_config_ = cache_manager_config;

  // GDN（linear attn）语义标记（= use_linear_attn，prefix cache 关也成立）。
  const auto& model_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  use_linear_attn_ = model_cfg != nullptr && model_cfg->use_linear_attn;
  BatchSchedulerConfig batch_cfg;
  if (Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_cfg).OK() &&
      batch_cfg.dspark_block_size == 0) {
    // DSpark reuses mtp_step_num for its draft block size, writes to private SWA without shifting
    // the prefix boundary row, and never replays NextN boundaries. Only NextN MTP needs COW.
    mtp_step_num_ = batch_cfg.mtp_step_num;
  }

  root_cached_block_ = new PrefixCachedBlock();
  root_cached_block_->is_root = true;

  // Initialize SWACacheManager only when SWA is configured.
  if (swa_block_allocator_group != nullptr && cache_manager_config_.sliding_window_size > 0) {
    const bool is_contiguous_swa_mode = !cache_manager_config_.enable_non_contiguous_swa_mode;
    swa_cache_manager_ =
        std::make_unique<SWACacheManager>(swa_block_allocator_group, cache_manager_config_.sliding_window_size,
                                          cache_manager_config_.block_token_num, is_contiguous_swa_mode);
    // Kunlun bounded replay maps every below-floor window slot to the reserved zero block (physical row 0).
    // ReserveReplayZeroBlock is a no-op on backends that do not map a zero row.
    if (cache_manager_config_.enable_request_private_swa || cache_manager_config_.enable_swa_encoder_replay) {
      swa_cache_manager_->ReserveReplayZeroBlock();
    }
    swa_cache_manager_->SetRequestPrivateMode(cache_manager_config_.enable_request_private_swa);
  }
}

PrefixCacheManager::~PrefixCacheManager() {
  KLLM_LOG_DEBUG << "PrefixCacheManager destroyed.";
  delete root_cached_block_;
}

bool PrefixCacheManager::TryReserveDummyPage(PrefixCachedBlock* /*cached_block*/, int /*memory_block_id*/) {
  return false;
}

void PrefixCacheManager::CheckDummyReservation() {}

void PrefixCacheManager::InitializeCachedBlocks() {
  size_t total_device_block_num = block_allocator_group_->GetDeviceBlockAllocator()->GetFreeBlockNumber();

  // block id 0 is root, so here start with block id 1.
  for (size_t i = 1; i <= total_device_block_num; ++i) {
    PrefixCachedBlock* cached_block = CreateCachedBlock(i);

    // allocate memory block on device0 and reuse its result for all devices.
    std::vector<int> blocks;
    block_allocator_group_->GetDeviceBlockAllocator(0)->AllocateBlocks(1, blocks);
    cached_block->memory_block_id = blocks[0];
    if (TryReserveDummyPage(cached_block, blocks[0])) {
      continue;
    }
    free_cached_blocks_.push(cached_block);
  }
  CheckDummyReservation();
  KLLM_LOG_DEBUG << "PrefixCacheManager initialized, device num:" << block_device_num_
                 << ", device block num:" << free_cached_blocks_.size()
                 << ", host block num:" << block_allocator_group_->GetHostBlockAllocator()->GetFreeBlockNumber();
}

void PrefixCacheManager::SetCacheEventRing(CacheEventRing* ring, size_t rank) {
  // The full-attention prefix metric does not account for hybrid state.
  if (swa_cache_manager_ || use_linear_attn_) {
    if (rank == 0) KLLM_LOG_WARNING << "Cache event reporting uses load only for SWA or linear attention";
    return;
  }
  cache_events_ = ring;
  cache_event_rank_ = rank;
}

bool PrefixCacheManager::ClearCacheForEventRecovery() {
  size_t freed_fa = 0;
  size_t freed_swa = 0;
  size_t skipped_swa = 0;
  ClearAllCachedBlocks(freed_fa, freed_swa, skipped_swa);
  return root_cached_block_->children.empty() && skipped_swa == 0;
}

std::shared_ptr<BlockAllocatorGroupInterface> PrefixCacheManager::GetBlockAllocatorGroup() const {
  return BaseCacheManager<PrefixCachedBlock, PrefixCachedRequest>::GetBlockAllocatorGroup();
}

size_t PrefixCacheManager::GetUsableBlockNumber() {
  return free_cached_blocks_.size() + reusable_cached_blocks_.size();
}

size_t PrefixCacheManager::GetRequestUsableBlockNumber(int64_t req_id) {
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    KLLM_THROW(FormatStr("Get usable block number for req %d error, req not exist.", req_id));
  }
  PrefixCachedRequest* cached_request = it->second.get();

  size_t reserved_block_num = 0;
  for (PrefixCachedBlock* cached_block : cached_request->cached_blocks) {
    if (reusable_cached_blocks_.find(cached_block) != reusable_cached_blocks_.end()) {
      ++reserved_block_num;
    }
  }

  return free_cached_blocks_.size() + reusable_cached_blocks_.size() - reserved_block_num;
}

size_t PrefixCacheManager::GetHostFreeBlockNumber() {
  return BaseCacheManager<PrefixCachedBlock, PrefixCachedRequest>::GetHostFreeBlockNumber();
}

size_t PrefixCacheManager::GetUsedBlockNumber() {
  return BaseCacheManager<PrefixCachedBlock, PrefixCachedRequest>::GetDeviceUsedBlockNumber() - GetUsableBlockNumber();
}

size_t PrefixCacheManager::GetRequestStepBlockNumber(int64_t req_id, size_t input_token_lens, size_t draft_token_num) {
  const auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    KLLM_THROW(FormatStr("Get step block number for req %d error, req not exist.", req_id));
  }
  const size_t block_token_num = cache_manager_config_.block_token_num;
  // 与 DirectCacheManager 保持一致：input 和 draft_token_num 分别按 block 向上取整。
  const size_t input_blocks = (input_token_lens + block_token_num) / block_token_num;
  const size_t draft_blocks = (draft_token_num + block_token_num - 1) / block_token_num;
  if (use_linear_attn_ && cache_manager_config_.linear_attn_sparse_snapshot_enabled) {
    it->second->swa_snapshot_lookahead_blocks = std::max(it->second->swa_snapshot_lookahead_blocks, draft_blocks);
  }
  if (cache_manager_config_.linear_attn_prefill_snapshot_enabled && it->second->req_state == RequestState::kWaiting) {
    auto& checkpoints = it->second->prefill_snapshot_blocks;
    checkpoints.clear();
    const size_t reusable_blocks = input_token_lens == 0 ? 0 : (input_token_lens - 1) / block_token_num;
    const size_t branch_blocks = it->second->prefill_snapshot_boundary / block_token_num;
    for (size_t blocks : {branch_blocks, reusable_blocks}) {
      if (blocks > it->second->shared_block_num && blocks <= reusable_blocks) checkpoints.push_back(blocks - 1);
    }
    std::sort(checkpoints.begin(), checkpoints.end());
    checkpoints.erase(std::unique(checkpoints.begin(), checkpoints.end()), checkpoints.end());
  }
  const size_t total_require_block_num = input_blocks + draft_blocks;
  return total_require_block_num - std::min(total_require_block_num, it->second->cached_blocks.size());
}

size_t PrefixCacheManager::GetRequestStepBlockNumberForOneNextToken(int64_t req_id) {
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    KLLM_THROW(FormatStr("Get step block number for req %d error, req not exist.", req_id));
  }
  return it->second->cached_blocks.back()->is_shareable ? 1 : 0;
}

Status PrefixCacheManager::GetRequestPrefixBlockNumberInternal(
    int64_t req_id, const std::vector<int>& input_token_ids, size_t check_token_num, bool need_swa_align,
    size_t& fa_shared_block_num, size_t& fa_unique_block_num, size_t& fa_shared_token_num, size_t& swa_shared_block_num,
    size_t& swa_unique_block_num, size_t& swa_shared_token_num) {
  auto it = cached_requests_.find(req_id);
  PrefixCachedRequest* request = (it == cached_requests_.end()) ? CreateCachedRequest(req_id) : it->second.get();
  KLLM_CHECK(input_token_ids.size() >= check_token_num);

  // State guard: both GetRequestPrefixBlockNumber and GetRequestPrefixBlockNumberBeforeRemoteCacheLoading
  // may only be called when the request is in kWaiting or kRemoteLoading state.
  // Calling them in kRunning/kFinished would corrupt the cached_blocks list and
  // the SWA window state that is already in use by the running inference.
  KLLM_CHECK_WITH_INFO(
      request->req_state == RequestState::kWaiting || request->is_remote_loading,
      FormatStr("GetRequestPrefixBlockNumber(Internal): req %d is in state %d, expected kWaiting or kRemoteLoading.",
                req_id, static_cast<int>(request->req_state)));

  // SWA window sizing uses the physical block size because the SWA window is measured in tokens.
  const size_t physical_block_token_num = cache_manager_config_.block_token_num;
  const size_t block_token_num = physical_block_token_num;

  // Check whether existed blocks is still valid.
  if (!request->cached_blocks.empty()) {
    for (size_t i = 0; i < request->cached_blocks.size(); ++i) {
      PrefixCachedBlock* cb = request->cached_blocks[i];
      PrefixCachedBlock* cb_prev = (i == 0) ? root_cached_block_ : request->cached_blocks[i - 1];

      // Make sure the block is not changed. Not check token size, just believe it.
      if (cb->parent == cb_prev && cb->is_shareable && cb->is_device_location &&
          CheckSameTokens(cb, input_token_ids.data() + (i * block_token_num), block_token_num)) {
        continue;
      }

      // block changed, remove left blocks and research.
      request->cached_blocks.erase(request->cached_blocks.begin() + i, request->cached_blocks.end());
      break;
    }
  }

  // Research from last block, because new matched block maybe generated yet.
  // When SWA is enabled, we must also verify that SWA cache is valid for all
  // blocks inside the SWA window of the candidate endpoint.
  //
  // The SWA window is dynamic: for a candidate endpoint of (i+1) blocks, the
  // window covers [max(0, (i+1) - sliding_window_blocks), i].  A position is
  // only valid if every block in that window has a valid SWA cache entry.
  //
  // Example: 10 blocks total, sliding_window = 2 blocks, FA matches 0-7,
  //          SWA valid at 4, 5, 7.
  //   candidate last=8: window=[6,7], block 6 missing → invalid
  //   candidate last=7: window=[5,6], block 6 missing → invalid
  //   candidate last=6: window=[4,5], both present  → valid ✓
  //   → last_swa_valid_idx = 6

  // 查询上限：match_token_num = check_token_num - 1，再按 block 下取整。
  // 效果：至少留 1 个 token（最多少匹配 1 整块）参与 prefill 算 Q/logits，无需查询侧全命中回退。
  // 当 check_token_num 为 block_token_num 整数倍时，实际少匹配一个完整 block。
  const size_t match_token_num = (check_token_num > 0) ? (check_token_num - 1) : 0;
  const size_t max_match_blocks = match_token_num / block_token_num;
  // 硬上限：已有匹配块也不能超过 match_token_num。
  if (request->cached_blocks.size() > max_match_blocks) {
    request->cached_blocks.resize(max_match_blocks);
  }

  // sliding_window_blocks: number of blocks in the SWA window (0 = SWA disabled).
  size_t sliding_window_blocks = 0;
  if (swa_cache_manager_ != nullptr && cache_manager_config_.sliding_window_size > 0) {
    // Round up so that a partial block at the window boundary is included.
    sliding_window_blocks =
        (cache_manager_config_.sliding_window_size + physical_block_token_num - 1) / physical_block_token_num;
  }

  // Phase 1: pure FA-tree scan — find the furthest valid position.
  // No SWA side-effects here; we only determine last_swa_valid_idx.
  //
  // We use a consecutive-streak counter: swa_valid_in_window counts how many
  // SWA-valid blocks appear in an unbroken run ending at the current position i.
  // When a block without a valid SWA entry is encountered the streak resets to 0,
  // because the SWA window requires every block inside it to be valid.
  //
  // Endpoint (i+1) is fully valid iff the streak has reached at least W
  // (sliding_window_blocks), meaning the last W blocks all have SWA cache.
  //
  // last_swa_valid_idx: number of blocks that are fully valid (FA hit + all SWA
  // blocks in the window valid).
  size_t last_swa_valid_idx = 0;

  // swa_valid_in_window: length of the current consecutive run of SWA-valid
  // blocks ending at position (i).  Resets to 0 whenever a block without a
  // valid SWA entry is seen.
  size_t swa_valid_in_window = 0;

  // Pre-populate the streak counter for already-matched blocks (SWA enabled only).
  // Walk backwards from the last matched block and count the unbroken tail of
  // SWA-valid blocks; that tail length is the initial streak value.
  // Also determine whether the already-matched endpoint itself is valid so that
  // last_swa_valid_idx can be initialised correctly.
  if (sliding_window_blocks > 0 && !request->cached_blocks.empty()) {
    const size_t already = request->cached_blocks.size();
    // Count the consecutive SWA-valid tail of the already-matched blocks.
    for (size_t k = already; k > 0; --k) {
      if (swa_cache_manager_->IsSWABlockValid(request->cached_blocks[k - 1]->block_id)) {
        ++swa_valid_in_window;
      } else {
        break;  // Streak broken; stop counting.
      }
    }
    // The already-matched endpoint is valid iff the streak covers the full window.
    if (swa_valid_in_window >= sliding_window_blocks) {
      last_swa_valid_idx = already;
    }
  }

  PrefixCachedBlock* cur_block = request->cached_blocks.empty() ? root_cached_block_ : request->cached_blocks.back();
  for (size_t i = request->cached_blocks.size(); i < max_match_blocks; ++i) {
    cur_block = FindChildCacheBlock(cur_block, input_token_ids.data() + (i * block_token_num), block_token_num);
    if (cur_block == nullptr) {
      break;
    }

    // Accumulate matched blocks (no request-state changes yet).
    request->cached_blocks.push_back(cur_block);

    if (sliding_window_blocks == 0) {
      // SWA disabled: every FA hit is unconditionally valid; no truncation needed.
      continue;
    }

    // Update the consecutive-streak counter:
    //   - If the new block has a valid SWA entry, extend the streak.
    //   - Otherwise the streak is broken; reset to 0.
    if (IsKdaSnapshotPool()) {
      // KDA: a legal endpoint needs BOTH conditions. The flag only says "a prefill step ended here";
      // it is not cleared when the slot is released, so an evicted slot would re-bind empty and the
      // model would restore uninitialised state -- a silent false hit. IsSWABlockValid also has to
      // pass, keyed by the tree block id (same id the slot was bound with).
      if (cur_block->has_linear_attn_snapshot && swa_cache_manager_->IsSWABlockValid(cur_block->block_id)) {
        last_swa_valid_idx = i + 1;
      }
      continue;
    }
    if (swa_cache_manager_->IsSWABlockValid(cur_block->block_id)) {
      ++swa_valid_in_window;
    } else {
      swa_valid_in_window = 0;
    }

    // Endpoint (i+1) is valid iff the last W blocks all have SWA cache,
    // i.e., the streak length has reached at least sliding_window_blocks.
    if (swa_valid_in_window >= sliding_window_blocks) {
      last_swa_valid_idx = i + 1;
    }
    // If the streak is shorter than W, continue scanning for a further valid
    // position — do not stop early.
  }

  // last_fa_valid_idx: the full FA-matched count before any SWA truncation.
  const size_t last_fa_valid_idx = request->cached_blocks.size();
  // A branch can match FA pages without having a usable state snapshot yet.
  // Preserve that boundary before clipping the hit to its materialized state.
  request->prefill_snapshot_boundary = cache_manager_config_.linear_attn_prefill_snapshot_enabled && use_linear_attn_ &&
                                               swa_cache_manager_ != nullptr && last_fa_valid_idx > last_swa_valid_idx
                                           ? last_fa_valid_idx * block_token_num
                                           : 0;

  const bool encoder_replay = cache_manager_config_.enable_swa_encoder_replay && sliding_window_blocks > 0;

  if (need_swa_align) {
    // encoder replay 保全部 FA 命中，不截断、不进 remote loading。
    if (sliding_window_blocks > 0 && !encoder_replay) {
      request->cached_blocks.resize(last_swa_valid_idx);
    }
  } else {
    // need_swa_align=false: FA cache is NOT truncated to SWA alignment.
    // cached_blocks retains the full FA-matched set.
    // fa_prefix_block_num records the full FA-matched count for AllocateBlocksForRemoteCache.
    request->fa_prefix_block_num = last_fa_valid_idx;
    request->is_remote_loading = true;
  }

  // A prefix lookup is a real FA cache hit. Refresh every block on the usable
  // matched path, including blocks retained from a previous lookup of this
  // waiting request. This does not reserve KV; allocation still does that.
  for (PrefixCachedBlock* cb : request->cached_blocks) {
    TouchCachedBlock(cb);
  }

  // Phase 2: Populate swa_window_fa_block_ids with the FA block ids in the SWA window
  // and increment hit_count for each window block that is a prefix-cache hit.
  //
  // IncrementHitCount is called here (at query time) so that the LFU eviction order
  // reflects every prefix-cache hit regardless of whether AllocateRequestBlocks is
  // subsequently called.  FA block registration (active_requests) and SWA holder
  // registration (AcquireSWABlock) are still deferred to AllocateRequestBlocks /
  // AllocateBlocksForRemoteCache (§4.0.3) because they require the availability
  // pre-check to have passed first.
  //
  // By pre-computing swa_window_fa_block_ids here, the Alloc functions can simply iterate
  // the list and call AcquireSWABlock without any re-scan.
  //
  // On re-entry (§4.0.1), cached_blocks may have been extended by a new FA-tree match.
  // We always recompute the window from scratch to reflect the latest state.
  if (swa_cache_manager_ != nullptr && sliding_window_blocks > 0) {
    // The effective SWA window endpoint is last_swa_valid_idx (already computed above).
    // For need_swa_align=true, cached_blocks was truncated to last_swa_valid_idx, so
    // cached_blocks.size() == last_swa_valid_idx.
    // For need_swa_align=false, cached_blocks.size() == last_fa_valid_idx >= last_swa_valid_idx.
    //
    // Release any real holder registrations before dropping this request's own reference to
    // them. The state guard above only guarantees req_state is kWaiting/kRemoteLoading *now* --
    // it does not guarantee this is this request's *first* time through this function. A request
    // that previously reached kRunning (AllocateRequestBlocksInternal called AcquireSWABlock for
    // every entry then in this list) and was later reset back to kWaiting for recompute (see
    // ContinuousBatchingStrategy::ResetRequest / SyncRecomputeRequest) is exactly such a
    // re-entry: ResetRequest's normal path already calls DestroyFinishedRequest, which releases
    // these holders, but the deferred-destroy branch (pending async global-cache put) is designed
    // to park the request out of waiting_queue until the real destroy runs -- a future bug in that
    // gate (or a yet-undiscovered path that resets req_state without a full DestroyFinishedRequest)
    // would otherwise let this blind clear() orphan live holders: the SWA cache manager would keep
    // considering req_id an active holder of these fa_block_ids forever (active_req_ids never
    // emptied), permanently denying them to every other request and eventually draining the pool
    // into the scheduler livelock this comment is here to prevent. SetReclaimable is a no-op for
    // any entry that was never a real holder (e.g. a prior call's Phase-2 prediction that never
    // reached AllocateRequestBlocks), so this is safe to run unconditionally on every re-entry.
    for (size_t fa_id : request->swa_window_fa_block_ids) {
      swa_cache_manager_->SetReclaimable(req_id, fa_id);
    }
    request->swa_window_fa_block_ids.clear();
    request->swa_window_block_idxs.clear();
    // 窗口重算：绑定标志必须跟随窗口内容复位，否则后续 Allocate 会误判"已绑定"而跳过重绑，
    // replay 窗口的行会退回 -1（本功能要修的空洞）；反之窗口已空而标志仍为真也会漏算 holder。
    request->replay_tail_swa_bound = false;
    request->encoder_replay_fa_preallocated = false;
    if (last_swa_valid_idx > 0 && !encoder_replay) {
      // 查询已硬上限 match_token_num=check-1，无需为全命中回退额外扩展窗口。
      const size_t win_start =
          (last_swa_valid_idx >= sliding_window_blocks) ? last_swa_valid_idx - sliding_window_blocks : 0;
      for (size_t i = win_start; i < last_swa_valid_idx; ++i) {
        const size_t fa_id = request->cached_blocks[i]->block_id;
        request->swa_window_fa_block_ids.push_back(fa_id);
        request->swa_window_block_idxs.push_back(i);
        // Increment hit_count here (at query time) so that the LFU eviction order
        // reflects every prefix-cache hit, regardless of whether AllocateRequestBlocks
        // is subsequently called.  AllocateRequestBlocksInternal will call AcquireSWABlock
        // (not ReuseSWABlock) to register the holder without double-counting.
        swa_cache_manager_->IncrementHitCount(fa_id);
      }
    }
  }

  // When SWA is disabled, last_swa_valid_idx is never updated; use the actual
  // number of matched blocks from the FA tree instead.
  swa_shared_block_num = (sliding_window_blocks == 0) ? last_fa_valid_idx : last_swa_valid_idx;
  fa_shared_block_num = (need_swa_align || sliding_window_blocks == 0) ? swa_shared_block_num : last_fa_valid_idx;
  if (encoder_replay && need_swa_align) {
    fa_shared_block_num = last_fa_valid_idx;
  }

  const size_t total_blocks_needed = (check_token_num + block_token_num - 1) / block_token_num;
  fa_unique_block_num = total_blocks_needed - std::min(total_blocks_needed, fa_shared_block_num);
  swa_unique_block_num = total_blocks_needed - std::min(total_blocks_needed, swa_shared_block_num);
  fa_shared_token_num = fa_shared_block_num * block_token_num;
  swa_shared_token_num = swa_shared_block_num * block_token_num;
  request->shared_block_num = swa_shared_block_num;
  if (encoder_replay && need_swa_align) {
    fa_shared_token_num = AlignDownSwaEncoderReplaySkip(last_fa_valid_idx * block_token_num,
                                                        cache_manager_config_.sliding_window_size, block_token_num);
    request->shared_block_num = last_fa_valid_idx;
  }
  // Freeze the external hit. UpdateRequestTokens later stores the publish
  // cursor in shared_block_num, and that cursor must not become the COW index.
  request->nextn_hit_block_num = request->shared_block_num;

  // last_swa>0 才是 SWA 树命中；encoder replay skip 来自 last_fa，两者必须拆开看。
  if (encoder_replay) {
    size_t swa_valid_block_num = 0;
    if (swa_cache_manager_ != nullptr) {
      for (const PrefixCachedBlock* block : request->cached_blocks) {
        if (swa_cache_manager_->IsSWABlockValid(block->block_id)) {
          ++swa_valid_block_num;
        }
      }
    }
    KLLM_LOG_DEBUG << "encoder replay prefix query req_id=" << req_id
                   << " encoder_replay=1 last_fa=" << last_fa_valid_idx << " last_swa=" << last_swa_valid_idx
                   << " swa_valid_blocks=" << swa_valid_block_num << " skip_tokens=" << fa_shared_token_num
                   << " shared_blocks=" << request->shared_block_num;
  }

  return Status();
}

Status PrefixCacheManager::GetRequestPrefixBlockNumber(int64_t req_id, const std::vector<int>& input_token_ids,
                                                       size_t check_token_num, size_t& shared_block_num,
                                                       size_t& unique_block_num, size_t& shared_token_num) {
  // 现网：shared_token_num == shared_block_num * block_token_num。
  // encoder replay：shared_block_num 为 FA 块数，shared_token_num 为 skip（少一个末窗 block）。
  size_t swa_shared_block_num = 0;
  size_t swa_unique_block_num = 0;
  size_t swa_shared_token_num = 0;
  return GetRequestPrefixBlockNumberInternal(req_id, input_token_ids, check_token_num,
                                             /*need_swa_align=*/true, shared_block_num, unique_block_num,
                                             shared_token_num, swa_shared_block_num, swa_unique_block_num,
                                             swa_shared_token_num);
}

Status PrefixCacheManager::GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(
    int64_t req_id, const std::vector<int>& input_token_ids, size_t check_token_num, size_t& fa_shared_block_num,
    size_t& fa_unique_block_num, size_t& fa_shared_token_num, size_t& swa_shared_block_num,
    size_t& swa_unique_block_num, size_t& swa_shared_token_num) {
  return GetRequestPrefixBlockNumberInternal(req_id, input_token_ids, check_token_num,
                                             /*need_swa_align=*/false, fa_shared_block_num, fa_unique_block_num,
                                             fa_shared_token_num, swa_shared_block_num, swa_unique_block_num,
                                             swa_shared_token_num);
}

void PrefixCacheManager::SetSwaBlockPersist(int64_t req_id, const std::vector<uint8_t>& persist) {
  // 找不到请求时忽略：调度可能在 Destroy 之后补一次空 persist。
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    return;
  }
  it->second->swa_block_persist = persist;
}

bool PrefixCacheManager::CheckSameTokens(const PrefixCachedBlock* block, const int* start, size_t len) {
  return std::memcmp(block->token_ids.data(), start, len * sizeof(int)) == 0;
}

PrefixCachedBlock* PrefixCacheManager::FindChildCacheBlock(PrefixCachedBlock* block, const int* start, size_t len) {
  std::vector<int> token_ids(start, start + len);

  auto it = block->children.find(token_ids);
  if (it == block->children.end()) {
    return nullptr;
  }

  return it->second;
}

PrefixCachedBlock* PrefixCacheManager::CreateEmptyCachedBlock() {
  PrefixCachedBlock* cached_block = new PrefixCachedBlock();
  cached_block->token_ids.resize(cache_manager_config_.block_token_num);

  cached_block->is_shareable = false;
  cached_block->is_device_location = true;

  return cached_block;
}

PrefixCachedBlock* PrefixCacheManager::CreateCachedBlock(size_t block_id) {
  PrefixCachedBlock* cached_block = CreateEmptyCachedBlock();
  cached_block->block_id = block_id;
  return cached_block;
}

void PrefixCacheManager::ResetCachedBlock(PrefixCachedBlock* cached_block) {
  // A tree block must leave evictable_cached_leaves_ before its sequence is reset.
  // FreeCachedBlocks removes the candidate first and calls ForgetCachedBlock after reset.

  if (cached_block->event_id != CacheEventRing::kNoEventId) {
    cache_events_->Remove(cache_event_rank_, cached_block->event_id);
    cached_block->event_id = CacheEventRing::kNoEventId;
  }
  cached_block->last_access_seq = 0;
  cached_block->is_shareable = false;
  cached_block->has_linear_attn_snapshot = false;
  cached_block->is_device_location = true;
  EraseFlexibleCacheMap(cached_block);
  cached_block->token_ids.clear();
  cached_block->token_ids.resize(cache_manager_config_.block_token_num);

  cached_block->active_requests.clear();

  cached_block->parent = nullptr;
  cached_block->children.clear();
}

/**
 * @brief Find the longest matching prefix block among children of the last block.
 */
void PrefixCacheManager::QueryIncompleteBlock(PrefixCachedBlock* last_block, const std::vector<int>& token_ids,
                                              int start_idx, PrefixCachedBlock*& prefix_append_block,
                                              size_t& prefix_append_len) {
  for (auto& try_block : last_block->children) {
    size_t i = 0;
    for (; i < cache_manager_config_.block_token_num; i++) {
      if (try_block.second->token_ids[i] != token_ids[start_idx + i]) {
        break;
      }
    }
    if (prefix_append_len < i) {
      prefix_append_len = i;
      prefix_append_block = try_block.second;
    }
  }
}

int PrefixCacheManager::GetPrefixLen(PrefixCachedBlock* block) {
  // Remove root node
  int len = -1 * cache_manager_config_.block_token_num;
  if (block == nullptr) {
    return 0;
  }
  while (block->parent) {
    len += cache_manager_config_.block_token_num;
    block = block->parent;
  }
  return len;
}

/**
 * @brief Updates the flexible cache for a given request by finding and copying matching data blocks.
 *
 * This function searches for the longest prefix match and extends it to form a longer matching sequence
 * within the provided token IDs. It then copies the matched data blocks into the flexible cache task list
 * for subsequent processing.
 *
 * @param req_id The request id
 * @param token_ids The input tokens of request
 * @param shared_token_num The prefix cache length of request
 * @param flexible_cached_copy_tasks Request member. The information of queried flexible cache tokens will be stored
 * here
 * @param req_flexible_cache_len Request member. The total num of queried flexible cache tokens will be stored here
 */
void PrefixCacheManager::UpdateFlexibleCache(int64_t req_id, const std::vector<int>& token_ids, int shared_token_num,
                                             std::vector<FlexibleCachedCopyTask>& flexible_cached_copy_tasks,
                                             size_t& req_flexible_cache_len) {
  // Check if the minimum flexible cache size is set and greater than 0
  size_t min_flexible_cache_num = cache_manager_config_.min_flexible_cache_num;
  if (min_flexible_cache_num == 0) {
    return;
  }

  size_t flexible_cache_len = 0;
  size_t flexible_cache_begin = 0;
  auto& block_token_num = cache_manager_config_.block_token_num;
  // 硬上限：prefix+flexible 合计最多覆盖 seq-1，至少留 1 个 token 参与 Q/logits。
  const size_t max_hit_end = token_ids.empty() ? 0 : (token_ids.size() - 1);
  if (static_cast<size_t>(shared_token_num) >= max_hit_end) {
    return;
  }
  // Check if there are enough tokens for flexible caching
  if (shared_token_num + min_flexible_cache_num + block_token_num * 2 > max_hit_end || shared_token_num == 0) {
    return;
  }
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    KLLM_THROW(FormatStr("Get usable block number for req %d error, req not exist.", req_id));
  }
  PrefixCachedRequest* cached_request = it->second.get();

  // Find the longest matching prefix tokens among children of the last block
  std::vector<PrefixCachedBlock*> cached_blocks;
  size_t prefix_append_len = 0;
  PrefixCachedBlock* prefix_append_block = nullptr;
  if (shared_token_num > 0) {
    PrefixCachedBlock* last_block = cached_request->cached_blocks[shared_token_num / block_token_num - 1];
    QueryIncompleteBlock(last_block, token_ids, shared_token_num, prefix_append_block, prefix_append_len);
    // prefix_append 也不能把命中推过 max_hit_end。
    if (shared_token_num + prefix_append_len > max_hit_end) {
      prefix_append_len = max_hit_end - shared_token_num;
    }
  }

  // Update shared_token_num with the length of the prefix append block
  auto new_shared_token_num = shared_token_num + prefix_append_len;

  // Iterate through the token_ids to find the best matching block for flexible caching
  for (uint32_t offset = new_shared_token_num; offset < new_shared_token_num + block_token_num; offset++) {
    if (min_flexible_cache_num + offset > max_hit_end) {
      break;
    }
    // 需要完整 block 才能查 flexible_cache_map，但命中终点仍受 max_hit_end 约束。
    if (offset + block_token_num > token_ids.size()) {
      break;
    }
    PrefixCachedBlock* cached_block = nullptr;
    std::vector<int> dst_token_ids(token_ids.begin() + offset, token_ids.begin() + offset + block_token_num);
    auto map_it = flexible_cache_map_.find(dst_token_ids);
    if (map_it != flexible_cache_map_.end()) {
      for (auto block : map_it->second) {
        size_t hit_num = block_token_num;
        uint32_t start_idx = block_token_num - (offset - new_shared_token_num);
        cached_block = block;
        std::vector<PrefixCachedBlock*> new_cached_blocks;
        if (offset != new_shared_token_num) {
          if (cached_block->parent == nullptr) {
            continue;
          }
          if (cached_block->parent->token_ids.empty()) {
            continue;
          }
          for (; start_idx < block_token_num; start_idx++) {
            if (cached_block->parent->token_ids[start_idx] != token_ids[offset - block_token_num + start_idx]) {
              break;
            }
          }
          if (start_idx != block_token_num) {
            continue;
          }
          new_cached_blocks.push_back(cached_block->parent);
        }
        new_cached_blocks.push_back(cached_block);
        bool partial_match = false;
        // 扩展时终点不超过 max_hit_end。
        for (; offset + hit_num + block_token_num <= max_hit_end; hit_num += block_token_num) {
          std::memcpy(dst_token_ids.data(), token_ids.data() + offset + hit_num, block_token_num * sizeof(int));
          auto it = cached_block->children.find(dst_token_ids);
          if (it != cached_block->children.end()) {
            cached_block = it->second;
            new_cached_blocks.push_back(cached_block);
          } else {
            partial_match = true;
            break;
          }
        }
        if (partial_match) {
          PrefixCachedBlock* flexible_append_block = nullptr;
          size_t flexible_append_len = 0;
          QueryIncompleteBlock(cached_block, dst_token_ids, 0, flexible_append_block, flexible_append_len);
          if (flexible_append_len > 0) {
            hit_num += flexible_append_len;
            new_cached_blocks.push_back(flexible_append_block);
          }
        }
        // 截断到 max_hit_end：offset + hit_num 不得超过 max_hit_end。
        if (offset + hit_num > max_hit_end) {
          hit_num = max_hit_end - offset;
        }

        if (hit_num >= min_flexible_cache_num && hit_num > flexible_cache_len) {
          cached_blocks = new_cached_blocks;
          flexible_cache_begin = (block_token_num - (offset - new_shared_token_num)) % block_token_num;
          flexible_cache_len = offset - new_shared_token_num + hit_num;
        }
      }
    }
  }

  // If no matching blocks are found, return early
  if (cached_blocks.empty()) {
    return;
  }

  // Calculate the number of flexible cached tokens to resize the tasks vector
  size_t new_flexible_cached_tokens = flexible_cache_len + prefix_append_len;
  // 硬上限：shared + flexible 合计不超过 max_hit_end。
  if (shared_token_num + new_flexible_cached_tokens > max_hit_end) {
    new_flexible_cached_tokens = max_hit_end - shared_token_num;
  }
  flexible_cached_copy_tasks.resize(new_flexible_cached_tokens);
  size_t idx = 0;
  int src_shared_token_num = GetPrefixLen(prefix_append_block);
  // Copy the prefix append block tokens to the flexible cache tasks
  const size_t capped_prefix_append_len = std::min(prefix_append_len, new_flexible_cached_tokens);
  for (; idx < capped_prefix_append_len; idx++) {
    flexible_cached_copy_tasks[idx].Update(
        shared_token_num + idx, src_shared_token_num + idx,
        cached_request->cached_blocks[shared_token_num / block_token_num]->memory_block_id,
        prefix_append_block->memory_block_id);
  }
  src_shared_token_num = GetPrefixLen(cached_blocks[0]);
  // Copy the remaining cached block tokens to the flexible cache tasks
  for (; idx < new_flexible_cached_tokens; idx++) {
    auto cached_token_idx = (idx - prefix_append_len + flexible_cache_begin);
    auto cached_blocks_idx = cached_token_idx / block_token_num;
    flexible_cached_copy_tasks[idx].Update(
        shared_token_num + idx, src_shared_token_num + cached_token_idx,
        cached_request->cached_blocks[(shared_token_num + idx) / block_token_num]->memory_block_id,
        cached_blocks[cached_blocks_idx]->memory_block_id);
  }
  req_flexible_cache_len = flexible_cached_copy_tasks.size();
}

void PrefixCacheManager::EraseFlexibleCacheMap(PrefixCachedBlock* cached_block) {
  auto map_it = flexible_cache_map_.find(cached_block->token_ids);
  if (map_it != flexible_cache_map_.end()) {
    auto block_set_it = map_it->second.find(cached_block);
    if (block_set_it != map_it->second.end()) {
      map_it->second.erase(block_set_it);
    }
    if (map_it->second.empty()) {
      flexible_cache_map_.erase(map_it);
    }
  }
}

void PrefixCacheManager::InsertFlexibleCacheMap(PrefixCachedBlock* cached_block) {
  flexible_cache_map_[cached_block->token_ids].insert(cached_block);
}

void PrefixCacheManager::FreeCachedBlockRecursively(PrefixCachedBlock* cached_block,
                                                    std::vector<PrefixCachedBlock*>& free_blocks, size_t& free_num) {
  if (cached_block->children.empty()) {
    // From reusable to free
    reusable_cached_blocks_.erase(cached_block);

    // Release the associated SWA block when the FA block is permanently freed.
    if (swa_cache_manager_ != nullptr) {
      swa_cache_manager_->FreeSWABlock(cached_block->block_id);
    }

    ResetCachedBlock(cached_block);
    free_cached_blocks_.push(cached_block);
    free_blocks.push_back(cached_block);
    free_num += 1;
    return;
  }

  // First process all children.
  for (const auto& pair : cached_block->children) {
    FreeCachedBlockRecursively(pair.second, free_blocks, free_num);
  }

  // Force reuse itself, from reusable to free
  reusable_cached_blocks_.erase(cached_block);

  // Release the associated SWA block when the FA block is permanently freed.
  if (swa_cache_manager_ != nullptr) {
    swa_cache_manager_->FreeSWABlock(cached_block->block_id);
  }

  ResetCachedBlock(cached_block);
  free_cached_blocks_.push(cached_block);
  free_blocks.push_back(cached_block);
  free_num += 1;
}

void PrefixCacheManager::ClearAllCachedBlocks(size_t& freed_fa_block_num, size_t& freed_swa_block_num,
                                              size_t& skipped_active_swa_block_num) {
  // FreeCachedBlocks 只从可回收叶子（active_requests 为空）里选，不会碰在途请求的 FA 块；
  // 随后再扫一遍兜底残留 SWA，但只回收 ref_count==0 的块，仍被在途请求持有的一律保留。
  FreeCachedBlocks(static_cast<size_t>(1e8), freed_fa_block_num);
  freed_swa_block_num = 0;
  skipped_active_swa_block_num = 0;
  if (swa_cache_manager_ != nullptr) {
    freed_swa_block_num = swa_cache_manager_->FreeAllReclaimableBlocks(skipped_active_swa_block_num);
  }
}

bool PrefixCacheManager::FreeCachedBlocks(size_t block_num, size_t& free_block_num,
                                          const std::vector<PrefixCachedBlock*>& reserved_blocks) {
  free_block_num = 0;
  if (block_num == 0) {
    return true;
  }
  std::vector<PrefixCachedBlock*> free_blocks;

  // Only build the reserved lookup when needed. The vector may be a full copy of
  // the requesting request's cached_blocks; repeated linear membership checks
  // made FreeCachedBlocks O(scanned x reserved) under Decode pressure.
  std::unordered_set<PrefixCachedBlock*> reserved_set;

  // Evict the least recently used reclaimable leaf. Removing an internal node
  // would discard its entire suffix subtree, often freeing far more than the
  // requested number of blocks and losing shared prefixes. Build the heap
  // only on eviction: a prefix hit updates each matched block's timestamp
  // in O(1) time instead of reordering a tree on every touch.
  using EvictableLeafKey = std::pair<uint64_t, PrefixCachedBlock*>;
  auto more_recent = [](const EvictableLeafKey& a, const EvictableLeafKey& b) { return a.first > b.first; };
  std::vector<EvictableLeafKey> eviction_heap;
  if (block_num == 1) {
    // Usually the oldest leaf is not reserved. Check it once before building
    // either a heap or a reserved lookup set.
    const auto it = std::min_element(
        evictable_cached_leaves_.begin(), evictable_cached_leaves_.end(),
        [](const PrefixCachedBlock* a, const PrefixCachedBlock* b) { return a->last_access_seq < b->last_access_seq; });
    PrefixCachedBlock* oldest = it == evictable_cached_leaves_.end() ? nullptr : *it;
    if (oldest != nullptr &&
        std::find(reserved_blocks.begin(), reserved_blocks.end(), oldest) != reserved_blocks.end()) {
      reserved_set.insert(reserved_blocks.begin(), reserved_blocks.end());
      oldest = nullptr;
      for (PrefixCachedBlock* cb : evictable_cached_leaves_) {
        if (reserved_set.count(cb) == 0 && (oldest == nullptr || cb->last_access_seq < oldest->last_access_seq)) {
          oldest = cb;
        }
      }
    }
    if (oldest != nullptr) {
      eviction_heap.emplace_back(oldest->last_access_seq, oldest);
    }
  } else {
    reserved_set.insert(reserved_blocks.begin(), reserved_blocks.end());
    eviction_heap.reserve(evictable_cached_leaves_.size());
    for (PrefixCachedBlock* cb : evictable_cached_leaves_) {
      if (reserved_set.count(cb) == 0) {
        eviction_heap.emplace_back(cb->last_access_seq, cb);
      }
    }
    std::make_heap(eviction_heap.begin(), eviction_heap.end(), more_recent);
  }

  while (free_block_num < block_num && !eviction_heap.empty()) {
    std::pop_heap(eviction_heap.begin(), eviction_heap.end(), more_recent);
    PrefixCachedBlock* cb = eviction_heap.back().second;
    eviction_heap.pop_back();
    if (evictable_cached_leaves_.erase(cb) == 0) {
      continue;
    }
    KLLM_CHECK_WITH_INFO(cb->is_shareable && cb->children.empty() && cb->active_requests.empty(),
                         "FA LRU selected a non-reclaimable leaf.");
    PrefixCachedBlock* parent = cb->parent;
    KLLM_CHECK_WITH_INFO(parent != nullptr, "FA LRU selected a block without a parent.");
    // A same-key child may already have replaced this entry. Only detach the
    // selected block if it is still the mapped child.
    auto child_it = parent->children.find(cb->token_ids);
    if (child_it != parent->children.end() && child_it->second == cb) {
      parent->children.erase(child_it);
    }
    FreeCachedBlockRecursively(cb, free_blocks, free_block_num);
    for (PrefixCachedBlock* freed : free_blocks) {
      ForgetCachedBlock(freed);
    }
    // Scratch buffer: cleared so each pass forgets only the blocks it freed.
    free_blocks.clear();
    // The parent only joins the candidate set after its last child is gone.
    RefreshEvictableLeaf(parent);
    // Only the multi-block path reaches this point: one reclaimed block already
    // satisfies block_num == 1, and that path is the one that fills reserved_set,
    // so the reserved check below is reliable.
    if (free_block_num < block_num && evictable_cached_leaves_.count(parent) != 0 && reserved_set.count(parent) == 0) {
      eviction_heap.emplace_back(parent->last_access_seq, parent);
      std::push_heap(eviction_heap.begin(), eviction_heap.end(), more_recent);
    }
  }

  return free_block_num >= block_num;
}

Status PrefixCacheManager::AllocateRequestBlocksInternal(
    PrefixCachedRequest* cached_request, int64_t req_id, std::vector<int>& req_block_ids, size_t fa_block_num,
    size_t minimum_swa_block_num, bool disable_swa_block_num_adjust, std::vector<int>& new_fa_block_ids,
    std::vector<int>& new_swa_fa_offsets, bool defer_encoder_replay_binding) {
  // SWA 只能绑在本轮新分配的 FA 上；调用方若算出 minimum_swa > fa_block_num，属参数错误。
  // 这里返回 Status 而不是 abort，避免线上误算直接打崩整个 serving。
  if (fa_block_num < minimum_swa_block_num) {
    return Status(RET_INVALID_ARGUMENT,
                  FormatStr("FA block num (%zu) should be no less than minimum SWA block num (%zu).", fa_block_num,
                            minimum_swa_block_num));
  }

  // ── SWA resource check BEFORE any allocation (pure query, no state change) ──
  // Query which new FA block positions should receive SWA blocks.
  //   swa_window_fa_block_ids is passed as reserved_fa_block_ids so that reclaimable
  //   SWA blocks in the current window are excluded from the available count. Without
  //   this, GetAvailableBlockCount() would count them as free capacity, but AcquireSWABlock
  //   (called below after this check) removes them from the reclaimable pool, leaving fewer
  //   blocks than expected for the new allocations.
  //   This is a pure query: if it returns -1 nothing has been allocated → clean OOM return.
  new_swa_fa_offsets.clear();
  if (swa_cache_manager_ != nullptr && minimum_swa_block_num > 0) {
    const size_t cur_fa_block_num = cached_request->cached_blocks.size();
    const size_t new_fa_block_num = cur_fa_block_num + fa_block_num;
    if (swa_cache_manager_->GetAllocatableSWACache(req_id, cur_fa_block_num, new_fa_block_num, minimum_swa_block_num,
                                                   disable_swa_block_num_adjust, new_swa_fa_offsets,
                                                   cached_request->swa_window_fa_block_ids) < 0) {
      return Status(RET_OUT_OF_DEVICE_MEMORY,
                    FormatStr("AllocateRequestBlocksInternal: GetAllocatableSWACache failed for req %d.", req_id));
    }
  }
  if (swa_cache_manager_ != nullptr && cache_manager_config_.linear_attn_prefill_snapshot_enabled) {
    const size_t first_new_block = cached_request->cached_blocks.size();
    for (size_t block : cached_request->prefill_snapshot_blocks) {
      if (block >= first_new_block && block < first_new_block + fa_block_num) {
        new_swa_fa_offsets.push_back(static_cast<int>(block));
      }
    }
    std::sort(new_swa_fa_offsets.begin(), new_swa_fa_offsets.end());
    new_swa_fa_offsets.erase(std::unique(new_swa_fa_offsets.begin(), new_swa_fa_offsets.end()),
                             new_swa_fa_offsets.end());
    if (new_swa_fa_offsets.size() >
        swa_cache_manager_->GetAvailableBlockCount(cached_request->swa_window_fa_block_ids)) {
      return Status(RET_OUT_OF_DEVICE_MEMORY, "Insufficient SWA capacity for intermediate prefill checkpoints");
    }
  }
  if (!defer_encoder_replay_binding && swa_cache_manager_ && swa_cache_manager_->IsRequestPrivateMode() &&
      cache_manager_config_.enable_swa_encoder_replay && !cached_request->replay_tail_swa_bound) {
    const size_t fa_tokens = cached_request->shared_block_num * cache_manager_config_.block_token_num;
    const size_t skip_block = AlignDownSwaEncoderReplaySkip(fa_tokens, cache_manager_config_.sliding_window_size,
                                                            cache_manager_config_.block_token_num) /
                              cache_manager_config_.block_token_num;
    const size_t end = std::min(cached_request->shared_block_num, cached_request->cached_blocks.size());
    size_t missing = new_swa_fa_offsets.size();
    const std::unordered_set<size_t> existing(cached_request->swa_window_block_idxs.begin(),
                                              cached_request->swa_window_block_idxs.end());
    for (size_t b = skip_block; b < end; ++b) {
      if (!existing.count(b) &&
          swa_cache_manager_->GetSWAMemoryBlockId(req_id, cached_request->cached_blocks[b]->block_id) < 0) {
        ++missing;
      }
    }
    if (missing > swa_cache_manager_->GetAvailableBlockCount()) {
      return Status(RET_OUT_OF_DEVICE_MEMORY, "Insufficient private SWA capacity for replay and new token blocks");
    }
  }
  // ── End SWA resource check ───────────────────────────────────────────────────

  // Ensure enough FA blocks are available; evict unreferenced cached blocks if needed.
  size_t needed_blocks = 0;
  if (fa_block_num > free_cached_blocks_.size()) {
    needed_blocks = fa_block_num - free_cached_blocks_.size();
  }

  const std::vector<PrefixCachedBlock*> empty_reserved_blocks;
  const std::vector<PrefixCachedBlock*>& reserved_blocks =
      (cached_request->req_state == RequestState::kWaiting || cached_request->req_state == RequestState::kRunning)
          ? cached_request->cached_blocks
          : empty_reserved_blocks;

  size_t free_block_num = 0;
  bool free_ok = true;
  if (needed_blocks > 0) {
    free_ok = FreeCachedBlocks(needed_blocks, free_block_num, reserved_blocks);
  }
  if (needed_blocks > 0 && !free_ok) {
    // 失败时打印完整 cache 状态，便于定位"明明 free_block_num 充足却分配失败"的根因。
    // 重点看 reusable 块为何无法被驱逐（reserved / active 引用分布）。
    size_t reusable_blocked_by_active = 0;
    size_t reusable_truly_free = 0;
    size_t reusable_in_reserved = 0;
    size_t evictable_reserved = 0;
    const std::unordered_set<PrefixCachedBlock*> reserved_set(reserved_blocks.begin(), reserved_blocks.end());
    for (PrefixCachedBlock* cb : reusable_cached_blocks_) {
      const bool in_reserved = reserved_set.count(cb) != 0;
      if (in_reserved) {
        ++reusable_in_reserved;
        evictable_reserved += evictable_cached_leaves_.count(cb);
      } else if (!cb->active_requests.empty()) {
        ++reusable_blocked_by_active;
      } else {
        ++reusable_truly_free;
      }
    }
    const size_t host_free = block_allocator_group_->GetHostBlockAllocator()->GetFreeBlockNumber();
    // 调度侧可恢复：decode OOM 压力下部分 req 分不到 block 是预期路径，最终由 preempt/recompute 消化。
    KLLM_LOG_WARNING << "AllocateRequestBlocks FAILED: req_id=" << req_id
                     << ", req_state=" << static_cast<int>(cached_request->req_state)
                     << ", req_block_num_already_held=" << req_block_ids.size()
                     << ", block_num_requested=" << fa_block_num << ", needed_from_reusable=" << needed_blocks
                     << ", actually_freed=" << free_block_num << " | free_cached=" << free_cached_blocks_.size()
                     << ", reusable_total=" << reusable_cached_blocks_.size()
                     << ", reusable_truly_free=" << reusable_truly_free
                     << ", reusable_blocked_by_active=" << reusable_blocked_by_active
                     << ", reusable_in_reserved=" << reusable_in_reserved
                     << ", evictable_leaves=" << evictable_cached_leaves_.size()
                     << ", evictable_reserved=" << evictable_reserved
                     << " | timed_total=" << timestamped_cached_blocks_.size()
                     << ", dummy_reserved=" << GetDummyReservedBlockNumber()
                     << ", reserved_blocks=" << reserved_blocks.size() << ", cached_reqs=" << cached_requests_.size()
                     << ", host_free=" << host_free;
    return Status(RET_OUT_OF_DEVICE_MEMORY, FormatStr("AllocateRequestBlocksInternal: not enough FA blocks "
                                                      "(needed=%zu, free=%zu).",
                                                      fa_block_num, free_cached_blocks_.size()));
  }

  // Both SWA and FA availability confirmed above.  Now register SWA blocks for the cached
  // FA blocks pre-computed in the query phase (§4.0.3: SWA registration must follow FA
  // availability confirmation).  IncrementHitCount was already called in Phase 2; here we
  // only call AcquireSWABlock to register req_id as an active holder.
  //
  // A prefix-cache-hit window position's FA tree node and its paired SWA sub-block do NOT share
  // a lifecycle: the FA node stays in the tree (and thus matchable) for as long as any request
  // references it, but the SWA sub-block is independently reclaimable (UpdateRequestTokens calls
  // SetReclaimable once a position slides out of a holder's own window) and can be evicted by
  // SWACacheManager's LFU policy for a *different* fa_block_id once it has zero active holders --
  // even though the FA tree node this virtual id is paired with is still perfectly valid. A later
  // request whose Phase-2 query re-matches that same FA position then predicts a window entry
  // whose SWA sub-block no longer exists. AcquireSWABlock alone is a silent no-op on a missing
  // entry (see its early-return guard), so without the fallback below, "Fill SWA output
  // parameters" (GetSWAMemoryBlockId < 0) would later drop that entry from this request's output
  // offsets -- desyncing swa_kv_cache_block_idx_offsets from the window length other code
  // (UpdateRequestTokens' trim, the compressor's tail-read bounds check) assumes, eventually
  // aborting there. Re-materialize it instead of losing it.
  // Tracks SWA references this call registered on req_id, so EVERY failure path below can undo
  // them. Mirrors the encoder-replay branch's acquired_ids/allocated_ids handling.
  //
  // Why this matters: AcquireSWABlock inserts req_id into that block's active_req_ids, which makes
  // it non-reclaimable and makes AllocateSWABlock refuse to replace it ("already has a
  // non-reclaimable SWA block"). A request that fails to launch stays in waiting_queue and retries
  // every schedule tick -- if its earlier acquisitions are not undone, it keeps holding those SWA
  // blocks forever, every other request targeting the same fa_block_id is refused, and sustained
  // prefix-cache pressure drains the pool until the scheduler livelocks (service stays up, nothing
  // ever gets scheduled).
  std::vector<size_t> swa_acquired_ids;
  std::vector<size_t> swa_allocated_ids;
  if (swa_cache_manager_ != nullptr && !defer_encoder_replay_binding) {
    Status bind_status;
    for (size_t fa_id : cached_request->swa_window_fa_block_ids) {
      if (swa_cache_manager_->GetSWAMemoryBlockId(fa_id) >= 0) {
        swa_cache_manager_->AcquireSWABlock(req_id, fa_id);
        swa_acquired_ids.push_back(fa_id);
      } else if (swa_cache_manager_->AllocateSWABlock(req_id, fa_id, fa_id) < 0) {
        bind_status = Status(RET_OUT_OF_DEVICE_MEMORY,
                             FormatStr("AllocateRequestBlocksInternal: failed to re-materialize an evicted SWA block "
                                       "(fa_block_id=%zu) for req %d's prefix-cache-hit window.",
                                       fa_id, req_id));
        break;
      } else {
        swa_allocated_ids.push_back(fa_id);
      }
    }
    if (!bind_status.OK()) {
      // No FA block has been popped yet at this point, so only this step's SWA bindings need undoing.
      for (size_t fa_block_id : swa_acquired_ids) {
        swa_cache_manager_->SetReclaimable(req_id, fa_block_id);
      }
      for (size_t fa_block_id : swa_allocated_ids) {
        swa_cache_manager_->SetReclaimable(req_id, fa_block_id);
        swa_cache_manager_->FreeSWABlock(fa_block_id);
      }
      return bind_status;
    }
  }

  // I donot want to check req block size here, because caller should guard this.
  const size_t req_block_num = req_block_ids.size();
  // NOTE: the kWaiting->kRunning transition used to live here, gated on req_block_num==0.
  // That is wrong: req_block_ids is the caller's (still-empty) output vector on every request's
  // very first allocation call, so req_block_num==0 is trivially true regardless of whether
  // fa_block_num>0 genuinely needs new blocks -- it does NOT mean "allocation already succeeded".
  // The per-position loop below (fa_block_num>0 case) can still fail and return an OOM Status
  // AFTER this point, leaving req_state stuck at kRunning with no new blocks actually bound.
  // A later retry of this same still-kWaiting-from-the-scheduler's-view request then calls
  // GetRequestPrefixBlockNumberInternal again and trips its "expected kWaiting or
  // kRemoteLoading" state guard (observed crash, DCP+prefix+DSpark high concurrency / OOM
  // pressure). Moved to just before the function's successful return (see below), where
  // reaching that point unconditionally means every allocation step actually succeeded.

  // The prefix cache may be invalid. Refer to cached_request for the authoritative data and clean up the invalid parts.
  req_block_ids.resize(std::min(req_block_ids.size(), cached_request->cached_blocks.size()));

  for (size_t i = req_block_num; i < cached_request->cached_blocks.size(); ++i) {
    PrefixCachedBlock* cb = cached_request->cached_blocks[i];

    // Fill prefix memory blocks.
    req_block_ids.push_back(cb->memory_block_id);

    // Not reusable if no request associated with it.
    if (cb->active_requests.empty()) {
      reusable_cached_blocks_.erase(cb);
    }

    // Associate request to prefill cached block.
    cb->active_requests[req_id] = std::make_pair(i, cached_request);
    RefreshEvictableLeaf(cb);
  }

  // Build a fast lookup set from the positions returned by GetAllocatableSWACache.
  const std::unordered_set<int> swa_positions(new_swa_fa_offsets.begin(), new_swa_fa_offsets.end());

  // ── encoder replay: bind the shared tail blocks the replayed window lands in ──────────────────
  // The replay window [skip, fa_cached) sits inside FA blocks matched from the prefix tree, so no
  // newly allocated block covers it and its rows would otherwise have no destination (raw_out_loc
  // stays -1) and no reader. Binding SWA to those blocks gives the replayed KV a home and puts the
  // window floor at the replay start. Nothing is marked content-fixed here, so this never turns into
  // a cross-request SWA hit. Decoder replay uses request-private bindings even when another
  // request already owns a physical SWA block for the same FA prefix; holders alone cannot
  // isolate concurrent writes. The ordinary encoder-only path retains its existing binding policy.
  //
  // Idempotency is decided by the window *content*, not by `replay_tail_swa_bound`: shared_block_num
  // also grows through paths that do not recompute the window (the decode-step fill after the request
  // left prefill), so entries bound earlier can still be in the list while the flag is false.
  // Re-binding them would append a duplicate index and break the strictly-ascending contract that
  // V41SwaPoolTokenPos (offsets[0] + i) and the window front-trim rely on.
  if (!defer_encoder_replay_binding && swa_cache_manager_ != nullptr &&
      cache_manager_config_.enable_swa_encoder_replay &&
      (!swa_cache_manager_->IsRequestPrivateMode() || !cached_request->replay_tail_swa_bound)) {
    const size_t replay_block_token_num = cache_manager_config_.block_token_num;
    const size_t fa_tokens = cached_request->shared_block_num * replay_block_token_num;
    const size_t skip_tokens =
        AlignDownSwaEncoderReplaySkip(fa_tokens, cache_manager_config_.sliding_window_size, replay_block_token_num);
    const size_t skip_block = skip_tokens / replay_block_token_num;
    const size_t replay_end_block = std::min(cached_request->shared_block_num, cached_request->cached_blocks.size());

    auto& window_ids = cached_request->swa_window_fa_block_ids;
    auto& window_idxs = cached_request->swa_window_block_idxs;
    const std::unordered_set<size_t> window_idx_set(window_idxs.begin(), window_idxs.end());

    if (skip_block < replay_end_block && window_idx_set.count(skip_block) == 0) {
      size_t missing_num = 0;
      for (size_t idx = skip_block; idx < replay_end_block; ++idx) {
        if (window_idx_set.count(idx) != 0) {
          continue;
        }
        if (swa_cache_manager_->GetSWAMemoryBlockId(req_id, cached_request->cached_blocks[idx]->block_id) < 0) {
          ++missing_num;
        }
      }
      if (missing_num > swa_cache_manager_->GetAvailableBlockCount(cached_request->swa_window_fa_block_ids)) {
        return Status(RET_OUT_OF_DEVICE_MEMORY,
                      FormatStr("AllocateRequestBlocksInternal: no SWA block for the encoder-replay window of req %d "
                                "(missing=%zu, fa_tokens=%zu, skip=%zu).",
                                req_id, missing_num, fa_tokens, skip_tokens));
      }

      std::vector<size_t> bound_ids;
      std::vector<size_t> bound_idxs;
      std::vector<size_t> allocated_ids;
      std::vector<size_t> acquired_ids;
      Status bind_status;
      for (size_t idx = skip_block; idx < replay_end_block && bind_status.OK(); ++idx) {
        if (window_idx_set.count(idx) != 0) {
          // 该下标早前步骤已绑定并登记过 holder，重复绑定会多加一次引用。
          continue;
        }
        const size_t fa_block_id = cached_request->cached_blocks[idx]->block_id;
#ifdef ENABLE_KUNLUN
        if (swa_cache_manager_->GetSWAMemoryBlockId(req_id, fa_block_id) >= 0) {
          // Private bindings already belong exclusively to this request; observing one does not
          // acquire new state and therefore must not add it to this step's rollback set.
          if (!swa_cache_manager_->IsRequestPrivateMode()) {
            swa_cache_manager_->AcquireSWABlock(req_id, fa_block_id);
            acquired_ids.push_back(fa_block_id);
          }
#else
        if (swa_cache_manager_->GetSWAMemoryBlockId(req_id, fa_block_id) >= 0) {
          swa_cache_manager_->AcquireSWABlock(req_id, fa_block_id);
          acquired_ids.push_back(fa_block_id);
#endif
        } else if (swa_cache_manager_->AllocateSWABlock(req_id, fa_block_id, idx) < 0) {
          bind_status = Status(RET_OUT_OF_DEVICE_MEMORY,
                               FormatStr("AllocateRequestBlocksInternal: failed to bind SWA for the encoder-replay "
                                         "window of req %d (fa_block_id=%zu).",
                                         req_id, fa_block_id));
        } else {
          allocated_ids.push_back(fa_block_id);
        }
        if (bind_status.OK()) {
          bound_ids.push_back(fa_block_id);
          bound_idxs.push_back(idx);
        }
      }
      if (!bind_status.OK()) {
        // Roll back only this step's bindings: no FA block has been popped yet at this point.
        for (size_t fa_block_id : acquired_ids) {
          swa_cache_manager_->SetReclaimable(req_id, fa_block_id);
        }
        for (size_t fa_block_id : allocated_ids) {
          if (swa_cache_manager_->IsRequestPrivateMode()) {
            // 本步新分配、尚未进入窗口列表：private mode 下只回滚当前请求的精确 binding，
            // 不能调用全局 FreeSWABlock，否则物理块仍留在 private map 中。
            swa_cache_manager_->FreeRequestBlock(req_id, fa_block_id);
          } else {
            // 非 private mode（例如只开 encoder replay）：与全文件其它清理路径一致，先置
            // reclaimable 再释放，否则会命中 FreeSWABlock 的 lifecycle 告警分支（该告警用于指示
            // 调用方生命周期 bug）。这里不能走 FreeRequestBlock，它要求 private mode。
            swa_cache_manager_->SetReclaimable(req_id, fa_block_id);
            swa_cache_manager_->FreeSWABlock(fa_block_id);
          }
        }
        return bind_status;
      }

      // 按下标归并插入（而非无脑前插）：列表里可能已含 replay 起点之后的条目（例如 prefill 阶段
      // 绑定并随窗口前向裁剪保留下来的尾块），归并后窗口下标保持严格升序。
      if (!bound_idxs.empty()) {
        std::vector<std::pair<size_t, size_t>> merged;
        merged.reserve(window_idxs.size() + bound_idxs.size());
        for (size_t i = 0; i < window_idxs.size(); ++i) {
          merged.emplace_back(window_idxs[i], window_ids[i]);
        }
        for (size_t i = 0; i < bound_idxs.size(); ++i) {
          merged.emplace_back(bound_idxs[i], bound_ids[i]);
        }
        std::stable_sort(merged.begin(), merged.end(),
                         [](const std::pair<size_t, size_t>& lhs, const std::pair<size_t, size_t>& rhs) {
                           return lhs.first < rhs.first;
                         });
        window_ids.clear();
        window_idxs.clear();
        for (const auto& entry : merged) {
          window_idxs.push_back(entry.first);
          window_ids.push_back(entry.second);
        }
      }
      cached_request->replay_tail_swa_bound = true;
      KLLM_LOG_DEBUG << "encoder replay swa window bound req=" << req_id << " fa_tokens=" << fa_tokens
                     << " skip=" << skip_tokens << " skip_block=" << skip_block << " bound_blocks=" << bound_ids.size()
                     << " window_size=" << cached_request->swa_window_fa_block_ids.size();
    } else if (window_idx_set.count(skip_block) != 0 ||
               (swa_cache_manager_->IsRequestPrivateMode() && skip_block == replay_end_block)) {
      // 起点已在窗口内：绑定早前已完成（标志可能因窗口重算丢失），这里只把标志补回一致。
      cached_request->replay_tail_swa_bound = true;
    }

    // 可执行不变量：模型侧按 offsets[0] + i 定位 SWA 行，窗口下标必须与数组等长且严格升序连续。
    const auto& check_ids = cached_request->swa_window_fa_block_ids;
    const auto& check_idxs = cached_request->swa_window_block_idxs;
    bool window_ok = check_ids.size() == check_idxs.size();
    for (size_t i = 0; window_ok && i < check_idxs.size(); ++i) {
      window_ok = (check_idxs[i] == check_idxs[0] + i);
    }
    KLLM_CHECK_WITH_INFO(
        window_ok, FormatStr("AllocateRequestBlocksInternal: req %d SWA window offsets must be strictly "
                             "ascending and contiguous (ids=%zu, idxs=%zu, first=%zu).",
                             req_id, check_ids.size(), check_idxs.size(), check_idxs.empty() ? 0 : check_idxs[0]));
  }

  new_fa_block_ids.clear();
  new_fa_block_ids.reserve(fa_block_num);

  // 从 free pool pop 的 fresh 块不应已存在于本请求的 cached_blocks 中，否则同一节点会挂到两个
  // parent 下形成 prefix tree 环。这里在成环之前 fail-fast；仅在确有 pop (fa_block_num>0) 时才建集合。
  std::unordered_set<PrefixCachedBlock*> alloc_guard;
  if (fa_block_num > 0) {
    alloc_guard.insert(cached_request->cached_blocks.begin(), cached_request->cached_blocks.end());
    if (alloc_guard.size() != cached_request->cached_blocks.size()) {
      KLLM_THROW(
          FormatStr("AllocateRequestBlocksInternal: req %d cached_blocks contains duplicate pointers before "
                    "alloc (distinct=%zu, total=%zu) — prefix tree corruption.",
                    req_id, alloc_guard.size(), cached_request->cached_blocks.size()));
    }
  }

  // Tracks every fa_block_id in *this* loop that completed its SWA block binding (i.e. every
  // position this loop has already committed, not just the one currently failing). The failure
  // rollback below must release these too: when position i fails, the rollback pops FA blocks
  // j=0..i (including the fully-bound j<i ones) back into free_cached_blocks_ for reuse by a
  // *different* future allocation, but that reset only touches the FA side -- it does not know
  // anything about SWA. Without this list, blocks 0..i-1's SWA blocks stay registered under
  // req_id in the SWA cache manager forever (their FA block_id now floats free in the FA pool
  // with no paired SWA entry pointing at it, and no release path ever visits them again, since
  // cached_request->swa_window_fa_block_ids/idxs were never updated to include them -- that
  // update only happens on this function's successful return, in the caller AllocateRequestBlocks).
  std::vector<std::pair<size_t, size_t>> fully_bound_in_loop;  // (global_idx, fa_block_id)

  // Allocate fa_block_num FA blocks; bind SWA blocks only at positions in swa_positions.
  for (size_t i = 0; i < fa_block_num; ++i) {
    PrefixCachedBlock* cached_block = free_cached_blocks_.front();
    free_cached_blocks_.pop();

    // popped fresh 块若已在 cached_blocks 中, 即命中双 free / 成环前兆 — 在成环前抛清晰错误。
    // insert().second == false 同时覆盖 "与已匹配块重复" 和 "本轮 pop 出重复块" 两种情况。
    if (!alloc_guard.insert(cached_block).second) {
      KLLM_THROW(
          FormatStr("AllocateRequestBlocksInternal: req %d popped free block already referenced in "
                    "cached_blocks (block_id=%zu, memory_block_id=%d, ptr=%p) — double-free/cycle precursor.",
                    req_id, cached_block->block_id, cached_block->memory_block_id, static_cast<void*>(cached_block)));
    }

    const size_t global_idx = cached_request->cached_blocks.size();
    new_fa_block_ids.push_back(cached_block->memory_block_id);
    cached_request->cached_blocks.push_back(cached_block);

    if (swa_cache_manager_ != nullptr && swa_positions.count(static_cast<int>(global_idx))) {
      const size_t fa_block_id = cached_block->block_id;
      if (swa_cache_manager_->AllocateSWABlock(cached_request->req_id, fa_block_id, global_idx) < 0) {
        // Unexpected: GetAllocatableSWACache already confirmed availability.
        // Roll back the SWA block allocated for this FA block, then all FA blocks so far.
        swa_cache_manager_->SetReclaimable(cached_request->req_id, fa_block_id);
        swa_cache_manager_->FreeSWABlock(fa_block_id);
        // Earlier iterations of *this* loop (j<i) may have already bound their own SWA blocks --
        // those must be released too before their FA block is reset and handed back to the shared
        // free pool below, or they orphan forever (see fully_bound_in_loop's declaration comment).
        for (const auto& bound : fully_bound_in_loop) {
          const size_t bound_fa_block_id = bound.second;
          swa_cache_manager_->SetReclaimable(cached_request->req_id, bound_fa_block_id);
          swa_cache_manager_->FreeSWABlock(bound_fa_block_id);
        }
        for (size_t j = 0; j <= i; ++j) {
          PrefixCachedBlock* cb = cached_request->cached_blocks.back();
          cached_request->cached_blocks.pop_back();
          swa_cache_manager_->SetReclaimable(req_id, cb->block_id);
          if (!swa_cache_manager_->IsRequestPrivateMode()) swa_cache_manager_->FreeSWABlock(cb->block_id);
          ResetCachedBlock(cb);
          free_cached_blocks_.push(cb);
        }
        // Also undo the window-position references acquired earlier in this same call, otherwise
        // this request keeps holding them across retries and eventually livelocks the pool.
        for (size_t fa_block_id_undo : swa_acquired_ids) {
          swa_cache_manager_->SetReclaimable(req_id, fa_block_id_undo);
        }
        for (size_t fa_block_id_undo : swa_allocated_ids) {
          swa_cache_manager_->SetReclaimable(req_id, fa_block_id_undo);
          swa_cache_manager_->FreeSWABlock(fa_block_id_undo);
        }
        new_fa_block_ids.clear();
        new_swa_fa_offsets.clear();
        return Status(RET_OUT_OF_DEVICE_MEMORY,
                      FormatStr("AllocateRequestBlocksInternal: unexpected AllocateSWABlock failure "
                                "at global_idx=%zu for req %d.",
                                global_idx, req_id));
      }
      fully_bound_in_loop.emplace_back(global_idx, fa_block_id);
    }
  }

  // Every allocation step above (SWA resource check, FA eviction, SWA re-materialization, and
  // the fa_block_num per-position loop) has now unconditionally succeeded -- any failure path
  // returned early instead of reaching here. Safe to mark the request running (see the comment
  // by req_block_num's declaration for why this must NOT be done earlier, and why
  // req_block_num==0 is not a useful signal for it).
  if (!cached_request->is_remote_loading) {
    cached_request->req_state = RequestState::kRunning;
  }
  return Status();
}

Status PrefixCacheManager::AllocateRequestBlocks(int64_t req_id, size_t block_num, std::vector<int>& req_block_ids,
                                                 std::vector<int>& swa_req_block_ids,
                                                 std::vector<size_t>& swa_block_idx_offsets,
                                                 int& mamba_kv_cache_block_id) {
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    return Status(RET_RUNTIME_FAILED, FormatStr("Allocate block for req %d error, req not exist.", req_id));
  }
  PrefixCachedRequest* cached_request = it->second.get();

  // Compute minimum_swa_block_num：
  // - gap = 当前 FA 右端相对已有 SWA 右端的缺口（含本轮新 FA）
  // - 但 AllocateRequestBlocksInternal 只能给「本轮新 FA」绑 SWA，因此必须再被 block_num 封顶。
  //   否则 DropUnbacked / 非连续 SWA 留下缺口后，decode 再 Allocate(0) 会算出 minimum_swa>=1 并
  //   触发非法参数（历史上是 KLLM_CHECK abort 打崩 serving）。
  const size_t sliding_window_blocks =
      (cache_manager_config_.sliding_window_size > 0 && cache_manager_config_.block_token_num > 0)
          ? (cache_manager_config_.sliding_window_size + cache_manager_config_.block_token_num - 1) /
                    cache_manager_config_.block_token_num +
                1
          : 0;
  // swa_window_block_idxs stores FA block indices; cur_swa_end is therefore derived directly from
  // its last entry before comparing against new_fa_total.
  const size_t cur_swa_end =
      cached_request->swa_window_block_idxs.empty() ? 0 : cached_request->swa_window_block_idxs.back() + 1;
  const size_t new_fa_total = cached_request->cached_blocks.size() + block_num;
  const size_t swa_gap = (new_fa_total > cur_swa_end) ? (new_fa_total - cur_swa_end) : 0;
  // The tail window must include the logical checkpoint before speculative FA reservations.
  const size_t snapshot_window =
      sliding_window_blocks + (use_linear_attn_ && cache_manager_config_.linear_attn_sparse_snapshot_enabled
                                   ? cached_request->swa_snapshot_lookahead_blocks
                                   : 0);
  const size_t minimum_swa_block_num = (swa_cache_manager_ != nullptr && sliding_window_blocks > 0)
                                           ? std::min({swa_gap, snapshot_window, block_num})
                                           : 0;

  // Allocate new FA blocks; SWA binding is determined by GetAllocatableSWACache inside.
  std::vector<int> new_fa_block_ids;
  std::vector<int> new_swa_fa_offsets;
  Status status = AllocateRequestBlocksInternal(cached_request, req_id, req_block_ids, block_num, minimum_swa_block_num,
                                                /*disable_swa_block_num_adjust*/ false, new_fa_block_ids,
                                                new_swa_fa_offsets, cached_request->encoder_replay_fa_preallocated);
  if (!status.OK()) {
    return Status(status.GetCode(),
                  FormatStr("Allocate %d blocks for req %d error: %s", block_num, req_id, status.GetMessage()));
  }

  // Append new FA block ids to the output list.
  for (int mem_id : new_fa_block_ids) {
    req_block_ids.push_back(mem_id);
  }

  // Append only the FA blocks that actually received SWA blocks to the window tracking arrays.
  // new_swa_fa_offsets contains the global FA block indices (ascending) chosen by
  // GetAllocatableSWACache inside AllocateRequestBlocksInternal.
  if (swa_cache_manager_ != nullptr) {
    for (int pos : new_swa_fa_offsets) {
      const size_t global_idx = static_cast<size_t>(pos);
      const size_t fa_block_id = cached_request->cached_blocks[global_idx]->block_id;
      cached_request->swa_window_fa_block_ids.push_back(fa_block_id);
      cached_request->swa_window_block_idxs.push_back(global_idx);
    }
  }

  // Fill SWA output parameters directly from the per-block index arrays.
  // swa_block_idx_offsets[i] is the FA block global index for swa_req_block_ids[i].
  if (swa_cache_manager_ != nullptr) {
    swa_req_block_ids.clear();
    swa_block_idx_offsets.clear();
    for (size_t i = 0; i < cached_request->swa_window_fa_block_ids.size(); ++i) {
      int mem_id = swa_cache_manager_->GetSWAMemoryBlockId(req_id, cached_request->swa_window_fa_block_ids[i]);
      if (mem_id >= 0) {
        swa_req_block_ids.push_back(mem_id);
        swa_block_idx_offsets.push_back(cached_request->swa_window_block_idxs[i]);
      } else {
        KLLM_LOG_ERROR << "Failed to get SWA memory block id for fa_block_id="
                       << cached_request->swa_window_fa_block_ids[i];
      }
    }
  }
  ApplyNextnBoundaryCow(cached_request, req_block_ids);
  KLLM_LOG_SCHEDULER << "AllocateRequestBlocks, req_id=" << req_id << ", block_num=" << block_num
                     << ", req_block_num=" << cached_request->cached_blocks.size()
                     << ", swa_block_idx_offsets.size=" << swa_block_idx_offsets.size() << ", "
                     << Vector2Str(swa_block_idx_offsets);
  mamba_kv_cache_block_id = -1;  // Prefix has no mamba support.
  return Status();
}

Status PrefixCacheManager::AllocateRequestBlocksWithoutSwa(int64_t req_id, size_t block_num,
                                                           std::vector<int>& req_block_ids,
                                                           int& mamba_kv_cache_block_id) {
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    return Status(RET_RUNTIME_FAILED, FormatStr("Allocate block for req %d error, req not exist.", req_id));
  }
  PrefixCachedRequest* cached_request = it->second.get();

  // minimum_swa_block_num = 0：不查 SWA 容量也不绑块。defer_encoder_replay_binding 保证
  // replay 尾块的绑定也一并推迟——此时最终命中长度未知，按本地命中算窗口会错位。
  std::vector<int> new_fa_block_ids;
  std::vector<int> new_swa_fa_offsets;
  Status status = AllocateRequestBlocksInternal(cached_request, req_id, req_block_ids, block_num,
                                                /*minimum_swa_block_num=*/0,
                                                /*disable_swa_block_num_adjust=*/false, new_fa_block_ids,
                                                new_swa_fa_offsets, /*defer_encoder_replay_binding=*/true);
  if (!status.OK()) {
    return Status(status.GetCode(),
                  FormatStr("Allocate %d FA-only blocks for req %d error: %s", block_num, req_id, status.GetMessage()));
  }

  for (int mem_id : new_fa_block_ids) {
    req_block_ids.push_back(mem_id);
  }

  // ApplyNextnBoundaryCow 会把边界块替换成请求私有副本，与 AllocateRequestBlocks 保持一致；
  // 否则后续 replay 的窗口写入会落在共享块上。
  ApplyNextnBoundaryCow(cached_request, req_block_ids);

  cached_request->encoder_replay_fa_preallocated = true;
  mamba_kv_cache_block_id = -1;  // Prefix has no mamba support（与 AllocateRequestBlocks 一致）。
  KLLM_LOG_SCHEDULER << "AllocateRequestBlocksWithoutSwa, req_id=" << req_id << ", block_num=" << block_num
                     << ", req_block_num=" << cached_request->cached_blocks.size()
                     << ", swa_bound_so_far=" << cached_request->swa_window_fa_block_ids.size();
  return Status();
}

Status PrefixCacheManager::BindSwaForEncoderReplay(int64_t req_id, size_t cached_token_num,
                                                   std::vector<int>& swa_req_block_ids,
                                                   std::vector<size_t>& swa_block_idx_offsets) {
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    return Status(RET_RUNTIME_FAILED, FormatStr("BindSwaForEncoderReplay: req %d not found.", req_id));
  }
  if (swa_cache_manager_ == nullptr) {
    // 没有 SWA 分配器（Direct / 单测旁路）：没有窗口概念，保持出参不变。
    return Status();
  }
  PrefixCachedRequest* cached_request = it->second.get();

  const size_t block_token_num = cache_manager_config_.block_token_num;
  const size_t skip_block =
      AlignDownSwaEncoderReplaySkip(cached_token_num, cache_manager_config_.sliding_window_size, block_token_num) /
      block_token_num;
  if (cached_token_num / block_token_num > cached_request->cached_blocks.size()) {
    return Status(RET_INVALID_ARGUMENT, "Encoder replay hit exceeds allocated FA blocks");
  }
  Status status = AppendEncoderReplaySwa(*cached_request, skip_block, cached_token_num / block_token_num,
                                         swa_req_block_ids, swa_block_idx_offsets);
  if (status.OK()) {
    cached_request->replay_tail_swa_bound = true;
  }
  return status;
}

// 只扩展已有 FA。右端与 GetRequestStepBlockNumber 的预留口径一致，避免与新 FA 之间留洞。
Status PrefixCacheManager::ExtendSwaForEncoderReplay(int64_t req_id, size_t start_token_num, size_t end_token_num,
                                                     size_t extra_kv_tokens, std::vector<int>& swa_req_block_ids,
                                                     std::vector<size_t>& swa_block_idx_offsets) {
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end() || !it->second->encoder_replay_fa_preallocated || swa_cache_manager_ == nullptr) {
    return Status();
  }
  auto& request = *it->second;
  const size_t block_token_num = cache_manager_config_.block_token_num;
  const size_t end_block =
      (end_token_num + block_token_num) / block_token_num + (extra_kv_tokens + block_token_num - 1) / block_token_num;
  return AppendEncoderReplaySwa(request, start_token_num / block_token_num,
                                std::min(end_block, request.cached_blocks.size()), swa_req_block_ids,
                                swa_block_idx_offsets);
}

// V41 用 offsets.front() + i 寻址；保留已绑定前缀，只向右扩展且不留下空洞。
Status PrefixCacheManager::AppendEncoderReplaySwa(PrefixCachedRequest& request, size_t begin_block, size_t end_block,
                                                  std::vector<int>& swa_req_block_ids,
                                                  std::vector<size_t>& swa_block_idx_offsets) {
  auto& ids = request.swa_window_fa_block_ids;
  auto& offsets = request.swa_window_block_idxs;
  const size_t first_new_block = offsets.empty() ? begin_block : offsets.back() + 1;
  std::vector<int> memory_ids;
  for (size_t fa_id : ids) {
    const int memory_id = swa_cache_manager_->GetSWAMemoryBlockId(request.req_id, fa_id);
    if (memory_id < 0) {
      return Status(RET_RUNTIME_FAILED, "Missing SWA memory block in encoder replay window");
    }
    memory_ids.push_back(memory_id);
  }
  for (size_t idx = first_new_block; idx < end_block; ++idx) {
    const size_t fa_id = request.cached_blocks[idx]->block_id;
    int memory_id = swa_cache_manager_->GetSWAMemoryBlockId(request.req_id, fa_id);
    if (memory_id >= 0) {
      swa_cache_manager_->AcquireSWABlock(request.req_id, fa_id);
    } else {
      memory_id = swa_cache_manager_->AllocateSWABlock(request.req_id, fa_id, idx);
    }
    if (memory_id < 0) {
      for (size_t bound = first_new_block; bound < idx; ++bound) {
        swa_cache_manager_->SetReclaimable(request.req_id, request.cached_blocks[bound]->block_id);
      }
      return Status(RET_OUT_OF_DEVICE_MEMORY,
                    FormatStr("Encoder replay SWA allocation failed for req %ld at block %zu", request.req_id, idx));
    }
    memory_ids.push_back(memory_id);
  }
  for (size_t idx = first_new_block; idx < end_block; ++idx) {
    ids.push_back(request.cached_blocks[idx]->block_id);
    offsets.push_back(idx);
  }
  swa_req_block_ids = std::move(memory_ids);
  swa_block_idx_offsets = offsets;
  return Status();
}

void PrefixCacheManager::ApplyNextnBoundaryCow(PrefixCachedRequest* cached_request, std::vector<int>& req_block_ids) {
  // nextn_hit_block_num is the radix match. shared_block_num also counts blocks
  // this request has since published; those pages already hold its KV.
  // DCP is gone upstream, so the old `dcp_size > 1` guard is dropped with it.
  if (mtp_step_num_ == 0 || cached_request->nextn_hit_block_num == 0) {
    return;
  }
  // Same block as NextnBoundaryIndex(prefix_cache_len, block_token_num) in the executor: nextn_hit_block_num is
  // already the matched block count, so the "-1" is the boundary block. The hit length is block aligned by
  // construction (LinearAttnShareableTokens rounds it down), which is what makes the two forms agree.
  const size_t idx = cached_request->nextn_hit_block_num - 1;
  if (idx >= req_block_ids.size() || idx >= cached_request->cached_blocks.size()) {
    KLLM_LOG_WARNING << "ApplyNextnBoundaryCow req " << cached_request->req_id << ": boundary index " << idx
                     << " is outside req_block_ids(" << req_block_ids.size() << ")/cached_blocks("
                     << cached_request->cached_blocks.size() << "); leaving the NextN ledger as is.";
    return;
  }
  const int src = cached_request->cached_blocks[idx]->memory_block_id;
  if (cached_request->nextn_boundary_block == nullptr) {
    if (free_cached_blocks_.empty()) {
      // Tolerant by design, same as upstream NoteNextnCacheWrite: a per-request NextN boundary hole must not
      // fail the allocation (or the step) for every other request on the rank. The request keeps its hit
      // without a private boundary block, the shifted NextN row is simply not reused, and the ledger check
      // downstream logs instead of aborting.
      KLLM_LOG_WARNING << "NextN boundary copy skipped for req " << cached_request->req_id
                       << ": no free block. The shifted NextN row will not be reused.";
      return;
    }
    PrefixCachedBlock* block = free_cached_blocks_.front();
    free_cached_blocks_.pop();
    ResetCachedBlock(block);
    cached_request->nextn_boundary_block = block;
    cached_request->nextn_boundary_src_block = src;
    KLLM_LOG_INFO << "NextN boundary block req=" << cached_request->req_id << " src=" << src
                  << " private=" << block->memory_block_id << " hit_blocks=" << cached_request->nextn_hit_block_num;
  }
  req_block_ids[idx] = cached_request->nextn_boundary_block->memory_block_id;
}

void PrefixCacheManager::ReleaseNextnBoundaryBlock(PrefixCachedRequest* cached_request) {
  PrefixCachedBlock* block = cached_request->nextn_boundary_block;
  if (block == nullptr) {
    return;
  }
  cached_request->nextn_boundary_block = nullptr;
  cached_request->nextn_boundary_src_block = -1;
  ResetCachedBlock(block);
  free_cached_blocks_.push(block);
}

int PrefixCacheManager::GetNextnBoundarySrcBlock(int64_t req_id) {
  const auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    return -1;
  }
  return it->second->nextn_boundary_src_block;
}

Status PrefixCacheManager::AllocateBlocksForRemoteCache(int64_t req_id, std::vector<int>& req_block_ids,
                                                        size_t fa_block_num, size_t swa_block_num,
                                                        std::vector<int>& remote_fa_block_ids,
                                                        std::vector<int>& remote_swa_block_ids) {
  if (swa_cache_manager_ && swa_cache_manager_->IsRequestPrivateMode()) {
    return Status(RET_INVALID_ARGUMENT, "Request-private replay SWA cannot load a shared remote SWA snapshot");
  }
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    return Status(RET_RUNTIME_FAILED, FormatStr("AllocateBlocksForRemoteCache: req %d not found.", req_id));
  }
  PrefixCachedRequest* cached_request = it->second.get();

  if (!cached_request->is_remote_loading) {
    return Status(RET_RUNTIME_FAILED,
                  FormatStr("AllocateBlocksForRemoteCache: req %d is not in remote_loading state.", req_id));
  }

  // Allocate fa_block_num FA blocks; SWA blocks are bound at positions chosen by
  // GetAllocatableSWACache (called inside AllocateRequestBlocksInternal).
  // AllocateRequestBlocksInternal also registers req_id into active_requests for all
  // cached_blocks entries not yet registered (the previously-matched cached FA blocks).
  std::vector<int> new_swa_fa_offsets;
  Status status =
      AllocateRequestBlocksInternal(cached_request, req_id, req_block_ids, fa_block_num, swa_block_num,
                                    /*disable_swa_block_num_adjust*/ true, remote_fa_block_ids, new_swa_fa_offsets);
  if (!status.OK()) {
    return Status(status.GetCode(), FormatStr("AllocateBlocksForRemoteCache req %d: %s", req_id, status.GetMessage()));
  }

  // AcquireSWABlock for the cached FA blocks (swa_window_fa_block_ids) was already called
  // inside AllocateRequestBlocksInternal after the availability checks (§4.0.3).
  // IncrementHitCount was called earlier in GetRequestPrefixBlockNumberInternal (Phase 2).

  // Record the FA block ids that actually received SWA blocks, using the positions returned
  // by GetAllocatableSWACache inside AllocateRequestBlocksInternal.
  cached_request->remote_cache_swa_fa_block_ids.clear();
  if (swa_cache_manager_ != nullptr) {
    for (int pos : new_swa_fa_offsets) {
      cached_request->remote_cache_swa_fa_block_ids.push_back(
          cached_request->cached_blocks[static_cast<size_t>(pos)]->block_id);
    }
  }

  // Fill remote_swa_block_ids with SWA memory block IDs for the caller.
  remote_swa_block_ids.clear();
  if (swa_cache_manager_ != nullptr) {
    for (size_t fa_id : cached_request->remote_cache_swa_fa_block_ids) {
      int mem_id = swa_cache_manager_->GetSWAMemoryBlockId(req_id, fa_id);
      if (mem_id >= 0) {
        remote_swa_block_ids.push_back(mem_id);
      }
    }
  }

  // G2: Mark that FA and SWA blocks have been allocated and registered to req_id.
  // This transitions the request from kRemoteLoading to kRemoteLoadingBlockAllocated.
  cached_request->is_remote_loading_block_allocated = true;

  return Status();
}

// Release FA blocks (and their bound SWA blocks) in cached_request->cached_blocks
// starting from trunc_start_offset up to the end of the list, then resize the list
// to trunc_start_offset.
//
// For each released FA block:
//   - If the block is not shareable: FreeSWABlock is called (if swa_cache_manager_ != nullptr),
//     then the block is reset and returned to free_cached_blocks_.
//   - If the block is shareable: the request is removed from active_requests;
//     reusable_cached_blocks_ when no references remain.
//
// Does NOT touch swa_window_fa_block_ids or remote_cache_swa_fa_block_ids; callers are
// responsible for managing those lists before calling this method.
void PrefixCacheManager::TruncateRequestBlocks(PrefixCachedRequest* cached_request, size_t trunc_start_offset) {
  KLLM_LOG_SCHEDULER << "TruncateRequestBlocks req=" << cached_request->req_id << " trunc_start=" << trunc_start_offset
                     << " cached_blocks.size=" << cached_request->cached_blocks.size();
  for (size_t i = trunc_start_offset; i < cached_request->cached_blocks.size(); ++i) {
    PrefixCachedBlock* cb = cached_request->cached_blocks[i];
    KLLM_LOG_SCHEDULER << "TruncateRequestBlocks req=" << cached_request->req_id << " block[" << i
                       << "] id=" << cb->block_id << " is_shareable=" << cb->is_shareable
                       << " active_reqs=" << cb->active_requests.size();
    if (swa_cache_manager_ && swa_cache_manager_->IsRequestPrivateMode()) {
      swa_cache_manager_->SetReclaimable(cached_request->req_id, cb->block_id);
    }
    if (!cb->is_shareable) {
      // Non-shareable block: free its SWA block and return the FA block to the free pool.
      if (swa_cache_manager_ != nullptr) {
        swa_cache_manager_->FreeSWABlock(cb->block_id);
      }
      ResetCachedBlock(cb);
      free_cached_blocks_.push(cb);
      continue;
    }

    // Shareable block: remove this request's reference.
    cb->active_requests.erase(cached_request->req_id);

    // Make reusable if no request left.
    if (cb->active_requests.empty()) {
      reusable_cached_blocks_.insert(cb);
    }
    RefreshEvictableLeaf(cb);
  }
  cached_request->cached_blocks.resize(trunc_start_offset);
}

Status PrefixCacheManager::ConfirmRemoteCacheLoadingResult(int64_t req_id, const std::vector<int>& kvcached_token_ids,
                                                           size_t shareable_kvcache_token_num,
                                                           const std::vector<size_t>& matched_remote_swa_block_indexs) {
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    return Status(RET_RUNTIME_FAILED, FormatStr("ConfirmRemoteCacheLoadingResult: req %d not found.", req_id));
  }
  PrefixCachedRequest* cached_request = it->second.get();

  if (!cached_request->is_remote_loading) {
    return Status(RET_RUNTIME_FAILED,
                  FormatStr("ConfirmRemoteCacheLoadingResult: req %d is not in remote_loading state.", req_id));
  }

  const size_t block_token_num = cache_manager_config_.block_token_num;
  const size_t shareable_block_num = shareable_kvcache_token_num / block_token_num;
  const size_t fa_prefix_block_num = cached_request->fa_prefix_block_num;

  // Pre-check: shareable_kvcache_token_num must not reduce the request's existing coverage.
  if (swa_cache_manager_ != nullptr) {
    // SWA enabled: must cover at least the rightmost token position in swa_window_fa_block_ids.
    const size_t swa_right_token_pos =
        (cached_request->swa_window_block_idxs.empty() ? 0 : (cached_request->swa_window_block_idxs.back() + 1)) *
        block_token_num;
    if (shareable_kvcache_token_num < swa_right_token_pos) {
      return Status(RET_RUNTIME_FAILED,
                    FormatStr("ConfirmRemoteCacheLoadingResult: req %d shareable_kvcache_token_num %zu < "
                              "swa_right_token_pos %zu.",
                              req_id, shareable_kvcache_token_num, swa_right_token_pos));
    }
  } else {
    // SWA disabled: must cover at least fa_prefix_block_num blocks.
    const size_t fa_max_token_pos = fa_prefix_block_num * block_token_num;
    if (shareable_kvcache_token_num < fa_max_token_pos) {
      return Status(RET_RUNTIME_FAILED,
                    FormatStr("ConfirmRemoteCacheLoadingResult: req %d shareable_kvcache_token_num %zu < "
                              "fa_max_token_pos %zu.",
                              req_id, shareable_kvcache_token_num, fa_max_token_pos));
    }
  }

  // Step 1 (no SWA): truncate cached_blocks to shareable_block_num, then call UpdateRequestTokens
  // only if new blocks were loaded beyond the original fa_prefix_block_num.
  if (swa_cache_manager_ == nullptr) {
    TruncateRequestBlocks(cached_request, shareable_block_num);

    cached_request->shared_block_num = fa_prefix_block_num;
    cached_request->nextn_hit_block_num = fa_prefix_block_num;
    cached_request->is_remote_loading = false;
    cached_request->fa_prefix_block_num = 0;
    // G4a: Transition to kRunning only if blocks were allocated (kRemoteLoadingBlockAllocated).
    // If no blocks were allocated (kRemoteLoading), stay in kWaiting so the scheduler
    // knows to re-allocate before dispatching.
    cached_request->req_state =
        cached_request->is_remote_loading_block_allocated ? RequestState::kRunning : RequestState::kWaiting;
    cached_request->is_remote_loading_block_allocated = false;

    if (cached_request->cached_blocks.size() > fa_prefix_block_num) {
      std::vector<int> req_block_ids;
      bool block_merged = false;
      std::vector<int> swa_req_block_ids;
      std::vector<size_t> swa_block_idx_offsets;
      return UpdateRequestTokens(req_id, kvcached_token_ids, shareable_kvcache_token_num, req_block_ids, block_merged,
                                 swa_req_block_ids, swa_block_idx_offsets);
    }
    return Status();
  }

  // Step 2 (SWA enabled): SWA window block count is assumed to be 1.
  // matched_remote_swa_block_indexs.size() <= 1.
  //
  // Step 2.1: Adjust FA cache and SWA cache.
  //
  // Case 1 (size == 0): no remote SWA match.
  //   Free all remote SWA blocks, then truncate cached_blocks to swa_aligned_block_num
  //   (= swa_window_block_idxs.back() + 1) so that FA cache
  //   and SWA cache are aligned at the SWA window's right boundary.
  //
  // Case 2 (size == 1): remote SWA matched.
  //   k = matched_remote_swa_block_indexs[0].
  //   old_fa_block_id = remote_cache_swa_fa_block_ids[k] is the FA block that currently
  //   holds the remote-loaded SWA content.
  //   dst_fa_block_id = cached_blocks[shareable_block_num - 1]->block_id is the target FA block.
  //   Release the old SWA window (SetReclaimable) so that dst_fa_block_id has no bound SWA block,
  //   satisfying Transfer's precondition.
  //   If old_fa_block_id != dst_fa_block_id, Transfer the SWA block to dst_fa_block_id.
  //   Otherwise call SetSWABlockContentFixed directly.
  //   Free all unmatched remote SWA blocks.
  //   Rebuild the SWA window as [shareable_block_num - 1, shareable_block_num).
  //   Truncate cached_blocks to shareable_block_num.

  if (matched_remote_swa_block_indexs.empty()) {
    // Case 1: no remote SWA match.
    // G7: Free all remote SWA blocks (keyed by remote FA block ids) before clearing the list.
    // When is_remote_loading_block_allocated=true, these SWA blocks were allocated by
    // AllocateBlocksForRemoteCache and must be freed here to avoid a SWA block leak.
    if (swa_cache_manager_ != nullptr) {
      for (size_t fa_block_id : cached_request->remote_cache_swa_fa_block_ids) {
        swa_cache_manager_->FreeSWABlock(fa_block_id);
      }
    }
    cached_request->remote_cache_swa_fa_block_ids.clear();

    // Truncate FA cache to align with the SWA cache right boundary.
    // fa_prefix_block_num >= swa cache length, so we must truncate cached_blocks down to
    // swa_window_block_idxs.back() + 1 (the block count that covers exactly the SWA window's
    // rightmost FA block).
    // FreeSWABlock calls inside TruncateRequestBlocks are no-ops for already-freed SWA blocks.
    const size_t swa_aligned_block_num =
        cached_request->swa_window_block_idxs.empty() ? 0 : (cached_request->swa_window_block_idxs.back() + 1);
    KLLM_CHECK_WITH_INFO(swa_aligned_block_num == shareable_block_num,
                         FormatStr("swa_aligned_block_num %zu should be equal to shareable_block_num %zu.",
                                   swa_aligned_block_num, shareable_block_num));
    TruncateRequestBlocks(cached_request, swa_aligned_block_num);
  } else {
    // Case 2: remote SWA matched (exactly one match since window size == 1).
    const size_t k = matched_remote_swa_block_indexs[0];
    const size_t old_fa_block_id = cached_request->remote_cache_swa_fa_block_ids[k];
    const size_t dst_fa_block_id = cached_request->cached_blocks[shareable_block_num - 1]->block_id;

    // Release the old SWA window BEFORE Transfer so that dst_fa_block_id has no bound SWA block
    // (Transfer precondition: dst must have no associated SWA block).
    auto& ids = cached_request->swa_window_fa_block_ids;
    auto& idxs = cached_request->swa_window_block_idxs;
    for (size_t fa_id : ids) {
      swa_cache_manager_->SetReclaimable(req_id, fa_id);
    }
    ids.clear();
    idxs.clear();

    // Free all unmatched remote SWA blocks.
    const size_t remote_swa_count = cached_request->remote_cache_swa_fa_block_ids.size();
    for (size_t i = 0; i < remote_swa_count; ++i) {
      if (i != k) {
        swa_cache_manager_->FreeSWABlock(cached_request->remote_cache_swa_fa_block_ids[i]);
      }
    }
    cached_request->remote_cache_swa_fa_block_ids.clear();

    // Migrate the remote SWA block to the correct FA block.
    if (old_fa_block_id != dst_fa_block_id) {
      // Transfer re-keys the SWA block from the remote FA block to the prefix-tree FA block.
      swa_cache_manager_->Transfer(old_fa_block_id, dst_fa_block_id, shareable_block_num - 1);
    } else {
      // 与本地 AppendFilled 共用 persist 门控；encoder replay persist=0 时不得 content-fixed。
      MaybePersistSwaBlock(swa_cache_manager_.get(), cached_request, shareable_block_num - 1, dst_fa_block_id,
                           cache_manager_config_.enable_swa_encoder_replay);
    }

    // Rebuild the SWA window pointing to the new rightmost FA block.
    ids.push_back(dst_fa_block_id);
    idxs.push_back(shareable_block_num - 1);

    // Truncate cached_blocks to shareable_block_num.
    TruncateRequestBlocks(cached_request, shareable_block_num);
  }

  // Step 2.2: FA cache and SWA cache are now aligned.
  // All FA blocks and SWA blocks in cached_blocks are valid and usable.
  // Call UpdateRequestTokens only if new blocks were loaded beyond fa_prefix_block_num.
  // In Case 1 (no match), cached_blocks was truncated to swa_aligned_block_num <= fa_prefix_block_num,
  // so cached_blocks.size() == cached_request->cached_blocks.size() is the correct shared count.
  cached_request->shared_block_num =
      matched_remote_swa_block_indexs.empty() ? cached_request->cached_blocks.size() : shareable_block_num;
  // nextn_hit_block_num 是外部命中的冻结值（见 GetRequestPrefixBlockNumberInternal），
  // 这里的 shared_block_num 只是发布游标，不能用它覆盖 COW 索引。
  cached_request->is_remote_loading = false;
  cached_request->fa_prefix_block_num = 0;
  // G4b: Same sub-state branching as G4a for the SWA-enabled path.
  cached_request->req_state =
      cached_request->is_remote_loading_block_allocated ? RequestState::kRunning : RequestState::kWaiting;
  cached_request->is_remote_loading_block_allocated = false;

  if (cached_request->cached_blocks.size() > fa_prefix_block_num) {
    std::vector<int> req_block_ids;
    bool block_merged = false;
    std::vector<int> swa_req_block_ids;
    std::vector<size_t> swa_block_idx_offsets;
    return UpdateRequestTokens(req_id, kvcached_token_ids, shareable_kvcache_token_num, req_block_ids, block_merged,
                               swa_req_block_ids, swa_block_idx_offsets);
  }
  return Status();
}

void PrefixCacheManager::DestroyFinishedRequest(int64_t req_id) {
  const auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    KLLM_LOG_ERROR << "DestroyFinishedRequest req " << req_id << " not exists.";
    return;
  }

  // put 仍在飞时寄存的 SWA 必须先释放，避免 Destroy 后泄漏；重复 End 是空操作。
  EndSwaPutHold(req_id);

  PrefixCachedRequest& cached_request = *it->second.get();
  ReleaseNextnBoundaryBlock(&cached_request);
  RecycleDeferredBlocks(&cached_request);

  // G5: Sub-state branching for remote-loading cleanup.
  if (cached_request.is_remote_loading) {
    if (cached_request.is_remote_loading_block_allocated) {
      // kRemoteLoadingBlockAllocated: FA blocks were registered to req_id via
      // AllocateRequestBlocksInternal (active_requests).
      // Set req_state=kRunning so TruncateRequestBlocks releases SWA blocks correctly.
      // TruncateRequestBlocks will call FreeSWABlock for each non-shareable FA block it
      // releases, so no explicit FreeSWABlock/SetReclaimable loops are needed here.
      // Just clear the list references to avoid stale FA block IDs after truncation.
      cached_request.remote_cache_swa_fa_block_ids.clear();
      cached_request.swa_window_fa_block_ids.clear();
      cached_request.replay_tail_swa_bound = false;
      cached_request.req_state = RequestState::kRunning;
      TruncateRequestBlocks(&cached_request, 0);
    } else {
      // kRemoteLoading: FA blocks were NOT registered to req_id (§4.0.3).
      // Drop data structures only; do NOT call TruncateRequestBlocks.
      if (swa_cache_manager_ != nullptr) {
        cached_request.remote_cache_swa_fa_block_ids.clear();
        for (size_t fa_block_id : cached_request.swa_window_fa_block_ids) {
          swa_cache_manager_->SetReclaimable(req_id, fa_block_id);
        }
        cached_request.swa_window_fa_block_ids.clear();
        cached_request.replay_tail_swa_bound = false;
      }
      cached_request.cached_blocks.clear();
    }
    cached_request.is_remote_loading = false;
    cached_request.is_remote_loading_block_allocated = false;
    cached_request.fa_prefix_block_num = 0;
  } else {
    // Normal (non-remote-loading) state.
    // Release SWA window blocks: mark all SWA blocks still held by this request as reclaimable.
    if (swa_cache_manager_ != nullptr) {
      for (size_t fa_block_id : cached_request.swa_window_fa_block_ids) {
        swa_cache_manager_->SetReclaimable(req_id, fa_block_id);
      }
      cached_request.swa_window_fa_block_ids.clear();
      cached_request.replay_tail_swa_bound = false;
    }

    // If not waiting, remove request from associated cache blocks and return non-shareable
    // blocks to the free pool.
    if (cached_request.req_state != RequestState::kWaiting) {
      TruncateRequestBlocks(&cached_request, 0);
    }
  }

  if (swa_cache_manager_ != nullptr) swa_cache_manager_->FreeRequestBlocks(req_id);
  const size_t released_block_count = cached_request.cached_blocks.size();
  cached_requests_.erase(it);
  KLLM_LOG_SCHEDULER << "DestroyFinishedRequest req " << req_id << " released, blocks=" << released_block_count
                     << ", free=" << free_cached_blocks_.size() << ", reusable=" << reusable_cached_blocks_.size()
                     << ", timed=" << timestamped_cached_blocks_.size() << ", cached_reqs=" << cached_requests_.size()
                     << ", usable=" << GetUsableBlockNumber() << ", device_used=" << GetDeviceUsedBlockNumber();
}

Status PrefixCacheManager::MergeFilledCachedBlocks(PrefixCachedRequest* cached_request, size_t block_index,
                                                   PrefixCachedBlock* dst_cached_block,
                                                   PrefixCachedBlock* src_cached_block,
                                                   std::vector<int>& req_block_ids) {
  // No children, no requests, just update request which reference src cached block.
  // The merged node gains a reference, so it is no longer reclaimable, and the
  // merge itself counts as a hit on it.
  reusable_cached_blocks_.erase(dst_cached_block);
  dst_cached_block->active_requests[cached_request->req_id] = std::make_pair(block_index, cached_request);
  RefreshEvictableLeaf(dst_cached_block);
  TouchCachedBlock(dst_cached_block);

  // Update request's block to new one.
  cached_request->cached_blocks[block_index] = dst_cached_block;

  // Update internal memory block ids of the request.
  req_block_ids[block_index] = dst_cached_block->memory_block_id;

  return Status();
}

Status PrefixCacheManager::AppendFilledCachedBlock(PrefixCachedRequest* cached_request, size_t block_index,
                                                   PrefixCachedBlock* cached_block, std::vector<int>& req_block_ids,
                                                   bool& block_merged, bool defer_merged_block_recycle,
                                                   size_t snapshot_ready_block) {
  PrefixCachedBlock* shadow_parent =
      (block_index == 0) ? root_cached_block_ : cached_request->cached_blocks[block_index - 1];

  // Try to find a brother block that have same data
  auto it = shadow_parent->children.find(cached_block->token_ids);
  const bool snapshot_ready = snapshot_ready_block == SIZE_MAX || block_index == snapshot_ready_block;
  // Sparse state snapshots do not prevent merging identical FA pages. Endpoint lookup
  // still requires a valid snapshot. A fresh checkpoint may transfer into an unbound
  // node, but must not be discarded in favor of an existing, unmaterialized binding.
  const bool sparse_snapshots = cache_manager_config_.linear_attn_sparse_snapshot_enabled;
  const bool sparse_fa_merge =
      sparse_snapshots && use_linear_attn_ && swa_cache_manager_ != nullptr && it != shadow_parent->children.end() &&
      cache_manager_config_.enable_non_contiguous_swa_mode &&
      (!snapshot_ready || swa_cache_manager_->GetSWAMemoryBlockId(cached_request->req_id, it->second->block_id) < 0);
  if (it != shadow_parent->children.end() &&
      (!use_linear_attn_ || swa_cache_manager_ == nullptr ||
       (IsKdaSnapshotPool() && (!sparse_snapshots || !cache_manager_config_.enable_non_contiguous_swa_mode)) ||
       sparse_fa_merge || swa_cache_manager_->IsSWABlockValid(it->second->block_id))) {
    PrefixCachedBlock* dst_cached_block = it->second;
    KLLM_LOG_SCHEDULER << "AppendFilledCachedBlock req=" << cached_request->req_id << " block_index=" << block_index
                       << " MERGE path: dst_block_id=" << dst_cached_block->block_id
                       << " dst_active_reqs=" << dst_cached_block->active_requests.size();
    // Found it, merge to existed block.
    MergeFilledCachedBlocks(cached_request, block_index, dst_cached_block, cached_block, req_block_ids);
    // The new FA block is being merged into an existing tree node; its SWA block
    // is no longer needed (the existing node's SWA block will be used instead).
    //
    // src 无 SWA 绑定时整段跳过：此时 dst 也保持无 SWA，语义即「该位置不是合法命中终点」。
    // 全局 cache 命中范围内的 SWA 会被 DropUnbackedSwaBlocks 释放，非连续 SWA 模式下中段
    // FA block 本来也不绑 SWA；这两种情况若继续往下走会让 Transfer 因前置条件 1 失败而 abort。
    //
    // SwaCacheManager calls below use the req_id-aware overloads: when request_private_mode_ is
    // off they delegate straight through to the plain (non-req_id) ones keyed by the same
    // fa_block_id, while also supporting per-request private SWA allocation when that mode is
    // enabled.
    if (swa_cache_manager_ != nullptr &&
        swa_cache_manager_->GetSWAMemoryBlockId(cached_request->req_id, cached_block->block_id) >= 0) {
      auto& ids = cached_request->swa_window_fa_block_ids;
      const auto& idxs = cached_request->swa_window_block_idxs;

      const size_t src_fa_block_id = cached_block->block_id;
      const size_t dst_fa_block_id = dst_cached_block->block_id;
      const size_t virtual_block_index = block_index;
      const int dst_mem_id = swa_cache_manager_->GetSWAMemoryBlockId(cached_request->req_id, dst_fa_block_id);

      // Replace the old FA block id with the merged block's FA block id in
      // swa_window_fa_block_ids so that the window remains consistent.
      // Locate the entry by searching swa_window_block_idxs for virtual_block_index.
      if (dst_mem_id < 0) {
        // Transfer a newly published checkpoint into an existing FA node without a snapshot.
        const bool transferred =
            swa_cache_manager_->Transfer(cached_request->req_id, src_fa_block_id, dst_fa_block_id, virtual_block_index);
        KLLM_CHECK_WITH_INFO(transferred, FormatStr("Transfer SWA block from fa_block_id %zu to %zu failed on merge.",
                                                    src_fa_block_id, dst_fa_block_id));
        if (!sparse_snapshots || snapshot_ready) {
          const bool persisted = MaybePersistSwaBlock(swa_cache_manager_.get(), cached_request, block_index,
                                                      dst_fa_block_id, cache_manager_config_.enable_swa_encoder_replay);
          if (IsKdaSnapshotPool() && persisted && snapshot_ready) {
            dst_cached_block->has_linear_attn_snapshot = true;
          }
        }
        for (size_t k = 0; k < idxs.size(); ++k) {
          if (idxs[k] == virtual_block_index) {
            ids[k] = dst_fa_block_id;
            break;
          }
        }
      } else {
        // dst 已有 SWA：live request 改用 dst。若已有 successor 使用 src metadata，
        // src SWA 与 FA 一起延迟回收；否则保持原来的即时释放。
        if (!defer_merged_block_recycle) {
          swa_cache_manager_->SetReclaimable(cached_request->req_id, src_fa_block_id);
          swa_cache_manager_->FreeSWABlock(src_fa_block_id);
        }
        for (size_t k = 0; k < idxs.size(); ++k) {
          if (idxs[k] == virtual_block_index) {
            ids[k] = dst_fa_block_id;
            // A destination that is a replay-window binding is never content-fixed: ReuseSWABlock would
            // push it onto the content-fixed LFU list while AcquireSWABlock only clears
            // reclaimable_non_content_fixed_, leaving a stale LFU entry that could later evict the block
            // while other requests still hold it. Decide by the destination's own state so ordinary
            // content-fixed destinations keep accumulating hit_count and LFU order.
            if (swa_cache_manager_->IsSWABlockValid(dst_fa_block_id)) {
              swa_cache_manager_->ReuseSWABlock(cached_request->req_id, dst_fa_block_id);
            } else {
              swa_cache_manager_->AcquireSWABlock(cached_request->req_id, dst_fa_block_id);
            }
            break;
          }
        }
      }
      // If virtual_block_index is not found in idxs, the block has already slid out of the window.
    }
    if (defer_merged_block_recycle) {
      cached_request->deferred_recycle_blocks.push_back(cached_block);
    } else {
      ResetCachedBlock(cached_block);
      free_cached_blocks_.push(cached_block);
    }
    block_merged = true;
    return Status();
  }

  // Not found, mark it shareable, trace request info.
  KLLM_LOG_SCHEDULER << "AppendFilledCachedBlock req=" << cached_request->req_id << " block_index=" << block_index
                     << " NON-MERGE path: block_id=" << cached_block->block_id;
  cached_block->is_shareable = true;
  cached_block->active_requests[cached_request->req_id] = std::make_pair(block_index, cached_request);

  // GDN 每批只有 snapshot_ready 的块有快照；encoder replay 再按 persist 掩码决定是否盖章。
  // has_linear_attn_snapshot 跟着这次发布一起置位：命中侧只认带快照的块，所以它必须
  // 和「state 真的落盘」严格同步，不能由块序号倒推（尾块对齐后的位置不落在 stride 上）。
  if (snapshot_ready) {
    // The flag is the hit side's only "a state was published here" marker, so it follows the persist result:
    // request-private mode and a zero encoder-replay mask skip the SetSWABlockContentFixed call.
    const bool persisted =
        MaybePersistSwaBlock(swa_cache_manager_.get(), cached_request, block_index, cached_block->block_id,
                             cache_manager_config_.enable_swa_encoder_replay);
    cached_block->has_linear_attn_snapshot = IsKdaSnapshotPool() && persisted;
  }

  // add to tree block.
  cached_block->parent = shadow_parent;
  cached_block->parent->children[cached_block->token_ids] = cached_block;
  // A block without an event ID cannot be the parent of a published event.
  if (cache_events_ && (shadow_parent->is_root || shadow_parent->event_id != CacheEventRing::kNoEventId)) {
    const auto event_id = cache_events_->Store(cache_event_rank_, shadow_parent->event_id, cached_block->token_ids);
    if (event_id != CacheEventRing::kNoEventId) {
      cached_block->event_id = event_id;
    }
  }
  // The parent has a child now, so it must leave the candidate set.
  RefreshEvictableLeaf(shadow_parent);
  InsertFlexibleCacheMap(cached_block);
  TouchCachedBlock(cached_block);

  // Not reusable now.
  reusable_cached_blocks_.erase(cached_block);

  return Status();
}

void PrefixCacheManager::RecycleDeferredBlocks(PrefixCachedRequest* cached_request) {
  for (PrefixCachedBlock* cached_block : cached_request->deferred_recycle_blocks) {
    if (swa_cache_manager_ != nullptr &&
        swa_cache_manager_->GetSWAMemoryBlockId(cached_request->req_id, cached_block->block_id) >= 0) {
      swa_cache_manager_->SetReclaimable(cached_request->req_id, cached_block->block_id);
      swa_cache_manager_->FreeSWABlock(cached_block->block_id);
    }
    ResetCachedBlock(cached_block);
    free_cached_blocks_.push(cached_block);
  }
  cached_request->deferred_recycle_blocks.clear();
}

Status PrefixCacheManager::UpdateRequestTokens(int64_t req_id, const std::vector<int>& kvcached_token_ids,
                                               size_t shareable_kvcache_token_num, std::vector<int>& req_block_ids,
                                               bool& block_merged, std::vector<int>& swa_req_block_ids,
                                               std::vector<size_t>& swa_block_idx_offsets,
                                               bool defer_merged_block_recycle) {
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    return Status(RET_RUNTIME_FAILED, FormatStr("Update request token error, req %d is not found.", req_id));
  }

  PrefixCachedRequest* cached_request = it->second.get();

  if (kvcached_token_ids.size() < shareable_kvcache_token_num) {
    return Status(RET_RUNTIME_FAILED,
                  FormatStr("Update request token error,  kvcached_token_ids.size=%d < shareable_kvcache_token_num=%d.",
                            kvcached_token_ids.size(), shareable_kvcache_token_num));
  }

  RecycleDeferredBlocks(cached_request);

  // Return if block is not full.
  const size_t physical_block_token_num = cache_manager_config_.block_token_num;
  const size_t effective_block_token_num = physical_block_token_num;
  const size_t filled_block_num = shareable_kvcache_token_num / effective_block_token_num;
  KLLM_LOG_SCHEDULER << "UpdateRequestTokens req=" << req_id << " shareable_token_num=" << shareable_kvcache_token_num
                     << " effective_block_token_num=" << effective_block_token_num
                     << " filled_block_num=" << filled_block_num
                     << " shared_block_num=" << cached_request->shared_block_num
                     << " cached_blocks.size=" << cached_request->cached_blocks.size();
  if (filled_block_num <= cached_request->shared_block_num) {
    // Even if no new blocks are filled, the SWA window may have advanced.
    // Fall through to the SWA window slide logic below.
  } else {
    if (cached_request->cached_blocks.size() < filled_block_num) {
      return Status(RET_RUNTIME_FAILED,
                    FormatStr("Update request token error,  req %d block size %d less than filled block num %d.",
                              req_id, cached_request->cached_blocks.size(), filled_block_num));
    }

    // Maybe there are more than one blocks should be process.
    // Normally only the final filled block has a GDN state. Inline prefill also materializes
    // the explicitly reserved checkpoints; publish them only after this successful forward.
    const bool linear_attn_snapshot = use_linear_attn_ && swa_cache_manager_ != nullptr;
    for (size_t i = cached_request->shared_block_num; i < filled_block_num; ++i) {
      // Fill token ids: stride by effective_block_token_num so each tree node gets the token IDs
      // for its corresponding global token range.
      memcpy(cached_request->cached_blocks[i]->token_ids.data(),
             kvcached_token_ids.data() + (i * effective_block_token_num), effective_block_token_num * sizeof(int));

      // Append new filled block to tree.
      const bool prefill_checkpoint = cache_manager_config_.linear_attn_prefill_snapshot_enabled &&
                                      std::binary_search(cached_request->prefill_snapshot_blocks.begin(),
                                                         cached_request->prefill_snapshot_blocks.end(), i);
      AppendFilledCachedBlock(cached_request, i, cached_request->cached_blocks[i], req_block_ids, block_merged,
                              defer_merged_block_recycle,
                              linear_attn_snapshot ? (prefill_checkpoint ? i : filled_block_num - 1) : SIZE_MAX);
    }
    cached_request->shared_block_num = filled_block_num;
    auto& checkpoints = cached_request->prefill_snapshot_blocks;
    checkpoints.erase(checkpoints.begin(), std::lower_bound(checkpoints.begin(), checkpoints.end(), filled_block_num));
  }

  // SWA window sliding: release SWA blocks that have slid out of the window.
  if (swa_cache_manager_ != nullptr && cache_manager_config_.sliding_window_size > 0) {
    const size_t sliding_window_size = cache_manager_config_.sliding_window_size;
    size_t swa_left_block = 0;
    if (shareable_kvcache_token_num > sliding_window_size) {
      const size_t swa_left_token = shareable_kvcache_token_num - sliding_window_size;
      // idxs (swa_window_block_idxs) holds SWA block indices; one index unit covers exactly
      // physical_block_token_num global tokens.
      swa_left_block = swa_left_token / physical_block_token_num;
    }

    // Release SWA blocks whose FA block index < swa_left_block.
    // swa_window_fa_block_ids is ordered by block index (oldest first);
    // swa_window_block_idxs[i] holds the FA global index for ids[i].
    auto& ids = cached_request->swa_window_fa_block_ids;
    auto& idxs = cached_request->swa_window_block_idxs;
    const bool put_hold = swa_put_hold_reqs_.count(req_id) > 0;
    // put hold 期间不能把滑出窗口的 SWA 从请求列表摘掉：executor 的 put 快照读的就是
    // swa_kv_cache_blocks / offsets。摘掉后 DSv4（W≈1）只剩尾部不满块，满块选点为空。
    // 也不 SetReclaimable，避免异步 D2H 读到被回收的显存。真正的滑窗回收放到 EndSwaPutHold。
    if (!put_hold) {
      size_t released = 0;
      while (released < ids.size() && released < idxs.size() && idxs[released] < swa_left_block) {
        swa_cache_manager_->SetReclaimable(req_id, ids[released]);
        ++released;
      }
      ids.erase(ids.begin(), ids.begin() + released);
      idxs.erase(idxs.begin(), idxs.begin() + released);
    }

    // Rebuild swa_req_block_ids and swa_block_idx_offsets from the per-block index arrays.
    swa_req_block_ids.clear();
    swa_block_idx_offsets.clear();
    for (size_t i = 0; i < ids.size() && i < idxs.size(); ++i) {
      int mem_id = swa_cache_manager_->GetSWAMemoryBlockId(req_id, ids[i]);
      if (mem_id >= 0) {
        swa_req_block_ids.push_back(mem_id);
        swa_block_idx_offsets.push_back(idxs[i]);
      }
    }
  }

  return Status();
}

Status PrefixCacheManager::DropUnbackedSwaBlocks(int64_t req_id, size_t keep_start_block_idx,
                                                 std::vector<int>& swa_req_block_ids,
                                                 std::vector<size_t>& swa_block_idx_offsets) {
  if (swa_cache_manager_ == nullptr) {
    return Status();
  }

  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    return Status(RET_RUNTIME_FAILED, FormatStr("DropUnbackedSwaBlocks: req %d is not found.", req_id));
  }
  PrefixCachedRequest* cached_request = it->second.get();

  // encoder replay: the entries of the replay window [skip, fa_cached) are bound by this request and are
  // never backed by remote SWA content, so the index-based trim below must not remove them — doing so
  // would reopen the window hole this feature exists to close. Only those entries are protected: other
  // entries keep the original trimming semantics, and requests that never bound a replay window
  // (replay_tail_swa_bound false, e.g. plain decode or PD-v2 requests on a replay-enabled deployment)
  // are trimmed exactly as before.
  bool has_replay_floor = false;
  size_t replay_floor_idx = 0;
  if (cache_manager_config_.enable_swa_encoder_replay && cached_request->replay_tail_swa_bound) {
    const size_t replay_block_token_num = cache_manager_config_.block_token_num;
    const size_t fa_tokens = cached_request->shared_block_num * replay_block_token_num;
    const size_t skip_tokens =
        AlignDownSwaEncoderReplaySkip(fa_tokens, cache_manager_config_.sliding_window_size, replay_block_token_num);
    replay_floor_idx = skip_tokens / replay_block_token_num;
    has_replay_floor = true;
  }

  auto& ids = cached_request->swa_window_fa_block_ids;
  auto& idxs = cached_request->swa_window_block_idxs;
  if (ids.size() != idxs.size()) {
    return Status(RET_RUNTIME_FAILED,
                  FormatStr("DropUnbackedSwaBlocks: req %d swa window size mismatch, ids=%zu, idxs=%zu.", req_id,
                            ids.size(), idxs.size()));
  }

  std::vector<size_t> kept_ids;
  std::vector<size_t> kept_idxs;
  size_t freed_num = 0;
  size_t released_num = 0;
  for (size_t i = 0; i < idxs.size(); ++i) {
    if (idxs[i] >= keep_start_block_idx || (has_replay_floor && idxs[i] >= replay_floor_idx)) {
      kept_ids.push_back(ids[i]);
      kept_idxs.push_back(idxs[i]);
      continue;
    }

    // 先摘掉本请求的持有关系，否则下面的 FreeSWABlock 会因 active_req_ids 非空而报 lifecycle warn。
    swa_cache_manager_->SetReclaimable(req_id, ids[i]);
    ++released_num;

    // 树上的共享 block 可能被其它请求引用，只能交还给 reclaimable 池；本请求新分配的
    // block（全局命中范围内那些从未写入 SWA 内容的）直接释放，把配额还给 SWA 池。
    const bool is_shareable =
        idxs[i] < cached_request->cached_blocks.size() && cached_request->cached_blocks[idxs[i]]->is_shareable;
    if (!is_shareable) {
      swa_cache_manager_->FreeSWABlock(ids[i]);
      ++freed_num;
    }
  }
  ids.swap(kept_ids);
  idxs.swap(kept_idxs);

  swa_req_block_ids.clear();
  swa_block_idx_offsets.clear();
  for (size_t i = 0; i < ids.size(); ++i) {
    const int mem_id = swa_cache_manager_->GetSWAMemoryBlockId(req_id, ids[i]);
    if (mem_id >= 0) {
      swa_req_block_ids.push_back(mem_id);
      swa_block_idx_offsets.push_back(idxs[i]);
    }
  }

  KLLM_LOG_INFO << "DropUnbackedSwaBlocks req " << req_id << " keep_start=" << keep_start_block_idx
                << ", released=" << released_num << ", freed=" << freed_num << ", kept=" << ids.size();
  return Status();
}

void PrefixCacheManager::BeginSwaPutHold(int64_t req_id) {
  if (swa_cache_manager_ == nullptr) {
    return;
  }
  swa_put_hold_reqs_.insert(req_id);
  KLLM_LOG_DEBUG << "BeginSwaPutHold req " << req_id;
}

void PrefixCacheManager::EndSwaPutHold(int64_t req_id) {
  swa_put_hold_reqs_.erase(req_id);

  if (swa_cache_manager_ == nullptr) {
    return;
  }
  auto it = cached_requests_.find(req_id);
  if (it == cached_requests_.end()) {
    return;
  }

  // EndSwaPutHold 仅在 scheduler 线程经 GlobalCachePutTracker::DrainPutCompletions 调用，
  // 与 UpdateRequestTokens 同线程，避免并发改 SWA LFU。
  PrefixCachedRequest* cached_request = it->second.get();
  const size_t physical_block_token_num = cache_manager_config_.block_token_num;
  const size_t effective_block_token_num = physical_block_token_num;
  const size_t sliding_window_size = cache_manager_config_.sliding_window_size;
  // hold 期间跳过的滑窗回收在这里补做。shareable 用已填满块数近似即可（偏保守）。
  const size_t shareable_token_num = cached_request->shared_block_num * effective_block_token_num;
  size_t swa_left_block = 0;
  if (sliding_window_size > 0 && shareable_token_num > sliding_window_size) {
    swa_left_block = (shareable_token_num - sliding_window_size) / physical_block_token_num;
  }

  auto& ids = cached_request->swa_window_fa_block_ids;
  auto& idxs = cached_request->swa_window_block_idxs;
  size_t released = 0;
  while (released < ids.size() && released < idxs.size() && idxs[released] < swa_left_block) {
    swa_cache_manager_->SetReclaimable(req_id, ids[released]);
    ++released;
  }
  ids.erase(ids.begin(), ids.begin() + released);
  idxs.erase(idxs.begin(), idxs.begin() + released);

  // 兼容旧路径：若仍有显式寄存列表，一并回收。
  auto& held = cached_request->swa_put_held_fa_block_ids;
  for (size_t fa_block_id : held) {
    swa_cache_manager_->SetReclaimable(req_id, fa_block_id);
    ++released;
  }
  held.clear();

  if (released > 0) {
    KLLM_LOG_SCHEDULER << "EndSwaPutHold req " << req_id << ", released=" << released
                       << ", swa_left_block=" << swa_left_block;
  }
}

void PrefixCacheManager::RefreshEvictableLeaf(PrefixCachedBlock* cached_block) {
  if (cached_block == nullptr || cached_block->is_root) {
    return;
  }
  if (cached_block->last_access_seq != 0 && reusable_cached_blocks_.count(cached_block) != 0 &&
      cached_block->is_shareable && cached_block->active_requests.empty() && cached_block->children.empty()) {
    evictable_cached_leaves_.insert(cached_block);
  } else {
    evictable_cached_leaves_.erase(cached_block);
  }
}

void PrefixCacheManager::TouchCachedBlock(PrefixCachedBlock* cached_block) {
  if (cached_block->last_access_seq == 0) {
    timestamped_cached_blocks_.insert(cached_block);
  }
  cached_block->last_access_seq = ++next_cached_block_lru_seq_;
}

void PrefixCacheManager::ForgetCachedBlock(PrefixCachedBlock* cached_block) {
  evictable_cached_leaves_.erase(cached_block);
  timestamped_cached_blocks_.erase(cached_block);
}

bool PrefixCacheManager::IsPrefixCachingEnabled() {
  return BaseCacheManager<PrefixCachedBlock, PrefixCachedRequest>::IsPrefixCachingEnabled();
}

void PrefixCacheManager::AddBatchShared(int64_t req_id, const std::vector<int>& input_token_ids,
                                        const size_t shared_token_num, const size_t seq_token_num,
                                        const size_t logits_slice_begin, std::vector<int64_t>& shared_req_ids) {
  BaseCacheManager<PrefixCachedBlock, PrefixCachedRequest>::AddBatchShared(
      req_id, input_token_ids, shared_token_num, seq_token_num, logits_slice_begin, shared_req_ids);
}

void PrefixCacheManager::ClearBatchShared() {
  BaseCacheManager<PrefixCachedBlock, PrefixCachedRequest>::ClearBatchShared();
}

}  // namespace ksana_llm
