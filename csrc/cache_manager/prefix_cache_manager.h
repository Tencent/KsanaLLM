/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "cache_manager/base_cache_manager.h"
#include "cache_manager/cache_event_ring.h"
#include "cache_manager/cache_manager_interface.h"
#include "cache_manager/swa_cache_manager.h"
#include "configure/environment.h"
#include "runtime/request_state.h"
#include "runtime/threadpool.h"
#include "utils/calc_intvec_hash.h"

namespace ksana_llm {

struct PrefixCachedRequest;

// Describe a cached data, on either device or host.
struct PrefixCachedBlock {
  // ///////////////////////////////////////////////////////////////////////////
  // Common field for base class.

  // The unique id of this block, independent with content, not changed after created.
  size_t block_id = 0;

  // Whether the block is on device or host.
  bool is_device_location = true;

  // The block id shared by all devices.
  // If this cached block is swaped out, the value is host block id.
  int memory_block_id = -1;

  // ///////////////////////////////////////////////////////////////////////////
  // Prefix cached block only.

  // The hash code of this block's content.
  size_t hash_code = 0;

  // Last FA prefix access; zero means this block has not entered the tree.
  uint64_t last_access_seq = 0;
  int64_t event_id = CacheEventRing::kNoEventId;

  // Whether it is the root node.
  bool is_root = false;

  // The parent block.
  PrefixCachedBlock* parent = nullptr;

  // The child blocks, key is hash code of tokens.
  // std::unordered_map<size_t, std::list<PrefixCachedBlock*>> children;
  std::unordered_map<std::vector<int>, PrefixCachedBlock*, TokensHash, TokensEqual> children;

  // Whether this block contain valid cache data and be shareable.
  bool is_shareable = false;

  // KDA (linear-attn) only: whether this block carries a published recurrent-state
  // snapshot, i.e. a prefill step ended exactly here. Only these blocks are legal
  // prefix-cache endpoints: the state needed to resume from a position exists only
  // where one was published, and the hit side must not accept any other block.
  bool has_linear_attn_snapshot = false;

  // The token ids of this block.
  std::vector<int> token_ids;

  // All running or finished requests that reference this block.
  // pair.first is position index of current block in request.
  std::unordered_map<int, std::pair<int, PrefixCachedRequest*>> active_requests;
};

// Describe the cache information for a infer request.
struct PrefixCachedRequest {
  // The id of this request, as same as the id of InferRequest.
  int64_t req_id;

  // The request state, waiting or running or finished.
  RequestState req_state = RequestState::kWaiting;

  // Cursor of blocks already published into the radix tree. Starts as the
  // external prefix match, then UpdateRequestTokens advances it as this
  // request fills its own blocks. Not the COW index.
  size_t shared_block_num = 0;

  // External radix hit, frozen when the match is recorded. COW replaces only
  // this prefix's last block. Blocks this request later publishes stay in its
  // own block table; swapping those for a private page drops KV the forward
  // already wrote.
  size_t nextn_hit_block_num = 0;

  // Private copy of the last hit block. NextN row (hit_len - 1) is recomputed
  // into it; the tree keeps the original memory id. Not inserted into cached_blocks.
  PrefixCachedBlock* nextn_boundary_block = nullptr;
  int nextn_boundary_src_block = -1;

  // Speculative lookahead lies beyond the logical state boundary in the FA allocation.
  size_t swa_snapshot_lookahead_blocks = 0;

  // A matched FA prefix may still need its linear-attention state materialized.
  size_t prefill_snapshot_boundary = 0;

  // Checkpoints reserved for the pending complete prefill; publish only after its successful commit.
  std::vector<size_t> prefill_snapshot_blocks;

  // 与 FA cached_blocks 按下标对齐；长度由调度取 max(FA,SWA)。空向量：现网全入库，encoder replay 不入库。
  std::vector<uint8_t> swa_block_persist;

  // The cached blocks associated with this request, not include root node.
  // Contain all blocks even when request is waiting, or blocks that haved been swapped.
  std::vector<PrefixCachedBlock*> cached_blocks;

  // encoder replay only: set once the SWA blocks covering the replayed window of the shared prefix
  // have been bound. Keeps the binding step idempotent — AllocateRequestBlocks runs on every step,
  // including decode steps that allocate no new FA block.
  //
  // Lifecycle: set after a successful bind, reset wherever swa_window_fa_block_ids is cleared (window
  // recompute in the query phase, remote-loading cancel, request teardown), so the flag never claims a
  // binding the list no longer holds. The binding itself also decides idempotency from the window
  // content (whether swa_window_block_idxs already contains the replay floor), and keeps the offsets
  // strictly ascending — V41SwaPoolTokenPos maps a token to its SWA row by offsets[0] + i.
  bool replay_tail_swa_bound = false;

  // FA 已由全局查询 hook 预分配，调度按实际步长扩展 SWA 窗口。
  bool encoder_replay_fa_preallocated = false;

  // FA block ids that are currently inside this request's SWA window.
  // The list is ordered by block index (smallest index first).
  // Used to:
  //   1. Call SetReclaimable(true) for each id when the request ends.
  //   2. Call SetReclaimable(true) for ids that slide out of the window in
  //      UpdateRequestTokens.
  std::vector<size_t> swa_window_fa_block_ids;

  // Per-block virtual SWA index: swa_window_block_idxs[i] is the FA block index corresponding to
  // swa_window_fa_block_ids[i] (one unit per block_token_num global tokens).
  // Must always have the same length as swa_window_fa_block_ids.
  // Replaces the old scalar swa_window_start_block_idx to support non-contiguous windows.
  std::vector<size_t> swa_window_block_idxs;

  // Legacy: FA ids parked during put hold (newer path keeps them in swa_window_* until
  // EndSwaPutHold). Still drained on EndSwaPutHold for compatibility.
  std::vector<size_t> swa_put_held_fa_block_ids;

  // Merge sources still referenced by the metadata of one already-issued successor batch.
  std::vector<PrefixCachedBlock*> deferred_recycle_blocks;

  // Whether the request is in remote_loading state.
  // Set to true after GetRequestPrefixBlockNumber(need_align_swa=false).
  // Set to false after ConfirmRemoteCacheLoadingResult.
  // While true, AllocateRequestBlocks, UpdateRequestTokens, and
  // AppendFilledCachedBlock must not be called.
  bool is_remote_loading = false;

  // Set to true after AllocateBlocksForRemoteCache succeeds.
  // Combined with is_remote_loading to encode two sub-states:
  //   is_remote_loading=true,  is_remote_loading_block_allocated=false → kRemoteLoading
  //   is_remote_loading=true,  is_remote_loading_block_allocated=true  → kRemoteLoadingBlockAllocated
  // Reset to false in ConfirmRemoteCacheLoadingResult and Destroy* methods.
  bool is_remote_loading_block_allocated = false;

  // When need_align_swa=false, the actual furthest FA cache hit block count
  // (not truncated by SWA alignment). Equals cached_blocks.size() after
  // GetRequestPrefixBlockNumberBeforeRemoteCacheLoading.
  // Used by AllocateBlocksForRemoteCache to:
  //   1. Determine the FA block range to load (new blocks start at fa_prefix_block_num).
  //   2. Re-scan cached_blocks[0..fa_prefix_block_num) to register SWA blocks for
  //      the cached FA blocks (deferred from the query phase per §4.0.3).
  size_t fa_prefix_block_num = 0;

  // FA block ids of the newly allocated FA blocks that have a SWA block bound to them,
  // as recorded by AllocateBlocksForRemoteCache.
  // remote_cache_swa_fa_block_ids[k] == cached_blocks[fa_prefix_block_num + k]->block_id.
  // After ConfirmRemoteCacheLoadingResult:
  //   - Matched entries (size() == 1): SetSWABlockContentFixed is called to mark data available.
  //   - Unmatched entries are freed via SWACacheManager::FreeSWABlock.
  //   - The list is cleared.
  // If the request is destroyed while is_remote_loading=true, all entries must be freed.
  std::vector<size_t> remote_cache_swa_fa_block_ids;
};

// Used to support prefix caching.
class PrefixCacheManager : public CacheManagerInterface,
                           public BaseCacheManager<PrefixCachedBlock, PrefixCachedRequest> {
 public:
  explicit PrefixCacheManager(const CacheManagerConfig& cache_manager_config,
                              std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group = nullptr,
                              std::shared_ptr<BlockAllocatorGroupInterface> swa_block_allocator_group = nullptr);
  virtual ~PrefixCacheManager();

  // Initialize all the memory blocks.
  void InitializeCachedBlocks() override;
  void SetCacheEventRing(CacheEventRing* ring, size_t rank) override;
  bool ClearCacheForEventRecovery() override;

  std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup() const override;

  // Get all usable block number, including free and reusable ones.
  size_t GetUsableBlockNumber() override;

  // The value is from block manager.
  size_t GetHostFreeBlockNumber() override;

  // The value is from block manager.
  size_t GetUsedBlockNumber() override;

  // Calculate the actual number of unallocated blocks by passing the input length and obtaining the required block
  // number for the specific request.
  size_t GetRequestStepBlockNumber(int64_t req_id, size_t input_token_lens, size_t draft_token_num = 0) override;

  // Get the needed block num for specific request if only one next token.
  size_t GetRequestStepBlockNumberForOneNextToken(int64_t req_id) override;

  // Get the usable block num for specific request.
  // The method will exclude the cached blocks of this request.
  size_t GetRequestUsableBlockNumber(int64_t req_id) override;

  // FA and SWA caches are aligned (need_swa_align=true).
  // shared_block_num: number of FA blocks matched (= last_fa_valid_idx, which equals last_swa_valid_idx when aligned).
  //                   When SWA is disabled this is simply the full FA-matched count.
  // unique_block_num: remaining FA blocks needed beyond shared_block_num to cover check_token_num.
  // shared_token_num: 现网等于 shared_block_num * block_token_num；encoder replay 为 skip。
  Status GetRequestPrefixBlockNumber(int64_t req_id, const std::vector<int>& input_token_ids, size_t check_token_num,
                                     size_t& shared_block_num, size_t& unique_block_num,
                                     size_t& shared_token_num) override;
  // FA and SWA caches are NOT aligned (need_swa_align=false).
  // FA group (first): fa_shared_block_num, fa_unique_block_num, fa_shared_token_num.
  // SWA group (second): swa_shared_block_num, swa_unique_block_num, swa_shared_token_num.
  // Request enters kRemoteLoading state; caller must invoke AllocateBlocksForRemoteCache +
  // ConfirmRemoteCacheLoadingResult before inference.
  Status GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(int64_t req_id, const std::vector<int>& input_token_ids,
                                                             size_t check_token_num, size_t& fa_shared_block_num,
                                                             size_t& fa_unique_block_num, size_t& fa_shared_token_num,
                                                             size_t& swa_shared_block_num, size_t& swa_unique_block_num,
                                                             size_t& swa_shared_token_num) override;
  // Allocate new blocks for request, called only when req is running.
  Status AllocateRequestBlocks(int64_t req_id, size_t block_num, std::vector<int>& req_block_ids,
                               std::vector<int>& swa_req_block_ids,
                               std::vector<size_t>& swa_block_idx_offsets,
                               int& mamba_kv_cache_block_id) override;

  // 只分 FA 不绑 SWA。encoder replay 下全局 cache 的命中长度决定 SWA 窗口，
  // 在查询返回前无法确定窗口位置，因此首步 prefill 走本函数，绑定推迟到
  // BindSwaForEncoderReplay。见 CacheManagerInterface 中的完整契约。
  Status AllocateRequestBlocksWithoutSwa(int64_t req_id, size_t block_num, std::vector<int>& req_block_ids,
                                         int& mamba_kv_cache_block_id) override;

  // 命中长度确定后补绑 replay 窗口的 SWA。窗口由 cached_token_num 与自身的
  // sliding_window_size / block_token_num 推出，调用方不重复该算式。
  // 已在窗口中的位置跳过（幂等）；失败回滚本次新绑的块。
  // 见 CacheManagerInterface 中的完整契约。
  Status BindSwaForEncoderReplay(int64_t req_id, size_t cached_token_num, std::vector<int>& swa_req_block_ids,
                                 std::vector<size_t>& swa_block_idx_offsets) override;

  // 仅对全局查询 hook 预分配的请求，为本步使用的已有 FA 补绑 SWA。
  Status ExtendSwaForEncoderReplay(int64_t req_id, size_t start_token_num, size_t end_token_num, size_t extra_kv_tokens,
                                   std::vector<int>& swa_req_block_ids,
                                   std::vector<size_t>& swa_block_idx_offsets) override;

  // Allocate blocks for remote cache loading (only valid in kRemoteLoading state).
  Status AllocateBlocksForRemoteCache(int64_t req_id, std::vector<int>& req_block_ids, size_t fa_block_num,
                                      size_t swa_block_num, std::vector<int>& remote_fa_block_ids,
                                      std::vector<int>& remote_swa_block_ids) override;

  // Confirm remote cache loading result and transition out of kRemoteLoading state.
  // See CacheManagerInterface::ConfirmRemoteCacheLoadingResult for full contract.
  Status ConfirmRemoteCacheLoadingResult(int64_t req_id, const std::vector<int>& kvcached_token_ids,
                                         size_t shareable_kvcache_token_num,
                                         const std::vector<size_t>& matched_remote_swa_block_indexs) override;

  // Update the token ids of this request.
  // This method will update request memory blocks if the origin block is merged and set block_merged as true.
  Status UpdateRequestTokens(int64_t req_id, const std::vector<int>& kvcached_token_ids,
                             size_t shareable_kvcache_token_num, std::vector<int>& req_block_ids, bool& block_merged,
                             std::vector<int>& swa_req_block_ids, std::vector<size_t>& swa_block_idx_offsets,
                             bool defer_merged_block_recycle = false) override;

  // Release SWA blocks bound to FA block indices below keep_start_block_idx.
  // See CacheManagerInterface::DropUnbackedSwaBlocks for the full contract.
  Status DropUnbackedSwaBlocks(int64_t req_id, size_t keep_start_block_idx, std::vector<int>& swa_req_block_ids,
                               std::vector<size_t>& swa_block_idx_offsets) override;

  // 覆盖 PrefixCachedRequest::swa_block_persist；找不到 req 则忽略。
  void SetSwaBlockPersist(int64_t req_id, const std::vector<uint8_t>& persist) override;

  // Park / release SWA blocks sliding out of the window while a global cache put is in flight.
  // See CacheManagerInterface for why this is required.
  void BeginSwaPutHold(int64_t req_id) override;
  void EndSwaPutHold(int64_t req_id) override;

  // Update internal state after request finished.
  void DestroyFinishedRequest(int64_t req_id) override;

  int GetNextnBoundarySrcBlock(int64_t req_id) override;

  // Free at least block_num cached blocks that could resued, reserve some blocks if needed.
  bool FreeCachedBlocks(size_t block_num, size_t& free_block_num,
                        const std::vector<PrefixCachedBlock*>& reserved_blocks = {});

  // Drop every reusable cached block (FA tree + SWA pool) and report how many were freed.
  // Invoked only by the internal clear-cache trigger, which the loopback-only /clear_cache
  // endpoint builds (the internal Request::clear_prefix_cache flag).
  //
  // SWA blocks still referenced by in-flight requests are kept and counted in
  // `skipped_active_swa_block_num` instead of being freed. A non-zero skip count means the clear
  // ran while the engine was busy, so the prefix cache is not fully empty.
  void ClearAllCachedBlocks(size_t& freed_fa_block_num, size_t& freed_swa_block_num,
                            size_t& skipped_active_swa_block_num);

  bool IsPrefixCachingEnabled() override;

  // Retrieve batch shared prefix among the current batch of scheduled requests based on input token IDs.
  void AddBatchShared(int64_t req_id, const std::vector<int>& input_token_ids, const size_t shared_token_num,
                      const size_t seq_token_num, const size_t logits_slice_begin,
                      std::vector<int64_t>& shared_req_ids) override;

  // Clear information about the batch shared prefix from the last batch of scheduled requests.
  void ClearBatchShared() override;

  // 作为 xfa dummy 扣下的物理页数。非昆仑派生类为 0。
  size_t GetDummyReservedBlockNumber() const override { return 0; }

 protected:
  // KunlunPrefixCacheManager 预留物理 [0, n) 作为 xfa dummy page。
  // 当前昆仑页表（graph/非 graph）的空列填 ATB page 0，物理页 0 不可分配或回收给业务请求。
  // 去除预留前须替换空列填充方式，并验证 eager/graph replay 的输出一致性。
  virtual bool TryReserveDummyPage(PrefixCachedBlock* cached_block, int memory_block_id);
  virtual void CheckDummyReservation();

 private:
  // Ensures free_cached_blocks_ has >= fa_block_num entries (calling FreeCachedBlocks if
  // needed), then allocates fa_block_num new FA blocks and appends them to
  // cached_request->cached_blocks.
  //
  // SWA block binding is query-driven: AcquireSWABlock is called for each block in
  // swa_window_fa_block_ids, then GetAllocatableSWACache(cur, cur + minimum_swa_block_num,
  // minimum_swa_block_num) determines which new FA block positions should receive SWA blocks.
  // Only those positions get AllocateSWABlock(); remaining FA blocks receive no SWA block.
  // GetAllocatableSWACache's return value (-1) is the sole SWA availability gate; no separate
  // GetAvailableBlockCount pre-check is performed.
  //
  // First synchronizes req_block_ids with cached_request->cached_blocks (invalid prefix
  // truncation, fill missing prefix memory ids, req_state transition when empty,
  // reusable/active_requests updates). Reserved blocks for eviction are then
  // cached_request->cached_blocks iff req_state is kWaiting or kRunning.
  //
  // Space-check and FreeCachedBlocks are owned by this method; callers do NOT need to
  // perform them before calling.
  //
  // Preconditions:
  //   - fa_block_num >= minimum_swa_block_num.
  //   - swa_cache_manager_ != nullptr when minimum_swa_block_num > 0.
  //
  // Output:
  //   - new_fa_block_ids: memory_block_id list of the fa_block_num newly allocated FA blocks.
  //   - new_swa_fa_offsets: FA block global indices (ascending) at which SWA blocks were
  //                         bound.  Length == GetAllocatableSWACache's output size (<= minimum_swa_block_num).
  //
  // Does NOT modify swa_window_fa_block_ids or swa_window_block_idxs.
  // defer_encoder_replay_binding：本轮不做 encoder replay 的窗口绑定与容量预检。用于开启
  // 全局 cache 的首步 prefill——此时最终命中长度还没回来，按本地命中算出的窗口会在命中
  // 变长后错位，绑定要等查询落定后由 BindSwaForEncoderReplay 补做。
  Status AllocateRequestBlocksInternal(PrefixCachedRequest* cached_request, int64_t req_id,
                                       std::vector<int>& req_block_ids, size_t fa_block_num,
                                       size_t minimum_swa_block_num, bool disable_swa_block_num_adjust,
                                       std::vector<int>& new_fa_block_ids, std::vector<int>& new_swa_fa_offsets,
                                       bool defer_encoder_replay_binding = false);

  // Internal implementation shared by GetRequestPrefixBlockNumber and
  // GetRequestPrefixBlockNumberBeforeRemoteCacheLoading.
  //
  // need_swa_align=true:  cached_blocks is truncated to last_swa_valid_idx; fa_shared_block_num
  //                       equals swa_shared_block_num.
  // need_swa_align=false: cached_blocks retains the full FA-matched set; fa_shared_block_num may
  //                       exceed swa_shared_block_num; request enters kRemoteLoading state.
  //
  // Outputs (FA group first, SWA group second):
  //   fa_shared_block_num:  number of FA blocks matched (last_fa_valid_idx when need_swa_align=false,
  //                         otherwise equals swa_shared_block_num).
  //   fa_unique_block_num:  blocks needed beyond fa_shared_block_num to cover check_token_num.
  //   fa_shared_token_num:  fa_shared_block_num * block_token_num.
  //   swa_shared_block_num: number of FA blocks with a fully-valid SWA window (last_swa_valid_idx).
  //   swa_unique_block_num: blocks needed beyond swa_shared_block_num to cover check_token_num.
  //   swa_shared_token_num: swa_shared_block_num * block_token_num.
  Status GetRequestPrefixBlockNumberInternal(int64_t req_id, const std::vector<int>& input_token_ids,
                                             size_t check_token_num, bool need_swa_align, size_t& fa_shared_block_num,
                                             size_t& fa_unique_block_num, size_t& fa_shared_token_num,
                                             size_t& swa_shared_block_num, size_t& swa_unique_block_num,
                                             size_t& swa_shared_token_num);
  // Whether the block token is equal to specific ones.
  bool CheckSameTokens(const PrefixCachedBlock* block, const int* start, size_t len);

  // Find tokens from cached blocks, return the matched blocks, return nullptr if not found.
  PrefixCachedBlock* FindChildCacheBlock(PrefixCachedBlock* block, const int* start, size_t len);

  // Create a new cached block.
  PrefixCachedBlock* CreateCachedBlock(size_t block_id);

  // Create a temporarily cached block, no block id generated.
  PrefixCachedBlock* CreateEmptyCachedBlock();

  // The cached block must be reset before reused, keep memory block id unchanged.
  void ResetCachedBlock(PrefixCachedBlock* cached_block);

  // Recursive free block and its all children.
  void FreeCachedBlockRecursively(PrefixCachedBlock* cached_block, std::vector<PrefixCachedBlock*>& free_blocks,
                                  size_t& free_num);

  // Maintain the set of reclaimable tree leaves used as FA LRU candidates.
  void RefreshEvictableLeaf(PrefixCachedBlock* cached_block);

  // Timestamp a filled or matched block; leaves are ordered only at eviction.
  void TouchCachedBlock(PrefixCachedBlock* cached_block);
  // Drop a freed block from both bookkeeping sets.
  void ForgetCachedBlock(PrefixCachedBlock* cached_block);

  // Append specific filled block to the tree. snapshot_ready_block：只有这块的快照真实、会盖章；SIZE_MAX = 全标。
  Status AppendFilledCachedBlock(PrefixCachedRequest* cached_request, size_t block_index,
                                 PrefixCachedBlock* cached_block, std::vector<int>& req_block_ids, bool& block_merged,
                                 bool defer_merged_block_recycle, size_t snapshot_ready_block);

  void RecycleDeferredBlocks(PrefixCachedRequest* cached_request);

  // Merge specific filled block to another.
  Status MergeFilledCachedBlocks(PrefixCachedRequest* cached_request, size_t block_index,
                                 PrefixCachedBlock* dst_cached_block, PrefixCachedBlock* src_cached_block,
                                 std::vector<int>& req_block_ids);

  void QueryIncompleteBlock(PrefixCachedBlock* last_block, const std::vector<int>& token_ids, int start_idx,
                            PrefixCachedBlock*& prefix_append_block, size_t& prefix_append_len);
  void EraseFlexibleCacheMap(PrefixCachedBlock* cached_block);
  void InsertFlexibleCacheMap(PrefixCachedBlock* cached_block);
  void UpdateFlexibleCache(int64_t req_id, const std::vector<int>& token_ids, int shared_token_num,
                           std::vector<FlexibleCachedCopyTask>& flexible_cached_copy_tasks,
                           size_t& req_flexible_cache_len);
  int GetPrefixLen(PrefixCachedBlock* block);

  // Release FA blocks (and their bound SWA blocks) in cached_request->cached_blocks
  // starting from trunc_start_offset up to the end of the list, then resize the list
  // to trunc_start_offset.
  //
  // For each released FA block:
  //   - If the block is not shareable: FreeSWABlock is called (if swa_cache_manager_ != nullptr),
  //     then the block is reset and returned to free_cached_blocks_.
  //   - If the block is shareable: the request is removed from active_requests;
  //     the block is inserted into reusable_cached_blocks_ when no references remain.
  //
  // Does NOT touch swa_window_fa_block_ids or remote_cache_swa_fa_block_ids; callers are
  // responsible for managing those lists before calling this method.
  void TruncateRequestBlocks(PrefixCachedRequest* cached_request, size_t trunc_start_offset);

 private:
  // SWA cache manager; null when SWA is not configured.
  std::unique_ptr<SWACacheManager> swa_cache_manager_;

  // GDN（linear attn）：SWA 块是 state 快照槽、不是注意力窗口（滑出算式按此分支）。
  bool use_linear_attn_ = false;
  CacheEventRing* cache_events_ = nullptr;
  size_t cache_event_rank_ = 0;

  // Read once at construction. MTP prefix hits copy the last shared block so the
  // shifted NextN row can be rewritten without touching the tree page.
  size_t mtp_step_num_ = 0;
  void ApplyNextnBoundaryCow(PrefixCachedRequest* cached_request, std::vector<int>& req_block_ids);

  // 扩展连续窗口；只有整段成功绑定后才提交窗口索引和出参。
  Status AppendEncoderReplaySwa(PrefixCachedRequest& request, size_t begin_block, size_t end_block,
                                std::vector<int>& swa_req_block_ids, std::vector<size_t>& swa_block_idx_offsets);

  // Whether this manager owns a KDA (linear-attn) state snapshot pool. The parser marks that by setting
  // sliding_window_size to 1 for linear-attn models; real SWA models carry a real window from dsv4_attn,
  // which can never be 1. This used to be keyed off split_fuse_token_num, so enabling KDA + prefix cache
  // without split fuse silently turned every hit into 0.
  // A true result implies the pool exists, so callers may dereference swa_cache_manager_. The hit side must
  // not infer an endpoint from the block ordinal: slots are bound and looked up by tree block id
  // (SWACacheManager::swa_blocks_ is keyed by cached_block->block_id, the same id AllocateSWABlock receives),
  // so PrefixCachedBlock::has_linear_attn_snapshot is the only trustworthy "a state was published here"
  // marker while IsSWABlockValid answers "that slot is still resident".
  bool IsKdaSnapshotPool() const;
  void ReleaseNextnBoundaryBlock(PrefixCachedRequest* cached_request);

  // Requests with an in-flight global cache put; their SWA blocks are parked on slide-out
  // rather than reclaimed. See BeginSwaPutHold.
  std::unordered_set<int64_t> swa_put_hold_reqs_;

  // The root block of block tree, not contain any memory block.
  // The tree struct only contain computed blocks, non-computed block is maintain by cached request itself.
  PrefixCachedBlock* root_cached_block_;
  std::unordered_map<std::vector<int>, std::unordered_set<PrefixCachedBlock*>, TokensHash, TokensEqual>
      flexible_cache_map_;
  // The cached blocks that have filled, but no request referenced it.
  std::unordered_set<PrefixCachedBlock*> reusable_cached_blocks_;

  // Source of PrefixCachedBlock::last_access_seq, stamped by TouchCachedBlock.
  uint64_t next_cached_block_lru_seq_ = 0;
  // Blocks that have entered the tree at least once. Logs and tests only:
  // eviction does not order by this set, and ResetCachedBlock leaves it alone.
  std::unordered_set<PrefixCachedBlock*> timestamped_cached_blocks_;
  // Membership changes only when a leaf becomes reclaimable or protected;
  // eviction orders these leaves only when memory needs to be reclaimed.
  std::unordered_set<PrefixCachedBlock*> evictable_cached_leaves_;
};

}  // namespace ksana_llm
