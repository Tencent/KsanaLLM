/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <list>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cache_manager/block_allocator/block_allocator_manager.h"
#include "utils/request.h"
#include "utils/status.h"

namespace ksana_llm {

class CacheEventRing;

class CacheManagerInterface {
 public:
  virtual void SetCacheEventRing(CacheEventRing* /*ring*/, size_t /*rank*/) {}
  // Called by the scheduler after requests have drained.
  virtual bool ClearCacheForEventRecovery() { return true; }

  // Initialize all the memory blocks.
  virtual void InitializeCachedBlocks() = 0;

  virtual std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup() const = 0;

  // Get all usable block number, including free and reusable ones.
  virtual size_t GetUsableBlockNumber() = 0;

  // The value is from block mamanger.
  virtual size_t GetHostFreeBlockNumber() = 0;

  // Get all used block number
  virtual size_t GetUsedBlockNumber() = 0;

  // Physical blocks reserved by the backend rather than held by requests.
  virtual size_t GetDummyReservedBlockNumber() const { return 0; }

  // Calculate the actual number of unallocated blocks by passing the input length and obtaining the required block
  // number for the specific request.
  //
  // Reservation policy (single source of truth for both V1 and EDS):
  //   accounting_block_token_num = block_token_num
  //   total_blocks = ceil((input_token_lens + 1) / accounting_block_token_num)  // +1 for the first sampler-produced
  //                + ceil(draft_token_num      / accounting_block_token_num)    //   token after prefill, + a
  //                                                                            //   separately-reserved chunk for
  //                                                                            //   draft lookahead.
  // The two terms are rounded up INDEPENDENTLY so that the draft tokens always land on their own block boundary (even
  // when input's tail block has free slots). This matches the "+1 block" design intent reused by the dispatcher in
  // pd_v2 — Decode and Prefill must end up with the same block count for the wire contract to hold.
  // draft_token_num covers MTP/DSpark and EAGLE3 alike; see GlobalContext::GetDraftStepNum.
  virtual size_t GetRequestStepBlockNumber(int64_t req_id, size_t input_token_lens, size_t draft_token_num = 0) = 0;

  // Get the needed block num for specific request if only one next token.
  virtual size_t GetRequestStepBlockNumberForOneNextToken(int64_t req_id) = 0;

  // Get the usable block num for specific request.
  virtual size_t GetRequestUsableBlockNumber(int64_t req_id) = 0;

  // Check the shared and unique block num of specific request, the token number must be enough for next generation.
  // The unique_block_num will always large than 0.
  // check_token_num is the token number need to check. It is always equal or less than input_token_ids.size().
  // check_token_num is less than input_token_ids.size() during chunked prefilling.
  //
  // FA and SWA caches are aligned (need_swa_align=true internally).
  // shared_block_num: number of FA blocks matched (= last_fa_valid_idx, which equals last_swa_valid_idx when aligned).
  //                   When SWA is disabled this is simply the full FA-matched count.
  // unique_block_num: remaining FA blocks needed beyond shared_block_num to cover check_token_num.
  // shared_token_num: 现网等于 shared_block_num * block_token_num；encoder replay
  //                   为 skip=align_down(FA − window, block)，与 shared_block_num 不再成比例。
  // The request can enter inference immediately after this call.
  virtual Status GetRequestPrefixBlockNumber(int64_t req_id, const std::vector<int>& input_token_ids,
                                             size_t check_token_num, size_t& shared_block_num, size_t& unique_block_num,
                                             size_t& shared_token_num) = 0;

  // Variant used before remote cache loading (need_swa_align=false internally).
  // FA cache and SWA cache hit positions are allowed to be unaligned so that the FA hit length
  // is preserved for subsequent remote loading.
  //
  // FA group (output first):
  //   fa_shared_block_num:  number of FA blocks actually matched in the prefix tree (last_fa_valid_idx).
  //   fa_unique_block_num:  blocks needed beyond fa_shared_block_num to cover check_token_num.
  //   fa_shared_token_num:  fa_shared_block_num * block_token_num.
  //
  // SWA group (output second):
  //   swa_shared_block_num: number of FA blocks whose SWA window is fully valid (last_swa_valid_idx).
  //                         Always <= fa_shared_block_num.
  //   swa_unique_block_num: blocks needed beyond swa_shared_block_num to cover check_token_num.
  //   swa_shared_token_num: swa_shared_block_num * block_token_num (SWA-aligned token boundary).
  //
  // The request enters kRemoteLoading state and must call AllocateBlocksForRemoteCache
  // followed by ConfirmRemoteCacheLoadingResult before inference.
  virtual Status GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(
      int64_t req_id, const std::vector<int>& input_token_ids, size_t check_token_num, size_t& fa_shared_block_num,
      size_t& fa_unique_block_num, size_t& fa_shared_token_num, size_t& swa_shared_block_num,
      size_t& swa_unique_block_num, size_t& swa_shared_token_num) = 0;

  // Allocate blocks for remote cache loading.
  // fa_block_num: number of FA blocks to allocate for remote loading
  //   (= target FA block total - already-hit FA block count).
  // swa_block_num: number of SWA blocks to allocate for remote loading
  //   (= SWA window size, independent of fa_block_num).
  //
  // Allocation logic:
  //   - New FA blocks are appended to cached_blocks (same as AllocateRequestBlocks).
  //   - New SWA blocks are bound to the first swa_block_num new FA blocks; FA ids are recorded in
  //     remote_cache_swa_fa_block_ids after success.
  //
  // req_block_ids: same role as in AllocateRequestBlocks — synchronized with prefix cached_blocks and
  //   appended with newly allocated FA memory_block_ids on success.
  // Returns:
  //   remote_fa_block_ids: memory_block_id list of newly allocated FA blocks (length=fa_block_num).
  //   remote_swa_block_ids: memory_block_id list of newly allocated SWA blocks (length=swa_block_num).
  virtual Status AllocateBlocksForRemoteCache(int64_t req_id, std::vector<int>& req_block_ids, size_t fa_block_num,
                                              size_t swa_block_num, std::vector<int>& remote_fa_block_ids,
                                              std::vector<int>& remote_swa_block_ids) = 0;

  // Confirm the result of remote cache loading and transition out of kRemoteLoading state.
  //
  // kvcached_token_ids: the actual token ids loaded into the remote cache blocks.
  //   Passed through to UpdateRequestTokens for newly loaded blocks.
  //
  // shareable_kvcache_token_num: number of tokens whose KV cache content is confirmed available.
  //   Preconditions (enforced; returns RET_RUNTIME_FAILED on violation):
  //   - If SWA is enabled:  >= token position of the rightmost token in swa_window_fa_block_ids.
  //   - If SWA is disabled: >= fa_prefix_block_num * block_token_num.
  //   This value must not reduce the request's existing coverage.
  //
  // matched_remote_swa_block_indexs: offsets into remote_cache_swa_fa_block_ids that matched.
  //   Size must be <= 1 (SWA window block count is fixed at 1).
  //   matched_remote_swa_block_indexs[0]=k means remote_cache_swa_fa_block_ids[k] holds the
  //   SWA content for the position at shareable_kvcache_token_num - 1.
  //
  // Processing (no SWA):
  //   1. Truncate cached_blocks to shareable_block_num = shareable_kvcache_token_num / block_token_num.
  //   2. If cached_blocks.size() > fa_prefix_block_num, call UpdateRequestTokens for new blocks.
  //
  // Processing (SWA enabled, window size == 1):
  //   Case 0 (no match): free all remote SWA blocks; truncate cached_blocks to fa_prefix_block_num.
  //   Case 1 (matched):  Transfer SWA block to cached_blocks[shareable_block_num-1]; update
  //                      swa_window_fa_block_ids; truncate cached_blocks to shareable_block_num;
  //                      if shareable_block_num > fa_prefix_block_num, call UpdateRequestTokens.
  virtual Status ConfirmRemoteCacheLoadingResult(int64_t req_id, const std::vector<int>& kvcached_token_ids,
                                                 size_t shareable_kvcache_token_num,
                                                 const std::vector<size_t>& matched_remote_swa_block_indexs) = 0;

  // Allocate new blocks for request, called only when req is running.
  // swa_req_block_ids and swa_block_idx_offsets are filled only when swa_block_allocator_group is configured.
  // mamba_kv_cache_block_id（出参，同 SWA out 参数契约）：mamba working block 物理 ID，
  // 未配置 mamba 或分配失败为 -1；随 FA/SWA 分配原子写回，调用方无需二次查询。
  virtual Status AllocateRequestBlocks(int64_t req_id, size_t block_num, std::vector<int>& req_block_ids,
                                       std::vector<int>& swa_req_block_ids, std::vector<size_t>& swa_block_idx_offsets,
                                       int& mamba_kv_cache_block_id) = 0;

  // 只分配主 KV（FA）块，不绑定任何 SWA 块。供 encoder replay 的首步 prefill 使用。
  //
  // 为什么需要单独的入口：SWA 的窗口位置由 skip = align_down(fa_tokens - window, block)
  // 决定，而 fa_tokens 在全局 cache 查询完成前是未知的。若在分配同时就绑 SWA，只能按
  // 本地 prefix 命中猜一个窗口，全局 cache 把前缀拉长后这个窗口就错了。所以 replay 下
  // 把两件事拆开：先按整段 prompt 分 FA（本函数），拿到最终命中长度后再绑 SWA
  // （BindSwaForEncoderReplay）。
  //
  // 与 AllocateRequestBlocks 的差别：
  //   - minimum_swa_block_num 恒为 0，不做 GetAllocatableSWACache 预检；
  //   - 不写 swa_window_fa_block_ids / swa_window_block_idxs；
  //   - 不做私有 SWA 模式的容量预检（那时 SWA 块还不存在）。
  // mamba_kv_cache_block_id 语义与 AllocateRequestBlocks 一致。
  //
  // 默认实现退化为 AllocateRequestBlocks(swa=0)，对 Direct 等没有 SWA 绑定的实现语义等价。
  // mamba_kv_cache_block_id 与 AllocateRequestBlocks 同语义：调用方必须原样透传到底层，
  // 不能在外面写死 -1，否则支持 mamba 的实现会在 replay 路径上静默丢失该块。
  virtual Status AllocateRequestBlocksWithoutSwa(int64_t req_id, size_t block_num, std::vector<int>& req_block_ids,
                                                 int& mamba_kv_cache_block_id) {
    std::vector<int> swa_block_ids;
    std::vector<size_t> swa_offsets;
    return AllocateRequestBlocks(req_id, block_num, req_block_ids, swa_block_ids, swa_offsets, mamba_kv_cache_block_id);
  }

  // 在 encoder replay 的命中长度确定后，为 replay 窗口绑定 SWA 块。
  //
  // cached_token_num：全局 cache 查询落定后的最终命中长度（token）。窗口
  //   [align_down(cached - sliding_window, block), align_down(cached, block)) 由实现
  //   按自身的 sliding_window_size / block_token_num 计算，调用方不需要重复该公式。
  //
  // cached_token_num 可以为 0；未命中部分的 SWA 按实际调度步通过 ExtendSwaForEncoderReplay 绑定。
  //
  // 幂等：已在 swa_window_fa_block_ids 中的位置会被跳过，因此同一请求重复调用安全。
  // 分配失败返回 RET_OUT_OF_DEVICE_MEMORY 并回滚本次已绑的块，已绑状态不变。
  // swa_req_block_ids / swa_block_idx_offsets 按最终窗口全量重建（不是增量追加）。
  //
  // 默认实现返回空操作：没有 SWA 分配器的实现（Direct / mock）不需要补绑，
  // 出参保持不变。
  virtual Status BindSwaForEncoderReplay(int64_t /*req_id*/, size_t /*cached_token_num*/,
                                         std::vector<int>& /*swa_req_block_ids*/,
                                         std::vector<size_t>& /*swa_block_idx_offsets*/) {
    return Status();
  }

  // 按本步 token 范围补绑已预分配 FA 的 SWA；新 FA 仍由 AllocateRequestBlocks 处理。
  virtual Status ExtendSwaForEncoderReplay(int64_t /*req_id*/, size_t /*start_token_num*/, size_t /*end_token_num*/,
                                           size_t /*extra_kv_tokens*/, std::vector<int>& /*swa_req_block_ids*/,
                                           std::vector<size_t>& /*swa_block_idx_offsets*/) {
    return Status();
  }

  virtual void UpdateFlexibleCache(int64_t req_id, const std::vector<int>& token_ids, int shared_token_num,
                                   std::vector<FlexibleCachedCopyTask>& flexible_cached_copy_tasks,
                                   size_t& req_flexible_cache_len) = 0;

  // Update the token ids of this request.
  // This method will update request memory blocks if the origin block is merged and set block_merged as true.
  // swa_req_block_ids and swa_block_idx_offsets are updated only when swa_block_allocator_group is configured.
  // defer_merged_block_recycle keeps merged source blocks alive for an already-issued successor batch.
  virtual Status UpdateRequestTokens(int64_t req_id, const std::vector<int>& kvcached_token_ids,
                                     size_t shareable_kvcache_token_num, std::vector<int>& req_block_ids,
                                     bool& block_merged, std::vector<int>& swa_req_block_ids,
                                     std::vector<size_t>& swa_block_idx_offsets,
                                     bool defer_merged_block_recycle = false) = 0;

  // Release the SWA blocks bound to FA block indices below keep_start_block_idx.
  //
  // Called after a global cache hit extends the request's prefix past its local prefix-cache hit:
  // the FA blocks in that range hold KV content fetched from the global store, but their SWA blocks
  // were never written.  Without this call UpdateRequestTokens would merge those FA blocks into the
  // prefix tree and AppendFilledCachedBlock would mark their garbage SWA content as valid.
  //
  // keep_start_block_idx: the first FA block index whose SWA must be kept.  Callers pass
  //   (hit_block_num - swa_window_block_num) so the boundary window that actually received global
  //   SWA content survives; every SWA binding before it is released.
  //
  // Shareable (in-tree) FA blocks only get SetReclaimable — their SWA blocks may be shared with
  // other requests and must not be freed.  Non-shareable blocks are freed outright.
  //
  // swa_req_block_ids / swa_block_idx_offsets are rebuilt from the surviving window so the caller
  // can write them back to the InferRequest; leaving stale memory ids there would let the model
  // write into SWA memory that has been handed to another request.
  //
  // No-op returning OK when SWA is not enabled.
  virtual Status DropUnbackedSwaBlocks(int64_t req_id, size_t keep_start_block_idx, std::vector<int>& swa_req_block_ids,
                                       std::vector<size_t>& swa_block_idx_offsets) = 0;

  // 调度在 Allocate 成功后写入：persist[i]=0 时 AppendFilled 不得 SetSWABlockContentFixed。
  // Direct / mock 默认空实现。
  virtual void SetSwaBlockPersist(int64_t /*req_id*/, const std::vector<uint8_t>& /*persist*/) {}

  // Memory id of the shared block whose last NextN row a prefix hit must recompute,
  // or -1 when this request did not take a private copy of that block.
  virtual int GetNextnBoundarySrcBlock(int64_t /*req_id*/) { return -1; }

  // Park SWA blocks that slide out of the window instead of reclaiming them, until EndSwaPutHold.
  //
  // The executor uploads a request's SWA blocks asynchronously after forward, but the engine runs
  // UpdateRequestTokens for the same step as soon as the result comes back and releases every SWA
  // block that just slid out of the window.  Those are exactly the blocks the upload still has to
  // read, so without this hold another request can win them and the global store ends up with
  // another request's KV under this request's prefix hash — a silent wrong-answer cache entry.
  //
  // The hold only delays the release; it never raises peak SWA usage, because the request already
  // owned these blocks for the whole forward and the window slide happens in one shot right after.
  //
  // No-op when SWA is not enabled.
  virtual void BeginSwaPutHold(int64_t req_id) = 0;

  // Release everything parked by BeginSwaPutHold and stop parking for this request.
  // Must be called once all devices report their put done, and on request teardown so the
  // parked blocks cannot leak.
  virtual void EndSwaPutHold(int64_t req_id) = 0;

  // Update internal state after request finished.
  virtual void DestroyFinishedRequest(int64_t req_id) = 0;

  virtual bool IsPrefixCachingEnabled() = 0;

  // Retrieve batch shared prefix among the current batch of scheduled requests based on input token IDs.
  virtual void AddBatchShared(int64_t req_id, const std::vector<int>& input_token_ids, const size_t shared_token_num,
                              const size_t seq_token_num, const size_t logits_slice_begin,
                              std::vector<int64_t>& shared_req_ids) = 0;

  // Clear information about the batch shared prefix from the last batch of scheduled requests.
  virtual void ClearBatchShared() = 0;
};

}  // namespace ksana_llm
