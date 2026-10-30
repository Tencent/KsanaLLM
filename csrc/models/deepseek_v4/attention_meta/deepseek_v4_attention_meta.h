/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/base/attention_meta/c4_indexer_attention_meta.h"
#include "models/base/attention_meta/c4_indexer_shared_attention_meta.h"
#include "runtime/forward_request.h"

namespace ksana_llm {

// Forward declaration to avoid depending on executor/ from models/deepseek_v4/.
class CompressorSlotResource;
class ForwardingContext;
class BlockAllocatorManager;

// Compressor-specific shared tensors and persistent per-request state.
// Pre-allocated once at model startup; shared tensors serve as the backing store
// from which per-batch CompressorAttentionMeta tensor views are sliced.
struct CompressorSharedAttentionMeta {
  // Pre-allocated shared backing tensors (per-batch views are sliced from these)
  Tensor c4_indices_tensor;
  Tensor c128_indices_tensor;
  Tensor c4_indices_bundle_tensor;
  Tensor c128_load_indices_tensor;
  Tensor c4_indices_prev_tensor;
  Tensor seq_lens_tensor;
  Tensor extend_lens_tensor;
  Tensor c4_out_loc_tensor;
  Tensor c128_out_loc_tensor;

  // Prefill plan tensors (shape[2] used as init flag by compressor kernel)
  Tensor c4_compress_plan_tensor;
  Tensor c4_write_plan_tensor;
  Tensor c128_compress_plan_tensor;
  Tensor c128_write_plan_tensor;

  // Per-layer state base pointers (HOST, INT64, [layer_num_on_node])
  Tensor layer_c4_state_ptr_tensor;
  Tensor layer_c4_indexer_state_ptr_tensor;
  Tensor layer_c128_state_ptr_tensor;
  bool layer_state_ptr_initialized = false;

  // Prefix cache tail indices (allocated only when enable_prefix_caching is true)
  Tensor tail_read_block_tensor;
  Tensor tail_target_indices_tensor;
  Tensor tail_write_indices_tensor;

  // State buffers (DEVICE, BYTES, [max_batch_size, slot_num, block_cache_size])
  Tensor c4_state_buffer;
  Tensor c4_indexer_state_buffer;
  Tensor c128_state_buffer;

  // Configuration fields (set by Init, used by PrepareCompressor*)
  int c4_slot_num = 2;
  int c128_slot_num = 1;
  int c4_layer_num_on_node = 0;
  int c128_layer_num_on_node = 0;
  int block_token_num = 0;

  // Cached at registration time; used directly by PrepareCompressor / PrepareIndices
  // to avoid map lookup + dynamic_cast on every forward step.
  CompressorSlotResource* slot_resource_ = nullptr;

  // Tracks which requests have already had their tail indices prepared
  // (used by PrepareTailIndices). Accessed exclusively from the execute thread,
  // therefore no locking needed. Stale entries are lazily pruned in
  // PrepareCompressor by checking whether the slot still exists.
  std::unordered_set<int64_t> tail_prepared_req_ids_;

  // Allocates all tensors and initialises slot management.
  // No-op when dsv4_attn is nullptr.
  void Init(const RuntimeConfig& runtime_config, int layer_num_on_node, int layer_start_on_node,
            std::shared_ptr<BaseModelCacheLayout> block_cache_layout);
};

// MQA-specific shared tensors and persistent cross-batch state.
// Pre-allocated once at model startup; shared tensors serve as the backing store
// from which per-batch MqaAttentionMeta tensor views are sliced.
struct MqaSharedAttentionMeta {
  // Kernel-defined layout constants (tightly coupled to flash_sparse_mla kernel)
  static constexpr size_t kSwaSize = 128;
  static constexpr size_t kC4Ratio = C4IndexerSharedAttentionMeta::kC4Ratio;
  static constexpr size_t kC128Ratio = 128;
  static constexpr size_t kTopkBlockSize = 64;  // FlashMLA kernel performs block-style index reads
  static_assert(kSwaSize % kTopkBlockSize == 0, "kSwaSize must be a multiple of kTopkBlockSize");
  static constexpr size_t kFallbackWriteAllThreshold = 9;  // for compressor kernel

  // Pre-allocated backing tensors (per-batch views are sliced from these)
  Tensor raw_out_loc_tensor;         // DEVICE, INT32, [max_token_num]
  Tensor swa_block_indices_tensor;   // DEVICE, INT32, [max_token_num, kSwaSize]
  Tensor c128_block_indices_tensor;  // DEVICE, INT32, [max_token_num, aligned_max_c128_seq_len]
  Tensor c128_topk_lengths_tensor;   // DEVICE, INT32, [max_batch_size]

  // DCP+MTP/DSpark split-meta cache: AttentionMetaCreator::BuildAttentionMetas splits one
  // multi-token verify request into N single-token page_metas sharing the same ForwardRequest*,
  // each calling PrepareMqaPaged once (k = 0, 1, ..., N-1, in order -- see
  // dcp_mtp_token_index's doc comment). PrepareOutLoc and PrepareBlockIndicesAndTopkLengths each
  // need to produce N rows of data from ONE kernel/host computation over the request's full
  // extend range (the kernel needs the WIDE view to build each row's noncausal window against
  // every sibling position -- see PrepareBlockIndicesAndTopkLengths's comment), then let every
  // one of the N split calls slice out its own row. Without this cache, split call k naively
  // re-ran the full computation and advanced the shared tensors' write cursor by N again, so N
  // calls advanced the cursor by N^2 instead of N -- overflowing swa_block_indices_tensor/
  // c128_block_indices_tensor/c128_global_positions_tensor/raw_out_loc_tensor once total
  // decode-step rows exceeded max_token_num (see memory
  // project_cp_pcp_verification_checklist.md §42.0).
  //
  // Two independent req-pointer keys (not one): PrepareOutLoc and PrepareBlockIndicesAndTopkLengths
  // are called back-to-back for the SAME split group but are functionally unrelated computations
  // over independent backing tensors -- sharing one key would make the second function's k=0 call
  // (for a request PrepareOutLoc already cached) wrongly believe it, too, has cached data.
  // Cleared every step by ResetCursor(); a stale pointer from a prior step could otherwise alias a
  // freshly-allocated ForwardRequest at the same address.
  const void* out_loc_split_cache_req_ = nullptr;
  Tensor out_loc_split_cache_;
  const void* block_indices_split_cache_req_ = nullptr;
  Tensor block_indices_split_cache_swa_;
  Tensor block_indices_split_cache_c128_;
  Tensor block_indices_split_cache_c128_global_;
  // c128_topk_lengths_tensor is per-REQUEST (one value, not one per split row), so k=0's call
  // already wrote the single correct value for this request; later calls just reuse it as-is
  // (no row-narrowing needed, unlike the three tensors above).
  Tensor block_indices_split_cache_topk_lengths_;
  // Non-contiguous SWA buffer region: ReserveSwaBufferRegion/PrepareSwaCopyLists must run ONCE per
  // request per step (k=0 of a DCP+MTP/DSpark split group), not once per split call -- every one
  // of the N split calls shares the same req (same kv_cached_token_num/seq_len), so calling these
  // N times would (a) reserve N independent buffer regions, advancing swa_buffer_cursor by N times
  // the real requirement, and (b) queue N redundant sets of pre/post-copy D2D transfers that all
  // target the SAME pool address (PrepareSwaCopyLists's post-copy condition depends only on the
  // request's kv_cached_token_num/seq_len, identical across all N calls) -- a race whose winner
  // depends on GPU scheduling order, producing the DCP+DSpark non-deterministic divergence tracked
  // in memory project_cp_pcp_verification_checklist.md §52.0. Calls k=1..N-1 reuse k=0's
  // swa_buffer_region_start and skip the D2D queuing entirely (mqa_meta.has_non_contiguous_swa
  // stays true so PrepareOutLoc/PrepareBlockIndicesAndTopkLengths's buffer-relative math is still
  // exercised, just without re-reserving or re-queuing).
  const void* swa_buffer_split_cache_req_ = nullptr;
  int swa_buffer_split_cache_region_start_ = 0;

  // tile_scheduler_metadatas (one entry per q_seq_len [1..threshold], plus one extra for flash prefill)
  std::vector<Tensor> c4_tile_scheduler_metadatas;
  std::vector<Tensor> c128_tile_scheduler_metadatas;
  Tensor c4_num_splits_tensor;    // DEVICE, INT32, [max_batch_size + 1 + decode_token_num_threshold]
  Tensor c128_num_splits_tensor;  // DEVICE, INT32, [max_batch_size + 1 + decode_token_num_threshold]

  // Shared tensors accessed directly by attention modules
  // layer_swa_kv_cache_ptr_tensor layout:
  //   slot 0       : device_block_num (int64)
  //   slot 1       : swa_block_size   (int64)
  //   slot 2..2+N-1: per-layer SWA base ptr (void*)
  Tensor layer_swa_kv_cache_ptr_tensor;  // HOST, INT64, [2 + layer_num_on_node]
  Tensor c4_block_indices_tensor;        // DEVICE, INT32, [max_token_num, index_topk] — written by C4 Indexer
  // DCP scratch tensors for cross-rank top-K merge (allocated only when dcp_size > 1).
  Tensor dcp_raw_topk_indices_tensor;       // DEVICE, INT32, [max_token_num, index_topk] — local logical positions
  Tensor dcp_local_topk_scores_tensor;      // DEVICE, FP32,  [max_token_num, index_topk] — scores for the above
  Tensor dcp_global_topk_positions_tensor;  // DEVICE, INT32, [max_token_num, index_topk] — MergeDcpTopK output
  // Global logical c128 chunk ids, one column per chunk. Distinct from c128_block_indices_tensor, which
  // holds physical slots: the DCP read path needs logical ids so it can filter by chunk ownership and
  // convert to local slots downstream.
  Tensor c128_global_positions_tensor;  // DEVICE, INT32, [max_token_num, aligned_max_c128_seq_len]
  // Allocation is decided once in Init; ResetCursor zeroes the row cursor each batch, so this flag
  // (not GetElementNumber) is what distinguishes "not allocated" from "cursor at zero".
  bool c128_global_positions_allocated = false;
  // tail tensor layout:
  //   slot 0     : device_block_num (int64)
  //   slot 1..N-1: per-layer tail base ptr (void*)
  Tensor layer_tail_attn_cache_ptr_tensor;     // HOST, INT64, [1 + layer_num_on_node]
  Tensor layer_tail_indexer_cache_ptr_tensor;  // HOST, INT64, [1 + layer_num_on_node]

  // SWA cache buffer for non-contiguous SWA block support.
  // Provides a contiguous block space that mirrors the pool layout, used when
  // any flash request has non-contiguous swa_kv_cache_block_idx_offsets.
  Tensor swa_cache_buffer;                   // DEVICE, UINT8, [swa_buffer_num_blocks * per_layer_swa_block_size]
  Tensor layer_swa_cache_buffer_ptr_tensor;  // HOST, INT64, [2 + layer_num_on_node] (same layout as
                                             //   layer_swa_kv_cache_ptr_tensor but pointing into buffer)
  int swa_buffer_num_blocks = 0;
  int per_layer_swa_block_size = 0;  // = swa_block_size / layer_num_on_node; stride per buffer slot

  // Step-scoped cursor into swa_cache_buffer: the next free slot. One batch step can invoke
  // PrepareMqaFlash once AND PrepareMqaPaged once per page_meta bucket (q_seq_len-sorted decode
  // groups, or one bucket per MTP token under DCP) -- each call reserves its own disjoint slice of
  // the shared buffer by reading and advancing this cursor (see ReserveSwaBufferRegion in
  // deepseek_v4_mqa_builder.cpp), so two meta groups in the same step never alias the same
  // physical slots. Previously each call independently started counting from slot 0, so a flash
  // group and a paged bucket (or two paged buckets) processed in the same step silently wrote
  // their SWA K/V into the same buffer bytes, corrupting one request's context with another's.
  // Reset to 0 once per step in ResetCursor(), before any Prepare* call for that step.
  int swa_buffer_cursor = 0;

  // Backing device tensors for BatchMemoryD2D addr lists (per-batch views sliced from these).
  Tensor swa_pre_copy_src_tensor;  // DEVICE, UINT64, [swa_buffer_num_blocks]
  Tensor swa_pre_copy_dst_tensor;
  Tensor swa_post_copy_src_tensor;
  Tensor swa_post_copy_dst_tensor;

  // Scratch tensors for the per-meta InvokePrepareDsv4MqaMeta GPU kernel.
  Tensor cu_extend_lens_tensor;                 // DEVICE, INT32, [max_batch_size + 1]
  Tensor cu_prefix_lens_tensor;                 // DEVICE, INT32, [max_batch_size + 1]
  Tensor swa_prefix_tail_block_indices_tensor;  // DEVICE, INT32, [max_batch_size, kSwaSize]
  std::vector<int> cu_extend_lens_host;
  std::vector<int> cu_prefix_lens_host;
  std::vector<int> swa_prefix_tail_block_indices_host;

  // Configuration (set by Init, read-only during Prepare*)
  int layer_num_on_node = 0;
  int swa_block_size = 0;
  int block_token_num = 0;

  // Persistent cross-batch state: SWA / tail base addresses are resolved eagerly at executor
  // startup via ResolveSwaBasePointers (no longer on first Prepare).
  bool layer_kv_cache_ptr_initialized = false;

  // Allocates all tensors and initialises configuration. No-op when dsv4_attn is nullptr.
  void Init(const RuntimeConfig& runtime_config, int layer_num_on_node, int rank,
            std::shared_ptr<BaseModelCacheLayout> block_cache_layout);

  // Resets shared tensor write cursors before each batch.
  void ResetCursor();

  // Resolves SWA pool base addresses eagerly: converts the per-layer offsets written by Init()
  // in layer_swa_kv_cache_ptr_tensor (slots 2..2+N-1), layer_tail_attn_cache_ptr_tensor and
  // layer_tail_indexer_cache_ptr_tensor (slots 1..N) into absolute pointers (pool_base + offset),
  // and fills slot 0 of all three tables with pool_block_num. Must be called once at executor
  // startup, before any forward uploads the meta to device — KV-write paths that bypass
  // PrepareMqa (e.g. DSpark InjectKV) dereference these pointers unconditionally. A second call
  // is a contract violation (in-place offset→pointer conversion is not reversible).
  // pool_base: base address of this rank's SWA device block pool (block 0 of the allocator).
  // pool_block_num: number of device blocks in the pool.
  Status ResolveSwaBasePointers(const void* pool_base, int64_t pool_block_num);
};

// Eagerly resolves MQA SWA base pointers on every ModelInput slot's shared attention meta.
Status ResolveMqaSwaBasePointers(ForwardingContext* forwarding_context,
                                 const std::shared_ptr<BlockAllocatorManager>& swa_block_allocator_manager);

// Compressor-specific per-batch attention input tensors.
// Each tensor is a view sliced from CompressorSharedAttentionMeta's backing tensors.
struct CompressorAttentionMeta {
  // Requests handled by this path (flash or paged) for this dp group.
  // Populated by PrepareCompressor(); uses its own IsPaged routing, which differs from
  // FlashAttentionMeta::dp_reqs (standard kFlash routing). MTP decode requests
  // (q_seq_len > 1, kv_cached > 0) belong to flash_compressor but are kPage in standard routing.
  std::vector<const ForwardRequest*> dp_reqs;

  // Total input token count for this compressor path, i.e. sum of GetInputIdsLength()
  // over dp_reqs. Populated by PrepareCompressor(); used by compressor.cpp as the kv_score
  // slice boundary instead of model_input->dp_context_tokens / dp_decode_tokens.
  size_t dp_tokens = 0;

  // Tensor views of the shared backing tensors
  Tensor c4_indices_tensor;
  Tensor c128_indices_tensor;
  Tensor c4_indices_bundle_tensor;
  Tensor c128_load_indices_tensor;
  Tensor c4_indices_prev_tensor;
  Tensor seq_lens_tensor;
  Tensor extend_lens_tensor;
  Tensor c4_out_loc_tensor;
  Tensor c128_out_loc_tensor;

  // Persistent host staging vectors (must outlive async H2D memcpy)
  std::vector<int> c4_indices_host;
  std::vector<int> c128_indices_host;
  std::vector<int> c4_indices_bundle_host;
  std::vector<int> c128_load_indices_host;
  std::vector<int> c4_indices_prev_host;
  std::vector<int> seq_lens_host;
  std::vector<int> extend_lens_host;
  std::vector<int> c4_out_loc_host;
  std::vector<int> c128_out_loc_host;

  void Reset() {
    dp_reqs.clear();
    dp_tokens = 0;
    c4_indices_host.clear();
    c128_indices_host.clear();
    c4_indices_bundle_host.clear();
    c128_load_indices_host.clear();
    c4_indices_prev_host.clear();
    seq_lens_host.clear();
    extend_lens_host.clear();
    c4_out_loc_host.clear();
    c128_out_loc_host.clear();
  }
};

// MQA-specific per-batch attention input tensors.
// Each tensor is a view sliced from MqaSharedAttentionMeta's backing tensors.
// dp_reqs / q_seq_len / total_dp_input_ids_len are inherited from AttentionMeta (the parent
// FlashAttentionMeta / PagedAttentionMeta) and are NOT duplicated here.
struct MqaAttentionMeta {
  // Tensor views of the shared backing tensors
  Tensor raw_out_loc_tensor;
  Tensor swa_block_indices_tensor;
  Tensor c128_block_indices_tensor;
  Tensor c128_topk_lengths_tensor;
  // Only populated under DCP (dcp_size > 1); empty otherwise.
  Tensor c128_global_positions_tensor;

  // tile_scheduler_metadata & num_splits sliced from shared pool per batch
  Tensor c4_tile_scheduler_metadata;
  Tensor c128_tile_scheduler_metadata;
  Tensor c4_num_splits;
  Tensor c128_num_splits;

  // Persistent host staging vectors (must outlive async H2D memcpy)
  std::vector<int> raw_out_loc_host;

  // Non-contiguous SWA cache buffer support.
  // True when any request in this flash batch has non-contiguous swa_kv_cache_block_idx_offsets.
  bool has_non_contiguous_swa = false;
  // This meta group's reserved starting slot in MqaSharedAttentionMeta::swa_cache_buffer (see its
  // swa_buffer_cursor comment). Set once per PrepareMqaFlash/PrepareMqaPaged call by
  // ReserveSwaBufferRegion, before PrepareSwaCopyLists/PrepareOutLoc/PrepareBlockIndicesAndTopkLengths
  // run -- all three must start their own per-request slot accumulation from this same value.
  int swa_buffer_region_start = 0;
  // Device tensor views (sliced from MqaSharedAttentionMeta backing tensors) for BatchMemoryD2D.
  Tensor swa_pre_copy_src_tensor;  // pool blocks → buffer (historical SWA window)
  Tensor swa_pre_copy_dst_tensor;
  Tensor swa_post_copy_src_tensor;  // buffer → pool blocks (new tokens written this step)
  Tensor swa_post_copy_dst_tensor;
  // Host staging for the addr lists above (must outlive H2D memcpy in PrepareMqaFlash).
  std::vector<uint64_t> swa_pre_copy_src_host;
  std::vector<uint64_t> swa_pre_copy_dst_host;
  std::vector<uint64_t> swa_post_copy_src_host;
  std::vector<uint64_t> swa_post_copy_dst_host;

  void Reset() {
    raw_out_loc_host.clear();
    has_non_contiguous_swa = false;
    swa_buffer_region_start = 0;
    // Drop last batch's views: a fresh Prepare* call re-slices them, and a flash-only or decode-only
    // batch must not leave a stale view pointing into another meta's rows.
    c128_global_positions_tensor = Tensor();
    swa_pre_copy_src_host.clear();
    swa_pre_copy_dst_host.clear();
    swa_post_copy_src_host.clear();
    swa_post_copy_dst_host.clear();
  }
};

// DeepSeekV4-specific shared attention tensors (standard + MLA/DSA/Compressor/MQA/C4Indexer).
struct DeepSeekV4SharedAttentionMeta : public StandardSharedAttentionMeta {
  MLASharedAttentionMeta mla;
  DSASharedAttentionMeta dsa;
  CompressorSharedAttentionMeta compressor;
  MqaSharedAttentionMeta mqa;
  C4IndexerSharedAttentionMeta c4_indexer;

  // TODO(临时方案): 实现 SharedAttentionMeta 的临时 getter 接口，见基类注释。
  MLASharedAttentionMeta* GetMLA() override { return &mla; }
  const MLASharedAttentionMeta* GetMLA() const override { return &mla; }
  DSASharedAttentionMeta* GetDSA() override { return &dsa; }
  const DSASharedAttentionMeta* GetDSA() const override { return &dsa; }
  MqaSharedAttentionMeta* GetMqa() override { return &mqa; }
  const MqaSharedAttentionMeta* GetMqa() const override { return &mqa; }
  IndexerSharedAttentionMeta* GetIndexer() override { return &c4_indexer; }
  const IndexerSharedAttentionMeta* GetIndexer() const override { return &c4_indexer; }
};

// DeepSeekV4-specific flash (prefill) attention input.
struct DeepSeekV4FlashAttentionMeta : public FlashAttentionMeta {
  MLAAttentionMeta mla;
  DSAAttentionMeta dsa;
  CompressorAttentionMeta compressor;
  MqaAttentionMeta mqa;
  C4IndexerAttentionMeta c4_indexer;

  // TODO(临时方案): 实现 AttentionMeta 的临时 getter 接口，见基类注释。
  MLAAttentionMeta* GetMLA() override { return &mla; }
  const MLAAttentionMeta* GetMLA() const override { return &mla; }
  DSAAttentionMeta* GetDSA() override { return &dsa; }
  const DSAAttentionMeta* GetDSA() const override { return &dsa; }
  IndexerAttentionMeta* GetIndexer() override { return &c4_indexer; }
  const IndexerAttentionMeta* GetIndexer() const override { return &c4_indexer; }
};

// DeepSeekV4-specific paged (decode) attention input.
struct DeepSeekV4PagedAttentionMeta : public PagedAttentionMeta {
  MLAAttentionMeta mla;
  DSAAttentionMeta dsa;
  CompressorAttentionMeta compressor;
  MqaAttentionMeta mqa;
  C4IndexerAttentionMeta c4_indexer;

  // TODO(临时方案): 实现 AttentionMeta 的临时 getter 接口，见基类注释。
  MLAAttentionMeta* GetMLA() override { return &mla; }
  const MLAAttentionMeta* GetMLA() const override { return &mla; }
  DSAAttentionMeta* GetDSA() override { return &dsa; }
  const DSAAttentionMeta* GetDSA() const override { return &dsa; }
  IndexerAttentionMeta* GetIndexer() override { return &c4_indexer; }
  const IndexerAttentionMeta* GetIndexer() const override { return &c4_indexer; }
};

}  // namespace ksana_llm
