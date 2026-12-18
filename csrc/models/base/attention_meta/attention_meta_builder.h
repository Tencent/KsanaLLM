/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/context.h"
#include "configure/schedule_config_parser.h"
#include "device/device_utils.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/dsa_shared_attention_meta.h"
#include "models/base/attention_meta/mla_shared_attention_meta.h"
#include "models/base/base_model.h"
#include "models/base/base_model_config.h"

namespace ksana_llm {

struct StandardSharedAttentionMeta;  // forward declaration for SharedAttentionMeta::GetStandard()
struct MqaSharedAttentionMeta;       // forward declaration for SharedAttentionMeta::GetMqa()
struct MqaV41SharedAttentionMeta;    // forward declaration for SharedAttentionMeta::GetMqaV41()
struct IndexerSharedAttentionMeta;   // forward declaration for SharedAttentionMeta::GetIndexer()
struct KpoolSharedAttentionMeta;     // forward declaration for SharedAttentionMeta::GetKpool()

struct AttentionBuilderConfig {
  const BaseModelConfig& model_config;
  const RuntimeConfig& runtime_config;
  bool enable_blocked_multi_token_forwarding_kv = false;
  bool use_flashinfer_for_decode = false;
  int rank = 0;
  int layer_num_on_node = 0;
  int block_size = 0;
  const std::vector<std::string>& kv_cache_types;
  const std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>>& kv_cache_layer_offsets;
  size_t attn_dp_group_id = 0;
  int attn_dp_rank_id = 0;
  std::shared_ptr<Context> context;
  Event& kvcache_offset_event;
  Event& rotary_embedding_event;
  RunMode run_mode = RunMode::kMain;
  bool xpu_graph_mode = false;
  Tensor* graph_rotary_pos_buf_ptr = nullptr;
  // Updated by ForwardingContext while cudaStream capture is active.
  bool graph_capturing = false;
  int cp_size = 1;
  int cp_rank = 0;
  // Layers packed into the "kv-cache" block. Includes MTP nextn; excludes EAGLE3 Draft.
  // Zero keeps callers that only set layer_num_on_node on the execution count.
  int layer_num_per_block = 0;
  size_t draft_block_size = 0;
  std::vector<KvCacheLayerOffsets> draft_kv_cache_layer_offsets;
  // KV/SWA block allocator group/rank id: rank/attn_tensor_parallel_size and rank%attn_tensor_parallel_size.
  // Under KLLM_PCP_OPT_8CARD_DP these stay node-wide (rank/8, rank%8) while attn_dp_group_id/attn_dp_rank_id
  // narrow to the request-routing DP group (rank/4, rank%4); block allocators must use these. Kept at the
  // end (with defaults) so positional aggregate initializers that stop before these fields stay valid.
  size_t kv_block_group_id = 0;
  int kv_block_rank_id = 0;
  // An optional backend policy for fixed decode table width and valid page padding.
  size_t (*decode_block_table_bucket)(size_t) = nullptr;
  // Optional physical page stride supplied by hybrid cache layouts. Zero preserves legacy geometry.
  size_t kv_cache_block_stride_in_pages = 0;
  // Unit of ForwardRequest::atb_kv_cache_base_blk_ids; converted when the physical geometry differs.
  size_t external_kv_cache_block_stride_in_pages = 0;
};

// Empty base class for all shared attention meta objects.
//
// TODO(临时方案): GetStandard/GetMLA/GetDSA 是替代 AsStandardShared/AccessMLAShared/AccessDSAShared
// 的临时接口，避免后者对内存布局的强假设（UB 风险）。正式方案应在类型体系完成重构后统一清理。
// 调用方可直接解引用返回指针，无需判空（调用方明确自身使用的派生类型）。
struct SharedAttentionMeta {
  virtual ~SharedAttentionMeta() = default;

  virtual StandardSharedAttentionMeta* GetStandard() { return nullptr; }
  virtual const StandardSharedAttentionMeta* GetStandard() const { return nullptr; }
  virtual MLASharedAttentionMeta* GetMLA() { return nullptr; }
  virtual const MLASharedAttentionMeta* GetMLA() const { return nullptr; }
  virtual DSASharedAttentionMeta* GetDSA() { return nullptr; }
  virtual const DSASharedAttentionMeta* GetDSA() const { return nullptr; }
  virtual MqaSharedAttentionMeta* GetMqa() { return nullptr; }
  virtual const MqaSharedAttentionMeta* GetMqa() const { return nullptr; }
  virtual MqaV41SharedAttentionMeta* GetMqaV41() { return nullptr; }
  virtual const MqaV41SharedAttentionMeta* GetMqaV41() const { return nullptr; }
  virtual IndexerSharedAttentionMeta* GetIndexer() { return nullptr; }
  virtual const IndexerSharedAttentionMeta* GetIndexer() const { return nullptr; }
  virtual KpoolSharedAttentionMeta* GetKpool() { return nullptr; }
  virtual const KpoolSharedAttentionMeta* GetKpool() const { return nullptr; }

  // 每步下发的 forward 类型（主 forward / MTP 草稿步 / …）：只有需要它的模型 override。
  virtual void SetRunMode(RunMode) {}
};

// Shared attention tensors and reusable host scratch buffers owned by ModelInput.
struct StandardSharedAttentionMeta : public SharedAttentionMeta {
  Tensor input_length;
  Tensor kv_list;
  Tensor eagle3_draft_kv_list;
  Tensor kv_cache_offset;
  Tensor rotary_embedding_pos;
  Tensor rotary_embedding_mask;
  Tensor block_table;
  Tensor eagle3_draft_block_table;

  // Static backing capacity in elements; survives per-step shape = {0} cursor resets.
  size_t block_table_capacity = 0;
  size_t eagle3_draft_block_table_capacity = 0;
  // Non-owning Tensor::GetView slices from earlier buckets in a multi-bucket step do not retain
  // the backing Tensor's reference_; if an eager fallback growth replaces backing at offset > 0,
  // the old backing Tensor is held here until EnsureBlockTableCapacity sees offset == 0 on a subsequent step.
  std::vector<Tensor> retired_block_tables;
  std::vector<Tensor> retired_draft_block_tables;

  // Scratch for context parallelism: CpCoordinator::PartitionZigzag's cp_reverse_index for the
  // whole dp batch, uploaded once per step by PrepareCpLocalPositions and viewed by every
  // FlashAttentionMeta (see FlashAttentionMeta::token_reverse_index). Allocated unconditionally,
  // like rotary_embedding_pos, since it stays unused (and cheap) when cp_size == 1.
  Tensor cp_token_reverse_index;

  // Full-sequence rotary positions [prefill_full | decode] for consumers that operate on the
  // replicated full sequence under CP (e.g. DSpark InjectKV writing into each rank's SWA KV
  // pool), whereas `rotary_embedding_pos` holds only this rank's local zigzag prefill positions
  // when attn_cp_size > 1.
  Tensor cp_full_rotary_embedding_pos;
  std::vector<int64_t> cp_full_rotary_pos_host;

  // One group-major decode layout per input slot, shared by routing and output merges.
  Tensor decode_group_reverse_index;
  std::vector<int> decode_group_reverse_index_host;
  std::vector<int> decode_group_offsets_host;
  size_t decode_group_max_tokens = 0;
  size_t decode_group_token_capacity = 0;

  // CP indices into the full packed hidden input: [zigzag prefill | this group's decode].
  // DeepSeekV41DecoderLayer::ForwardAttention gathers both ranges with ScatterToLocal in mixed CP batches.
  // FlashAttentionMeta views the prefill range; paged metas do not consume separate index views.
  Tensor cp_local_abs_positions;
  // Host backing keeps its capacity shape; per-step metas take views of the written rows.
  Tensor cp_local_abs_positions_host;
  // Zigzag-split flash queries, build slots and the KV reverse index, then bind the flash row views.
  // Append decode indices only for V4.1 mixed batches, whose decoder consumes the shared tensor directly.
  // No-op when CP is disabled.
  void PrepareCpLocalPositions(FlashAttentionMeta& flash, const std::vector<std::unique_ptr<PagedAttentionMeta>>& pages,
                               const AttentionBuilderConfig& config);

  Tensor layer_kv_cache_ptr;
  Tensor eagle3_draft_layer_kv_cache_ptr;
  bool layer_kv_cache_ptr_initialized = false;

  Tensor dp_flexible_rotary_embedding_mask;
  Tensor dp_src_flexible_rotary_embedding_pos;
  Tensor dp_dst_flexible_rotary_embedding_pos;
  Tensor dp_dst_flexible_kv_cache_tensor;
  Tensor dp_src_flexible_kv_cache_tensor;
  Tensor dp_dst_flexible_token_idx_tensor;
  Tensor dp_src_flexible_token_idx_tensor;
  Tensor dp_flexible_offset_uint64_tensor;

  std::vector<int> input_length_host;

  // KUNLUN: persistent decode rotary staging buffers (avoid per-step allocation +
  // keep source alive past async H2D since KUNLUN drops the host sync in decode path).
  std::vector<int64_t> decode_rotary_pos_host;
  std::vector<int64_t> decode_rotary_mask_ones;
  // Dedicated decode all-ones mask. Prefill writes non-ones into rotary_embedding_mask, so decode
  // cannot reuse that buffer; this one is filled once and viewed every decode step.
  Tensor decode_rotary_mask_ones_device;
  bool decode_rotary_mask_ones_ready = false;

  // Last decode step's host copies. Device +1 when each entry is previous+1
  // (true decode, 1 token/req). First step / batch change still H2D.
  std::vector<int> decode_input_length_cache;
  std::vector<int64_t> decode_rotary_pos_cache;

  StandardSharedAttentionMeta* GetStandard() override { return this; }
  const StandardSharedAttentionMeta* GetStandard() const override { return this; }
};

namespace attention_meta_builder_detail {

// Reuses preallocated storage. Offsets is pre-sized to the routing group count;
// successful outputs contain group starts and a de-padding map. Outputs are unspecified on failure.
Status BuildDecodeGroupMergeHost(const std::vector<ForwardRequest>& requests, size_t token_capacity,
                                 std::vector<int>& offsets, std::vector<int>& reverse_index, size_t& max_group_tokens);

// Upper-bounds the KV block-ID columns a single request may hold across prefill and speculative
// decode lookahead (including independent input/draft block rounding in CacheManager and XPU Graph
// fixed model-context width), without multiplying by batch size. Shared by ModelInput and
// AttentionMetaCreator so all block tables use a single source of truth.
inline size_t ComputeMaxBlocksPerSeq(const BaseModelConfig& model_config, const RuntimeConfig& runtime) {
  const size_t block_token_num = runtime.attn_backend_config.block_token_num;
  if (block_token_num == 0) {
    return 0;
  }
  const size_t prefill_blocks = (runtime.max_seq_len + block_token_num) / block_token_num +
                                DivRoundUp(runtime.spec_extra_kv_tokens, block_token_num);
  // Decode block reservation (GetMaxRequiredTokenNum) adds next-step extra_token_capacity on top of
  // GetPlanningSequenceLen(), which already includes the inflight step's workload_multiplier:
  // - MTP / Eagle3 / DSpark each reserve 1x step_num for inflight + 1x step_num for next step = 2x.
  // - PTP reserves 2x ptp_step_num (verify + parallel placeholders) per step across inflight + next step = 4x.
  // - Trie speculative decoding bounds draft depth by TrieGenerator::kMaxDepth = 16.
  constexpr size_t kDecodeInflightAndNextStepMultiplier = 2;
  constexpr size_t kPtpDecodeInflightAndNextStepMultiplier = 4;
  constexpr size_t kMaxTrieSpeculativeDraftTokens = 16;
  const size_t ptp_steps = model_config.ptp_step_num;
  const size_t dspark_steps =
      model_config.dspark != nullptr ? static_cast<size_t>(model_config.dspark->dspark_block_size) : 0;
  const size_t decode_lookahead = std::max(
      {size_t{0}, kDecodeInflightAndNextStepMultiplier * runtime.mtp_step_num,
       kDecodeInflightAndNextStepMultiplier * runtime.eagle3_step_num,
       kDecodeInflightAndNextStepMultiplier * dspark_steps, kPtpDecodeInflightAndNextStepMultiplier * ptp_steps,
       runtime.enable_speculative_decoding ? kMaxTrieSpeculativeDraftTokens : size_t{0}});
  size_t max_blocks_per_seq =
      std::max(prefill_blocks, (runtime.max_seq_len + decode_lookahead + block_token_num) / block_token_num);
#ifdef ENABLE_KUNLUN
  const bool xpu_graph_mode = runtime.enable_cuda_graph && std::getenv("DISABLE_XPU_GRAPH") == nullptr;
  if (xpu_graph_mode && model_config.max_position_embeddings > 0) {
    const size_t xsglang_table_cols =
        (static_cast<size_t>(model_config.max_position_embeddings) + block_token_num) / block_token_num;
    max_blocks_per_seq = std::max(max_blocks_per_seq, xsglang_table_cols);
  }
#endif
  return max_blocks_per_seq;
}

// Static O(B) element capacity for StandardSharedAttentionMeta::block_table / eagle3_draft_block_table.
inline size_t GetStandardBlockTableCapacity(const BaseModelConfig& model_config, const RuntimeConfig& runtime) {
  return runtime.max_batch_size * ComputeMaxBlocksPerSeq(model_config, runtime);
}

// Static O(B) element capacity for DSASharedAttentionMeta::expanded_block_table across all backends.
// Returns 0 when max_blocks_per_seq == 0 or decode_token_num_threshold <= kMaxQueriesPerBlockTableRow:
// in that regime every paged bucket has q_len <= kMaxQueriesPerBlockTableRow and therefore
// expanded_batch_size == 1 (see AttentionMetaCreator::BuildAttentionMetas), so
// PrepareDSAExpandedBlockTable returns early without touching DSASharedAttentionMeta::expanded_block_table.
inline size_t GetDSAExpandedBlockTableCapacity(size_t max_blocks_per_seq, const RuntimeConfig& runtime,
                                               size_t max_token_num, size_t decode_token_num_threshold) {
  if (max_blocks_per_seq == 0 || decode_token_num_threshold <= DSAAttentionMeta::kMaxQueriesPerBlockTableRow) {
    return 0;
  }
  size_t max_expanded_rows_per_req = 1;
  constexpr size_t kMaxQueriesPerRow = DSAAttentionMeta::kMaxQueriesPerBlockTableRow;
  for (size_t q_len = 1; q_len <= decode_token_num_threshold; ++q_len) {
    const size_t queries_per_row = (q_len % kMaxQueriesPerRow == 0) ? kMaxQueriesPerRow : 1;
    max_expanded_rows_per_req = std::max(max_expanded_rows_per_req, q_len / queries_per_row);
  }
  size_t max_rows = runtime.max_batch_size * max_expanded_rows_per_req;
  if (runtime.separate_prefill_decode && max_token_num > max_rows) {
    max_rows = max_token_num;
  }
  return max_rows * max_blocks_per_seq;
}

int32_t ConvertKvCacheBlockId(int32_t block_id, size_t source_stride, size_t destination_stride);

void PrepareKVCacheBlocks(StandardAttentionMeta& meta, StandardSharedAttentionMeta& shared_meta,
                          const AttentionBuilderConfig& config);

// Ensures backing has room for [offset, offset + elements): logs a warning and grows in eager mode,
// or fails fast if graph capture / XPU graph pins device addresses.
void EnsureBlockTableCapacity(Tensor& backing, size_t& capacity, std::vector<Tensor>& retired, size_t offset,
                              size_t elements, const AttentionBuilderConfig& config, const char* table_name);

// Initializes shared cache bases without allocating or uploading a per-request block table.
void PrepareLayerKVCachePointers(const StandardAttentionMeta& meta, StandardSharedAttentionMeta& shared_meta,
                                 const AttentionBuilderConfig& config, int layer_kv_cache_ptr_layer_factor,
                                 int layer_kv_cache_ptr_kv_factor);

// Prepares the block table and layer_kv_cache_ptr for flashinfer / blocked-multi-token paths.
// layer_kv_cache_ptr_layer_factor: number of flat cache pages encoded per block slot (use 1 for DSA,
// layer_num_on_node for uniform layouts, or kv-cache layer_num_per_block when it differs from execution layers)
// layer_kv_cache_ptr_kv_factor: number of pointers per layer slot (1 for MLA, 2 for standard K+V)
void PrepareKVCacheBlockTable(StandardAttentionMeta& meta, StandardSharedAttentionMeta& shared_meta,
                              const AttentionBuilderConfig& config, int layer_kv_cache_ptr_layer_factor,
                              int layer_kv_cache_ptr_kv_factor);

// Capacity of the shared kv_cache_offset buffer, used by AttentionMetaCreator allocation.
//
// kNextN verify buckets accumulate (bucket_size = reqs+1) into this buffer within ONE
// BuildModelInput; the verify group can hold up to max_batch_size * threshold rows (one row
// per draft position per decode request), plus one offset slot per bucket (<= threshold+1
// distinct q values). The old formula max_batch_size + 1 + threshold only covered a single
// bucket, so a large kNextN verify group overflowed it.
inline size_t GetKVCacheOffsetCapacity(const RuntimeConfig& runtime_config) {
  const size_t decode_token_num_threshold = GetDecodeTokenNumThreshold();
  return runtime_config.max_batch_size * (decode_token_num_threshold + 1) + decode_token_num_threshold + 1;
}

}  // namespace attention_meta_builder_detail

}  // namespace ksana_llm
