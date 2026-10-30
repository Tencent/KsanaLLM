/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <vector>

#include "runtime/forward_request.h"
#include "utils/tensor.h"
#ifdef ENABLE_CUDA
#  include "kernels/nvidia/deepseek_deepgemm_wrapper.h"
#endif

namespace ksana_llm {

struct MLAAttentionMeta;
struct DSAAttentionMeta;
struct IndexerAttentionMeta;
struct KpoolAttentionMeta;

// Minimal base class for all attention input types.
// Holds only the per-batch control fields that every attention path shares.
// Model-specific tensor fields (MLA / DSA) live in MLAAttentionMeta / DSAAttentionMeta
// on DeepSeek model derived types; use GetMLA / GetDSA to reach them.
//
// TODO(临时方案): GetMLA/GetDSA 是替代旧内存布局转换的临时接口，
// 避免后者对派生类型字段顺序的强假设。正式方案应在类型体系完成重构后统一清理。
// 调用方可直接解引用返回指针，无需判空（调用方明确自身使用的派生类型）。
struct AttentionMeta {
  AttentionMeta() = default;
  AttentionMeta(AttentionMeta&&) = default;
  AttentionMeta& operator=(AttentionMeta&&) = default;
  // Disable the time-consuming copy
  AttentionMeta(const AttentionMeta&) = delete;
  AttentionMeta& operator=(const AttentionMeta&) = delete;

  virtual ~AttentionMeta() = default;

  virtual MLAAttentionMeta* GetMLA() { return nullptr; }
  virtual const MLAAttentionMeta* GetMLA() const { return nullptr; }
  virtual DSAAttentionMeta* GetDSA() { return nullptr; }
  virtual const DSAAttentionMeta* GetDSA() const { return nullptr; }
  virtual IndexerAttentionMeta* GetIndexer() { return nullptr; }
  virtual const IndexerAttentionMeta* GetIndexer() const { return nullptr; }
  virtual KpoolAttentionMeta* GetKpool() { return nullptr; }
  virtual const KpoolAttentionMeta* GetKpool() const { return nullptr; }

  std::vector<ForwardRequest*> dp_reqs;

  size_t q_seq_len = 0;
  size_t expanded_batch_size = 1;
  size_t total_dp_input_ids_len = 0;

  void Reset() {
    dp_reqs.clear();
    q_seq_len = 0;
    expanded_batch_size = 1;
    total_dp_input_ids_len = 0;
  }
};

// MLA-specific per-batch attention input tensors.
struct MLAAttentionMeta {
  Tensor tile_scheduler_metadata;
  Tensor num_splits;
  // DCP only (dcp_size > 1): the tile scheduler metadata for a decode step run at the DCP-expanded
  // head count (head_num_per_tp * dcp_size). FlashMLA recomputes num_sm_parts from the num_heads it
  // is called with, so this must be a table generated for exactly that head count -- reusing the
  // regular tile_scheduler_metadata above (generated for head_num_per_tp) is undefined. Never read
  // when dcp_size <= 1; see MLASharedAttentionMeta::Init / PrepareFlashMla.
  Tensor dcp_tile_scheduler_metadata;
};

// DSA-specific per-batch attention input tensors.
struct DSAAttentionMeta {
#ifdef ENABLE_CUDA
  static constexpr int kMaxQueriesPerBlockTableRow = nvidia::kDeepGemmMaxQSeqLen;
#else
  static constexpr int kMaxQueriesPerBlockTableRow = 1;
#endif

  Tensor paged_schedule_meta;
  Tensor store_out_loc;
  Tensor expanded_block_table;
};

// Standard tensor fields shared by both flash (prefill) and paged (decode) paths.
struct StandardAttentionMeta : public AttentionMeta {
  // Tensors in input_meta are views of the shared pool tensors in ModelInput.
  // Their shape is used to locate the offset of each input_meta in the shared tensors.
  Tensor input_length;
  Tensor kv_list;
  // One-layer K/V pointer list backed by the independent EAGLE3 Draft pool.
  Tensor eagle3_draft_kv_list;
  Tensor kv_cache_offset;
  Tensor rotary_embedding_pos;
  Tensor rotary_embedding_mask;
  Tensor block_table;
  Tensor eagle3_draft_block_table;
  // Host copies of the tensors above, filled when the meta is built. Decode reads
  // these instead of synchronizing the compute stream to copy them back.
  std::vector<int32_t> input_length_host;
  std::vector<int32_t> block_table_host;
  // DCP (Decode Context Parallelism) only, flash/prefill path: per-token index into dp_reqs (i.e.
  // which request each row of a multi-request flash batch belongs to), int32, shape {total
  // tokens}. block_table has one row per REQUEST (see attention_meta_builder.cpp's
  // PrepareKVCacheBlockTable), but InvokeFilterDcpTopKToLocalSlots indexes block_table one row per
  // TOKEN -- for decode that's the same thing (one token per request per step), but a flash batch
  // concatenates many tokens per request, so this array lets the kernel look up "which request's
  // block_table row does this token belong to" instead of assuming row==token index. Built by
  // StandardFlashAttentionMetaBuilder::PrepareFlashRotary alongside rotary_embedding_pos, in
  // dp_reqs iteration order (so row i here matches block_table row i). Unpopulated for the paged
  // (decode) path, which never needs it.
  Tensor dcp_batch_indices;
};

// Attention input for the flash (prefill) path.
struct FlashAttentionMeta : public StandardAttentionMeta {
  // Whether this prefill batch will populate the kv-cache tensors.
  bool use_cache = true;

  // Context parallelism splits a request's query over the cp ranks while the kv cache stays
  // replicated, so neither the rope positions nor the causal extent of the local query can be
  // derived from the request alone any more. Both vectors below stay empty when cp_size == 1 and
  // consumers then keep their existing per-request derivation.
  //
  // Absolute position, inside its own sequence, of every locally-owned token, concatenated over
  // dp_reqs in order. local_abs_position_offsets holds the dp_reqs.size() + 1 prefix sums used to
  // slice it per request.
  std::vector<int> local_abs_positions;
  std::vector<int> local_abs_position_offsets;

  // CpCoordinator::PartitionZigzag's per_rank_actual_token value (identical across ranks): every
  // rank's local row count, padded up to the largest rank's, for this step's dp batch. A batch mixing
  // requests of different lengths makes each rank's raw local_abs_positions.size() diverge (zigzag
  // splits per-request, not per-batch), but ncclAllGather requires every rank to contribute the same
  // element count -- CpCommunicator::AllGatherKv/AllGatherHidden pad their local input up to this
  // count before the collective and rely on it to size the gathered (rank-major) output's per-rank
  // stride, matching PartitionZigzag's cp_reverse_index math. 0 when cp_size == 1.
  size_t cp_max_rank_tokens = 0;

  // View into StandardSharedAttentionMeta::cp_token_reverse_index for this step's dp batch:
  // CpCoordinator::PartitionZigzag's cp_reverse_index, uploaded once per step by
  // ModelInput::PrepareCpFlashSlots and shared by every layer's CpCommunicator::AllGatherKv call to
  // reorder the all-gathered KV from rank-major back to sequence-major absolute order. Unset when
  // cp_size == 1.
  Tensor token_reverse_index;

  // View into StandardSharedAttentionMeta::cp_local_abs_positions for this step's dp batch: the
  // int32 device mirror of local_abs_positions above, uploaded once per step by
  // ModelInput::PrepareCpFlashSlots. Used as a GatherFirstDimLayer index to select this cp_rank's
  // local rows back out of a full-sequence tensor -- see ForwardingContext::GetCpTrunkCommunicator.
  // Unset when cp_size == 1.
  Tensor local_abs_positions_dev;

  // One entry per flash slot. A cp request contributes two slots, its zigzag chunk pair, and each
  // slot only sees the causal prefix up to its own end, so extend/seq lengths differ between them.
  struct FlashSlot {
    size_t req_index = 0;  // index into dp_reqs
    int local_tokens = 0;  // query rows owned by this slot
    int causal_len = 0;    // kv rows visible to this slot; its last query row sees causal_len - 1
  };
  std::vector<FlashSlot> slots;

  // Per-slot (parallel to slots, same length; a direct lookup array, not a cu_seqlens-style prefix
  // sum) offsets consumed by FlashMlaAttentionLayer's chunk loop. MlaAttentionMetaBuilder's
  // PrepareChunkKV forces one slot per chunk under CP (a slot's causal window is a prefix of the
  // full sequence, not a disjoint range, so packing multiple slots into one varlen call would
  // require duplicating overlapping KV rows; one slot per chunk keeps each call's KV read a simple
  // contiguous prefix), so a chunk's slot count (slots[i].local_tokens / .causal_len) is read
  // directly off slots itself rather than by differencing consecutive offsets.
  // slot_q_offsets[i]: slot i's offset into the CP-local q_nope_rope_tensor / k_rope_buffer layout
  // (== running sum of slots[0..i).local_tokens).
  // slot_kv_offsets[i]: slot i's owning request's offset into the gathered full-sequence kv_buffer /
  // k_rope_buffer (== dp_input_offset's value for slots[i].req_index; a request's two slots repeat
  // the same value since both read from the same full-sequence KV, differing only in causal_len).
  std::vector<size_t> slot_q_offsets;
  std::vector<size_t> slot_kv_offsets;
};

// Attention input for the paged (decode) path.
struct PagedAttentionMeta : public StandardAttentionMeta {
  // DCP (decode-context-parallelism) write-batch compaction. Every rank in a DCP group reads KV
  // for the full decode batch every step (StandardAttentionMeta::input_length is substituted to
  // this rank's local dense KV length by PrepareInputLength when dcp_size > 1), but only the rank
  // that owns a request's newest token (global position % dcp_size == dcp_rank; see
  // ComputeDcpTokenOwnership in model_input.cpp) may write it into the paged cache -- every rank
  // writing it would each overwrite the same physical slot with a different token's KV.
  //
  // dcp_write_row_indices holds the row indices into dp_reqs (0-based) this rank owns this step.
  // dcp_write_cache_offset/dcp_write_input_length are the same rows gathered out of
  // kv_cache_offset/input_length -- exactly the (cache_offsets_ptr, context_lens_ptr) a
  // MlaPagedKVCacheCopy call restricted to batch_size == dcp_write_row_indices.shape[0] needs.
  // Views into StandardSharedAttentionMeta's same-named capacity tensors, sized to 0 rows (and
  // otherwise unused) when dcp_size == 1.
  Tensor dcp_write_row_indices;
  Tensor dcp_write_cache_offset;
  Tensor dcp_write_input_length;
  // When DCP and MTP are both active, BuildAttentionMetas splits one multi-token verify request
  // into N single-token metas (one per draft position). This field is the 0-based index of the
  // token being verified in this meta (-1 = normal single-token decode, no splitting).
  int dcp_mtp_token_index = -1;
};

}  // namespace ksana_llm
