/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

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
  // Decode-context-parallel group this rank belongs to; see ComputeDcpTokenOwnership in
  // model_input.cpp. 1/0 disables DCP-specific branches in the paged (decode) builders.
  int dcp_size = 1;
  int dcp_rank = 0;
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

  // Scratch for context parallelism: CpCoordinator::PartitionZigzag's cp_reverse_index for the
  // whole dp batch, uploaded once per step by ModelInput::PrepareCpFlashSlots and viewed by every
  // FlashAttentionMeta (see FlashAttentionMeta::token_reverse_index). Allocated unconditionally,
  // like rotary_embedding_pos, since it stays unused (and cheap) when cp_size == 1.
  Tensor cp_token_reverse_index;

  // Device mirror of FlashAttentionMeta::local_abs_positions (int32, GatherFirstDimLayer's expected
  // index dtype), uploaded once per step by ModelInput::PrepareCpFlashSlots and viewed by every
  // FlashAttentionMeta (see FlashAttentionMeta::local_abs_positions_dev). Used to select this
  // cp_rank's local rows back out of a full-sequence tensor (the inverse of token_reverse_index's
  // gather), e.g. after a CP-unaware ModelCommunicator collective has been run on the restored full
  // sequence -- see ForwardingContext::GetCpTrunkCommunicator.
  Tensor cp_local_abs_positions;

  // Capacity backing StandardAttentionMeta::dcp_batch_indices (see its doc comment). Built by
  // StandardFlashAttentionMetaBuilder::PrepareFlashRotary alongside rotary_embedding_pos, same
  // running-offset-view pattern, same per-token granularity. Allocated unconditionally (cheap, like
  // rotary_embedding_pos) and left unused when dcp_size == 1.
  Tensor dcp_batch_indices;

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

  // Capacity backing PagedAttentionMeta::dcp_write_row_indices/dcp_write_cache_offset/
  // dcp_write_input_length; same max_batch_size capacity and running-offset-view pattern as
  // input_length above, since a step's requests split across page_metas the same way. Allocated
  // unconditionally (cheap, like rotary_embedding_pos) and left at 0 rows when dcp_size == 1.
  Tensor dcp_write_row_indices;
  Tensor dcp_write_cache_offset;
  Tensor dcp_write_input_length;
  // H2D copy sources for the three tensors above. Must be persistent members, not locals inside
  // PrepareDcpWriteBatch: MemcpyAsync only enqueues the copy, so a stack vector would be destroyed
  // before the H2D stream actually reads from it.
  std::vector<int32_t> dcp_write_row_indices_host;
  std::vector<int32_t> dcp_write_cache_offset_host;
  std::vector<int32_t> dcp_write_input_length_host;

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

void PrepareKVCacheBlocks(StandardAttentionMeta& meta, StandardSharedAttentionMeta& shared_meta,
                          const AttentionBuilderConfig& config);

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
