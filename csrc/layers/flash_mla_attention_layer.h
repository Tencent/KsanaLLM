/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "layers/attention_layer.h"
#include "layers/gather_first_dim_layer.h"
#include "models/base/attention_meta/attention_meta.h"

namespace ksana_llm {

class CpCommunicator;

struct FlashMlaAttentionInputs {
  const Tensor* dp_input_offset;
  const Tensor* dp_input_offset_host;
  const Tensor* kv_list;
  const Tensor* dp_input_prefix;
  const Tensor* dp_prefill_q_offset;
  const Tensor* dp_prefill_q_offset_host;
  const Tensor* chunk_kv_batch_starts_host;
  const Tensor* chunk_kv_cu_extend_lens;
  const Tensor* chunk_kv_cu_seq_lens;
  const Tensor* kv_cache_offset;
  const Tensor* rotary_embedding_pos;
  const Tensor* rotary_embedding_mask;
  const Tensor* dp_src_flexible_rotary_embedding_pos;
  const Tensor* dp_dst_flexible_rotary_embedding_pos;
  const Tensor* dp_flexible_rotary_embedding_mask;
  const Tensor* dp_dst_flexible_kv_cache;
  const Tensor* dp_src_flexible_kv_cache;
  const Tensor* dp_dst_flexible_token_idx;
  const Tensor* dp_src_flexible_token_idx;
  const Tensor* dp_flexible_offset_uint64;
  const Tensor* forward_shape;
  const Tensor* q_nope_rope;
  const Tensor* kv_buffer;
  const Tensor* k_rope_buffer;
  const Tensor* kv_b_nope_proj_weight;
  const Tensor* v_head_proj_weight;
  const Tensor* k_buffer;
  const Tensor* v_buffer;

  // Context parallelism: non-null only when cp_size > 1. cp_communicator/token_reverse_index drive
  // CpCommunicator::AllGatherKv, reconstructing the full-sequence compressed KV latent (kv_buffer)
  // and RoPE'd k_pe (k_rope_buffer) from every CP rank's local zigzag shard; cp_full_kv_buffer /
  // cp_full_k_rope_buffer are the pre-allocated (MlaBuffers-owned) destinations for that gather.
  // cp_full_k_nope_buffer / cp_full_v_buffer hold the kv_b_nope_proj_ / v_head_proj_ absorb outputs
  // already computed (by FlashMlaAttention::Forward) on the full gathered latent.
  CpCommunicator* cp_communicator = nullptr;
  const Tensor* token_reverse_index = nullptr;
  Tensor* cp_full_kv_buffer = nullptr;
  Tensor* cp_full_k_rope_buffer = nullptr;
  Tensor* cp_full_k_nope_buffer = nullptr;
  Tensor* cp_full_v_buffer = nullptr;
  // FlashAttentionMeta::cp_max_rank_tokens for this step: the batch-wide, padded-to-largest per-rank
  // row count CpCommunicator::AllGatherKv needs to pad k_rope_buffer's local gather to (see its
  // comment) -- a batch mixing requests of different lengths makes each rank's raw local row count
  // diverge, but the all-gather requires every rank to contribute the same element count.
  size_t cp_max_rank_tokens = 0;
  // Host-side per-slot lookups (see FlashAttentionMeta comments): needed because PrepareChunkKV
  // forces one slot per chunk under CP, so the chunk loop reads a slot's own local_tokens/causal_len
  // and CP-local/gathered offsets directly instead of differencing the request-granular
  // dp_prefill_q_offset/dp_input_offset arrays the non-CP path uses.
  const std::vector<FlashAttentionMeta::FlashSlot>* cp_slots = nullptr;
  const std::vector<size_t>* cp_slot_q_offsets = nullptr;
  const std::vector<size_t>* cp_slot_kv_offsets = nullptr;

  // DCP (decode-context-parallelism): non-null / >1 only when dcp_size > 1. Restricts the KV-cache
  // write to just the tokens this rank owns (absolute position % dcp_size == dcp_rank), compacted to
  // local dense addressing -- see ModelInput::PrepareDcpPrefillWriteBatch and
  // PagedMlaAttentionInputs::dcp_write_row_indices for the decode-side equivalent. Requires every
  // dp-group flash request's skip_token_num == 0 (chunked-prefill / prefix-cache-hit under DCP is
  // out of scope). No cross-rank merge is needed here (unlike decode's CombineDcpAttention): prefill
  // attention reads only the tokens it is itself computing, never historical cache, so DCP only
  // changes *where* this step's KV gets physically written.
  int dcp_size = 1;
  int dcp_rank = 0;
  const Tensor* dcp_prefill_owned_rows = nullptr;
  const Tensor* dcp_prefill_local_without_prefix_offsets = nullptr;
  const Tensor* dcp_prefill_prefix_offsets = nullptr;
#ifdef ENABLE_KUNLUN
  // Kunlun-specific fields (not used by CUDA/Ascend)
  const Tensor* dp_input_offset_int32;       // device int32 offsets (for xfa VectorParam ATTN_LVSL)
  const Tensor* dp_prefill_q_offset_int32;   // device int32 offsets (for xfa VectorParam ATTN_LVSL)
  const Tensor* layer_kv_cache;              // layer kv cache ptr (for block_num metadata)
  const Tensor* block_table;                 // block table (unused on Kunlun, kept for interface compat)
  const Tensor* prefix_kv_buffer;            // prefix kv buffer (unused on Kunlun, no prefix cache)
  const Tensor* qlod_host_tensor;            // HOST int32 cumulative q offsets [batch_size+1]
  const Tensor* kvlod_host_tensor;           // HOST int32 cumulative kv offsets [batch_size+1]
  const Tensor* layers_slot_mapping;         // per-layer per-token slot mapping (device)
  const Tensor* atb_attention_attr;          // [slot_mapping_dim_1, max_num_blocks_per_query]
  const Tensor* prefix_kvlod_host_tensor;     // HOST int32 prefix cumulative lengths [batch_size+1]
  const Tensor* prefix_kvlod_dev_tensor;     // DEVICE int32 prefix cumulative lengths [batch_size+1]
  const Tensor* kv_b_proj_combined_weight;   // weight for prefix kv_b_proj
  // Per-chunk cross-attention max_seq hints, precomputed in PrepareChunkKV (HOST, [num_chunks]).
  // chunk q side = max q_len (new tokens) in the chunk; chunk kv side = max PREFIX length in the chunk
  // (Kunlun cross-attn reads prefix-only KV, unlike NVIDIA's total-kv absorb). Nullptr → the layer
  // falls back to a 逐差分 max over the chunk-local lods (defensive single-chunk path).
  const Tensor* chunk_kv_max_q_host = nullptr;
  const Tensor* chunk_kv_max_prefix_host = nullptr;
#endif
};

class FlashMlaAttentionLayer : public AttentionLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;
  Status Forward(const FlashMlaAttentionInputs& inputs, Tensor* output);

  virtual size_t GetWorkspaceSize() override;

 private:
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const FlashMlaAttentionInputs& inputs, Tensor* output);

  // NOTE: the per-chunk prefix-cache helper (previously ForwardChunkT) lives as a file-local
  // free function in kunlun/flash_mla_attention_layer.cpp. It is deliberately NOT declared here
  // so that non-Kunlun translation units including this header never reference xdnn::Context.

 private:
  size_t max_step_token_num_ = 0;
  size_t max_chunked_kv_tokens_ = 0;

  // DCP prefill write-batch compaction scratch (see ForwardT); cheap to allocate unconditionally
  // since it stays unused when dcp_size <= 1. Sized to max_step_token_num_ rows (worst case: every
  // token in the step is owned by this rank).
  std::shared_ptr<GatherFirstDimLayer> dcp_gather_layer_ = nullptr;
  Tensor dcp_prefill_compacted_kv_;
  Tensor dcp_prefill_compacted_k_rope_;
};

}  // namespace ksana_llm
