/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "layers/attention_layer.h"
#include "layers/gather_first_dim_layer.h"

namespace ksana_llm {

class DcpCommunicator;

struct PagedMlaAttentionInputs {
  const Tensor* hidden_buffer_1;
  const Tensor* kv_seq_len;
  const Tensor* kv_list;
  const Tensor* cache_offset;
  const Tensor* rotary_embedding_pos;
  const Tensor* rotary_embedding_mask;
  const Tensor* layer_kv_cache;
  const Tensor* block_table;
  const Tensor* q_nope;
  const Tensor* q_pe;
  const Tensor* compressed_kv;
  const Tensor* k_pe;
  const Tensor* tile_scheduler_metadata;
  const Tensor* num_splits;

  // DCP (decode-context-parallelism): 1/0 when disabled. See PagedMlaAttentionLayer::ForwardT for
  // how these restrict the KV-cache write to just the rows this rank owns this step, while the
  // FlashMla read always runs over the full batch (kv_seq_len already holds this rank's local
  // dense KV length for every row -- see ComputeDcpLocalDenseLen in paged_attention_meta_builder.cpp).
  int dcp_size = 1;
  int dcp_rank = 0;
  const Tensor* dcp_write_row_indices = nullptr;
  const Tensor* dcp_write_cache_offset = nullptr;
  const Tensor* dcp_write_input_length = nullptr;
  // Non-null only when dcp_size > 1 (mirrors FlashMlaAttentionLayer's cp_communicator input for
  // PCP). ForwardT gathers this rank's Query across the DCP group, runs one attention pass over the
  // whole group's head set against this rank's own KV shard, then calls
  // dcp_communicator->CombineDcpAttention to reduce-scatter back to this rank's own heads -- see
  // DcpCommunicator's class comment for the full algorithm.
  DcpCommunicator* dcp_communicator = nullptr;
  // Only read when dcp_size > 1: the tile scheduler metadata for a decode step whose head count is
  // the DCP-expanded one (head_num_per_tp * dcp_size), which differs from the regular
  // tile_scheduler_metadata above. FlashMLA recomputes num_sm_parts from the num_heads it is called
  // with, so feeding it a metadata table generated for a different head count is undefined.
  const Tensor* dcp_tile_scheduler_metadata = nullptr;
#ifdef ENABLE_KUNLUN
  // Kunlun-specific fields (not used by CUDA/Ascend)
  const Tensor* context_len_host;     // context lengths [batch_size], int32, HOST
  const Tensor* context_len_device;   // DEVICE mirror of context_len_host
  const Tensor* valid_batch_host;     // HOST: [0,1,...,batch_size-1] prefix for xfa MLA kernel
  const Tensor* valid_batch_device;   // DEVICE mirror of valid_batch_host
  const Tensor* k_cache_blocks_base;  // kv_cache base (NO layer offset), DEVICE
  const Tensor* layers_slot_mapping;  // per-token slot mapping, DEVICE
  const Tensor* layers_block_table;   // per-layer block table, DEVICE
  const Tensor* atb_attention_attr;   // [slot_mapping_dim_1, max_blocks_per_query]
  // forward_shape: HOST scalar vector. Kunlun slots consumed by this layer:
  //   shape[10] = decode max_context_len (dp_single_token_request_max_tokens, UpdateBeforeForward)
  const Tensor* forward_shape;
#endif
};

class PagedMlaAttentionLayer : public AttentionLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  Status Forward(const PagedMlaAttentionInputs& inputs, Tensor* output);

 private:
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const PagedMlaAttentionInputs& inputs, Tensor* output);

  // DCP (decode-context-parallelism) scratch. All sized to max_batch_size rows and allocated
  // unconditionally (cheap; never touched when dcp_size <= 1). See ForwardT.
  //
  // dcp_gather_layer_/dcp_compacted_* compact this rank's owned rows (inputs.dcp_write_row_indices)
  // out of compressed_kv/k_pe before the KV-cache write, so the write only touches those rows while
  // the FlashMla read still runs over the full batch.
  std::shared_ptr<GatherFirstDimLayer> dcp_gather_layer_ = nullptr;
  Tensor dcp_compacted_compressed_kv_;
  Tensor dcp_compacted_k_pe_;
  // This rank's Query and its partial attention result for the DCP-expanded head set
  // (head_num_per_tp * dcp_size heads): the Query AllGather output, the partial attention output,
  // and the partial softmax LSE ([max_batch_size, expanded_heads] float32, fed to
  // InvokeMlaPagedAttentionRead's out_softmax_lse_ptr). All scratch -- only the final
  // ReduceScattered/permuted result is written back into the caller's output tensor.
  Tensor dcp_gathered_q_nope_;
  Tensor dcp_gathered_q_pe_;
  Tensor dcp_expanded_output_;
  Tensor dcp_local_lse_;
  // FlashMLA's private workspace for the expanded-head pass. Must be its own buffer, NOT the shared
  // hidden_buffer_1: that pool is sized for the static head_num_per_tp and is used by many layers,
  // and FlashMLA's workspace demand grows with num_heads (see ApplyWorkspaceBuffer).
  Tensor dcp_mla_workspace_;
  // runtime_config.parallel_basic_config.dcp_size, captured at Init so ForwardT need not re-read the
  // config; mirrors inputs.dcp_size (used only as a cross-check that the layer was sized correctly).
  int dcp_size_ = 1;
};

}  // namespace ksana_llm
