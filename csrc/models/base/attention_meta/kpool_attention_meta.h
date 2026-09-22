/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "layers/kpool_types.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Kpool-specific shared tensors for the index_kpool > 1 path (e.g. Glm5Next).
struct KpoolSharedAttentionMeta {
  size_t max_assemble_plan_rows = 0;
  size_t max_tail_plan_rows = 0;
  // One append cursor per plan; backing tensor shapes retain their capacity.
  size_t assemble_plan_rows = 0;
  size_t tail_plan_rows = 0;
  size_t write_plan_rows = 0;
  // Pre-allocated shared backing tensors (per-batch views are sliced from these)
  Tensor kpool_seq_lens_tensor;       // DEVICE, INT32, [max_step_token_num]
  Tensor kpool_state_indices_tensor;  // DEVICE, INT32, [max_batch_size]

  KpoolAssemblePlan assemble_plan;         // DEVICE, INT32, [max_assemble_plan_rows]
  KpoolTailScatterPlan tail_scatter_plan;  // DEVICE, INT32, [max_tail_plan_rows]
  KpoolWritePlan write_plan;               // DEVICE, one row per multi-token request

  bool layer_kpool_state_ptr_initialized = false;
  // layout: slot 0 = total_block_num (lazy), slot 1+2*i = k ptr, slot 1+2*i+1 = score ptr.
  // Per-layer values are offsets at Init, resolved to pointers at Prepare time.
  Tensor layer_kpool_state_ptr_tensor;  // HOST, INT64, [1 + 2 * layer_num_on_node]

  // A slot index s returned by the resource.
  Tensor dsa_kpool_state_buffer;  // DEVICE, BYTES, [slot_pool_capacity, block_cache_size]
};

// Kpool-specific per-batch tensors for the index_kpool > 1 path (e.g. Glm5Next).
struct KpoolAttentionMeta {
  // Kpool state indices: per-request kpool state slot offset.
  Tensor kpool_state_indices_tensor;  // [batch], int32, device
  std::vector<int32_t> kpool_state_indices_host;
  // Per-token raw sequence lengths.
  Tensor kpool_seq_lens_tensor;  // [dp_context_tokens / dp_decode_tokens], int32, device
  std::vector<int32_t> kpool_seq_lens_host;

  // Per-request fused write plan for multi-token paged buckets.
  KpoolWritePlan write_plan;
  std::vector<int32_t> kpool_write_req_host;
  std::vector<int32_t> kpool_write_start_host;
  std::vector<int32_t> kpool_write_loc_host;

  // Per-pool assemble plan for flash extend.
  KpoolAssemblePlan assemble_plan;
  std::vector<int32_t> kpool_assemble_req_host;
  std::vector<int32_t> kpool_assemble_n_from_tail_host;
  std::vector<int32_t> kpool_assemble_chunk_src_start_host;
  std::vector<int32_t> kpool_assemble_tail_logical_base_host;
  std::vector<int32_t> kpool_assemble_write_loc_host;

  // Flash writes only the remainder after assembling its complete pools.
  KpoolTailScatterPlan tail_scatter_plan;
  std::vector<int32_t> kpool_tail_req_host;
  std::vector<int32_t> kpool_tail_dst_logical_start_host;
  std::vector<int32_t> kpool_tail_chunk_src_start_host;
  std::vector<int32_t> kpool_tail_n_write_host;
};

}  // namespace ksana_llm
