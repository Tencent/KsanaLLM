/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "utils/tensor.h"

namespace ksana_llm {

// Kpool-specific shared tensors for the index_kpool > 1 path (e.g. Glm5Next).
struct KpoolSharedAttentionMeta {
  // Pre-allocated shared backing tensors (per-batch views are sliced from these)
  Tensor kpool_seq_lens_tensor;       // DEVICE, INT32, [max_step_token_num]
  Tensor kpool_state_indices_tensor;  // DEVICE, INT32, [max_batch_size]

  // Kpool assemble (writes) plan backing tensor.
  Tensor kpool_assemble_req_tensor;                // DEVICE, INT32, [max_plan_pools]
  Tensor kpool_assemble_n_from_tail_tensor;        // DEVICE, INT32, [max_plan_pools]
  Tensor kpool_assemble_chunk_src_start_tensor;    // DEVICE, INT32, [max_plan_pools]
  Tensor kpool_assemble_tail_logical_base_tensor;  // DEVICE, INT32, [max_plan_pools]
  Tensor kpool_assemble_write_loc_tensor;          // DEVICE, INT32, [max_plan_pools]

  // Kpool tail scatter plan backing tensor.
  Tensor kpool_tail_req_tensor;                // DEVICE, INT32, [max_batch_size]
  Tensor kpool_tail_dst_logical_start_tensor;  // DEVICE, INT32, [max_batch_size]
  Tensor kpool_tail_chunk_src_start_tensor;    // DEVICE, INT32, [max_batch_size]
  Tensor kpool_tail_n_write_tensor;            // DEVICE, INT32, [max_batch_size]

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

  // Kpool assemble (writes) plan: per-pool tensors for complete pools (flash path only).
  Tensor kpool_assemble_req_tensor;  // [n_pools], int32, device
  std::vector<int32_t> kpool_assemble_req_host;
  Tensor kpool_assemble_n_from_tail_tensor;  // [n_pools], int32, device
  std::vector<int32_t> kpool_assemble_n_from_tail_host;
  Tensor kpool_assemble_chunk_src_start_tensor;  // [n_pools], int32, device
  std::vector<int32_t> kpool_assemble_chunk_src_start_host;
  Tensor kpool_assemble_tail_logical_base_tensor;  // [n_pools], int32, device
  std::vector<int32_t> kpool_assemble_tail_logical_base_host;
  Tensor kpool_assemble_write_loc_tensor;  // [n_pools], int32, device
  std::vector<int32_t> kpool_assemble_write_loc_host;

  // Kpool tail scatter plan (flash path only, populated when non-divisible tails exist).
  Tensor kpool_tail_req_tensor;  // [n_tail_rows], int32, device
  std::vector<int32_t> kpool_tail_req_host;
  Tensor kpool_tail_dst_logical_start_tensor;  // [n_tail_rows], int32, device
  std::vector<int32_t> kpool_tail_dst_logical_start_host;
  Tensor kpool_tail_chunk_src_start_tensor;  // [n_tail_rows], int32, device
  std::vector<int32_t> kpool_tail_chunk_src_start_host;
  Tensor kpool_tail_n_write_tensor;  // [n_tail_rows], int32, device
  std::vector<int32_t> kpool_tail_n_write_host;
};

}  // namespace ksana_llm
