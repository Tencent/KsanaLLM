/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>
#ifdef ENABLE_KUNLUN
#  include <map>
#  include <unordered_map>
#endif

#include "layers/kpool_types.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Kpool-specific shared tensors for the index_kpool > 1 path (e.g. Glm5Next).
struct KpoolSharedAttentionMeta {
#ifdef ENABLE_KUNLUN
  // Metadata remains address-stable per captured batch. The dense KV gather
  // scratch is shared: decode writes/consumes it only on the primary compute
  // stream, never during host metadata preparation. Reserve the largest shape
  // once so all graph buckets can keep the same pointer without reallocations.
  Tensor kunlun_sparse_decode_workspace;
  std::unordered_map<size_t, KunlunSparseMlaDecodeMeta> kunlun_sparse_decode;
  std::unordered_map<size_t, KunlunKpoolDecodeMeta> kunlun_kpool_decode;
  // One stable input plan per causal query, keyed by (batch, q_seq_len).
  std::map<std::pair<size_t, size_t>, std::vector<KunlunKpoolDecodeMeta>> kunlun_kpool_verify;
#endif
  size_t max_assemble_plan_rows = 0;
  size_t max_tail_plan_rows = 0;
  // Ranking covers every visible pool, so this backing spans the step's pools plus
  // whatever prefixes its requests already wrote.
  size_t max_gather_plan_rows = 0;
  // One append cursor per plan; backing tensor shapes retain their capacity.
  size_t assemble_plan_rows = 0;
  size_t gather_plan_rows = 0;
  size_t tail_plan_rows = 0;
  size_t write_plan_rows = 0;
  // Pre-allocated shared backing tensors (per-batch views are sliced from these)
  Tensor kpool_seq_lens_tensor;       // DEVICE, INT32, [max_step_token_num]
  Tensor kpool_state_indices_tensor;  // DEVICE, INT32, [max_batch_size]
  // Per-token pool count and tail-ring remainder, derived once per step.
  Tensor kpool_visible_lengths_tensor;  // DEVICE, INT32, [max_step_token_num]
  Tensor kpool_tail_lengths_tensor;     // DEVICE, INT32, [max_step_token_num]
  // Packed [lengths, {0, rows}, pool_lengths, tail_remainders] for the all-visible
  // kpool expand path. Same rows and same numbers as the two arrays above, built
  // once per step so no indexer layer has to pack and upload it again.
  Tensor kpool_visible_row_data_tensor;  // DEVICE, INT32, [max_step_token_num * 3 + 2]
  // Per-token prefix length inside its own request: row r of the dense top-k ranks
  // exactly this many columns, so the kernel needs no causal mask.
  Tensor kpool_local_lengths_tensor;  // DEVICE, INT32, [max_step_token_num]
  Tensor kpool_query_starts_tensor;     // DEVICE, INT32, [max_batch_size + 1]
  Tensor kpool_pages_tensor;            // DEVICE, INT32, [max_batch_size * max page stride]
  Tensor kpool_qlod_tensor;             // DEVICE, INT32, [2 * max_batch_size]
  Tensor kpool_kvlod_tensor;            // DEVICE, INT32, [2 * max_batch_size]

  KpoolAssemblePlan assemble_plan;         // DEVICE, INT32, [max_assemble_plan_rows]
  KpoolTailScatterPlan tail_scatter_plan;  // DEVICE, INT32, [max_tail_plan_rows]
  KpoolWritePlan write_plan;               // DEVICE, one row per multi-token request
  // Backs the per-batch gather_loc_tensor of KpoolAttentionMeta: ranking reads every
  // pool a request already wrote, so it spans the prefix pools the assemble plan skips.
  Tensor gather_loc_tensor;  // DEVICE, INT32, [max_gather_plan_rows]

  bool layer_kpool_state_ptr_initialized = false;
  // layout: slot 0 = total_block_num (lazy), slot 1+2*i = k ptr, slot 1+2*i+1 = score ptr.
  // Per-layer values are offsets at Init, resolved to pointers at Prepare time.
  Tensor layer_kpool_state_ptr_tensor;  // HOST, INT64, [1 + 2 * layer_num_on_node]

  // A slot index s returned by the resource.
  Tensor dsa_kpool_state_buffer;  // DEVICE, BYTES, [slot_pool_capacity, block_cache_size]
};

// Kpool-specific per-batch tensors for the index_kpool > 1 path (e.g. Glm5Next).
struct KpoolAttentionMeta {
#ifdef ENABLE_KUNLUN
  // Shallow tensor views retain their shared owner across request-meta rebuilds.
  KunlunSparseMlaDecodeMeta kunlun_sparse_decode;
  KunlunKpoolDecodeMeta kunlun_kpool_decode;
  std::vector<KunlunKpoolDecodeMeta> kunlun_kpool_verify;
#endif
  // Kpool state indices: per-request kpool state slot offset.
  Tensor kpool_state_indices_tensor;  // [batch], int32, device
  std::vector<int32_t> kpool_state_indices_host;
  // Per-token raw sequence lengths.
  Tensor kpool_seq_lens_tensor;  // [dp_context_tokens / dp_decode_tokens], int32, device
  std::vector<int32_t> kpool_seq_lens_host;
  // Derived from the lengths above, once per step for every layer.
  Tensor kpool_visible_lengths_tensor;  // same shape, int32, device
  Tensor kpool_tail_lengths_tensor;     // same shape, int32, device
  Tensor kpool_visible_row_data_tensor;  // [rows * 3 + 2], int32, device
  Tensor kpool_local_lengths_tensor;     // [rows], int32, device
  // Request boundaries and the identity page table, built once per step.
  std::vector<int32_t> kpool_query_starts_host;  // [batch + 1], host
  Tensor kpool_query_starts_tensor;              // same shape, int32, device
  Tensor kpool_pages_tensor;                     // [batch, page_stride], int32, device
  // Per-request LoD pairs {0, rows} and {0, pooled_len}, host and device.
  std::vector<int32_t> kpool_qlod_host;
  std::vector<int32_t> kpool_kvlod_host;
  Tensor kpool_qlod_tensor;
  Tensor kpool_kvlod_tensor;

  // Per-request fused write plan for multi-token paged buckets.
  KpoolWritePlan write_plan;
  std::vector<int32_t> kpool_write_req_host;
  std::vector<int32_t> kpool_write_start_host;
  std::vector<int32_t> kpool_write_loc_host;

  // Per-pool assemble plan for flash extend.
  KpoolAssemblePlan assemble_plan;
  // Pools this step ranks: per request, the ones earlier chunks already wrote
  // followed by the ones assembled here, in ascending pool order.
  Tensor gather_loc_tensor;
  std::vector<int32_t> kpool_gather_loc_host;
  int32_t kpool_gather_pool_num = 0;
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
