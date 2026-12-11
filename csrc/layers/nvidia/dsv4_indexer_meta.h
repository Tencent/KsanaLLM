/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "layers/batch_meta_upload.h"
#include "runtime/forward_request.h"
#include "utils/tensor.h"

namespace ksana_llm {

struct Dsv4IndexerRatioMeta {
  uint32_t compress_ratio = 1;

  // Execution cache shared by layers of this ratio within one model Forward.
  mutable bool sched_meta_initialized = false;

  size_t max_seq_kv = 0;

  Tensor seq_lens_tensor;
  Tensor cu_seq_len_k_start_tensor;
  Tensor cu_seq_len_k_end_tensor;
  Tensor cu_seq_len_blocks_tensor;
  Tensor compressed_seq_len_offset_tensor;
  Tensor schedule_meta_tensor;

  Tensor seq_lens_host;
  Tensor cu_seq_len_k_start_host;
  Tensor cu_seq_len_k_end_host;
  Tensor cu_seq_len_blocks_host;
  Tensor compressed_seq_len_offset_host;

  // Flash logits gather uses global KV ranges and chunk-local row bounds.
  Tensor chunk_token_starts_host;
  Tensor chunk_kv_token_ranges_host;
  Tensor chunk_max_compressed_kv_lens_host;
};

// Common views and staging are prepared once; lengths and chunks depend on the ratio.
struct Dsv4IndexerBatchMeta {
  enum class Type { kPrefill, kDecode };

  Type type = Type::kPrefill;
  // Preparation was enqueued for this batch; Prepare skips repeated calls.
  // This does not indicate device completion.
  bool prepared = false;

  size_t token_num = 0;
  // PCP: this batch was narrowed to this rank's zigzag-local prefill rows by SetPcpPrefillRows.
  bool pcp_local = false;
  std::vector<int> pcp_local_abs_positions;

  std::vector<ForwardRequest*> requests;
  std::array<Dsv4IndexerRatioMeta, 2> ratio_metas;

  Tensor positions_tensor;
  Tensor store_out_loc_tensor;
  Tensor block_table_tensor;
  Tensor batch_indices_tensor;
  Tensor layer_kv_cache_ptr_tensor;

  Tensor positions_host;
  Tensor store_out_loc_host;
  Tensor block_table_host;
  Tensor batch_indices_host;

  void Reset() { *this = Dsv4IndexerBatchMeta(); }
};

// NVIDIA V4.1 metadata follows the Kunlun owner/batch/ratio interface. Other
// models keep the legacy model-level indexer builders and tensor views.
class Dsv4IndexerMeta {
 public:
  Dsv4IndexerBatchMeta prefill;
  Dsv4IndexerBatchMeta decode;
  Tensor layer_kv_cache_ptr_tensor;

  void Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config, int layer_num_on_node,
            size_t max_table_block_num, int rank);

  void ResetCursor();

  // Starts a new batch, resetting owned metadata and binding both buckets.
  void Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id);

  void BindBatchViews(const std::vector<ForwardRequest*>& requests, Dsv4IndexerBatchMeta::Type type,
                      Dsv4IndexerBatchMeta& meta);

  // Enqueues preparation once per BindBatchViews; repeated calls are no-ops.
  void Prepare(Dsv4IndexerBatchMeta& meta, Stream& stream);

  // Narrows a prefill batch to this rank's zigzag-local rows (PCP): the Q side -- sequential lengths,
  // chunk boundaries, positions, store locations -- covers only the rows in local_abs_positions, while
  // the K side stays global (per-request compressed offsets and the visible-length walk into the full
  // sequence). local_abs_positions is expressed in the new-token-only space, monotonically increasing
  // (see ModelInput::PrepareCpFlashSlots). Must run after BindBatchViews/Partition and before Prepare.
  void SetPcpPrefillRows(Dsv4IndexerBatchMeta& meta, const std::vector<int>& local_abs_positions);

  // Select replay Q rows while retaining each source chunk's KV coordinates.
  // Replay has independent upload storage; only immutable cache/offset views are borrowed.
  Status PrepareReplay(const Dsv4IndexerBatchMeta& full, const std::vector<int64_t>& token_indices,
                       Dsv4IndexerBatchMeta& replay, Stream& stream);

 private:
  void BindViews(Dsv4IndexerBatchMeta& meta, bool replay);
  void PreparePrefillChunks(const Dsv4IndexerBatchMeta& meta, Dsv4IndexerRatioMeta& ratio_meta);
  // PCP-local variant: Q chunks span this rank's rows only, KV ranges stay in the global packed space.
  void PreparePcpPrefillChunks(const Dsv4IndexerBatchMeta& meta, Dsv4IndexerRatioMeta& ratio_meta);
  void Upload(Dsv4IndexerBatchMeta& meta, Stream& stream);

  struct RatioStorage {
    Tensor seq_lens_tensor;
    Tensor cu_seq_len_k_start_tensor;
    Tensor cu_seq_len_k_end_tensor;
    Tensor cu_seq_len_blocks_tensor;
    Tensor compressed_seq_len_offset_tensor;
    Tensor chunk_token_starts_host;
    Tensor chunk_kv_token_ranges_host;
    Tensor chunk_max_compressed_kv_lens_host;
    Tensor paged_schedule_meta;
  };

  BatchMetaUpload upload_;

  Tensor positions_tensor_;
  Tensor store_out_loc_tensor_;
  Tensor block_table_tensor_;
  Tensor batch_indices_tensor_;

  std::array<RatioStorage, 2> ratio_storage_;

  bool global_prefill_ = false;
  // Context-parallel (PCP) prefill: stateful flag consumed by PreparePrefillChunks/Prepare.
  bool pcp_enabled_ = false;

  size_t max_token_num_ = 0;
  size_t max_batch_size_ = 0;
  size_t max_table_block_num_ = 0;
  size_t chunk_capacity_ = 0;
  size_t max_chunked_kv_tokens_ = 0;

  std::array<size_t, 2> max_chunked_q_tokens_{};
  size_t candidate_block_size_ = 0;
  size_t block_token_num_ = 0;
};

}  // namespace ksana_llm
