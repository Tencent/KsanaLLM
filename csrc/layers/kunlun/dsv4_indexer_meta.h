/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "runtime/forward_request.h"
#include "utils/tensor.h"

namespace ksana_llm {

struct Dsv4IndexerChunkMeta {
  size_t token_offset = 0;
  size_t token_num = 0;
  size_t kv_num = 0;
  size_t first_request = 0;
  size_t request_num = 0;
  size_t lod_offset = 0;

  int max_seq_q = 0;
  int max_seq_kv = 0;

  Tensor q_lod_tensor;
  Tensor k_lod_tensor;
};

struct Dsv4IndexerRatioMeta {
  uint32_t compress_ratio = 1;

  int max_seq_kv = 0;
  std::vector<Dsv4IndexerChunkMeta> chunks;

  Tensor seq_lens_tensor;
  Tensor chunk_lod_tensor;

  std::vector<int32_t> seq_lens_host;
  std::vector<int32_t> chunk_lod_host;
};

// Common views and staging are prepared once; lengths and chunks depend on the ratio.
struct Dsv4IndexerBatchMeta {
  enum class Type { kPrefill, kDecode };

  Type type = Type::kPrefill;

  size_t token_num = 0;
  size_t extend_len = 1;
  int dcp_mtp_token_index = -1;
  std::vector<int32_t> query_starts;
  std::vector<int32_t> query_lens;

  int attn_head_dim = 0;

  std::vector<ForwardRequest*> requests;
  std::array<Dsv4IndexerRatioMeta, 2> ratio_metas;

  Tensor positions_tensor;
  Tensor block_table_tensor;
  Tensor expanded_block_table_tensor;
  Tensor request_seq_lens_tensor;
  Tensor batch_indices_tensor;
  Tensor layer_kv_cache_ptr_tensor;

  std::vector<int64_t> positions_host;
  std::vector<int32_t> block_table_host;
  std::vector<int32_t> expanded_block_table_host;
  std::vector<int32_t> request_seq_lens_host;
  std::vector<int32_t> batch_indices_host;
};

class Dsv4IndexerMeta {
 public:
  void Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config, int layer_num_on_node,
            size_t max_table_block_num);

  void ResetCursor();

  // Matches AttentionMetaCreator's DP filtering and flash/paged routing, including DCP+MTP.
  void Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id, Dsv4IndexerBatchMeta& prefill,
                 std::vector<Dsv4IndexerBatchMeta>& decode);

  // Builds a prefill view for the absolute tail ranges selected by decoder bounded replay.
  void PartitionReplay(const std::vector<ForwardRequest*>& requests, const std::vector<int32_t>& query_starts,
                       const std::vector<int32_t>& query_lens, Dsv4IndexerBatchMeta& meta);

  void Prepare(Dsv4IndexerBatchMeta& meta, Stream& stream);

 private:
  // Binds shared tensor views to one routed bucket; prefill also prepares chunk layouts.
  // query_starts/query_lens optionally override the per-request absolute query range (decoder replay).
  void BindBatchViews(const std::vector<ForwardRequest*>& requests, Dsv4IndexerBatchMeta::Type type,
                      Dsv4IndexerBatchMeta& meta, int dcp_mtp_token_index = -1,
                      const std::vector<int32_t>* query_starts = nullptr,
                      const std::vector<int32_t>* query_lens = nullptr);

  void PrepareChunks(const Dsv4IndexerBatchMeta& meta, Dsv4IndexerRatioMeta& ratio_meta);

  struct RatioStorage {
    Tensor seq_lens_tensor;
    Tensor chunk_lod_tensor;
  };

  Tensor positions_tensor_;
  Tensor block_table_tensor_;
  Tensor expanded_block_table_tensor_;
  Tensor request_seq_lens_tensor_;
  Tensor batch_indices_tensor_;
  Tensor layer_kv_cache_ptr_tensor_;

  // C1/C2 lengths and chunks coexist, including every decode bucket.
  std::array<RatioStorage, 2> ratio_storage_;

  size_t max_token_num_ = 0;
  size_t max_batch_size_ = 0;
  size_t max_table_row_num_ = 0;
  size_t max_table_block_num_ = 0;
  size_t max_chunked_kv_tokens_ = 0;

  std::array<size_t, 2> max_chunked_q_tokens_{};
  int attn_head_dim_ = 0;
  int dcp_size_ = 1;
};

}  // namespace ksana_llm
