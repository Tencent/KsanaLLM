/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "layers/kunlun/dsv4_indexer_shard_meta.h"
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
};

struct Dsv4IndexerRatioMeta {
  uint32_t compress_ratio = 1;

  // Execution cache shared by layers of this ratio within one model Forward.
  // BindBatchViews rebuilds the batch metadata and resets it for the next Forward.
  // Layers consume the same batch serially on the primary compute stream.
  mutable int64_t launch_batch_limit = 0;

  int max_seq_kv = 0;
  // Prepare selects full or rank-local chunks/LODs once for all layer calls.
  Dsv4IndexerShardMeta::Layout shard;
  std::vector<Dsv4IndexerChunkMeta> chunks;

  Tensor seq_lens_tensor;
  // Per chunk: Q LOD, compressed K LOD, then uncompressed K LOD for C2.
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
  std::vector<int32_t> query_lens;

  int attn_head_dim = 0;

  std::vector<ForwardRequest*> requests;
  std::array<Dsv4IndexerRatioMeta, 2> ratio_metas;

  Tensor positions_tensor;
  Tensor block_table_tensor;
  Tensor expanded_block_table_tensor;
  Tensor request_seq_lens_tensor;
  Tensor query_lod_tensor;
  Tensor batch_indices_tensor;
  Tensor layer_kv_cache_ptr_tensor;

  std::vector<int64_t> positions_host;
  std::vector<int32_t> block_table_host;
  std::vector<int32_t> expanded_block_table_host;
  std::vector<int32_t> request_seq_lens_host;
  std::vector<int32_t> batch_indices_host;
  std::vector<int32_t> query_lod_host;
};

class Dsv4IndexerMeta {
 public:
  void Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config, int layer_num_on_node,
            size_t max_table_block_num, int rank);

  void ResetCursor();

  // At most one decode bucket, including mixed widths and DCP+MTP; empty when no local decode requests exist.
  void Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id, Dsv4IndexerBatchMeta& prefill,
                 std::vector<Dsv4IndexerBatchMeta>& decode);

  // Builds a prefill view for the absolute tail ranges selected by decoder bounded replay.
  void PartitionReplay(const std::vector<ForwardRequest*>& requests, const std::vector<int32_t>& query_starts,
                       const std::vector<int32_t>& query_lens, Dsv4IndexerBatchMeta& meta);

  void Prepare(Dsv4IndexerBatchMeta& meta, Stream& stream);

 private:
  // Binds shared tensor views to one routed bucket; prefill also prepares chunk layouts.
  // query_lens optionally selects each request's tail range (decoder replay).
  void BindBatchViews(const std::vector<ForwardRequest*>& requests, Dsv4IndexerBatchMeta::Type type,
                      Dsv4IndexerBatchMeta& meta, const std::vector<int32_t>* query_lens = nullptr);

  void PreparePrefillChunks(const Dsv4IndexerBatchMeta& meta, Dsv4IndexerRatioMeta& ratio_meta);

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

  // C1/C2 lengths coexist; C1 decode reuses the LOD storage for query offsets.
  std::array<RatioStorage, 2> ratio_storage_;

  size_t max_token_num_ = 0;
  size_t max_batch_size_ = 0;
  size_t max_table_block_num_ = 0;
  size_t max_chunked_kv_tokens_ = 0;

  std::array<size_t, 2> max_chunked_q_tokens_{};
  int attn_head_dim_ = 0;
  Dsv4IndexerShardMeta shard_meta_;
};

}  // namespace ksana_llm
