/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <cstdint>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "runtime/forward_request.h"
#include "utils/tensor.h"

namespace ksana_llm {

struct Dsv41MqaLayerMeta {
  void* swa_cache = nullptr;
  const void* compressed_cache = nullptr;

  int64_t swa_rows = 0;
  int64_t compressed_rows = 0;

  int64_t swa_block_bytes = 0;
  int64_t swa_blocks = 0;

  uint32_t compress_ratio = 0;
};

// Views and persistent H2D staging for all requests in one DP group.
struct Dsv41MqaBatchMeta {
  enum class Type { kPrefill, kDecode };

  static constexpr Type type = Type::kDecode;
  bool noncausal = false;
  // Preparation was enqueued for this batch; Prepare skips repeated calls.
  // This does not indicate device completion.
  bool prepared = false;

  size_t token_num = 0;
  int window_width = 128;
  int64_t max_seq_q = 1;
  int64_t max_seq_kv = 0;

  std::vector<const ForwardRequest*> requests;
  const std::vector<Dsv41MqaLayerMeta>* layers = nullptr;

  Tensor positions_tensor;
  Tensor slot_mapping_tensor;
  Tensor raw_out_loc_tensor;  // Paged write slots consumed by DSpark KV injection.
  Tensor window_indices_tensor;
  Tensor query_start_loc_tensor;
  Tensor kv_len_tensor;

  std::vector<int64_t> positions_host;
  std::vector<int64_t> slot_mapping_host;
  std::vector<int32_t> window_indices_host;
  std::vector<int32_t> raw_out_loc_host;
  std::vector<int32_t> query_start_loc_host;
  std::vector<int32_t> kv_len_host;
};

// Owns the shared storage and per-layer cache geometry. It must outlive meta
// views, asynchronous copies and layer calls.
class Dsv41MqaMeta {
 public:
  void Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config, int layer_num_on_node,
            int layer_start_on_node, BaseModelCacheLayout& cache_layout);

  void ResetCursor();

  void Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id, bool noncausal,
                 Dsv41MqaBatchMeta& meta);

  // Enqueues preparation once per Partition; repeated calls are no-ops.
  void Prepare(Dsv41MqaBatchMeta& meta, const Tensor& compressed_cache_ptr_tensor, Stream& stream);

 private:
  int64_t PoolRow(const ForwardRequest& request, int position) const;

  Tensor positions_tensor_;
  Tensor slot_mapping_tensor_;
  Tensor raw_out_loc_tensor_;
  Tensor window_indices_tensor_;
  Tensor query_start_loc_tensor_;
  Tensor kv_len_tensor_;

  std::vector<size_t> swa_layer_offsets_;
  std::vector<Dsv41MqaLayerMeta> layers_;

  size_t max_token_num_ = 0;
  size_t max_batch_size_ = 0;
  size_t window_capacity_ = 128;

  int block_token_num_ = 0;
  int64_t swa_rows_per_block_ = 0;
  int64_t swa_block_bytes_ = 0;
  int64_t compressed_rows_per_block_ = 0;
};

}  // namespace ksana_llm
