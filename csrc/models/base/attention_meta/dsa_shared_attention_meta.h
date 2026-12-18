/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "models/base/attention_meta/attention_meta.h"

namespace ksana_llm {

// DSA-specific shared tensors (indexer KV, paged schedule, expanded batch views).
struct DSASharedAttentionMeta {
  Tensor store_out_loc;
  Tensor layer_indexer_kv_cache_ptr;
  std::vector<Tensor> paged_schedule_metas;
  Tensor expanded_block_table;
  size_t expanded_block_table_capacity = 0;  // Static int32 capacity, independent of the per-step shape[0] cursor.
  std::vector<Tensor> retired_block_tables;

  // Hierarchical top-k candidate table [max_token_num, topk_blocks] int32.
  Tensor hierarchical_candidate_blocks;

  // Allocates DSA shared tensors; max_blocks_per_seq is the per-request KV block-ID column upper bound.
  // Caller must ensure DSA is enabled (model_config.dsa != nullptr) before calling.
  void Init(const RuntimeConfig& runtime_config, int layer_num_on_node, size_t max_blocks_per_seq,
            size_t max_token_num, size_t decode_token_num_threshold, size_t candidate_topk_blocks = 0);
};

}  // namespace ksana_llm
