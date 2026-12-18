/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/dsa_shared_attention_meta.h"

#include "models/base/attention_meta/attention_meta_builder.h"

#ifdef ENABLE_CUDA
#  include "csrc/utils/nvidia/cuda_utils.h"
#endif

namespace ksana_llm {

void DSASharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int layer_num_on_node,
                                  size_t max_blocks_per_seq, size_t max_token_num, size_t decode_token_num_threshold,
                                  size_t candidate_topk_blocks) {
  store_out_loc = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  layer_indexer_kv_cache_ptr =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1 + static_cast<size_t>(layer_num_on_node * 2)});

  int num_sms = 0;
#ifdef ENABLE_CUDA
  num_sms = llm_kernels::utils::GetSMCount();
#endif
  for (size_t q_len = 1; q_len <= decode_token_num_threshold; ++q_len) {
    paged_schedule_metas.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                      std::vector<size_t>{static_cast<size_t>(num_sms + 1), 2, 1});
  }

  const size_t expanded_capacity = attention_meta_builder_detail::GetDSAExpandedBlockTableCapacity(
      max_blocks_per_seq, runtime_config, max_token_num, decode_token_num_threshold);
  if (expanded_capacity > 0) {
    expanded_block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {expanded_capacity});
    expanded_block_table_capacity = expanded_block_table.GetElementNumber();
  } else {
    expanded_block_table = Tensor();
    expanded_block_table_capacity = 0;
  }

  if (candidate_topk_blocks > 0) {
    hierarchical_candidate_blocks =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num, candidate_topk_blocks});
  }
}

}  // namespace ksana_llm
