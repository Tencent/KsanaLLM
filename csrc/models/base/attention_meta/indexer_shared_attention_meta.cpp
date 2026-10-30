/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/indexer_shared_attention_meta.h"
#include "configure/environment.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {

void IndexerSharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int rank) {
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
  if (base_cfg->dsa == nullptr) {
    return;
  }
  InitCore(runtime_config, rank, /*compress_ratio_val=*/static_cast<int>(base_cfg->dsa->index_kpool));
}

void IndexerSharedAttentionMeta::InitCore(const RuntimeConfig& runtime_config, int rank, int compress_ratio_val) {
  compress_ratio = compress_ratio_val;
  attn_dp_group_id = static_cast<uint32_t>(rank / runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  max_chunked_q_tokens = static_cast<int>(
      ComputeIndexerMaxQChunkSize(runtime_config.max_seq_len / compress_ratio_val, runtime_config.max_step_token_num));
  max_chunked_kv_tokens = static_cast<int>(runtime_config.max_chunked_kv_tokens);

  const size_t max_batch_size = runtime_config.max_batch_size;
  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t max_chunks = max_batch_size;
  chunk_token_starts_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_chunks + 1});
  chunk_kv_token_ranges_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_chunks * 2});
  chunk_max_compressed_kv_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_chunks});

  cu_seq_len_end_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  cu_seq_len_k_start_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  cu_seq_len_k_end_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  cu_seq_len_blocks_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  batch_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  compressed_seq_len_offset_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_batch_size + 1});
#ifdef ENABLE_KUNLUN
  chunk_meta_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {5 * max_token_num + 2 * max_batch_size + 2});
#endif
}

void IndexerSharedAttentionMeta::ResetCursor() {
  cu_seq_len_end_tensor.shape = {0};
  cu_seq_len_k_start_tensor.shape = {0};
  cu_seq_len_k_end_tensor.shape = {0};
  cu_seq_len_blocks_tensor.shape = {0};
  batch_indices_tensor.shape = {0};
  compressed_seq_len_offset_tensor.shape = {0};
#ifdef ENABLE_KUNLUN
  chunk_meta_tensor.shape = {0};
#endif
  dp_context_tokens = 0;
  dp_decode_tokens = 0;
}

}  // namespace ksana_llm
