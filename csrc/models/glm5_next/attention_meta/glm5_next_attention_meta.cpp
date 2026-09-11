/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/attention_meta/glm5_next_attention_meta.h"

#include <fmt/core.h>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/environment.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {

void Glm5NextSharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int layer_num_on_node_param, int rank,
                                       std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
  // Glm5Next kpool path assumes a real pool size; enforced once here so the
  // builders can rely on it unconditionally.
  KLLM_CHECK_WITH_INFO(base_cfg->dsa != nullptr && base_cfg->dsa->index_kpool > 1,
                       "Glm5NextSharedAttentionMeta requires dsa->index_kpool > 1.");

  // Initialize mamba/KDA state (inherited from KimiK3).
  KimiK3SharedAttentionMeta::Init(runtime_config, layer_num_on_node_param, rank, block_cache_layout);

  const size_t max_batch_size = runtime_config.max_batch_size;
  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t max_plan_pools = max_token_num / base_cfg->dsa->index_kpool + max_batch_size;

  // Shared tensor for kpool slicing.
  kpool.kpool_seq_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  kpool.kpool_state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.kpool_assemble_req_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.kpool_assemble_n_from_tail_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.kpool_assemble_chunk_src_start_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.kpool_assemble_tail_logical_base_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.kpool_assemble_write_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.kpool_tail_req_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.kpool_tail_dst_logical_start_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.kpool_tail_chunk_src_start_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.kpool_tail_n_write_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});

  // slot 0 = total_block_num (lazy), slots 1..2N = per-layer k/score offsets.
  kpool.layer_kpool_state_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1ul + 2ul * static_cast<size_t>(layer_num_on_node)});

  size_t* layer_kpool_ptr = kpool.layer_kpool_state_ptr_tensor.GetPtr<size_t>() + 1;
  const auto tail_cache_layout = block_cache_layout->GetBlockCacheLayout("tail-cache");
  for (int layer_idx = 0; layer_idx < layer_num_on_node; ++layer_idx) {
    const auto k_offsets = tail_cache_layout->GetKvCacheLayerOffsets(layer_idx, "k");
    KLLM_CHECK_WITH_INFO(k_offsets.k_offset == k_offsets.v_offset,
                         "Glm5NextSharedAttentionMeta requires k_offset == v_offset for k");
    const auto score_offsets = tail_cache_layout->GetKvCacheLayerOffsets(layer_idx, "score");
    KLLM_CHECK_WITH_INFO(score_offsets.k_offset == score_offsets.v_offset,
                         "Glm5NextSharedAttentionMeta requires k_offset == v_offset for score");
    *layer_kpool_ptr++ = k_offsets.k_offset;
    *layer_kpool_ptr++ = score_offsets.k_offset;

    KLLM_LOG_DEBUG << fmt::format("Glm5Next kpool layer {} k_offset={} score_offset={}", layer_idx, k_offsets.k_offset,
                                  score_offsets.k_offset);
  }

  // Kpool state buffer: per-request contiguous slot pool.
  const size_t max_pp_batch_num = std::max<size_t>(runtime_config.max_pp_batch_num, 1);
  const size_t slot_pool_capacity = max_batch_size * max_pp_batch_num;
  const size_t state_block_size = tail_cache_layout->GetBlockCacheSize();

  kpool.dsa_kpool_state_buffer =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {slot_pool_capacity, state_block_size});

  KLLM_LOG_INFO << fmt::format(
      "Glm5NextSharedAttentionMeta kpool init: layer_num_on_node={} slot_pool_capacity={} "
      "(= max_batch_size={} * max_pp_batch_num={}) state_block_size={}",
      layer_num_on_node, slot_pool_capacity, max_batch_size, max_pp_batch_num, state_block_size);
}

}  // namespace ksana_llm
