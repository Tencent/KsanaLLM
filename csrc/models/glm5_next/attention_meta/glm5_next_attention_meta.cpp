/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/attention_meta/glm5_next_attention_meta.h"

#include <fmt/core.h>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "layers/kpool_types.h"
#include "configure/environment.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {

void Glm5NextSharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int layer_num_on_node_param, int rank,
                                       std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
                                       bool allocate_mamba_state) {
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
  // Glm5Next kpool path assumes a real pool size; enforced once here so the
  // builders can rely on it unconditionally.
  KLLM_CHECK_WITH_INFO(base_cfg->dsa != nullptr && base_cfg->dsa->index_kpool > 1,
                       "Glm5NextSharedAttentionMeta requires dsa->index_kpool > 1.");

  // Initialize mamba/KDA state (inherited from KimiK3).
  KimiK3SharedAttentionMeta::Init(runtime_config, layer_num_on_node_param, rank, block_cache_layout,
                                  allocate_mamba_state);

  const size_t max_batch_size = runtime_config.max_batch_size;
  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t max_plan_pools = max_token_num / base_cfg->dsa->index_kpool + max_batch_size;
  const size_t max_tail_plan_rows = max_batch_size;
  const size_t max_closed_pools =
      DivRoundUp(static_cast<size_t>(GetDecodeTokenNumThreshold()), static_cast<size_t>(base_cfg->dsa->index_kpool));
  kpool.max_assemble_plan_rows = max_plan_pools;
  kpool.max_tail_plan_rows = max_tail_plan_rows;
#ifdef ENABLE_KUNLUN
  kpool.max_gather_plan_rows =
      max_plan_pools + max_batch_size * DivRoundUp(static_cast<size_t>(runtime_config.max_seq_len),
                                                   static_cast<size_t>(base_cfg->dsa->index_kpool));
#endif

  // Shared tensor for kpool slicing.
  kpool.kpool_seq_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  kpool.kpool_visible_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  // KpoolVisibleRowDataElements(max_token_num): lengths, {0, rows}, pool counts and
  // tail remainders packed for one upload.
  kpool.kpool_visible_row_data_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num * 3 + 2});
  kpool.kpool_tail_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  kpool.kpool_local_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  kpool.kpool_query_starts_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1});
  kpool.kpool_qlod_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2 * max_batch_size});
  kpool.kpool_kvlod_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2 * max_batch_size});
  kpool.kpool_pages_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
             {max_batch_size * DivRoundUp(static_cast<size_t>(runtime_config.max_seq_len),
                                          static_cast<size_t>(kKpoolPageSize))});
  kpool.kpool_state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.write_plan.req = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.write_plan.write_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  kpool.write_plan.write_loc = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size, max_closed_pools});
  kpool.assemble_plan.req = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.assemble_plan.n_from_tail = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.assemble_plan.chunk_src_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.assemble_plan.tail_logical_base = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
  kpool.assemble_plan.write_loc = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_plan_pools});
#ifdef ENABLE_KUNLUN
  kpool.gather_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kpool.max_gather_plan_rows});
#endif
  kpool.tail_scatter_plan.req = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tail_plan_rows});
  kpool.tail_scatter_plan.dst_logical_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tail_plan_rows});
  kpool.tail_scatter_plan.chunk_src_start = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tail_plan_rows});
  kpool.tail_scatter_plan.n_write = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_tail_plan_rows});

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
  const size_t slot_pool_capacity = runtime_config.SlotPoolCapacity();
  const size_t state_block_size = tail_cache_layout->GetBlockCacheSize();

  kpool.dsa_kpool_state_buffer =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {slot_pool_capacity, state_block_size});

  KLLM_LOG_INFO << fmt::format(
      "Glm5NextSharedAttentionMeta kpool init: layer_num_on_node={} slot_pool_capacity={} "
      "(= max_batch_size={} * max_pp_batch_num={}) state_block_size={}",
      layer_num_on_node, slot_pool_capacity, runtime_config.max_batch_size, runtime_config.max_pp_batch_num,
      state_block_size);
}

}  // namespace ksana_llm
