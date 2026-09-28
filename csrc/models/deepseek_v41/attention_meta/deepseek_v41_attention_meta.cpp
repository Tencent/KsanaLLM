/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"

#include <fmt/core.h>

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#endif
#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "configure/environment.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {

void CompressorV41SharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int layer_num_on_node_param,
                                            int layer_start_on_node_param,
                                            std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  const auto& env = *Singleton<Environment>::GetInstance();
  const auto& base_cfg = *env.GetBaseModelConfig();
  if (base_cfg.dsv41_attn == nullptr) {
    return;
  }
  KLLM_CHECK_WITH_INFO(base_cfg.dsv4_attn != nullptr,
                       "CompressorV41SharedAttentionMeta: V4.1 requires a dsv4_attn config (compress_ratios)");

  block_token_num = runtime_config.attn_backend_config.block_token_num;

  const size_t max_token_num = runtime_config.max_step_token_num;
  positions_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  c1_out_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  c2_out_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});

  const auto c2_state_layout = block_cache_layout->GetBlockCacheLayout("C2-state");
  c2_slot_num = static_cast<int>(ComputeC2RingSize());
  const size_t block_cache_size = c2_state_layout->GetBlockCacheSize();

  // The slot pool must hold every concurrently in-flight request across all PP batches.
  const size_t max_batch_size = runtime_config.max_batch_size;
  const size_t max_pp_batch_num = std::max<size_t>(runtime_config.max_pp_batch_num, 1);
  const size_t slot_pool_capacity = max_batch_size * max_pp_batch_num;
  state_ring_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
                             {slot_pool_capacity, static_cast<size_t>(c2_slot_num), block_cache_size});

  // Pre-compute per-layer state base pointers from the layout. The layout
  // offset is the layer's base within ONE ring row; scale by c2_slot_num to
  // get the layer's base within one slot region. The builder later resolves
  // these to absolute pointers (plain base + offset, same as V4).
  layer_c2_state_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(layer_num_on_node_param)});
  size_t* layer_c2_state_ptr = layer_c2_state_ptr_tensor.GetPtr<size_t>();
  const auto& compress_ratios = base_cfg.dsv4_attn->compress_ratios;
  for (int layer_idx = 0; layer_idx < layer_num_on_node_param; ++layer_idx) {
    *layer_c2_state_ptr++ =
        c2_state_layout->GetKvCacheLayerOffsets(layer_idx, "attention").k_offset * static_cast<size_t>(c2_slot_num);
    if (compress_ratios[layer_start_on_node_param + layer_idx] == 2u &&
        base_cfg.dsv41_attn->IsKvSourceLayer(static_cast<uint32_t>(layer_start_on_node_param + layer_idx))) {
      ++c2_layer_num_on_node;
    }
  }

  KLLM_LOG_INFO << fmt::format(
      "CompressorV41SharedAttentionMeta init: c2_layer_num_on_node={} c2_slot_num={} block_cache_size={} "
      "slot_pool_capacity={}",
      c2_layer_num_on_node, c2_slot_num, block_cache_size, slot_pool_capacity);
}

void MqaV41SharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int layer_num_on_node_param, int rank,
                                     std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  const auto& env = *Singleton<Environment>::GetInstance();
  const auto& base_cfg = *env.GetBaseModelConfig();
  if (base_cfg.dsv41_attn == nullptr) {
    return;
  }
  KLLM_CHECK_WITH_INFO(base_cfg.dsv4_attn != nullptr, "MqaV41SharedAttentionMeta: V4.1 requires a dsv4_attn config");

  layer_num_on_node = layer_num_on_node_param;
  block_token_num = runtime_config.attn_backend_config.block_token_num;

  KLLM_CHECK_WITH_INFO(base_cfg.dsv4_attn->sliding_window == static_cast<int>(kSwaSize),
                       "MqaV41SharedAttentionMeta requires sliding_window == 128");
  KLLM_CHECK_WITH_INFO(block_token_num > 0 && (block_token_num & (block_token_num - 1)) == 0,
                       "MqaV41SharedAttentionMeta requires block_token_num to be a power of two");

  // SWA-cache layout is registered by DeepSeekV41ModelCacheLayout.
  KLLM_CHECK_WITH_INFO(block_cache_layout->IsBlockCacheTypeExist("SWA-cache"),
                       "MqaV41SharedAttentionMeta requires 'SWA-cache' layout to be registered.");
  swa_block_size = static_cast<int>(block_cache_layout->GetBlockCacheLayout("SWA-cache")->GetBlockCacheSize());
  KLLM_CHECK_WITH_INFO(swa_block_size > 0, "MqaV41SharedAttentionMeta requires a positive SWA-cache block size");

  KLLM_LOG_INFO << fmt::format(
      "MqaV41SharedAttentionMeta init: rank={} layer_num_on_node={} block_token_num={} swa_block_size={}", rank,
      layer_num_on_node, block_token_num, swa_block_size);

  const size_t max_token_num = runtime_config.max_step_token_num;
  raw_out_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  swa_block_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num, kSwaSize});

  const size_t max_batch_size = runtime_config.max_batch_size;
  cu_extend_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1});
  cu_prefix_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1});
  swa_prefix_tail_block_indices_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size, kSwaSize});

  // layer_swa_kv_cache_ptr_tensor: slot 0 = device_block_num (ResolveSwaBasePointers),
  // slot 1 = swa_block_size (Init, invariant), slots 2..N-1 = per-layer SWA offsets (Init)
  // later converted to absolute pointers by ResolveSwaBasePointers.
  layer_swa_kv_cache_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2ul + static_cast<size_t>(layer_num_on_node)});
  *(layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>() + 1) = static_cast<int64_t>(swa_block_size);

  // Pre-compute per-layer SWA offsets from the layout (fixed at startup). The V4.1 SWA
  // layout registers no tail regions, so only the "swa" offsets are queried.
  size_t* layer_swa_ptr = layer_swa_kv_cache_ptr_tensor.GetPtr<size_t>() + 2;
  const auto swa_block_layout = block_cache_layout->GetBlockCacheLayout("SWA-cache");
  for (int layer_idx = 0; layer_idx < layer_num_on_node; ++layer_idx) {
    const auto layer_offsets = swa_block_layout->GetKvCacheLayerOffsets(layer_idx, "swa");
    KLLM_CHECK_WITH_INFO(layer_offsets.k_offset == layer_offsets.v_offset,
                         "MqaV41SharedAttentionMeta requires k_offset == v_offset for SWA");
    *layer_swa_ptr++ = layer_offsets.k_offset;
  }

#ifdef ENABLE_CUDA
  const size_t head_num_per_tp = base_cfg.head_num / runtime_config.parallel_basic_config.attn_tensor_parallel_size;
  for (size_t q_len = 1; q_len <= GetDecodeTokenNumThreshold(); ++q_len) {
    c1_tile_scheduler_metadatas.emplace_back(
        MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
        std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, q_len)),
                            static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});
    c2_tile_scheduler_metadatas.emplace_back(
        MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
        std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, q_len)),
                            static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});
  }
  // Extra entry for flash (prefill): q_len=1 gives maximum num_sm_parts
  c1_tile_scheduler_metadatas.emplace_back(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, 1)),
                          static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});
  c2_tile_scheduler_metadatas.emplace_back(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, 1)),
                          static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});

  const size_t num_splits_size = runtime_config.max_batch_size + 1 + GetDecodeTokenNumThreshold();
  c1_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {num_splits_size});
  c2_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {num_splits_size});
#endif
}

void MqaV41SharedAttentionMeta::ResetCursor() {
  raw_out_loc_tensor.shape = {0};
  swa_block_indices_tensor.shape = {0};
  c1_num_splits_tensor.shape = {0};
  c2_num_splits_tensor.shape = {0};
}

Status MqaV41SharedAttentionMeta::ResolveSwaBasePointers(const void* pool_base, int64_t pool_block_num) {
  if (layer_num_on_node == 0) {
    // MQA not in use (dsv41_attn was null at Init).
    return Status();
  }
  KLLM_CHECK_WITH_INFO(!layer_kv_cache_ptr_initialized,
                       "MqaV41SharedAttentionMeta::ResolveSwaBasePointers: already initialized");
  KLLM_CHECK_WITH_INFO(pool_base != nullptr, "MqaV41SharedAttentionMeta::ResolveSwaBasePointers: pool_base is nullptr");
  KLLM_CHECK_WITH_INFO(
      pool_block_num > 0,
      "MqaV41SharedAttentionMeta::ResolveSwaBasePointers: invalid pool_block_num=" + std::to_string(pool_block_num));

  // NOTE: slots 2..N-1 currently hold per-layer offsets (written by Init). Convert them
  // in-place to absolute pointers (pool_base + offset). Slot 1 (swa_block_size) was written
  // during Init(); leave it unchanged.
  int64_t* swa_meta = layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>();
  swa_meta[0] = pool_block_num;

  void** layer_swa_ptr = layer_swa_kv_cache_ptr_tensor.GetPtr<void*>() + 2;
  uint8_t* const cache_base_ptr = static_cast<uint8_t*>(const_cast<void*>(pool_base));

  for (int layer_idx = 0; layer_idx < layer_num_on_node; ++layer_idx) {
    *layer_swa_ptr = cache_base_ptr + reinterpret_cast<size_t>(*layer_swa_ptr);
    ++layer_swa_ptr;
  }
  layer_kv_cache_ptr_initialized = true;

  KLLM_LOG_INFO << fmt::format(
      "Resolved V4.1 MQA SWA pool base at startup, base_ptr={} pool_block_num={} swa_block_size={} layers={}",
      static_cast<const void*>(cache_base_ptr), pool_block_num, swa_block_size, layer_num_on_node);
  return Status();
}

}  // namespace ksana_llm
