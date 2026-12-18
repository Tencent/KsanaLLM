/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta.h"

#include <fmt/core.h>

#include <algorithm>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "cache_manager/cache_layout/kda_cache_layout.h"
#include "configure/environment.h"
#ifdef ENABLE_CUDA
#  include "kernels/nvidia/kda_kernel_wrapper.h"
#else
constexpr int kKdaChunkSize = 64;
#endif
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

void KimiK3SharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int layer_num_on_node_param, int rank,
                                     std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
                                     bool allocate_mamba_state) {
  const size_t max_batch_size = runtime_config.max_batch_size;
  const size_t max_seq_len = std::max<size_t>(runtime_config.max_seq_len, 1);
  const size_t max_num_chunks = ((max_seq_len + kKdaChunkSize - 1) / kKdaChunkSize) * std::max(max_batch_size, 1ul);

  // Shared tensor for slicing. Seqlen capacities: see KimiK3SharedAttentionMeta.
  state_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  has_initial_state_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BOOL, {max_batch_size});
  chunk_offsets_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1});
  chunk_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_num_chunks, 2});
  state_group_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  commit_dst_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  verify_cu_seqlens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {2 * max_batch_size});

  layer_num_on_node = layer_num_on_node_param;

  // slot 0 = total_block_num (lazy), slots 1..2N = per-layer conv/recurrent offsets.
  layer_mamba_kv_cache_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1ul + 2ul * static_cast<size_t>(layer_num_on_node)});

  size_t* layer_mamba_ptr = layer_mamba_kv_cache_ptr_tensor.GetPtr<size_t>() + 1;
  const auto mamba_state_layout = block_cache_layout->GetBlockCacheLayout("mamba-state");
  for (int layer_idx = 0; layer_idx < layer_num_on_node; ++layer_idx) {
    const auto conv_offsets = mamba_state_layout->GetKvCacheLayerOffsets(layer_idx, "conv");
    KLLM_CHECK_WITH_INFO(conv_offsets.k_offset == conv_offsets.v_offset,
                         "KimiK3SharedAttentionMeta requires k_offset == v_offset for conv");
    const auto recurrent_offsets = mamba_state_layout->GetKvCacheLayerOffsets(layer_idx, "recurrent");
    KLLM_CHECK_WITH_INFO(recurrent_offsets.k_offset == recurrent_offsets.v_offset,
                         "KimiK3SharedAttentionMeta requires k_offset == v_offset for recurrent");
    *layer_mamba_ptr++ = conv_offsets.k_offset;
    *layer_mamba_ptr++ = recurrent_offsets.k_offset;

    KLLM_LOG_DEBUG << fmt::format("KimiK3 mamba layer {} conv_offset={} recurrent_offset={}", layer_idx,
                                  conv_offsets.k_offset, recurrent_offsets.k_offset);
  }

  // Mamba state buffer: per-request contiguous slot pool.
  // Total slots = slot_pool_capacity * decode_token_num.
  const size_t slot_pool_capacity = runtime_config.SlotPoolCapacity();
  const size_t decode_token_num = GetDecodeTokenNumThreshold();
  const size_t state_block_size = mamba_state_layout->GetBlockCacheSize();
#ifdef ENABLE_KUNLUN
  state_group_reserve = (allocate_mamba_state && runtime_config.mtp_step_num > 0) ? 1 : 0;
#endif
  if (allocate_mamba_state) {
    mamba_state_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
                                {slot_pool_capacity + state_group_reserve, decode_token_num, state_block_size});
  } else {
    KLLM_LOG_INFO << "KDA state buffer skipped on the speculative draft slot";
  }

  if (block_cache_layout->IsBlockCacheTypeExist("SWA-cache")) {
    snapshot_layout = static_cast<KDAStateLayout*>(block_cache_layout->GetBlockCacheLayout("SWA-cache").get());
    // 每个请求最多 1 条恢复 + (1+mtp) 条发布（MTP 开启时后者按 version 行逐条入表），
    // 故按 (1+decode_token_num) 倍留足容量。
#ifdef ENABLE_CUDA
    // 设备端任务表只有 CUDA 的 GdnSnapshotCopy 用；昆仑走 host 任务表 + 逐层 D2D 拷贝，不需要这块 buffer。
    snapshot_tasks_buf =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size * (1 + decode_token_num), 3});
#endif
    KLLM_LOG_INFO << fmt::format("KDA snapshot pool (meta): layers={} block_bytes={} layer_stride={} state_versions={}",
                                 snapshot_layout->NumKdaLayers(), snapshot_layout->GetBlockCacheSize(),
                                 snapshot_layout->LayerStride(), decode_token_num);
  }

  KLLM_LOG_INFO << fmt::format(
      "KimiK3SharedAttentionMeta init: layer_num_on_node={} slot_pool_capacity={} "
      "(= max_batch_size={} * max_pp_batch_num={}) decode_token_num={} state_block_size={}",
      layer_num_on_node, slot_pool_capacity, runtime_config.max_batch_size, runtime_config.max_pp_batch_num,
      decode_token_num, state_block_size);
}

}  // namespace ksana_llm
