/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/mla_shared_attention_meta.h"
#include "configure/environment.h"
#include "utils/singleton.h"

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/flash_mla/flash_mla.h"
#  include "csrc/kernels/nvidia/flash_mla/kernels/params.h"
#  include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#endif

namespace ksana_llm {

void MLASharedAttentionMeta::Init(const RuntimeConfig& runtime_config, size_t decode_token_num_threshold, int rank) {
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN) || defined(ENABLE_DCU)
  if (base_cfg->mla == nullptr) {
    return;
  }

  const size_t max_batch_size = runtime_config.max_batch_size;
#endif

#ifdef ENABLE_CUDA
  const size_t head_num_per_tp = base_cfg->head_num / runtime_config.parallel_basic_config.attn_tensor_parallel_size;

  // Written via a running-offset view, one (batch_size+1)-sized slice per
  // MLAAttentionMetaBuilder call (mla_attention_meta_builder.cpp) -- same accumulation pattern as
  // deepseek_v4's c4/c128_num_splits_tensor. Under DCP+MTP/DSpark split, one decode step issues up
  // to max_batch_size*(decode_token_num_threshold+1) such calls (one per split meta, each with
  // batch_size==1), so the running offset can accumulate up to 2x that many elements. The old
  // additive bound only covered the non-split case.
  num_splits = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                      {2 * max_batch_size * (decode_token_num_threshold + 1)});

  for (size_t q_len = 1; q_len <= decode_token_num_threshold; ++q_len) {
    if (base_cfg->dsa != nullptr) {
      tile_scheduler_metadatas.emplace_back(
          MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
          std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, q_len)),
                              static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});
    } else {
      llm_kernels::nvidia::FlashMlaWorkspaceMap flash_mla_workspace_map;
      llm_kernels::nvidia::GetNumSmParts(flash_mla_workspace_map, q_len * head_num_per_tp, /*num_heads_k*/ 1, rank);
      tile_scheduler_metadatas.emplace_back(
          MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
          std::vector<size_t>{static_cast<size_t>(flash_mla_workspace_map.num_sm_parts),
                              llm_kernels::nvidia::TileSchedulerMetaDataSize});
    }
  }

  if (base_cfg->dsa != nullptr) {
    tile_scheduler_metadatas.emplace_back(
        MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
        std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, 1)),
                            static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});
  }

  // DCP: the whole group's head set is fed to one FlashMLA call, so the scheduler table must be
  // generated for num_heads = head_num_per_tp * dcp_size. Only q_len == 1 is needed (DCP's decode
  // path rejects multi-token steps); sized identically to the loop above otherwise.
  const size_t dcp_size = runtime_config.parallel_basic_config.dcp_size;
  if (dcp_size > 1) {
    if (base_cfg->dsa != nullptr) {
      dcp_tile_scheduler_metadata = Tensor(
          MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
          std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp * dcp_size, 1)),
                              static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});
    } else {
      llm_kernels::nvidia::FlashMlaWorkspaceMap dcp_workspace_map;
      llm_kernels::nvidia::GetNumSmParts(dcp_workspace_map, static_cast<int>(head_num_per_tp * dcp_size),
                                         /*num_heads_k*/ 1, rank);
      dcp_tile_scheduler_metadata = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                           std::vector<size_t>{static_cast<size_t>(dcp_workspace_map.num_sm_parts),
                                                               llm_kernels::nvidia::TileSchedulerMetaDataSize});
    }
  }

#endif  // ENABLE_CUDA

  // Chunked-KV buffers: pre-allocate to worst-case sizes (shapes overwritten per batch).
  // Guard must match PrepareChunkKV() in mla_attention_meta_builder.cpp: KUNLUN runs the
  // two-step (chunked-prefix) MLA attention path too, so these buffers must exist there.
  // Leaving this CUDA-only (as on master) left chunk_kv_batch_starts_host unallocated on
  // KUNLUN, and PrepareChunkKV then wrote through the null host pointer -> coredump on the
  // first MLA prefill.
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN) || defined(ENABLE_DCU)
  max_chunked_kv_tokens = static_cast<int>(runtime_config.max_chunked_kv_tokens);
  // PCP: PrepareChunkKV packs flash_meta.slots (two per CP request) instead of dp_reqs when CP is
  // active, doubling the worst-case unit count these buffers must hold.
  const size_t cp_size = runtime_config.parallel_basic_config.attn_cp_size;
  const size_t max_chunk_units = cp_size > 1 ? 2 * max_batch_size : max_batch_size;
  chunk_kv_batch_starts_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_chunk_units + 1});
  chunk_kv_cu_extend_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2 * max_chunk_units});
  chunk_kv_cu_seq_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2 * max_chunk_units});
#endif
#ifdef ENABLE_KUNLUN
  // Per-chunk cross-attention max_seq hints (one entry per chunk, at most max_batch_size chunks).
  chunk_kv_max_q_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_batch_size});
  chunk_kv_max_prefix_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_batch_size});
#endif
}

}  // namespace ksana_llm
