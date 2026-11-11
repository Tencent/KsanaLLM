/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta.h"

#include <fmt/core.h>
#include <algorithm>

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#endif
#include "cache_manager/block_allocator/block_allocator_manager.h"
#include "cache_manager/cache_layout/deepseek_v4_cache_layout.h"
#include "configure/environment.h"
#include "device/device_utils.h"
#include "models/base/forwarding_context.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"
#include "utils/status.h"

namespace ksana_llm {

void CompressorSharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int layer_num_on_node_param,
                                         int layer_start_on_node_param,
                                         std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
  if (base_cfg->dsv4_attn == nullptr) {
    return;
  }

  block_token_num = runtime_config.attn_backend_config.block_token_num;

  const size_t max_batch_size = runtime_config.max_batch_size;
  const size_t max_token_num = runtime_config.max_step_token_num;

  c4_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  c128_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  // load_first_page | load_second_page | write_pages[0] | write_pages[1]
  c4_indices_bundle_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {4ul * max_batch_size});
  c128_load_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  c4_indices_prev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  seq_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
  extend_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});

  c4_out_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  c128_out_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});

  if (runtime_config.enable_prefix_caching) {
    tail_read_block_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
    tail_target_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size});
    tail_write_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  }

  // kPrefillPlanDim from:
  // 3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/compressor/plan.h
  constexpr size_t kPrefillPlanDim = 16ul;
  c4_compress_plan_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {max_token_num, kPrefillPlanDim, 1});
  c4_write_plan_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {max_token_num, kPrefillPlanDim, 1});
  c128_compress_plan_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {max_token_num, kPrefillPlanDim, 1});
  c128_write_plan_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {max_token_num, kPrefillPlanDim, 1});

  layer_c4_state_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(layer_num_on_node_param)});
  layer_c4_indexer_state_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(layer_num_on_node_param)});
  layer_c128_state_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(layer_num_on_node_param)});

  // Pre-compute per-layer state base pointers from the cache layout.
  // The layout is fixed at startup; these pointers are reused across all forward steps.
  size_t* layer_c4_state_ptr = layer_c4_state_ptr_tensor.GetPtr<size_t>();
  size_t* layer_c4_indexer_state_ptr = layer_c4_indexer_state_ptr_tensor.GetPtr<size_t>();
  size_t* layer_c128_state_ptr = layer_c128_state_ptr_tensor.GetPtr<size_t>();

  const auto c4_state_layout = block_cache_layout->GetBlockCacheLayout("C4-state");
  const auto c4_indexer_state_layout = block_cache_layout->GetBlockCacheLayout("indexer-state");
  const auto c128_state_layout = block_cache_layout->GetBlockCacheLayout("C128-state");
  const auto& compress_ratios = base_cfg->dsv4_attn->compress_ratios;

  for (int layer_idx = 0; layer_idx < layer_num_on_node_param; ++layer_idx) {
    const auto c4_offsets = c4_state_layout->GetKvCacheLayerOffsets(layer_idx, "attention");
    KLLM_CHECK_WITH_INFO(c4_offsets.k_offset == c4_offsets.v_offset,
                         "CompressorSharedAttentionMeta requires k_offset == v_offset");
    const auto c4_indexer_offsets = c4_indexer_state_layout->GetKvCacheLayerOffsets(layer_idx, "attention");
    KLLM_CHECK_WITH_INFO(c4_indexer_offsets.k_offset == c4_indexer_offsets.v_offset,
                         "CompressorSharedAttentionMeta requires k_offset == v_offset");
    const auto c128_offsets = c128_state_layout->GetKvCacheLayerOffsets(layer_idx, "attention");
    KLLM_CHECK_WITH_INFO(c128_offsets.k_offset == c128_offsets.v_offset,
                         "CompressorSharedAttentionMeta requires k_offset == v_offset");

    *layer_c4_state_ptr++ = c4_offsets.k_offset;
    *layer_c4_indexer_state_ptr++ = c4_indexer_offsets.k_offset;
    *layer_c128_state_ptr++ = c128_offsets.k_offset;

    if (compress_ratios[layer_start_on_node_param + layer_idx] == 4) {
      ++c4_layer_num_on_node;
    } else if (compress_ratios[layer_start_on_node_param + layer_idx] == 128) {
      ++c128_layer_num_on_node;
    }
  }

  // When spec is enabled, extra slots are required to handle cross-boundary fallback cases.
  KLLM_CHECK_WITH_INFO(GetDecodeTokenNumThreshold() <= MqaSharedAttentionMeta::kFallbackWriteAllThreshold,
                       fmt::format("Compressor kernel only supports at most {} decode tokens",
                                   MqaSharedAttentionMeta::kFallbackWriteAllThreshold));
  c4_slot_num = static_cast<int>(ComputeC4SlotNum());
  c128_slot_num = static_cast<int>(ComputeC128SlotNum());

  const size_t slot_pool_capacity = runtime_config.SlotPoolCapacity();
  c4_state_buffer =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
             {slot_pool_capacity, static_cast<size_t>(c4_slot_num), c4_state_layout->GetBlockCacheSize()});
  c4_indexer_state_buffer =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
             {slot_pool_capacity, static_cast<size_t>(c4_slot_num), c4_indexer_state_layout->GetBlockCacheSize()});
  c128_state_buffer =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
             {slot_pool_capacity, static_cast<size_t>(c128_slot_num), c128_state_layout->GetBlockCacheSize()});

  KLLM_LOG_INFO << fmt::format(
      "CompressorSharedAttentionMeta init: c4_layer_num_on_node={} c4_slot_num={} "
      "c128_layer_num_on_node={} c128_slot_num={} "
      "slot_pool_capacity={} (= max_batch_size={} * max_pp_batch_num={})",
      c4_layer_num_on_node, c4_slot_num, c128_layer_num_on_node, c128_slot_num, slot_pool_capacity, max_batch_size,
      runtime_config.max_pp_batch_num);
}

void MqaSharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int layer_num_on_node_param, int rank,
                                  std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
  if (base_cfg->dsv4_attn == nullptr) {
    return;
  }

  layer_num_on_node = layer_num_on_node_param;
  block_token_num = runtime_config.attn_backend_config.block_token_num;
  const int index_topk = base_cfg->dsa->index_topk;

  KLLM_CHECK_WITH_INFO(block_token_num % static_cast<int>(kC4Ratio) == 0, "block_token_num must be a multiple of 4");
  KLLM_CHECK_WITH_INFO(block_token_num % static_cast<int>(kC128Ratio) == 0,
                       "block_token_num must be a multiple of 128");
  KLLM_CHECK_WITH_INFO(base_cfg->dsv4_attn->sliding_window == static_cast<int>(kSwaSize), "sliding_window must be 128");
  KLLM_CHECK_WITH_INFO(index_topk % static_cast<int>(kTopkBlockSize) == 0,
                       "index_topk must be a multiple of kTopkBlockSize");

  // SWA-cache layout is unconditionally registered by DeepSeekV4ModelCacheLayout.
  KLLM_CHECK_WITH_INFO(block_cache_layout->IsBlockCacheTypeExist("SWA-cache"),
                       "MqaSharedAttentionMeta requires 'SWA-cache' layout to be registered.");
  swa_block_size = static_cast<int>(block_cache_layout->GetBlockCacheLayout("SWA-cache")->GetBlockCacheSize());
  KLLM_CHECK_WITH_INFO(swa_block_size > 0, "SWA-cache block size must be > 0");

  KLLM_LOG_INFO << fmt::format(
      "MqaSharedAttentionMeta init: rank={} layer_num_on_node={} block_size={} swa_block_size={}", rank,
      layer_num_on_node, runtime_config.attn_backend_config.block_size, swa_block_size);

  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t max_seq_len = runtime_config.max_seq_len;
  // DSpark non-causal attention needs wider SWA indices: window + block_size tokens, aligned to kTopkBlockSize.
  const size_t dspark_block_size = base_cfg->dspark ? base_cfg->dspark->dspark_block_size : 0;
  const size_t effective_swa_size =
      dspark_block_size > 0 ? RoundUp(kSwaSize + dspark_block_size, kTopkBlockSize) : kSwaSize;

  raw_out_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  swa_block_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num, effective_swa_size});
  c4_block_indices_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num, static_cast<size_t>(index_topk)});

  const int dcp_size = static_cast<int>(runtime_config.parallel_basic_config.dcp_size);
  if (dcp_size > 1) {
    dcp_raw_topk_indices_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num, static_cast<size_t>(index_topk)});
    dcp_local_topk_scores_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {max_token_num, static_cast<size_t>(index_topk)});
    dcp_global_topk_positions_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num, static_cast<size_t>(index_topk)});
  }

  c128_block_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                     {max_token_num, RoundUp(max_seq_len / kC128Ratio, kTopkBlockSize)});
  if (dcp_size > 1) {
    c128_global_positions_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                          {max_token_num, RoundUp(max_seq_len / kC128Ratio, kTopkBlockSize)});
    c128_global_positions_allocated = true;
  }

  const size_t max_batch_size = runtime_config.max_batch_size;
  // c128_topk_lengths_tensor is written via a running-offset view (one row per
  // PrepareBlockIndicesAndTopkLengths call, see deepseek_v4_mqa_builder.cpp) rather than being
  // rewritten in place each call like cu_extend_lens/cu_prefix_lens/swa_prefix_tail_block_indices
  // below. Under DCP+MTP/DSpark split (attention_meta_creator.cpp splits one multi-token request
  // into N single-token metas), one decode step issues batch_size*N such calls, so this must be
  // sized like shared_meta.input_length (attention_meta_creator.cpp), not bare max_batch_size --
  // otherwise the kernel's c128_topk_lengths[req_idx] write walks past this buffer once the
  // running offset exceeds max_batch_size.
  c128_topk_lengths_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size * (GetDecodeTokenNumThreshold() + 1)});
  cu_extend_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1});
  cu_prefix_lens_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1});
  swa_prefix_tail_block_indices_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size, kSwaSize});

  // layer_swa_kv_cache_ptr_tensor: slot 0 = device_block_num, slot 1 = swa_block_size, slot 2..N-1 = per-layer base
  layer_swa_kv_cache_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2ul + static_cast<size_t>(layer_num_on_node)});
  // tail tensors: slot 0 = device_block_num, slot 1..N-1 = per-layer base
  layer_tail_attn_cache_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1ul + static_cast<size_t>(layer_num_on_node)});
  layer_tail_indexer_cache_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1ul + static_cast<size_t>(layer_num_on_node)});

  // Write swa_block_size into slot 1 once; it does not change across forward steps.
  *(layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>() + 1) = static_cast<int64_t>(swa_block_size);

  // DCP decode requires the buffer path unconditionally (see DetectNonContiguousSwa in
  // deepseek_v4_mqa_builder.cpp): req->swa_kv_cache_blocks is permanently empty under DCP, so the
  // buffer is the only working storage, not an optional perf mode gated by the config flag alone.
  // Allocate it whenever dcp_size > 1 regardless of enable_non_contiguous_swa_mode, which
  // otherwise defaults to false and left these tensors permanently unallocated (zero pointer),
  // crashing the first PrepareSwaCopyLists call once the DCP runtime path was fixed to request it.
  if (runtime_config.enable_non_contiguous_swa_mode || dcp_size > 1) {
    // SWA cache buffer: contiguous scratch space for non-contiguous SWA block support.
    // Each buffer slot holds only the SWA KV portion of one layer for one block.
    // swa_block_size includes SWA + tail data for ALL layers; we must not touch tail data in
    // pre/post copy, so per_layer_swa_block_size = ComputeKeyValueHeadBytes (pure SWA KV only).
    per_layer_swa_block_size = static_cast<int>(
        ComputeKeyValueHeadBytes(*base_cfg, runtime_config.attn_backend_config.kv_cache_dtype, block_token_num));
    // Buffer slots per request = end_blk - swa_start_blk + 1 ≤ (kSwaSize + extend_len) / block_token_num + 2.
    // Total across the batch: extend tokens ≤ max_step_token_num, so
    //   total ≤ max_step_token_num / block_token_num + (kSwaSize / block_token_num + 2) * max_batch_size + 1.
    //
    // Under DCP (dcp_size>1) with MTP/DSpark active (mtp_step_num>0), attention_meta_creator.cpp's
    // "DCP + MTP split" (dcp_size>1 && input_ids_len>1) turns ONE request's decode-verify step into
    // N independent single-token page_metas (one per draft/verify position), each calling
    // ReserveSwaBufferRegion for what is logically the same request's same SWA window -- so the
    // per-request worst case multiplies by that split factor instead of being reserved once.
    // Without this factor, swa_buffer_cursor silently overruns swa_buffer_num_blocks under
    // concurrent DCP+DSpark load (observed: cursor reaching ~1.5x capacity), writing past the end
    // of swa_cache_buffer and corrupting whatever device memory follows it -- the garbled/binary
    // output this was traced from. dcp_size==1 or mtp_step_num==0 (no split) makes this 1 (no-op).
    //
    // Use the SAME GetDecodeTokenNumThreshold()+1 split-factor convention already established for
    // this exact bug class below (c128_topk_lengths_tensor, c4_num_splits_tensor/
    // c128_num_splits_tensor) rather than re-deriving mtp_step_num+1 here -- the two are not the
    // same value (GetDecodeTokenNumThreshold() itself already equals mtp_step_num+1, so re-deriving
    // "+1" independently under-counts by one whole max_batch_size*kSwaWindowBlocks margin relative
    // to the rest of the codebase's convention for this split).
    const size_t dcp_mtp_split_factor =
        (dcp_size > 1 && runtime_config.mtp_step_num > 0) ? (GetDecodeTokenNumThreshold() + 1) : 1;
    const size_t kSwaWindowBlocks = kSwaSize / static_cast<size_t>(block_token_num) + 2;
    swa_buffer_num_blocks = static_cast<int>(
        runtime_config.max_step_token_num / static_cast<size_t>(block_token_num) +
        kSwaWindowBlocks * static_cast<size_t>(runtime_config.max_batch_size) * dcp_mtp_split_factor + 1);
    swa_cache_buffer =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
               {static_cast<size_t>(swa_buffer_num_blocks) * static_cast<size_t>(per_layer_swa_block_size)});
    layer_swa_cache_buffer_ptr_tensor =
        Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2ul + static_cast<size_t>(layer_num_on_node)});
    // Fully initialise buffer ptr tensor here: all data is available at Init time.
    //   slot 0: swa_buffer_num_blocks
    //   slot 1: per_layer_swa_block_size (stride between buffer slots)
    //   slot 2..N+1: per-layer base pointers — all point to buffer_base (no per-layer offset in buffer)
    layer_swa_cache_buffer_ptr_tensor.GetPtr<int64_t>()[0] = static_cast<int64_t>(swa_buffer_num_blocks);
    layer_swa_cache_buffer_ptr_tensor.GetPtr<int64_t>()[1] = static_cast<int64_t>(per_layer_swa_block_size);
    {
      uint8_t* buf_device = swa_cache_buffer.GetPtr<uint8_t>();
      void** buf_layer_ptrs = layer_swa_cache_buffer_ptr_tensor.GetPtr<void*>() + 2;
      for (int li = 0; li < layer_num_on_node; ++li) {
        buf_layer_ptrs[li] = buf_device;
      }
    }
    // Addr list backing tensors for BatchMemoryD2D pre/post copies
    swa_pre_copy_src_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {static_cast<size_t>(swa_buffer_num_blocks)});
    swa_pre_copy_dst_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {static_cast<size_t>(swa_buffer_num_blocks)});
    swa_post_copy_src_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {static_cast<size_t>(swa_buffer_num_blocks)});
    swa_post_copy_dst_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {static_cast<size_t>(swa_buffer_num_blocks)});
  }

  // Pre-compute per-layer SWA / tail cache offsets from the layout (fixed at startup).
  size_t* layer_swa_ptr = layer_swa_kv_cache_ptr_tensor.GetPtr<size_t>() + 2;
  size_t* layer_tail_attn_ptr = layer_tail_attn_cache_ptr_tensor.GetPtr<size_t>() + 1;
  size_t* layer_tail_indexer_ptr = layer_tail_indexer_cache_ptr_tensor.GetPtr<size_t>() + 1;
  const auto swa_block_layout = block_cache_layout->GetBlockCacheLayout("SWA-cache");
  for (int layer_idx = 0; layer_idx < layer_num_on_node; ++layer_idx) {
    const auto layer_offsets = swa_block_layout->GetKvCacheLayerOffsets(layer_idx, "swa");
    KLLM_CHECK_WITH_INFO(layer_offsets.k_offset == layer_offsets.v_offset,
                         "MqaSharedAttentionMeta requires k_offset == v_offset for SWA");
    *layer_swa_ptr++ = layer_offsets.k_offset;

    const auto tail_attn_offsets = swa_block_layout->GetKvCacheLayerOffsets(layer_idx, "tail_attn");
    *layer_tail_attn_ptr++ = tail_attn_offsets.k_offset;

    const auto tail_indexer_offsets = swa_block_layout->GetKvCacheLayerOffsets(layer_idx, "tail_indexer");
    *layer_tail_indexer_ptr++ = tail_indexer_offsets.k_offset;

    KLLM_LOG_DEBUG << fmt::format("layer {} swa_offset={} tail_attn_offset={} tail_indexer_offset={}", layer_idx,
                                  layer_offsets.k_offset, tail_attn_offsets.k_offset, tail_indexer_offsets.k_offset);
  }

#ifdef ENABLE_CUDA
  const size_t head_num_per_tp = base_cfg->head_num / runtime_config.parallel_basic_config.attn_tensor_parallel_size;
  for (size_t q_len = 1; q_len <= GetDecodeTokenNumThreshold(); ++q_len) {
    c4_tile_scheduler_metadatas.emplace_back(
        MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
        std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, q_len)),
                            static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});
    c128_tile_scheduler_metadatas.emplace_back(
        MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
        std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, q_len)),
                            static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});
  }
  // Extra entry for flash (prefill): q_len=1 gives maximum num_sm_parts
  c4_tile_scheduler_metadatas.emplace_back(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, 1)),
                          static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});
  c128_tile_scheduler_metadatas.emplace_back(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      std::vector<size_t>{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, 1)),
                          static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)), 1});

  // c4/c128_num_splits_tensor are written via a running-offset view too (one (batch_size+1)-sized
  // slice per AssignTileSchedulerAndNumSplits call, see deepseek_v4_mqa_builder.cpp). Under
  // DCP+MTP/DSpark split, one decode step issues up to max_batch_size*(threshold+1) such calls
  // (one per split meta, each with batch_size==1), so the running offset can accumulate up to
  // 2x that many elements (the "+1" per call adds up alongside the batch_size itself). The old
  // additive max_batch_size+1+threshold bound (sized for the non-split case: at most
  // max_batch_size total requests, split across at most a handful of q_seq_len buckets) is far
  // too small here -- same under-sizing bug as c128_topk_lengths_tensor above.
  const size_t num_splits_size = 2 * runtime_config.max_batch_size * (GetDecodeTokenNumThreshold() + 1);
  c4_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {num_splits_size});
  c128_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {num_splits_size});
#endif
}

void MqaSharedAttentionMeta::ResetCursor() {
  raw_out_loc_tensor.shape = {0};
  swa_block_indices_tensor.shape = {0};
  c128_block_indices_tensor.shape = {0};
  c128_topk_lengths_tensor.shape = {0};
  if (c128_global_positions_allocated) {
    c128_global_positions_tensor.shape[0] = 0;
  }
  c4_num_splits_tensor.shape = {0};
  c128_num_splits_tensor.shape = {0};
  // One batch step can invoke PrepareMqaFlash once and PrepareMqaPaged once per page_meta
  // bucket; swa_buffer_cursor must only reset at the step boundary (here), not per call, so
  // every meta group in the step claims a disjoint slice of swa_cache_buffer (see its comment).
  swa_buffer_cursor = 0;
  // DCP+MTP/DSpark split cache must not survive across steps (see its doc comment) -- a stale
  // cached req pointer from a previous step could alias a freshly-allocated ForwardRequest at the
  // same address.
  out_loc_split_cache_req_ = nullptr;
  block_indices_split_cache_req_ = nullptr;
  swa_buffer_split_cache_req_ = nullptr;
}

Status MqaSharedAttentionMeta::ResolveSwaBasePointers(const void* pool_base, int64_t pool_block_num) {
  if (layer_num_on_node == 0) {
    // MQA not in use on this rank (use_dsv4_attn was false at Init).
    return Status();
  }
  KLLM_CHECK_WITH_INFO(!layer_kv_cache_ptr_initialized,
                       "MqaSharedAttentionMeta::ResolveSwaBasePointers: already initialized");
  KLLM_CHECK_WITH_INFO(pool_base != nullptr, "MqaSharedAttentionMeta::ResolveSwaBasePointers: pool_base is nullptr");
  KLLM_CHECK_WITH_INFO(pool_block_num > 0, "MqaSharedAttentionMeta::ResolveSwaBasePointers: invalid pool_block_num=" +
                                               std::to_string(pool_block_num));

  // NOTE: slots currently hold per-layer offsets (written by Init). Convert all three pointer
  // tables (SWA / tail_attn / tail_indexer) in-place to absolute pointers (pool_base + offset).
  // swa_meta[1] (swa_block_size) was written during Init(); leave it unchanged.
  int64_t* swa_meta = layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>();
  int64_t* tail_attn_meta = layer_tail_attn_cache_ptr_tensor.GetPtr<int64_t>();
  int64_t* tail_indexer_meta = layer_tail_indexer_cache_ptr_tensor.GetPtr<int64_t>();
  swa_meta[0] = pool_block_num;
  tail_attn_meta[0] = pool_block_num;
  tail_indexer_meta[0] = pool_block_num;

  void** layer_swa_ptr = layer_swa_kv_cache_ptr_tensor.GetPtr<void*>() + 2;
  void** layer_tail_attn_ptr = layer_tail_attn_cache_ptr_tensor.GetPtr<void*>() + 1;
  void** layer_tail_indexer_ptr = layer_tail_indexer_cache_ptr_tensor.GetPtr<void*>() + 1;
  uint8_t* const cache_base_ptr = static_cast<uint8_t*>(const_cast<void*>(pool_base));

  for (int layer_idx = 0; layer_idx < layer_num_on_node; ++layer_idx) {
    *layer_swa_ptr = cache_base_ptr + reinterpret_cast<size_t>(*layer_swa_ptr);
    *layer_tail_attn_ptr = cache_base_ptr + reinterpret_cast<size_t>(*layer_tail_attn_ptr);
    *layer_tail_indexer_ptr = cache_base_ptr + reinterpret_cast<size_t>(*layer_tail_indexer_ptr);
    KLLM_LOG_DEBUG << fmt::format("layer {} swa_base={} tail_attn_base={} tail_indexer_base={}", layer_idx,
                                  *layer_swa_ptr, *layer_tail_attn_ptr, *layer_tail_indexer_ptr);
    ++layer_swa_ptr;
    ++layer_tail_attn_ptr;
    ++layer_tail_indexer_ptr;
  }
  layer_kv_cache_ptr_initialized = true;

  KLLM_LOG_INFO << fmt::format(
      "Resolved MQA SWA pool base at startup, base_ptr={} pool_block_num={} swa_block_size={} layers={}",
      static_cast<const void*>(cache_base_ptr), pool_block_num, swa_block_size, layer_num_on_node);
  return Status();
}

namespace {

// Fetches this rank's SWA pool base (block 0) and device block count from the SWA allocator
// group addressed by (attn_dp_group_id, attn_dp_rank_id). Shared by the V4 and V4.1 MQA
// resolve branches below.
Status GetSwaPoolBase(const std::shared_ptr<BlockAllocatorManager>& swa_block_allocator_manager,
                      uint32_t attn_dp_group_id, uint32_t attn_dp_rank_id, void** pool_base, int64_t* pool_block_num) {
  auto swa_group = swa_block_allocator_manager->GetBlockAllocatorGroup(static_cast<int>(attn_dp_group_id));
  auto dev_allocator = swa_group->GetDeviceBlockAllocator(static_cast<int>(attn_dp_rank_id));

  std::vector<void*> block_ptrs;
  STATUS_CHECK_RETURN(dev_allocator->GetBlockPtrs({0}, block_ptrs));
  KLLM_CHECK_WITH_INFO(!block_ptrs.empty() && block_ptrs[0] != nullptr,
                       "ResolveMqaSwaBasePointers: SWA block 0 pointer is null (pool not preallocated yet?)");
  *pool_base = block_ptrs[0];
  *pool_block_num = static_cast<int64_t>(swa_group->GetBlockAllocatorGroupConfig().device_block_num);
  return Status();
}

}  // namespace

Status ResolveMqaSwaBasePointers(ForwardingContext* forwarding_context,
                                 const std::shared_ptr<BlockAllocatorManager>& swa_block_allocator_manager) {
  if (forwarding_context == nullptr) {
    KLLM_LOG_INFO << "ResolveMqaSwaBasePointers: forwarding context not ready, skip";
    return Status();
  }

  // 遍历所有已分配的槽位（主 / build-ahead / 投机草稿）；未分配的槽位为 nullptr，跳过。
  const size_t slot_num = ForwardingContext::kModelInputSlotCount;
  for (size_t slot = 0; slot < slot_num; ++slot) {
    auto& model_input = forwarding_context->GetModelInput(slot);
    if (!model_input || !model_input->shared_attention_meta) {
      continue;
    }
    SharedAttentionMeta& shared_meta = *model_input->shared_attention_meta;
    // KLLM_PCP_OPT_8CARD_DP: the SWA block allocator stays node-wide (one group, rank/attn_tp), so index
    // it by kv_block_group_id_/kv_block_rank_id_ -- NOT attn_dp_group_id_/attn_dp_rank_id_, which are the
    // request-routing DP group (rank/4) and would address a non-existent group 1 on ranks 4-7.
    const uint32_t kv_block_group_id = static_cast<uint32_t>(model_input->kv_block_group_id_);
    const uint32_t kv_block_rank_id = static_cast<uint32_t>(model_input->kv_block_rank_id_);

    if (MqaSharedAttentionMeta* mqa = shared_meta.GetMqa();
        mqa != nullptr && mqa->layer_num_on_node > 0 && !mqa->layer_kv_cache_ptr_initialized) {
      void* pool_base = nullptr;
      int64_t pool_block_num = 0;
      STATUS_CHECK_RETURN(
          GetSwaPoolBase(swa_block_allocator_manager, kv_block_group_id, kv_block_rank_id, &pool_base,
                         &pool_block_num));
      STATUS_CHECK_RETURN(mqa->ResolveSwaBasePointers(pool_base, pool_block_num));
    }

    if (MqaV41SharedAttentionMeta* mqa_v41 = shared_meta.GetMqaV41();
        mqa_v41 != nullptr && mqa_v41->layer_num_on_node > 0 && !mqa_v41->layer_kv_cache_ptr_initialized) {
      void* pool_base = nullptr;
      int64_t pool_block_num = 0;
      STATUS_CHECK_RETURN(
          GetSwaPoolBase(swa_block_allocator_manager, kv_block_group_id, kv_block_rank_id, &pool_base,
                         &pool_block_num));
      STATUS_CHECK_RETURN(mqa_v41->ResolveSwaBasePointers(pool_base, pool_block_num));
    }
  }
  return Status();
}

}  // namespace ksana_llm
