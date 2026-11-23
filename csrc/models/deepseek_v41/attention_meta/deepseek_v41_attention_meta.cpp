/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"

#include <fmt/core.h>

#include <algorithm>
#include <limits>
#include <type_traits>

#ifdef ENABLE_CUDA
#  include "3rdparty/LLM_kernels/csrc/kernels/nvidia/gather/gather.h"
#  include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#  include "device/nvidia/cuda_utils.h"
#elif defined(ENABLE_KUNLUN)
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#endif
#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "models/base/forwarding_context.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder.h"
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
  c2_layer_num_on_node =
      static_cast<int>(ComputeC2LayerNum(base_cfg, layer_start_on_node_param, layer_num_on_node_param));
  for (int layer_idx = 0; layer_idx < layer_num_on_node_param; ++layer_idx) {
    *layer_c2_state_ptr++ =
        c2_state_layout->GetKvCacheLayerOffsets(layer_idx, "attention").k_offset * static_cast<size_t>(c2_slot_num);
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

#if (defined(HAS_SM120) || defined(HAS_SM120A)) && defined(ENABLE_CUDA)
  PipelineConfig pipeline;
  Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline);
  // Reuse automatically within the existing serial model-input lifecycle. TP4/EP1
  // and TP8/EP8 are both safe: extra/top-k and request state remain layer-specific.
  if (runtime_config.max_pp_batch_num == 1 && pipeline.world_size == 1 && !runtime_config.separate_prefill_decode &&
      !runtime_config.enable_executor_build_ahead &&
      runtime_config.parallel_basic_config.attn_data_parallel_size == 1) {
    int device = 0;
    int major = 0;
    int minor = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    if (major == 12 && minor == 0 && llm_kernels::nvidia::IsFlashSparseMlaSupported()) {
      sm120_swa_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num * kSwaSize});
      sm120_swa_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
      reuse_sm120_swa_metadata = true;
      KLLM_LOG_INFO << "SM120 per-forward SWA metadata reuse enabled, rows=" << max_token_num;
    }
  }
#endif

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

DeepSeekV41SharedAttentionMeta::~DeepSeekV41SharedAttentionMeta() = default;

DeepSeekV41TailAttentionMetadata::~DeepSeekV41TailAttentionMetadata() {
  if (event_initialized) EventDestroy(ready_event);
}

namespace {

template <typename T>
void UploadTailVector(const std::vector<T>& host, Tensor& backing, Tensor& view, Stream& stream) {
  view = backing.GetView({host.size()});
  if (!host.empty()) {
    MemcpyAsync(view.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE, stream);
  }
}

#ifndef ENABLE_KUNLUN
// CUDA keeps its own tail indexer/attention metadata; Kunlun builds these in Dsv4IndexerMeta/Dsv41MqaMeta.
void InitTailIndexer(IndexerSharedAttentionMeta& indexer, size_t capacity) {
  indexer.chunk_capacity = capacity;
  indexer.cu_seq_len_end_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {capacity});
  indexer.cu_seq_len_k_start_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {capacity});
  indexer.cu_seq_len_k_end_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {capacity});
  indexer.cu_seq_len_blocks_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {capacity});
  indexer.batch_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {capacity});
  indexer.chunk_token_starts_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {capacity + 1});
  indexer.chunk_kv_token_ranges_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2 * capacity});
  indexer.chunk_max_compressed_kv_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {capacity});
}

void UploadTailIndexer(IndexerAttentionMeta& meta, IndexerSharedAttentionMeta& shared, Stream& stream) {
  UploadTailVector(meta.cu_seq_len_end_host, shared.cu_seq_len_end_tensor, meta.cu_seq_len_end_tensor, stream);
  UploadTailVector(meta.cu_seq_len_k_start_host, shared.cu_seq_len_k_start_tensor, meta.cu_seq_len_k_start_tensor,
                   stream);
  UploadTailVector(meta.cu_seq_len_k_end_host, shared.cu_seq_len_k_end_tensor, meta.cu_seq_len_k_end_tensor, stream);
  UploadTailVector(meta.cu_seq_len_blocks_host, shared.cu_seq_len_blocks_tensor, meta.cu_seq_len_blocks_tensor, stream);
  UploadTailVector(meta.batch_indices_host, shared.batch_indices_tensor, meta.batch_indices_tensor, stream);
}

Tensor TailScheduler(const Tensor& full) {
  auto shape = full.shape;
  KLLM_CHECK_WITH_INFO(shape.size() == 3, "Tail metadata requires a three-dimensional tile scheduler");
  shape[2] = 1;
  Tensor result(MemoryLocation::LOCATION_DEVICE, full.dtype, shape);
  result.shape[2] = 0;
  return result;
}
#endif

}  // namespace

void DeepSeekV41TailAttentionMetadata::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                                            const DeepSeekV41SharedAttentionMeta& full_shared, int rank,
                                            int layer_num_on_node, int layer_start_on_node, size_t max_table_block_num,
                                            BaseModelCacheLayout* cache_layout) {
#if !defined(ENABLE_CUDA) && !defined(ENABLE_KUNLUN)
  KLLM_CHECK_WITH_INFO(false, "decoder SWA bounded replay requires CUDA or Kunlun");
#else
  KLLM_CHECK_WITH_INFO(shared == nullptr, "Tail metadata must be initialized only once per ModelInput slot");
  KLLM_CHECK_WITH_INFO(model_config.dsa != nullptr && model_config.dsv41_attn != nullptr,
                       "Tail metadata requires V4.1 sparse attention config");
  batch_capacity = runtime_config.max_batch_size;
  token_capacity = runtime_config.max_step_token_num;
  shared = std::make_unique<DeepSeekV41SharedAttentionMeta>();
  flash = std::make_unique<DeepSeekV41FlashAttentionMeta>();
  shared->rotary_embedding_pos = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {token_capacity});
  shared->rotary_embedding_mask = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {token_capacity});
  shared->dsa.store_out_loc = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
#  ifdef ENABLE_KUNLUN
  KLLM_CHECK_WITH_INFO(cache_layout != nullptr && layer_num_on_node > 0 && max_table_block_num > 0,
                       "Kunlun tail metadata requires the node layer range and the block cache layout");
  shared->shared_mqa_v41.Init(runtime_config, model_config, layer_num_on_node, layer_start_on_node, *cache_layout);
  shared->shared_indexer.Init(runtime_config, model_config, layer_num_on_node, max_table_block_num, rank);
#  else
  // CUDA keeps its model-level tail metadata; the layer-level arguments are Kunlun-only.
  (void)rank;
  (void)layer_num_on_node;
  (void)layer_start_on_node;
  (void)max_table_block_num;
  (void)cache_layout;
  auto& mqa = shared->mqa_v41;
  mqa.raw_out_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  mqa.swa_block_indices_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity, MqaV41SharedAttentionMeta::kSwaSize});
  mqa.c1_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {batch_capacity + 1});
  mqa.c2_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {batch_capacity + 1});
  shared->mla.num_splits = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  InitTailIndexer(shared->c1_indexer, token_capacity);
  InitTailIndexer(shared->c2_indexer, token_capacity);
  auto& meta = static_cast<DeepSeekV41FlashAttentionMeta&>(*flash);
  meta.mla.tile_scheduler_metadata = TailScheduler(full_shared.mla.tile_scheduler_metadatas.back());
  meta.mqa_v41.c1_tile_scheduler_metadata = TailScheduler(full_shared.mqa_v41.c1_tile_scheduler_metadatas.back());
  meta.mqa_v41.c2_tile_scheduler_metadata = TailScheduler(full_shared.mqa_v41.c2_tile_scheduler_metadatas.back());
#  endif
  token_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  trunk_token_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  input_ids = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  topk_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity, model_config.dsa->index_topk});
  if (model_config.dsv41_attn->IsHierarchicalIndexerEnabled()) {
    shared->dsa.hierarchical_candidate_blocks = Tensor(
        MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity, model_config.dsv41_attn->candidate_topk_blocks});
  }
  EventCreateWithFlags(&ready_event, EVENT_DISABLE_TIMING);
  event_initialized = true;
#endif
}

void DeepSeekV41TailAttentionMetadata::Reset() {
  prepared = false;
  source_rows_ready = false;
  full_tokens = 0;
  total_prefix_tokens = 0;
  layout.Clear();
  mixed_layout = {};
  local_full_tokens = 0;
  trunk_tail_tokens = 0;
  trunk_token_starts.clear();
  trunk_tail_lens.clear();
  trunk_group_offsets.clear();
  raw_out_loc_host.clear();
  token_indices_host.clear();
  input_ids_host.clear();
  positions_host.clear();
  rotary_mask_host.clear();
  swa_indices_host.clear();
  if (flash) {
    flash->Reset();
#ifdef ENABLE_KUNLUN
    shared->shared_mqa_v41.ResetCursor();
    shared->shared_indexer.ResetCursor();
    shared->mqa_v41 = Dsv41MqaBatchMeta();
    static_cast<DeepSeekV41FlashAttentionMeta&>(*flash).indexer = Dsv4IndexerBatchMeta();
#elif defined(ENABLE_CUDA)
    auto& meta = static_cast<DeepSeekV41FlashAttentionMeta&>(*flash);
    meta.c1_indexer.Reset();
    meta.c2_indexer.Reset();
    meta.mqa_v41.Reset();
#endif
  }
}

namespace {

// Builds the row map for the trunk (residual stream) across every attention-DP group.
// `token_indices` are absolute rows in the original full packed batch; the packed trunk is
// ordered as [group0 flash tail | group0 decode | group1 flash tail | group1 decode | ...].
struct GlobalTrunkLayout {
  std::vector<int32_t> token_indices;
  std::vector<int32_t> token_starts;
  std::vector<int32_t> tail_lens;
  std::vector<int32_t> group_offsets;
  std::vector<int32_t> input_ids;
  size_t full_tokens = 0;
};

Status BuildGlobalTrunkLayout(const std::vector<const ForwardRequest*>& reqs, size_t window, size_t group_size,
                              GlobalTrunkLayout& layout) {
  layout = {};
  layout.group_offsets.assign(group_size, 0);
  size_t full_cursor = 0;
  size_t next_group = 0;
  int current_group = -1;
  bool seen_decode_in_group = false;
  for (const auto* req : reqs) {
    if (req == nullptr || req->forwarding_tokens == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "Global tail layout requires requests with forwarding_tokens");
    }
    if (req->attn_dp_group_id < 0 || req->attn_dp_group_id >= static_cast<int>(group_size) ||
        req->attn_dp_group_id + 1 < static_cast<int>(next_group)) {
      return Status(RET_INVALID_ARGUMENT, "Global tail layout requires DP-group-ordered requests");
    }
    if (static_cast<int>(req->attn_dp_group_id) != current_group) {
      current_group = static_cast<int>(req->attn_dp_group_id);
      seen_decode_in_group = false;
    }
    while (next_group <= static_cast<size_t>(req->attn_dp_group_id)) {
      layout.group_offsets[next_group++] = static_cast<int32_t>(layout.token_indices.size());
    }
    const bool is_flash = req->GetType() == ForwardRequestType::kFlash;
    if (!is_flash) {
      seen_decode_in_group = true;
    } else if (seen_decode_in_group) {
      return Status(RET_INVALID_ARGUMENT,
                    "Global tail layout requires flash requests to precede decode requests within each DP group");
    }
    const size_t input_len = req->GetInputIdsLength();
    const size_t seq_len = req->forwarding_tokens->size();
    const size_t tail_len = is_flash ? std::min(input_len, window) : input_len;
    const size_t pos_start = is_flash ? seq_len - tail_len : req->GetSkipTokenNum();
    if (tail_len > seq_len || pos_start > seq_len - tail_len) {
      return Status(RET_INVALID_ARGUMENT, "Global tail layout token slice exceeds forwarding_tokens size");
    }
    const size_t token_start = is_flash ? full_cursor + input_len - tail_len : full_cursor;
    layout.token_starts.push_back(static_cast<int32_t>(token_start));
    layout.tail_lens.push_back(static_cast<int32_t>(tail_len));
    for (size_t i = 0; i < tail_len; ++i) {
      layout.token_indices.push_back(static_cast<int32_t>(token_start + i));
      layout.input_ids.push_back((*req->forwarding_tokens)[pos_start + i]);
    }
    full_cursor += input_len;
  }
  while (next_group < group_size) {
    layout.group_offsets[next_group++] = static_cast<int32_t>(layout.token_indices.size());
  }
  layout.full_tokens = full_cursor;
  return Status();
}

}  // namespace

Status DeepSeekV41TailAttentionMetadata::Build(const DeepSeekV41FlashAttentionMeta& full_flash,
                                               const DeepSeekV41SharedAttentionMeta& full_shared,
                                               const RuntimeConfig& runtime_config, Stream& h2d_stream,
                                               const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages,
                                               const std::vector<ForwardRequest>* all_reqs) {
#if !defined(ENABLE_CUDA) && !defined(ENABLE_KUNLUN)
  return Status(RET_INVALID_ARGUMENT, "decoder SWA bounded replay requires CUDA or Kunlun");
#else
  Reset();
  if (!shared || !flash || !event_initialized) {
    return Status(RET_INVALID_ARGUMENT, "Tail metadata has not been initialized");
  }
  // Batch-wide invariants must run on every rank before any local-only (decode-only) early return,
  // otherwise flash and decode-only DP groups disagree on `prepared` and desynchronize collectives.
  if (runtime_config.parallel_basic_config.attn_cp_size > 1) {
    return Status(RET_INVALID_ARGUMENT, "Tail metadata does not support context parallelism (attn_cp_size > 1)");
  }
  if (runtime_config.enable_non_contiguous_swa_mode) {
    return Status(RET_INVALID_ARGUMENT,
                  "Tail metadata requires bounded V4.1 flash rows, contiguous SWA and a full block table");
  }
  const size_t dp_group_size = AttentionDpGroupCount(runtime_config.parallel_basic_config.tensor_parallel_size,
                                                     runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  if (all_reqs == nullptr && dp_group_size > 1) {
    return Status(RET_INVALID_ARGUMENT, "Tail metadata requires all_reqs when attention DP is enabled");
  }
  std::vector<const ForwardRequest*> all_req_ptrs;
  if (all_reqs != nullptr) {
    all_req_ptrs.reserve(all_reqs->size());
    for (const auto& req : *all_reqs) all_req_ptrs.push_back(&req);
  } else {
    all_req_ptrs.assign(full_flash.dp_reqs.begin(), full_flash.dp_reqs.end());
    if (pages != nullptr) {
      for (const auto& page : *pages) {
        all_req_ptrs.insert(all_req_ptrs.end(), page->dp_reqs.begin(), page->dp_reqs.end());
      }
    }
  }
  GlobalTrunkLayout trunk_layout;
  STATUS_CHECK_RETURN(BuildGlobalTrunkLayout(all_req_ptrs, MqaV41SharedAttentionMeta::kSwaSize, dp_group_size,
                                             trunk_layout));
  if (trunk_layout.token_indices.empty()) return Status();
  if (trunk_layout.token_indices.size() > token_capacity) {
    return Status(RET_INVALID_ARGUMENT, "Global tail rows exceed the independent token capacity");
  }
  full_tokens = trunk_layout.full_tokens;
  trunk_tail_tokens = trunk_layout.token_indices.size();
  const std::vector<int32_t> trunk_token_indices_host = trunk_layout.token_indices;
  const std::vector<int32_t> trunk_input_ids_host = trunk_layout.input_ids;
  trunk_token_starts = std::move(trunk_layout.token_starts);
  trunk_tail_lens = std::move(trunk_layout.tail_lens);
  trunk_group_offsets = std::move(trunk_layout.group_offsets);
  if (full_flash.dp_reqs.empty()) {
    // This DP group has no prefill rows. It participates in the global trunk gather/restore,
    // but keeps its normal paged attention metadata and dp_context_tokens == 0.
    local_full_tokens = 0;
    token_indices.shape = {0};
    topk_indices.shape[0] = 0;
    input_ids_host = trunk_input_ids_host;
    input_ids.shape = {trunk_tail_tokens};
    trunk_token_indices.shape = {trunk_tail_tokens};
    MemcpyAsync(trunk_token_indices.GetPtr<void>(), trunk_token_indices_host.data(),
                trunk_token_indices.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, h2d_stream);
    MemcpyAsync(input_ids.GetPtr<void>(), input_ids_host.data(), input_ids.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                h2d_stream);
    EventRecord(ready_event, h2d_stream);
    prepared = true;
    return Status();
  }
  if (full_flash.dp_reqs.size() > batch_capacity ||
      full_flash.total_dp_input_ids_len > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      full_flash.block_table.shape.size() != 2 || full_flash.block_table.shape[0] != full_flash.dp_reqs.size()) {
    return Status(RET_INVALID_ARGUMENT,
                  "Tail metadata requires bounded V4.1 flash rows, contiguous SWA and a full block table");
  }
  STATUS_CHECK_RETURN(BuildLateLayerTailLayout(full_flash.dp_reqs, MqaV41SharedAttentionMeta::kSwaSize, layout));
  if (layout.Empty()) return Status();
  if (layout.total_tail_tokens > token_capacity) {
    return Status(RET_INVALID_ARGUMENT, "Tail metadata exceeds its independent token capacity");
  }
  size_t decode_tokens = 0;
  if (pages) {
    for (const auto& page : *pages) decode_tokens += page->total_dp_input_ids_len;
  }
  STATUS_CHECK_RETURN(
      BuildLateLayerMixedLayout(layout, full_flash.total_dp_input_ids_len, decode_tokens, mixed_layout));
  if (mixed_layout.token_indices.size() > token_capacity) {
    return Status(RET_INVALID_ARGUMENT, "Mixed tail rows exceed independent backing capacity");
  }
  local_full_tokens = full_flash.total_dp_input_ids_len + decode_tokens;
  size_t counted_full_tokens = 0;
  for (size_t r = 0; r < full_flash.dp_reqs.size(); ++r) {
    const auto& req = *full_flash.dp_reqs[r];
    counted_full_tokens += req.GetInputIdsLength();
    total_prefix_tokens += static_cast<size_t>(layout.swa_floors[r]);
    for (int32_t t = 0; t < layout.tail_lens[r]; ++t) {
      const int32_t pos = layout.swa_floors[r] + t;
      positions_host.push_back(pos);
    }
  }
  if (counted_full_tokens != full_flash.total_dp_input_ids_len ||
      total_prefix_tokens > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return Status(RET_INVALID_ARGUMENT, "Full flash rows or absolute prefix lengths exceed the tail indexer contract");
  }
  token_indices_host.assign(mixed_layout.token_indices.begin(), mixed_layout.token_indices.end());
  if (pages) {
    for (const auto& page : *pages) {
      size_t count = 0;
      for (const auto* req : page->dp_reqs) {
        for (size_t pos = req->GetSkipTokenNum(); pos < req->forwarding_tokens->size(); ++pos) {
          positions_host.push_back(static_cast<int64_t>(pos));
          ++count;
        }
      }
      if (count != page->total_dp_input_ids_len) {
        return Status(RET_INVALID_ARGUMENT, "Paged bucket rows do not match the mixed tail layout");
      }
    }
  }
  rotary_mask_host.assign(mixed_layout.token_indices.size(), 1);
  auto& meta = static_cast<DeepSeekV41FlashAttentionMeta&>(*flash);
  meta.dp_reqs = full_flash.dp_reqs;
  meta.total_dp_input_ids_len = layout.total_tail_tokens;
  // q_seq_len == 0 is the existing FlashAttentionMeta sentinel for the flash scheduler slot;
  // the tail remains a context path because ModelInput::dp_context_tokens is the tail row count.
  meta.q_seq_len = 0;
  meta.use_cache = full_flash.use_cache;
  meta.block_table = full_flash.block_table;
  shared->block_table = full_flash.block_table;
  shared->layer_kv_cache_ptr = full_shared.layer_kv_cache_ptr;
  shared->layer_kv_cache_ptr_initialized = full_shared.layer_kv_cache_ptr_initialized;
  shared->dsa.layer_indexer_kv_cache_ptr = full_shared.dsa.layer_indexer_kv_cache_ptr;
#  ifdef ENABLE_KUNLUN
  std::vector<ForwardRequest*> mixed_requests(meta.dp_reqs.begin(), meta.dp_reqs.end());
  std::vector<int32_t> query_starts(layout.swa_floors.begin(), layout.swa_floors.end());
  std::vector<int32_t> query_lens(layout.tail_lens.begin(), layout.tail_lens.end());
  std::vector<int32_t> replay_floors(layout.swa_floors.begin(), layout.swa_floors.end());
  if (pages) {
    for (const auto& page : *pages) {
      for (auto* request : page->dp_reqs) {
        mixed_requests.push_back(request);
        const int32_t decode_len = static_cast<int32_t>(request->GetInputIdsLength());
        query_starts.push_back(static_cast<int32_t>(request->forwarding_tokens->size()) - decode_len);
        query_lens.push_back(decode_len);
        replay_floors.push_back(0);
      }
    }
  }
  shared->shared_mqa_v41.PartitionReplay(mixed_requests, query_starts, query_lens, replay_floors, shared->mqa_v41);
  shared->shared_mqa_v41.Prepare(shared->mqa_v41, full_shared.layer_kv_cache_ptr, h2d_stream);
  raw_out_loc_host = shared->mqa_v41.raw_out_loc_host;
  std::vector<int32_t> flash_query_starts(layout.swa_floors.begin(), layout.swa_floors.end());
  std::vector<int32_t> flash_query_lens(layout.tail_lens.begin(), layout.tail_lens.end());
  shared->shared_indexer.PartitionReplay(meta.dp_reqs, flash_query_starts, flash_query_lens, meta.indexer);
  // The tail owns an independent Dsv4IndexerMeta, whose host pointer table is allocated but never resolved
  // (only the standard builder fills it). The late-layer indexers would otherwise read a null cache base and
  // fault in the kernel. The layer cache addresses are layer-wide, so reuse the resolved full-batch table.
  if (full_shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>() == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Tail indexer requires the resolved indexer cache pointer table");
  }
  meta.indexer.layer_kv_cache_ptr_tensor = full_shared.dsa.layer_indexer_kv_cache_ptr;
  shared->shared_indexer.Prepare(meta.indexer, h2d_stream);
#  else
  auto& mqa = shared->mqa_v41;
  mqa.block_token_num = full_shared.mqa_v41.block_token_num;
  mqa.swa_block_size = full_shared.mqa_v41.swa_block_size;
  mqa.layer_num_on_node = full_shared.mqa_v41.layer_num_on_node;
  mqa.layer_swa_kv_cache_ptr_tensor = full_shared.mqa_v41.layer_swa_kv_cache_ptr_tensor;
  mqa.layer_kv_cache_ptr_initialized = full_shared.mqa_v41.layer_kv_cache_ptr_initialized;
  STATUS_CHECK_RETURN(
      BuildMqaV41TailHost(meta.dp_reqs, layout, mqa.block_token_num, meta.mqa_v41.raw_out_loc_host, swa_indices_host));
  raw_out_loc_host = meta.mqa_v41.raw_out_loc_host;
  if (pages) {
    for (const auto& page : *pages) {
      const auto& mqa_page = static_cast<const DeepSeekV41PagedAttentionMeta&>(*page).mqa_v41;
      if (mqa_page.raw_out_loc_host.size() != page->total_dp_input_ids_len) {
        return Status(RET_INVALID_ARGUMENT, "Missing paged SWA write locations for mixed tail");
      }
      raw_out_loc_host.insert(raw_out_loc_host.end(), mqa_page.raw_out_loc_host.begin(),
                              mqa_page.raw_out_loc_host.end());
    }
  }
#  endif
#  ifndef ENABLE_KUNLUN
  for (auto* indexer : {&shared->c1_indexer, &shared->c2_indexer}) {
    indexer->chunk_token_starts_host.shape = {token_capacity + 1};
    indexer->chunk_kv_token_ranges_host.shape = {2 * token_capacity};
    indexer->chunk_max_compressed_kv_lens_host.shape = {token_capacity};
  }
  STATUS_CHECK_RETURN(BuildV41TailIndexerHost(full_flash.c1_indexer, full_shared.c1_indexer, layout, meta.c1_indexer,
                                              shared->c1_indexer));
  STATUS_CHECK_RETURN(BuildV41TailIndexerHost(full_flash.c2_indexer, full_shared.c2_indexer, layout, meta.c2_indexer,
                                              shared->c2_indexer));
  UploadTailIndexer(meta.c1_indexer, shared->c1_indexer, h2d_stream);
  UploadTailIndexer(meta.c2_indexer, shared->c2_indexer, h2d_stream);
  UploadTailVector(positions_host, shared->rotary_embedding_pos, meta.rotary_embedding_pos, h2d_stream);
  UploadTailVector(rotary_mask_host, shared->rotary_embedding_mask, meta.rotary_embedding_mask, h2d_stream);
#  endif
  const size_t mixed_tokens = mixed_layout.token_indices.size();
#  ifndef ENABLE_KUNLUN
  shared->rotary_embedding_pos.shape = {mixed_tokens};
  shared->rotary_embedding_mask.shape = {mixed_tokens};
  meta.rotary_embedding_pos.shape = {layout.total_tail_tokens};
  meta.rotary_embedding_mask.shape = {layout.total_tail_tokens};
  shared->c1_indexer.dp_decode_tokens = decode_tokens;
  shared->c2_indexer.dp_decode_tokens = decode_tokens;
#  endif
  token_indices.shape = {mixed_tokens};
  input_ids_host = trunk_input_ids_host;
  input_ids.shape = {trunk_tail_tokens};
  trunk_token_indices.shape = {trunk_tail_tokens};
  MemcpyAsync(token_indices.GetPtr<void>(), token_indices_host.data(), token_indices.GetTotalBytes(),
              MEMCPY_HOST_TO_DEVICE, h2d_stream);
  MemcpyAsync(trunk_token_indices.GetPtr<void>(), trunk_token_indices_host.data(),
              trunk_token_indices.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, h2d_stream);
  MemcpyAsync(input_ids.GetPtr<void>(), input_ids_host.data(), input_ids.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              h2d_stream);
#  ifndef ENABLE_KUNLUN
  mqa.raw_out_loc_tensor.shape = {mixed_tokens};
  MemcpyAsync(mqa.raw_out_loc_tensor.GetPtr<void>(), raw_out_loc_host.data(), mixed_tokens * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, h2d_stream);
  meta.mqa_v41.raw_out_loc_tensor = mqa.raw_out_loc_tensor.GetView({layout.total_tail_tokens});
  meta.mqa_v41.swa_block_indices_tensor =
      mqa.swa_block_indices_tensor.GetView({layout.total_tail_tokens, MqaV41SharedAttentionMeta::kSwaSize});
  MemcpyAsync(meta.mqa_v41.swa_block_indices_tensor.GetPtr<void>(), swa_indices_host.data(),
              swa_indices_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, h2d_stream);
  meta.dsa.store_out_loc = shared->dsa.store_out_loc.GetView({layout.total_tail_tokens});
  MemsetAsync(meta.dsa.store_out_loc.GetPtr<void>(), 0xff, meta.dsa.store_out_loc.GetTotalBytes(), h2d_stream);
  meta.mla.num_splits = shared->mla.num_splits.GetView({2});
  meta.mqa_v41.c1_num_splits = mqa.c1_num_splits_tensor.GetView({meta.dp_reqs.size() + 1});
  meta.mqa_v41.c2_num_splits = mqa.c2_num_splits_tensor.GetView({meta.dp_reqs.size() + 1});
  meta.mla.tile_scheduler_metadata.shape[2] = 0;
  meta.mqa_v41.c1_tile_scheduler_metadata.shape[2] = 0;
  meta.mqa_v41.c2_tile_scheduler_metadata.shape[2] = 0;
#  endif
  topk_indices.shape[0] = mixed_tokens;
  if (shared->dsa.hierarchical_candidate_blocks.GetPtr<void>() != nullptr) {
    shared->dsa.hierarchical_candidate_blocks.shape[0] = mixed_tokens;
  }
  EventRecord(ready_event, h2d_stream);
  prepared = true;
  KLLM_LOG_DEBUG << "V4.1 tail metadata: full=" << full_tokens << " tail=" << layout.total_tail_tokens
                 << " requests=" << meta.dp_reqs.size();
  return Status();
#endif
}

#ifndef ENABLE_KUNLUN
Status DeepSeekV41TailAttentionMetadata::GatherSourceRows(const Tensor& full_topk,
                                                          const DeepSeekV41SharedAttentionMeta& full_shared,
                                                          Stream& compute_stream) {
  source_rows_ready = false;
  if (!prepared || full_topk.dtype != TYPE_INT32 || full_topk.shape.size() != 2 ||
      full_topk.shape[0] < local_full_tokens || full_topk.shape[1] != topk_indices.shape[1]) {
    return Status(RET_INVALID_ARGUMENT, "Tail top-k migration requires the current full source-layer result");
  }
  const auto& candidates = full_shared.dsa.hierarchical_candidate_blocks;
  auto& tail_candidates = shared->dsa.hierarchical_candidate_blocks;
  const bool migrate_candidates = tail_candidates.GetPtr<void>() != nullptr;
  if (migrate_candidates &&
      (candidates.dtype != TYPE_INT32 || candidates.shape.size() != 2 ||
       candidates.shape[0] < local_full_tokens || candidates.shape[1] != tail_candidates.shape[1])) {
    return Status(RET_INVALID_ARGUMENT, "Tail candidate migration requires the current full candidate-source result");
  }
#  ifdef ENABLE_CUDA
  StreamWaitEvent(compute_stream, ready_event);
  CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::GatherFirstDim(
      full_topk.GetPtr<void>(), token_indices.GetPtr<int>(), mixed_layout.token_indices.size(),
      full_topk.shape[1] * sizeof(int32_t), topk_indices.GetPtr<void>(), compute_stream.Get()));
  if (migrate_candidates) {
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::GatherFirstDim(
        candidates.GetPtr<void>(), token_indices.GetPtr<int>(), mixed_layout.token_indices.size(),
        candidates.shape[1] * sizeof(int32_t), tail_candidates.GetPtr<void>(), compute_stream.Get()));
  }
  source_rows_ready = true;
  return Status();
#  else
  return Status(RET_INVALID_ARGUMENT, "V4.1 tail result migration requires CUDA");
#  endif
}
#else
Status DeepSeekV41TailAttentionMetadata::GatherSourceRows(const Tensor& full_topk,
                                                          const DeepSeekV41SharedAttentionMeta& full_shared,
                                                          GatherFirstDimLayer& gather, Stream& compute_stream) {
  source_rows_ready = false;
  if (!prepared || full_topk.dtype != TYPE_INT32 || full_topk.shape.size() != 2 ||
      full_topk.shape[0] < local_full_tokens || full_topk.shape[1] != topk_indices.shape[1]) {
    return Status(RET_INVALID_ARGUMENT, "Tail top-k migration requires the current full source-layer result");
  }
  const auto& candidates = full_shared.dsa.hierarchical_candidate_blocks;
  auto& tail_candidates = shared->dsa.hierarchical_candidate_blocks;
  const bool migrate_candidates = tail_candidates.GetPtr<void>() != nullptr;
  if (migrate_candidates &&
      (candidates.dtype != TYPE_INT32 || candidates.shape.size() != 2 ||
       candidates.shape[0] < local_full_tokens || candidates.shape[1] != tail_candidates.shape[1])) {
    return Status(RET_INVALID_ARGUMENT, "Tail candidate migration requires the current full candidate-source result");
  }
  StreamWaitEvent(compute_stream, ready_event);
  STATUS_CHECK_RETURN(gather.Forward(&full_topk, &token_indices, &topk_indices));
  if (migrate_candidates) {
    STATUS_CHECK_RETURN(gather.Forward(&candidates, &token_indices, &tail_candidates));
  }
  source_rows_ready = true;
  return Status();
}
#endif

#ifndef ENABLE_KUNLUN
void DeepSeekV41TailAttentionMetadata::RestoreRows(Tensor& rows, const Tensor& full_view, const Tensor& workspace,
                                                   Stream& compute_stream, Context* context) const {
  (void)context;
  KLLM_CHECK_WITH_INFO(rows.shape.size() == 2 && full_view.shape.size() == 2 &&
                           rows.shape[0] == trunk_tail_tokens && rows.shape[1] == full_view.shape[1] &&
                           rows.dtype == full_view.dtype && rows.GetTotalBytes() <= workspace.GetTotalBytes(),
                       "Tail output rows must match the saved global layout and workspace capacity");
  const size_t row_bytes = rows.shape[1] * GetTypeSize(rows.dtype);
  MemcpyAsync(workspace.GetPtr<void>(), rows.GetPtr<void>(), rows.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              compute_stream);
  // full_view must retain ownership of the original backing, not be an unowned GetView.
  rows = full_view;
  MemsetAsync(rows.GetPtr<void>(), 0, rows.GetTotalBytes(), compute_stream);
  size_t packed = 0;
  for (size_t r = 0; r < trunk_tail_lens.size(); ++r) {
    const size_t count = trunk_tail_lens[r];
    const size_t full_row = trunk_token_starts[r];
    KLLM_CHECK_WITH_INFO(full_row + count <= full_view.shape[0], "Tail scatter exceeds full output rows");
    if (count != 0) {
      MemcpyAsync(rows.GetPtr<uint8_t>() + full_row * row_bytes,
                  workspace.GetPtr<uint8_t>() + packed * row_bytes, count * row_bytes, MEMCPY_DEVICE_TO_DEVICE,
                  compute_stream);
    }
    packed += count;
  }
  KLLM_CHECK_WITH_INFO(packed == trunk_tail_tokens, "Tail scatter must consume every packed row");
}

#else
void DeepSeekV41TailAttentionMetadata::RestoreRows(Tensor& rows, const Tensor& full_view, const Tensor& workspace,
                                                   Stream& compute_stream, Context* context) const {
  KLLM_CHECK_WITH_INFO(rows.shape.size() == 2 && full_view.shape.size() == 2 &&
                           rows.shape[0] == layout.total_tail_tokens + mixed_layout.decode_tokens &&
                           rows.shape[1] == full_view.shape[1] && rows.dtype == full_view.dtype &&
                           rows.GetTotalBytes() <= workspace.GetTotalBytes(),
                       "Tail output rows must match the saved full layout and workspace capacity");
  KLLM_CHECK_WITH_INFO(context != nullptr && context->device != nullptr,
                       "Kunlun tail restore requires a device context");
  auto* xpu_ctx =
      static_cast<xpytorch::xpu::api::Context*>(context->device->ext->GetXpuKernelContext(compute_stream.Get()));
  const size_t cols = rows.shape[1];
  const size_t compact_rows = rows.shape[0];
  const size_t full_rows = full_view.shape[0];

  auto restore_typed = [&](auto* type_tag) {
    using T = std::remove_pointer_t<decltype(type_tag)>;
    T* compact = rows.GetPtr<T>();
    T* staging = workspace.GetPtr<T>();
    KLLM_CHECK_WITH_INFO(XpuCopy<T>(xpu_ctx, compact, staging, compact_rows * cols) == 0,
                         "Kunlun tail restore failed to stage compact rows");

    // full_view must retain ownership of the original backing, not be an unowned GetView.
    rows = full_view;
    T* full = rows.GetPtr<T>();
    auto clear_range = [&](size_t begin, size_t end) {
      if (end > begin) {
        KLLM_CHECK_WITH_INFO(end <= full_rows, "Tail clear range exceeds full output rows");
        KLLM_CHECK_WITH_INFO(XpuConstant<T>(xpu_ctx, full + begin * cols, (end - begin) * cols, static_cast<T>(0)) == 0,
                             "Kunlun tail restore failed to clear discarded rows");
      }
    };

    // Same row-map contract as the CUDA branch: the scatter indexes token_indices by the packed tail cursor.
    KLLM_CHECK_WITH_INFO(layout.token_indices.size() == layout.total_tail_tokens,
                         "Tail row map must cover exactly the tail tokens");
    size_t packed_tail = 0;
    size_t full_cursor = 0;
    for (size_t r = 0; r < layout.tail_lens.size(); ++r) {
      const size_t count = layout.tail_lens[r];
      if (count != 0) {
        const size_t full_row = layout.token_indices[packed_tail];
        KLLM_CHECK_WITH_INFO(full_row >= full_cursor && full_row + count <= mixed_layout.full_flash_tokens,
                             "Tail scatter rows must be ordered inside the full flash rows");
        clear_range(full_cursor, full_row);
        KLLM_CHECK_WITH_INFO(
            XpuCopy<T>(xpu_ctx, staging + packed_tail * cols, full + full_row * cols, count * cols) == 0,
            "Kunlun tail restore failed to scatter flash rows");
        full_cursor = full_row + count;
      }
      packed_tail += count;
    }
    KLLM_CHECK_WITH_INFO(packed_tail == layout.total_tail_tokens, "Tail row map must be fully consumed");
    KLLM_CHECK_WITH_INFO(mixed_layout.full_flash_tokens >= full_cursor,
                         "Tail flash rows exceed the full flash output range");
    clear_range(full_cursor, mixed_layout.full_flash_tokens);
    const size_t decode_end = mixed_layout.full_flash_tokens + mixed_layout.decode_tokens;
    KLLM_CHECK_WITH_INFO(decode_end <= full_rows, "Paged output scatter exceeds full rows");
    if (mixed_layout.decode_tokens != 0) {
      KLLM_CHECK_WITH_INFO(
          XpuCopy<T>(xpu_ctx, staging + packed_tail * cols, full + mixed_layout.full_flash_tokens * cols,
                     mixed_layout.decode_tokens * cols) == 0,
          "Kunlun tail restore failed to scatter paged rows");
    }
    clear_range(decode_end, full_rows);
  };

  switch (rows.dtype) {
    case TYPE_FP16:
      restore_typed(static_cast<float16*>(nullptr));
      break;
    case TYPE_BF16:
      restore_typed(static_cast<bfloat16*>(nullptr));
      break;
    case TYPE_FP32:
      restore_typed(static_cast<float*>(nullptr));
      break;
    default:
      KLLM_THROW(fmt::format("Kunlun tail restore does not support dtype {}", rows.dtype));
  }
}
#endif

}  // namespace ksana_llm
