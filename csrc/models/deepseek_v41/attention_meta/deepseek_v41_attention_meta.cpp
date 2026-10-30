/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"

#include <fmt/core.h>

#include <algorithm>
#include <limits>

#ifdef ENABLE_CUDA
#  include "3rdparty/LLM_kernels/csrc/kernels/nvidia/gather/gather.h"
#  include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#  include "device/nvidia/cuda_utils.h"
#endif
#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "configure/environment.h"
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
  // INT64 mirrors for the Kunlun compressor / indexer ops (unused on CUDA).
  positions_i64_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_token_num});
  positions_minus1_i64_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_token_num});
  state_slot_i64_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_token_num});
  c1_out_loc_i64_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_token_num});
  c2_out_loc_i64_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_token_num});
  query_start_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                  {static_cast<size_t>(runtime_config.max_batch_size) + 1});
  token_to_req_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});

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

void InitTailIndexer(IndexerSharedAttentionMeta& indexer, size_t capacity) {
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

}  // namespace

void DeepSeekV41TailAttentionMetadata::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                                            const DeepSeekV41SharedAttentionMeta& full_shared) {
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
  auto& mqa = shared->mqa_v41;
  mqa.raw_out_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  mqa.swa_block_indices_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity, MqaV41SharedAttentionMeta::kSwaSize});
  mqa.c1_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {batch_capacity + 1});
  mqa.c2_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {batch_capacity + 1});
  shared->mla.num_splits = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  InitTailIndexer(shared->c1_indexer, token_capacity);
  InitTailIndexer(shared->c2_indexer, token_capacity);
  token_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  input_ids = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  topk_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity, model_config.dsa->index_topk});
  if (model_config.dsv41_attn->IsHierarchicalIndexerEnabled()) {
    shared->dsa.hierarchical_candidate_blocks = Tensor(
        MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity, model_config.dsv41_attn->candidate_topk_blocks});
  }
#ifdef ENABLE_CUDA
  auto& meta = static_cast<DeepSeekV41FlashAttentionMeta&>(*flash);
  meta.mla.tile_scheduler_metadata = TailScheduler(full_shared.mla.tile_scheduler_metadatas.back());
  meta.mqa_v41.c1_tile_scheduler_metadata = TailScheduler(full_shared.mqa_v41.c1_tile_scheduler_metadatas.back());
  meta.mqa_v41.c2_tile_scheduler_metadata = TailScheduler(full_shared.mqa_v41.c2_tile_scheduler_metadatas.back());
#endif
  EventCreateWithFlags(&ready_event, EVENT_DISABLE_TIMING);
  event_initialized = true;
}

void DeepSeekV41TailAttentionMetadata::Reset() {
  prepared = false;
  source_rows_ready = false;
  full_tokens = 0;
  total_prefix_tokens = 0;
  layout.Clear();
  mixed_layout = {};
  raw_out_loc_host.clear();
  token_indices_host.clear();
  input_ids_host.clear();
  positions_host.clear();
  rotary_mask_host.clear();
  swa_indices_host.clear();
  if (flash) {
    flash->Reset();
    auto& meta = static_cast<DeepSeekV41FlashAttentionMeta&>(*flash);
    meta.c1_indexer.Reset();
    meta.c2_indexer.Reset();
    meta.mqa_v41.Reset();
  }
}

Status DeepSeekV41TailAttentionMetadata::Build(const DeepSeekV41FlashAttentionMeta& full_flash,
                                               const DeepSeekV41SharedAttentionMeta& full_shared,
                                               const RuntimeConfig& runtime_config, Stream& h2d_stream,
                                               const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages) {
  Reset();
  if (!shared || !flash || !event_initialized) {
    return Status(RET_INVALID_ARGUMENT, "Tail metadata has not been initialized");
  }
  if (full_flash.dp_reqs.empty()) return Status();
  if (runtime_config.parallel_basic_config.attn_data_parallel_size > 1 ||
      runtime_config.enable_non_contiguous_swa_mode || full_flash.dp_reqs.size() > batch_capacity ||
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
  full_tokens = full_flash.total_dp_input_ids_len + decode_tokens;
  size_t counted_full_tokens = 0;
  for (size_t r = 0; r < full_flash.dp_reqs.size(); ++r) {
    const auto& req = *full_flash.dp_reqs[r];
    counted_full_tokens += req.GetInputIdsLength();
    total_prefix_tokens += static_cast<size_t>(layout.swa_floors[r]);
    for (int32_t t = 0; t < layout.tail_lens[r]; ++t) {
      const int32_t pos = layout.swa_floors[r] + t;
      positions_host.push_back(pos);
      input_ids_host.push_back(req.forwarding_tokens->at(pos));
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
          input_ids_host.push_back(req->forwarding_tokens->at(pos));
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
  const size_t mixed_tokens = mixed_layout.token_indices.size();
  shared->rotary_embedding_pos.shape = {mixed_tokens};
  shared->rotary_embedding_mask.shape = {mixed_tokens};
  meta.rotary_embedding_pos.shape = {layout.total_tail_tokens};
  meta.rotary_embedding_mask.shape = {layout.total_tail_tokens};
  shared->c1_indexer.dp_decode_tokens = decode_tokens;
  shared->c2_indexer.dp_decode_tokens = decode_tokens;
  token_indices.shape = {mixed_tokens};
  input_ids.shape = {mixed_tokens};
  MemcpyAsync(token_indices.GetPtr<void>(), token_indices_host.data(), token_indices.GetTotalBytes(),
              MEMCPY_HOST_TO_DEVICE, h2d_stream);
  MemcpyAsync(input_ids.GetPtr<void>(), input_ids_host.data(), input_ids.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              h2d_stream);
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
#ifdef ENABLE_CUDA
  meta.mla.tile_scheduler_metadata.shape[2] = 0;
  meta.mqa_v41.c1_tile_scheduler_metadata.shape[2] = 0;
  meta.mqa_v41.c2_tile_scheduler_metadata.shape[2] = 0;
#endif
  topk_indices.shape[0] = mixed_tokens;
  if (shared->dsa.hierarchical_candidate_blocks.GetPtr<void>() != nullptr) {
    shared->dsa.hierarchical_candidate_blocks.shape[0] = mixed_tokens;
  }
  EventRecord(ready_event, h2d_stream);
  prepared = true;
  KLLM_LOG_DEBUG << "V4.1 tail metadata: full=" << full_tokens << " tail=" << layout.total_tail_tokens
                 << " requests=" << meta.dp_reqs.size();
  return Status();
}

Status DeepSeekV41TailAttentionMetadata::GatherSourceRows(const Tensor& full_topk,
                                                          const DeepSeekV41SharedAttentionMeta& full_shared,
                                                          Stream& compute_stream) {
  source_rows_ready = false;
  if (!prepared || full_topk.dtype != TYPE_INT32 || full_topk.shape.size() != 2 || full_topk.shape[0] < full_tokens ||
      full_topk.shape[1] != topk_indices.shape[1]) {
    return Status(RET_INVALID_ARGUMENT, "Tail top-k migration requires the current full source-layer result");
  }
  const auto& candidates = full_shared.dsa.hierarchical_candidate_blocks;
  auto& tail_candidates = shared->dsa.hierarchical_candidate_blocks;
  const bool migrate_candidates = tail_candidates.GetPtr<void>() != nullptr;
  if (migrate_candidates && (candidates.dtype != TYPE_INT32 || candidates.shape.size() != 2 ||
                             candidates.shape[0] < full_tokens || candidates.shape[1] != tail_candidates.shape[1])) {
    return Status(RET_INVALID_ARGUMENT, "Tail candidate migration requires the current full candidate-source result");
  }
#ifdef ENABLE_CUDA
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
#else
  return Status(RET_INVALID_ARGUMENT, "V4.1 tail result migration requires CUDA");
#endif
}

void DeepSeekV41TailAttentionMetadata::RestoreRows(Tensor& rows, const Tensor& full_view, Tensor& workspace,
                                                   Stream& compute_stream) const {
  KLLM_CHECK_WITH_INFO(rows.shape.size() == 2 && full_view.shape.size() == 2 &&
                           rows.shape[0] == layout.total_tail_tokens + mixed_layout.decode_tokens &&
                           rows.shape[1] == full_view.shape[1] && rows.dtype == full_view.dtype &&
                           rows.GetTotalBytes() <= workspace.GetTotalBytes(),
                       "Tail output rows must match the saved full layout and workspace capacity");
  const size_t row_bytes = rows.shape[1] * GetTypeSize(rows.dtype);
  MemcpyAsync(workspace.GetPtr<void>(), rows.GetPtr<void>(), rows.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              compute_stream);
  // full_view must retain ownership of the original backing, not be an unowned GetView.
  rows = full_view;
  MemsetAsync(rows.GetPtr<void>(), 0, rows.GetTotalBytes(), compute_stream);
  size_t packed_tail = 0;
  for (size_t r = 0; r < layout.tail_lens.size(); ++r) {
    const size_t count = layout.tail_lens[r];
    if (count != 0) {
      const size_t full_row = layout.token_indices[packed_tail];
      KLLM_CHECK_WITH_INFO(full_row + count <= full_view.shape[0], "Tail scatter exceeds full output rows");
      MemcpyAsync(rows.GetPtr<uint8_t>() + full_row * row_bytes, workspace.GetPtr<uint8_t>() + packed_tail * row_bytes,
                  count * row_bytes, MEMCPY_DEVICE_TO_DEVICE, compute_stream);
    }
    packed_tail += count;
  }
  if (mixed_layout.decode_tokens != 0) {
    KLLM_CHECK_WITH_INFO(mixed_layout.full_flash_tokens + mixed_layout.decode_tokens <= full_view.shape[0],
                         "Paged output scatter exceeds full rows");
    MemcpyAsync(rows.GetPtr<uint8_t>() + mixed_layout.full_flash_tokens * row_bytes,
                workspace.GetPtr<uint8_t>() + packed_tail * row_bytes, mixed_layout.decode_tokens * row_bytes,
                MEMCPY_DEVICE_TO_DEVICE, compute_stream);
  }
}

}  // namespace ksana_llm
