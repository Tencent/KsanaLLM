/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"

#include <fmt/core.h>

#include <algorithm>
#include <utility>

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/dsv4_sparse_idx/dsv4_sparse_idx.h"
#  include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#  include "device/nvidia/cuda_utils.h"
#endif
#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "layers/gather_first_dim_layer.h"
#include "models/base/forwarding_context.h"
#include "models/base/model_input.h"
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
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  if (ready_event.Get()) EventDestroy(ready_event);
#endif
}

namespace {

template <typename T>
void UploadTailVector(const std::vector<T>& host, Tensor& tensor, Stream& stream) {
  tensor.shape = {host.size()};
  if (!host.empty()) {
    MemcpyAsync(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE, stream);
  }
}

template <typename T>
void UploadTailVector(const std::vector<T>& host, Tensor& backing, Tensor& view, Stream& stream) {
  view = backing.GetView({host.size()});
  UploadTailVector(host, view, stream);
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

size_t DeepSeekV41TailAttentionMetadata::TokenCapacity(const RuntimeConfig& runtime_config) {
  const size_t per_request =
      std::max(MqaV41SharedAttentionMeta::kSwaSize, static_cast<size_t>(GetDecodeTokenNumThreshold()));
  return std::min(runtime_config.max_step_token_num, static_cast<size_t>(runtime_config.max_batch_size) * per_request);
}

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
  KLLM_CHECK_WITH_INFO(!runtime_config.enable_non_contiguous_swa_mode,
                       "DeepSeekV41TailAttentionMetadata requires contiguous SWA block offsets");
  KLLM_CHECK_WITH_INFO(model_config.vocab_size > 0, "Tail metadata requires a positive vocab_size");
  vocab_size = model_config.vocab_size;
  mm_prefix_image_token_id = model_config.mm_prefix_image_token_id;
  token_capacity = TokenCapacity(runtime_config);
  shared = std::make_unique<DeepSeekV41SharedAttentionMeta>();
  flash = std::make_unique<DeepSeekV41FlashAttentionMeta>();
#  ifdef ENABLE_KUNLUN
  KLLM_CHECK_WITH_INFO(cache_layout != nullptr && layer_num_on_node > 0 && max_table_block_num > 0,
                       "Kunlun tail metadata requires the node layer range and the block cache layout");
  RuntimeConfig tail_runtime = runtime_config;
  tail_runtime.max_step_token_num = token_capacity;
  shared->shared_mqa_v41.Init(tail_runtime, model_config, layer_num_on_node, layer_start_on_node, *cache_layout);
  shared->shared_indexer.Init(tail_runtime, model_config, layer_num_on_node, max_table_block_num, rank);
#  else
  // CUDA keeps its model-level tail metadata; the layer-level arguments are Kunlun-only.
  (void)rank;
  (void)layer_num_on_node;
  (void)layer_start_on_node;
  (void)max_table_block_num;
  (void)cache_layout;
  shared->rotary_embedding_pos = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {token_capacity});
  shared->dsa.store_out_loc = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  auto& mqa = shared->mqa_v41;
  mqa.raw_out_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  mqa.swa_block_indices_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity, MqaV41SharedAttentionMeta::kSwaSize});
  mqa.c1_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {runtime_config.max_batch_size + 1});
  shared->mla.num_splits = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  InitTailIndexer(shared->c1_indexer, token_capacity);
#    if defined(HAS_SM120) || defined(HAS_SM120A)
  mqa.reuse_sm120_swa_metadata = full_shared.mqa_v41.reuse_sm120_swa_metadata;
  if (mqa.reuse_sm120_swa_metadata) {
    mqa.sm120_swa_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  }
#    endif
  auto& meta = static_cast<DeepSeekV41FlashAttentionMeta&>(*flash);
  meta.mla.tile_scheduler_metadata = TailScheduler(full_shared.mla.tile_scheduler_metadatas.back());
  meta.mqa_v41.c1_tile_scheduler_metadata = TailScheduler(full_shared.mqa_v41.c1_tile_scheduler_metadatas.back());
#  endif
  trunk_token_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  token_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  input_ids = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  size_t topk_capacity = token_capacity;
#  ifdef ENABLE_KUNLUN
  if (Dsv4IndexerShardMeta::SupportsSharding(tail_runtime)) {
    topk_capacity += runtime_config.parallel_basic_config.tensor_parallel_size - 1;
  }
#  endif
  tail_topk_indices =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {topk_capacity, model_config.dsa->index_topk});
  if (model_config.dsv41_attn->IsHierarchicalIndexerEnabled()) {
    shared->dsa.hierarchical_candidate_blocks = Tensor(
        MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity, model_config.dsv41_attn->candidate_topk_blocks});
  }
  EventCreateWithFlags(&ready_event, EVENT_DISABLE_TIMING);
#endif
}

void DeepSeekV41TailAttentionMetadata::Reset() {
  prepared = false;
  full_tokens = 0;
  local_full_tokens = 0;
  trunk_tail_tokens = 0;
  trunk_token_indices_host.clear();
  trunk_token_starts.clear();
  trunk_tail_lens.clear();
  trunk_group_offsets.clear();
  total_prefix_tokens = 0;
  layout.Clear();
  token_indices_host.clear();
  input_ids_host.clear();
  logits_indices_host.clear();
#ifdef ENABLE_CUDA
  raw_out_loc_host.clear();
  positions_host.clear();
  swa_indices_host.clear();
#endif
  if (flash) {
    flash->Reset();
#ifdef ENABLE_KUNLUN
    shared->shared_mqa_v41.ResetCursor();
    shared->shared_indexer.ResetCursor();
#elif defined(ENABLE_CUDA)
    auto& meta = static_cast<DeepSeekV41FlashAttentionMeta&>(*flash);
    meta.c1_indexer.Reset();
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
  std::vector<uint64_t> logits_indices;
  size_t full_tokens = 0;
};

struct TokenClampConfig {
  uint32_t vocab_size = 0;
  int mm_prefix_image_token_id = -1;
};

Status BuildGlobalTrunkLayout(const std::vector<ForwardRequest>& reqs, size_t window, size_t group_size,
                              const TokenClampConfig& clamp_config, GlobalTrunkLayout& layout) {
  layout = {};
  layout.group_offsets.assign(group_size, 0);
  size_t full_cursor = 0;
  size_t next_group = 0;
  bool seen_decode_in_group = false;
  for (const auto& req : reqs) {
    if (req.forwarding_tokens == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "Global tail layout requires requests with forwarding_tokens");
    }
    const size_t group_id = req.attn_dp_group_id;
    if (group_id >= group_size || group_id + 1 < next_group) {
      return Status(RET_INVALID_ARGUMENT, "Global tail layout requires DP-group-ordered requests");
    }
    if (group_id >= next_group) seen_decode_in_group = false;
    while (next_group <= group_id) {
      layout.group_offsets[next_group++] = static_cast<int32_t>(layout.token_indices.size());
    }
    const bool is_flash = req.GetType() == ForwardRequestType::kFlash;
    if (!is_flash) {
      seen_decode_in_group = true;
    } else if (seen_decode_in_group) {
      return Status(RET_INVALID_ARGUMENT,
                    "Global tail layout requires flash requests to precede decode requests within each DP group");
    }
    const size_t input_len = req.GetInputIdsLength();
    const size_t seq_len = req.forwarding_tokens->size();
    const size_t tail_len = is_flash ? std::min(input_len, window) : input_len;
    const size_t pos_start = is_flash ? seq_len - tail_len : req.GetSkipTokenNum();
    if (tail_len > seq_len || pos_start > seq_len - tail_len) {
      return Status(RET_INVALID_ARGUMENT, "Global tail layout token slice exceeds forwarding_tokens size");
    }
    const size_t token_start = is_flash ? full_cursor + input_len - tail_len : full_cursor;
    layout.token_starts.push_back(static_cast<int32_t>(token_start));
    layout.tail_lens.push_back(static_cast<int32_t>(tail_len));
    for (size_t i = 0; i < tail_len; ++i) {
      layout.token_indices.push_back(static_cast<int32_t>(token_start + i));
      layout.input_ids.push_back(ClampEmbeddingTokenId((*req.forwarding_tokens)[pos_start + i], clamp_config.vocab_size,
                                                       clamp_config.mm_prefix_image_token_id));
    }
    if (req.own_logits_row_num > tail_len) {
      return Status(RET_INVALID_ARGUMENT, "Requested logits rows fall outside the global decoder tail");
    }
    for (size_t row = layout.input_ids.size() - req.own_logits_row_num; row < layout.input_ids.size(); ++row) {
      layout.logits_indices.push_back(row);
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
  if (!shared || !flash || !ready_event.Get()) {
    return Status(RET_INVALID_ARGUMENT, "Tail metadata has not been initialized");
  }
  const size_t dp_group_size = AttentionDpGroupCount(runtime_config.parallel_basic_config.tensor_parallel_size,
                                                     runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  const bool cross_dp = dp_group_size > 1;
  GlobalTrunkLayout trunk;
  if (cross_dp) {
    // Configuration guarantees CP size 1 and contiguous SWA; the creator supplies all DP groups' requests.
    if (all_reqs == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "Cross-DP tail metadata requires all_reqs");
    }
    STATUS_CHECK_RETURN(BuildGlobalTrunkLayout(*all_reqs, MqaV41SharedAttentionMeta::kSwaSize, dp_group_size,
                                               TokenClampConfig{vocab_size, mm_prefix_image_token_id}, trunk));
    if (trunk.token_indices.empty()) return Status();
    if (trunk.token_indices.size() > token_capacity) {
      return Status(RET_INVALID_ARGUMENT, "Global tail rows exceed the independent token capacity");
    }
  }
  if (full_flash.dp_reqs.empty()) {
    if (!cross_dp) return Status();
    token_indices.shape = {0};
    tail_topk_indices.shape[0] = 0;
  } else {
    // The local attention layout uses this DP group's packed rows.
    STATUS_CHECK_RETURN(BuildLateLayerTailLayout(full_flash.dp_reqs, MqaV41SharedAttentionMeta::kSwaSize, layout));
    // The GLOBAL new-token count of this batch, summed from the requests by BuildLateLayerTailLayout
    // rather than read off full_flash.total_dp_input_ids_len: under PCP
    // ModelInput::PrepareCpFlashSlots has already narrowed that field to this rank's zigzag-local
    // share, while the row space below (and the trunk gather in
    // DeepSeekV41Model::GatherTailRowsInPlace) needs the full packed extend. The late layers run the
    // whole tail redundantly on every CP rank -- the trunk is all-gathered back to full width at the
    // end of each attention block -- so the tail's row space is CP-independent by construction.
    const size_t global_full_tokens = layout.total_extend_tokens;
    // Outside CP the narrowed field does not exist, so the two must agree; a mismatch there means the
    // flash meta and the requests disagree about this batch. Under CP the field only holds this rank's
    // zigzag-local share, so only a magnitude relation can be checked: the global count must cover it.
    if (runtime_config.parallel_basic_config.attn_cp_size > 1) {
      if (global_full_tokens < full_flash.total_dp_input_ids_len) {
        return Status(RET_INVALID_ARGUMENT, "Tail row space is smaller than this rank's CP share");
      }
    } else if (global_full_tokens != full_flash.total_dp_input_ids_len) {
      return Status(RET_INVALID_ARGUMENT, "Flash meta and the requests disagree about this batch");
    }
    if (!cross_dp && layout.total_tail_tokens == global_full_tokens) return Status();
    STATUS_CHECK_RETURN(BuildLocalMetadata(full_flash, full_shared, pages, h2d_stream));
  }
  if (cross_dp) {
    full_tokens = trunk.full_tokens;
    trunk_tail_tokens = trunk.token_indices.size();
    trunk_token_indices_host = std::move(trunk.token_indices);
    trunk_token_starts = std::move(trunk.token_starts);
    trunk_tail_lens = std::move(trunk.tail_lens);
    trunk_group_offsets = std::move(trunk.group_offsets);
    input_ids_host = std::move(trunk.input_ids);
    logits_indices_host = std::move(trunk.logits_indices);
    UploadTailVector(trunk_token_indices_host, trunk_token_indices, h2d_stream);
  }
  UploadTailVector(input_ids_host, input_ids, h2d_stream);
  EventRecord(ready_event, h2d_stream);
  prepared = true;
  KLLM_LOG_DEBUG << "V4.1 tail metadata: full=" << full_tokens << " tail=" << layout.total_tail_tokens
                 << " requests=" << full_flash.dp_reqs.size();
  return Status();
#endif
}

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
Status DeepSeekV41TailAttentionMetadata::BuildLocalMetadata(
    const DeepSeekV41FlashAttentionMeta& full_flash, const DeepSeekV41SharedAttentionMeta& full_shared,
    const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages, Stream& h2d_stream) {
#  ifdef ENABLE_KUNLUN
  // The tail owns an unresolved indexer pointer table. Reuse the full batch's layer-wide cache addresses.
  if (full_shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>() == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Tail indexer requires the resolved indexer cache pointer table");
  }
#  else
  if (full_flash.block_table.shape.size() != 2 || full_flash.block_table.shape[0] != full_flash.dp_reqs.size()) {
    return Status(RET_INVALID_ARGUMENT, "Tail metadata requires a full flash block table");
  }
#  endif
  auto append_input_ids = [this](const ForwardRequest& req, size_t start) {
    const auto& tokens = *req.forwarding_tokens;
    for (size_t i = start; i < tokens.size(); ++i) {
      input_ids_host.push_back(ClampEmbeddingTokenId(tokens[i], vocab_size, mm_prefix_image_token_id));
    }
    // Readers select the request's last rows, in the same batch-major order as ModelInput.
    for (size_t row = input_ids_host.size() - req.own_logits_row_num; row < input_ids_host.size(); ++row) {
      logits_indices_host.push_back(row);
    }
#  ifdef ENABLE_CUDA
    for (size_t pos = start; pos < tokens.size(); ++pos) positions_host.push_back(pos);
#  endif
  };
  for (size_t r = 0; r < full_flash.dp_reqs.size(); ++r) {
    total_prefix_tokens += static_cast<size_t>(layout.query_starts[r]);
    append_input_ids(*full_flash.dp_reqs[r], layout.query_starts[r]);
  }
  size_t decode_tokens = 0;
  if (pages) {
    for (const auto& page : *pages) {
      decode_tokens += page->total_dp_input_ids_len;
      for (const auto* req : page->dp_reqs) append_input_ids(*req, req->GetSkipTokenNum());
    }
  }
  // layout.total_extend_tokens, not full_flash.total_dp_input_ids_len: PCP narrows the latter to
  // this rank's zigzag-local share, while the tail's row space is the global packed extend.
  const size_t global_full_tokens = layout.total_extend_tokens;
  local_full_tokens = full_tokens = global_full_tokens + decode_tokens;
  token_indices_host.assign(layout.token_indices.begin(), layout.token_indices.end());
  for (size_t row = global_full_tokens; row < local_full_tokens; ++row) {
    token_indices_host.push_back(static_cast<int32_t>(row));
  }
  UploadTailVector(token_indices_host, token_indices, h2d_stream);
  auto& meta = static_cast<DeepSeekV41FlashAttentionMeta&>(*flash);
  meta.dp_reqs = full_flash.dp_reqs;
  meta.total_dp_input_ids_len = layout.total_tail_tokens;
  // Zero keeps the tail in the existing flash scheduler slot.
  meta.q_seq_len = 0;
  meta.use_cache = full_flash.use_cache;
  shared->layer_kv_cache_ptr = full_shared.layer_kv_cache_ptr;
  shared->layer_kv_cache_ptr_initialized = full_shared.layer_kv_cache_ptr_initialized;
  shared->dsa.layer_indexer_kv_cache_ptr = full_shared.dsa.layer_indexer_kv_cache_ptr;
  STATUS_CHECK_RETURN(BuildAttentionMetadata(full_flash, full_shared, pages, h2d_stream));
  const size_t mixed_tokens = token_indices_host.size();
  tail_topk_indices.shape[0] = mixed_tokens;
  if (shared->dsa.hierarchical_candidate_blocks.GetPtr<void>() != nullptr) {
    shared->dsa.hierarchical_candidate_blocks.shape[0] = mixed_tokens;
  }
  return Status();
}

Status DeepSeekV41TailAttentionMetadata::BuildAttentionMetadata(
    const DeepSeekV41FlashAttentionMeta& full_flash, const DeepSeekV41SharedAttentionMeta& full_shared,
    const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages, Stream& h2d_stream) {
  auto& meta = static_cast<DeepSeekV41FlashAttentionMeta&>(*flash);
#  ifdef ENABLE_KUNLUN
  shared->shared_indexer.BindBatchViews(meta.dp_reqs, Dsv4IndexerBatchMeta::Type::kPrefill, meta.indexer,
                                        layout.tail_lens);
  meta.indexer.layer_kv_cache_ptr_tensor = full_shared.dsa.layer_indexer_kv_cache_ptr;
  shared->shared_mqa_v41.PartitionReplay(meta.dp_reqs, layout, shared->mqa_v41, pages);
  shared->shared_mqa_v41.Prepare(shared->mqa_v41, full_shared.layer_kv_cache_ptr, h2d_stream);
  shared->shared_indexer.Prepare(meta.indexer, h2d_stream);
#  else
  meta.block_table = full_flash.block_table;
  shared->block_table = full_flash.block_table;
  auto& mqa = shared->mqa_v41;
  mqa.block_token_num = full_shared.mqa_v41.block_token_num;
  mqa.swa_block_size = full_shared.mqa_v41.swa_block_size;
  mqa.layer_num_on_node = full_shared.mqa_v41.layer_num_on_node;
  mqa.layer_swa_kv_cache_ptr_tensor = full_shared.mqa_v41.layer_swa_kv_cache_ptr_tensor;
  mqa.layer_kv_cache_ptr_initialized = full_shared.mqa_v41.layer_kv_cache_ptr_initialized;
  STATUS_CHECK_RETURN(
      BuildMqaV41TailHost(meta.dp_reqs, layout, mqa.block_token_num, raw_out_loc_host, swa_indices_host));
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
  // Restore the independent chunk capacity before the builder narrows these views.
  const size_t chunk_capacity = shared->c1_indexer.cu_seq_len_end_tensor.GetElementNumber();
  shared->c1_indexer.chunk_token_starts_host.shape = {chunk_capacity + 1};
  shared->c1_indexer.chunk_kv_token_ranges_host.shape = {2 * chunk_capacity};
  shared->c1_indexer.chunk_max_compressed_kv_lens_host.shape = {chunk_capacity};
  STATUS_CHECK_RETURN(BuildV41TailIndexerHost(full_flash.c1_indexer, full_shared.c1_indexer, layout, meta.c1_indexer,
                                              shared->c1_indexer));
  UploadTailIndexer(meta.c1_indexer, shared->c1_indexer, h2d_stream);
  UploadTailVector(positions_host, shared->rotary_embedding_pos, meta.rotary_embedding_pos, h2d_stream);
  const size_t mixed_tokens = token_indices_host.size();
  shared->rotary_embedding_pos.shape = {mixed_tokens};
  meta.rotary_embedding_pos.shape = {layout.total_tail_tokens};
  shared->c1_indexer.dp_decode_tokens = local_full_tokens - full_flash.total_dp_input_ids_len;
  mqa.raw_out_loc_tensor.shape = {mixed_tokens};
  MemcpyAsync(mqa.raw_out_loc_tensor.GetPtr<void>(), raw_out_loc_host.data(), mixed_tokens * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, h2d_stream);
  meta.mqa_v41.raw_out_loc_tensor = mqa.raw_out_loc_tensor.GetView({layout.total_tail_tokens});
  meta.mqa_v41.swa_block_indices_tensor =
      mqa.swa_block_indices_tensor.GetView({layout.total_tail_tokens, MqaV41SharedAttentionMeta::kSwaSize});
  MemcpyAsync(meta.mqa_v41.swa_block_indices_tensor.GetPtr<void>(), swa_indices_host.data(),
              swa_indices_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, h2d_stream);
#    if defined(HAS_SM120) || defined(HAS_SM120A)
  if (mqa.reuse_sm120_swa_metadata) {
    // Tail indices are private and only read by late attention; compact them once in place.
    meta.mqa_v41.sm120_swa_indices_tensor = meta.mqa_v41.swa_block_indices_tensor;
    meta.mqa_v41.sm120_swa_lengths_tensor = mqa.sm120_swa_lengths_tensor.GetView({layout.total_tail_tokens});
    llm_kernels::nvidia::ConvertSwaIndicesToPrefixValid(
        meta.mqa_v41.sm120_swa_indices_tensor.GetPtr<int32_t>(), static_cast<int>(layout.total_tail_tokens),
        static_cast<int>(MqaV41SharedAttentionMeta::kSwaSize), meta.mqa_v41.sm120_swa_lengths_tensor.GetPtr<int32_t>(),
        h2d_stream.Get());
  }
#    endif
  meta.dsa.store_out_loc = shared->dsa.store_out_loc.GetView({layout.total_tail_tokens});
  MemsetAsync(meta.dsa.store_out_loc.GetPtr<void>(), 0xff, meta.dsa.store_out_loc.GetTotalBytes(), h2d_stream);
  meta.mla.num_splits = shared->mla.num_splits.GetView({2});
  meta.mqa_v41.c1_num_splits = mqa.c1_num_splits_tensor.GetView({meta.dp_reqs.size() + 1});
  meta.mla.tile_scheduler_metadata.shape[2] = 0;
  meta.mqa_v41.c1_tile_scheduler_metadata.shape[2] = 0;
#  endif
  return Status();
}
#endif

Status DeepSeekV41TailAttentionMetadata::GatherSourceRows(const Tensor& full_topk,
                                                          const DeepSeekV41SharedAttentionMeta& full_shared,
                                                          GatherFirstDimLayer& gather) {
  if (!prepared || full_topk.dtype != TYPE_INT32 || full_topk.shape.size() != 2 ||
      full_topk.shape[0] < local_full_tokens || full_topk.shape[1] != tail_topk_indices.shape[1]) {
    return Status(RET_INVALID_ARGUMENT, "Tail top-k migration requires the current full source-layer result");
  }
  const auto& candidates = full_shared.dsa.hierarchical_candidate_blocks;
  auto& tail_candidates = shared->dsa.hierarchical_candidate_blocks;
  const bool migrate_candidates = tail_candidates.GetPtr<void>() != nullptr;
  if (migrate_candidates &&
      (candidates.dtype != TYPE_INT32 || candidates.shape.size() != 2 || candidates.shape[0] < local_full_tokens ||
       candidates.shape[1] != tail_candidates.shape[1])) {
    return Status(RET_INVALID_ARGUMENT, "Tail candidate migration requires the current full candidate-source result");
  }
  STATUS_CHECK_RETURN(gather.Forward(&full_topk, &token_indices, &tail_topk_indices));
  if (migrate_candidates) {
    STATUS_CHECK_RETURN(gather.Forward(&candidates, &token_indices, &tail_candidates));
  }
  return Status();
}
#ifdef ENABLE_CUDA
void DeepSeekV41TailAttentionMetadata::RestoreRows(Tensor& rows, const Tensor& full_view, const Tensor& workspace,
                                                   Stream& compute_stream, Context* context) const {
  (void)context;
  KLLM_CHECK_WITH_INFO(rows.shape.size() == 2 && full_view.shape.size() == 2 && rows.shape[0] == trunk_tail_tokens &&
                           rows.shape[1] == full_view.shape[1] && rows.dtype == full_view.dtype &&
                           rows.GetTotalBytes() <= workspace.GetTotalBytes(),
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
      MemcpyAsync(rows.GetPtr<uint8_t>() + full_row * row_bytes, workspace.GetPtr<uint8_t>() + packed * row_bytes,
                  count * row_bytes, MEMCPY_DEVICE_TO_DEVICE, compute_stream);
    }
    packed += count;
  }
  KLLM_CHECK_WITH_INFO(packed == trunk_tail_tokens, "Tail scatter must consume every packed row");
}

#endif

}  // namespace ksana_llm
