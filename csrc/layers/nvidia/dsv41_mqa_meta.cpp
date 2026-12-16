/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "layers/nvidia/dsv41_mqa_meta.h"
#include "configure/environment.h"
#include "csrc/kernels/nvidia/attention_meta/prepare_dsv4_mqa_meta.h"
#include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#include "device/nvidia/cuda_utils.h"
#include "layers/dsv4_attention_workspace.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

#if defined(HAS_SM120) || defined(HAS_SM120A)
#  include "csrc/kernels/nvidia/dsv4_sparse_idx/dsv4_sparse_idx.h"
#endif

namespace ksana_llm {
void MqaV41SharedAttentionMeta::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                                     int layer_num_on_node_param, int layer_start_on_node,
                                     BaseModelCacheLayout& cache_layout) {
  if (model_config.dsv41_attn == nullptr) {
    return;
  }
  KLLM_CHECK_WITH_INFO(model_config.dsv4_attn != nullptr,
                       "MqaV41SharedAttentionMeta: V4.1 requires a dsv4_attn config");
  KLLM_CHECK_WITH_INFO(!runtime_config.enable_non_contiguous_swa_mode,
                       "V4.1 MQA requires contiguous SWA block offsets");
  global_prefill_ = runtime_config.parallel_basic_config.IsAddCardDpGrouping();

  layer_num_on_node = layer_num_on_node_param;
  block_token_num = runtime_config.attn_backend_config.block_token_num;

  KLLM_CHECK_WITH_INFO(model_config.dsv4_attn->sliding_window == kDsv41SwaSize,
                       "MqaV41SharedAttentionMeta requires sliding_window == 128");
  KLLM_CHECK_WITH_INFO(block_token_num > 0 && (block_token_num & (block_token_num - 1)) == 0,
                       "MqaV41SharedAttentionMeta requires block_token_num to be a power of two");
  // SWA-cache layout is registered by DeepSeekV41ModelCacheLayout.
  KLLM_CHECK_WITH_INFO(cache_layout.IsBlockCacheTypeExist("SWA-cache"),
                       "MqaV41SharedAttentionMeta requires 'SWA-cache' layout to be registered.");
  swa_block_size = static_cast<int>(cache_layout.GetBlockCacheLayout("SWA-cache")->GetBlockCacheSize());
  KLLM_CHECK_WITH_INFO(swa_block_size > 0, "MqaV41SharedAttentionMeta requires a positive SWA-cache block size");

  KLLM_LOG_INFO << fmt::format(
      "MqaV41SharedAttentionMeta init: layer_start_on_node={} layer_num_on_node={} block_token_num={} "
      "swa_block_size={}",
      layer_start_on_node, layer_num_on_node, block_token_num, swa_block_size);

  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t max_batch_size = runtime_config.max_batch_size;
  // The single unified batch needs at most four padding bytes before INT64 positions.
  upload_.Init({{&raw_out_loc_tensor, TYPE_INT32, max_token_num},
                {&positions_tensor, TYPE_INT64, max_token_num},
                {&cu_extend_lens_tensor_, TYPE_INT32, max_batch_size + 1},
                {&swa_prefix_tail_block_indices_tensor_, TYPE_INT32, max_batch_size * kDsv41SwaSize}},
               sizeof(int32_t));
  const size_t draft = model_config.dspark != nullptr ? model_config.dspark->dspark_block_size : 0;
  swa_width_capacity = Dsv4SwaIndicesWidth(kDsv41SwaSize, draft);
  window_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num, swa_width_capacity});

#if defined(HAS_SM120) || defined(HAS_SM120A)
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
      sm120_swa_indices_tensor =
          Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num * swa_width_capacity});
      sm120_swa_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
      reuse_sm120_swa_metadata = true;
      KLLM_LOG_INFO << "SM120 per-forward SWA metadata reuse enabled, rows=" << max_token_num;
    }
  }
#endif

  // layer_swa_kv_cache_ptr_tensor: slot 0 = device_block_num (ResolveSwaBasePointers),
  // slot 1 = swa_block_size (Init, invariant), slots 2..N-1 = per-layer SWA offsets (Init)
  // later converted to absolute pointers by ResolveSwaBasePointers.
  layer_swa_kv_cache_ptr_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2ul + static_cast<size_t>(layer_num_on_node)});
  *(layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>() + 1) = static_cast<int64_t>(swa_block_size);

  // Pre-compute per-layer SWA offsets from the layout (fixed at startup). The V4.1 SWA
  // layout registers no tail regions, so only the "swa" offsets are queried.
  size_t* layer_swa_ptr = layer_swa_kv_cache_ptr_tensor.GetPtr<size_t>() + 2;
  const auto swa_block_layout = cache_layout.GetBlockCacheLayout("SWA-cache");
  for (int layer_idx = 0; layer_idx < layer_num_on_node; ++layer_idx) {
    const auto layer_offsets = swa_block_layout->GetKvCacheLayerOffsets(layer_idx, "swa");
    KLLM_CHECK_WITH_INFO(layer_offsets.k_offset == layer_offsets.v_offset,
                         "MqaV41SharedAttentionMeta requires k_offset == v_offset for SWA");
    *layer_swa_ptr++ = layer_offsets.k_offset;
  }

  const size_t head_num_per_tp = model_config.head_num / runtime_config.parallel_basic_config.attn_tensor_parallel_size;
  const std::vector<size_t> shape{static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(head_num_per_tp, 1)),
                                  static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int)),
                                  1};
  for (auto* schedulers : {&c0_tile_scheduler_metadatas, &c1_tile_scheduler_metadatas, &c2_tile_scheduler_metadatas}) {
    for (auto& scheduler : *schedulers) scheduler = Tensor(LOCATION_DEVICE, TYPE_INT32, shape);
  }
  num_splits_capacity_ = max_token_num + 3;
  c0_num_splits_tensor = Tensor(LOCATION_DEVICE, TYPE_INT32, {num_splits_capacity_});
  c1_num_splits_tensor = Tensor(LOCATION_DEVICE, TYPE_INT32, {num_splits_capacity_});
  c2_num_splits_tensor = Tensor(LOCATION_DEVICE, TYPE_INT32, {num_splits_capacity_});

  ResetCursor();
}

void MqaV41SharedAttentionMeta::ResetCursor() {
  batch.Reset();
  upload_.Reset({&cu_extend_lens_tensor_, &swa_prefix_tail_block_indices_tensor_});
  prefill.Reset();
  decode.Reset();
  cu_extend_lens_host_.shape = {0};
  swa_prefix_tail_block_indices_host_.shape = {0};
  c0_num_splits_tensor.shape = {0};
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

Status MqaV41SharedAttentionMeta::BindSwaCacheFrom(const MqaV41SharedAttentionMeta& source) {
  if (layer_kv_cache_ptr_initialized) return Status();
  KLLM_CHECK_WITH_INFO(!source.NeedsSwaBasePointers(), "BindSwaCacheFrom: source SWA pool is not initialized");
  block_token_num = source.block_token_num;
  swa_block_size = source.swa_block_size;
  layer_num_on_node = source.layer_num_on_node;
  layer_swa_kv_cache_ptr_tensor = source.layer_swa_kv_cache_ptr_tensor;
  layer_kv_cache_ptr_initialized = source.layer_kv_cache_ptr_initialized;
  return Status();
}

Status BuildMqaV41TailHost(const std::vector<ForwardRequest*>& reqs, const LateLayerTailLayout& layout,
                           int block_token_num, std::vector<int32_t>& raw_out_loc, std::vector<int32_t>& swa_indices) {
  raw_out_loc.clear();
  swa_indices.clear();
  if (block_token_num <= 0 || reqs.size() != layout.tail_lens.size() || reqs.size() != layout.query_starts.size()) {
    return Status(RET_INVALID_ARGUMENT, "Invalid V4.1 tail SWA layout");
  }

  constexpr int window = kDsv41SwaSize;
  for (size_t r = 0; r < reqs.size(); ++r) {
    const auto* req = reqs[r];
    if (layout.tail_lens[r] < 0 || layout.tail_lens[r] > window || layout.query_starts[r] < 0 ||
        static_cast<size_t>(layout.query_starts[r]) + layout.tail_lens[r] != req->forwarding_tokens->size()) {
      raw_out_loc.clear();
      swa_indices.clear();
      return Status(RET_INVALID_ARGUMENT, "Tail query start does not match the request's absolute tail positions");
    }
    const auto& blocks = req->swa_kv_cache_blocks;
    const auto& offsets = req->swa_kv_cache_block_idx_offsets;
    const int32_t swa_floor = layout.SwaFloor(r, *req);
    for (int t = 0; t < layout.tail_lens[r]; ++t) {
      const int pos = layout.query_starts[r] + t;
      raw_out_loc.push_back(V41SwaPoolTokenPos(blocks, offsets, pos, block_token_num));
      for (int column = 0; column < window; ++column) {
        const int kv_pos = pos - (window - 1) + column;
        swa_indices.push_back(V41SwaPoolTokenPosWithFloor(blocks, offsets, kv_pos, block_token_num, swa_floor));
      }
    }
  }
  if (raw_out_loc.size() != layout.total_tail_tokens) {
    raw_out_loc.clear();
    swa_indices.clear();
    return Status(RET_INVALID_ARGUMENT, "Tail SWA row count does not match the tail layout");
  }
  return Status();
}

void MqaV41SharedAttentionMeta::Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id,
                                          bool noncausal) {
  ResetCursor();
  auto& meta = batch;
  meta.noncausal = noncausal;
  std::vector<const ForwardRequest*> prefill_requests;
  std::vector<const ForwardRequest*> decode_requests;
  prefill_requests.reserve(requests.size());
  decode_requests.reserve(requests.size());
  for (const auto& request : requests) {
    const bool is_prefill = request.GetType() == ForwardRequestType::kFlash;
    if (!(global_prefill_ && is_prefill) && request.attn_dp_group_id != attn_dp_group_id) continue;
    (is_prefill ? prefill_requests : decode_requests).push_back(&request);
  }
  meta.requests.reserve(prefill_requests.size() + decode_requests.size());
  meta.requests.insert(meta.requests.end(), prefill_requests.begin(), prefill_requests.end());
  meta.requests.insert(meta.requests.end(), decode_requests.begin(), decode_requests.end());
  const size_t max_token_num = window_indices_tensor.shape[0];
  for (const auto* request : meta.requests) {
    const size_t extend = request->GetInputIdsLength();
    KLLM_CHECK_WITH_INFO(!noncausal || extend + kDsv41SwaSize - 1 <= swa_width_capacity,
                         "MQA draft block exceeds initialized SWA width");
    KLLM_CHECK_WITH_INFO(extend <= max_token_num - meta.token_num, "MQA token capacity exceeded");
    meta.token_num += extend;
  }
  meta.raw_out_loc_tensor = upload_.GetView(raw_out_loc_tensor, {meta.token_num}, meta.raw_out_loc_host);
  const size_t width = noncausal ? swa_width_capacity : kDsv41SwaSize;
  KLLM_CHECK_WITH_INFO(width <= window_indices_tensor.shape[1], "MQA SWA metadata width exceeds allocated capacity");
  meta.window_indices_tensor = window_indices_tensor.GetView({meta.token_num, width});
  meta.positions_tensor = upload_.GetView(positions_tensor, {meta.token_num}, meta.positions_host);
  const size_t lengths = meta.token_num == 0 ? 0 : meta.requests.size() + 1;
  cu_extend_lens_tensor_ = upload_.GetView(cu_extend_lens_tensor_, {lengths}, cu_extend_lens_host_);
  const size_t tail_rows = meta.token_num == 0 ? 0 : meta.requests.size();
  swa_prefix_tail_block_indices_tensor_ = upload_.GetView(
      swa_prefix_tail_block_indices_tensor_, {tail_rows, kDsv41SwaSize}, swa_prefix_tail_block_indices_host_);
  BindBatchViews(prefill_requests, Dsv41MqaBatchMeta::Type::kPrefill, 0, meta, prefill);
  BindBatchViews(decode_requests, Dsv41MqaBatchMeta::Type::kDecode, prefill.token_num, meta, decode);
}

void MqaV41SharedAttentionMeta::BindBatchViews(const std::vector<const ForwardRequest*>& requests,
                                               Dsv41MqaBatchMeta::Type type, size_t token_offset,
                                               const Dsv41MqaBatchMeta& batch, Dsv41MqaBatchMeta& meta) {
  meta = Dsv41MqaBatchMeta();
  meta.type = type;
  meta.noncausal = batch.noncausal;
  meta.token_offset = token_offset;
  meta.requests.assign(requests.begin(), requests.end());
  for (const auto* request : requests) {
    meta.token_num += request->GetInputIdsLength();
  }
  KLLM_CHECK(token_offset <= batch.token_num && meta.token_num <= batch.token_num - token_offset);
  if (meta.token_num == 0) return;
  meta.positions_tensor = batch.positions_tensor.GetView({meta.token_num}, token_offset);
  meta.positions_host = batch.positions_host.GetView({meta.token_num}, token_offset);
  meta.raw_out_loc_tensor = batch.raw_out_loc_tensor.GetView({meta.token_num}, token_offset);
  meta.raw_out_loc_host = batch.raw_out_loc_host.GetView({meta.token_num}, token_offset);
  const size_t width = batch.window_indices_tensor.shape[1];
  meta.window_indices_tensor = batch.window_indices_tensor.GetView({meta.token_num, width}, token_offset * width);
  const bool prefill = type == Dsv41MqaBatchMeta::Type::kPrefill;
  const size_t scheduler = prefill ? 1 : 0;
  auto bind = [&](Tensor& splits, const std::array<Tensor, 2>& schedulers, Tensor& split_view, Tensor& scheduler_view) {
    const size_t count = (prefill ? 1 : meta.token_num) + 1;
    KLLM_CHECK(splits.shape[0] <= num_splits_capacity_ && count <= num_splits_capacity_ - splits.shape[0]);
    split_view = splits.GetView({count}, splits.shape[0]);
    splits.shape[0] += count;
    scheduler_view = schedulers[scheduler];
    scheduler_view.shape[2] = 0;
  };
  bind(c0_num_splits_tensor, c0_tile_scheduler_metadatas, meta.c0_num_splits, meta.c0_tile_scheduler_metadata);
  bind(c1_num_splits_tensor, c1_tile_scheduler_metadatas, meta.c1_num_splits, meta.c1_tile_scheduler_metadata);
  bind(c2_num_splits_tensor, c2_tile_scheduler_metadatas, meta.c2_num_splits, meta.c2_tile_scheduler_metadata);
}

void MqaV41SharedAttentionMeta::Prepare(Stream& stream) {
  if (batch.prepared) {
    return;
  }
  if (batch.token_num == 0) {
    // Zero-element views retain their dtype/pointers; no metadata upload or kernel launch is needed.
    batch.prepared = true;
    prefill.prepared = true;
    decode.prepared = true;
    return;
  }
  auto* cu_extend = cu_extend_lens_host_.GetPtr<int32_t>();
  auto* tail = swa_prefix_tail_block_indices_host_.GetPtr<int32_t>();
  auto* raw_out_loc = batch.raw_out_loc_host.GetPtr<int32_t>();
  auto* positions = batch.positions_host.GetPtr<int64_t>();
  cu_extend[0] = 0;
  std::fill_n(tail, batch.requests.size() * kDsv41SwaSize, -1);
  size_t row = 0;
  int max_extend_len = 0;
  for (size_t r = 0; r < batch.requests.size(); ++r) {
    const auto& req = *batch.requests[r];
    const int extend = req.GetInputIdsLength();
    const int prefix = static_cast<int>(req.forwarding_tokens->size()) - extend;
    KLLM_CHECK_WITH_INFO(prefix >= 0 && extend > 0 && static_cast<size_t>(extend) <= batch.token_num - row,
                         "Invalid MQA query span");
    const int tail_width = kDsv41SwaSize - 1;
    for (int i = 0; i < tail_width; ++i) {
      tail[r * kDsv41SwaSize + i] = V41SwaPoolTokenPos(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets,
                                                       prefix - tail_width + i, block_token_num);
    }
    for (int i = prefix; i < prefix + extend; ++i) {
      raw_out_loc[row] =
          V41SwaPoolTokenPos(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets, i, block_token_num);
      positions[row++] = i;
    }
    cu_extend[r + 1] = cu_extend[r] + extend;
    max_extend_len = std::max(max_extend_len, extend);
  }
  KLLM_CHECK_WITH_INFO(row == batch.token_num, "MQA query count changed after partition");
  upload_.Upload({{batch.raw_out_loc_tensor, batch.raw_out_loc_host},
                  {batch.positions_tensor, batch.positions_host},
                  {cu_extend_lens_tensor_, cu_extend_lens_host_},
                  {swa_prefix_tail_block_indices_tensor_, swa_prefix_tail_block_indices_host_}},
                 stream);
  llm_kernels::nvidia::InvokePrepareDsv4MqaMeta(
      cu_extend_lens_tensor_.GetPtr<int32_t>(), nullptr, nullptr, batch.raw_out_loc_tensor.GetPtr<int32_t>(),
      swa_prefix_tail_block_indices_tensor_.GetPtr<int32_t>(), batch.requests.size(), block_token_num, 0,
      max_extend_len, batch.window_indices_tensor.GetPtr<int32_t>(), nullptr, nullptr, nullptr,
      batch.window_indices_tensor.shape[1], 0, false, batch.noncausal, stream.Get());
#if defined(HAS_SM120) || defined(HAS_SM120A)
  if (reuse_sm120_swa_metadata) {
    batch.sm120_swa_indices_tensor = sm120_swa_indices_tensor.GetView(batch.window_indices_tensor.shape);
    batch.sm120_swa_lengths_tensor = sm120_swa_lengths_tensor.GetView({batch.token_num});
    MemcpyAsync(batch.sm120_swa_indices_tensor.GetPtr<void>(), batch.window_indices_tensor.GetPtr<void>(),
                batch.window_indices_tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
    llm_kernels::nvidia::ConvertSwaIndicesToPrefixValid(batch.sm120_swa_indices_tensor.GetPtr<int32_t>(),
                                                        batch.token_num, batch.window_indices_tensor.shape[1],
                                                        batch.sm120_swa_lengths_tensor.GetPtr<int32_t>(), stream.Get());
  }
#endif
  batch.prepared = true;
  for (auto* meta : {&prefill, &decode}) {
#if defined(HAS_SM120) || defined(HAS_SM120A)
    if (meta->token_num > 0 && reuse_sm120_swa_metadata) {
      const size_t width = batch.window_indices_tensor.shape[1];
      meta->sm120_swa_indices_tensor =
          batch.sm120_swa_indices_tensor.GetView({meta->token_num, width}, meta->token_offset * width);
      meta->sm120_swa_lengths_tensor = batch.sm120_swa_lengths_tensor.GetView({meta->token_num}, meta->token_offset);
    }
#endif
    meta->prepared = true;
  }
}

}  // namespace ksana_llm
