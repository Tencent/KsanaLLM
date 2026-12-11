/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"

#include <fmt/core.h>

#include <algorithm>
#include <utility>

#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "layers/gather_first_dim_layer.h"
#include "models/base/forwarding_context.h"
#include "models/base/model_input.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"
#include "utils/logger.h"
#include "utils/singleton.h"

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#  include "device/nvidia/cuda_utils.h"
#  include "layers/nvidia/dsv41_mqa_meta.h"
#  if defined(HAS_SM120) || defined(HAS_SM120A)
#    include "csrc/kernels/nvidia/dsv4_sparse_idx/dsv4_sparse_idx.h"
#  endif
#endif

namespace ksana_llm {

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

}  // namespace

size_t DeepSeekV41TailAttentionMetadata::TokenCapacity(const RuntimeConfig& runtime_config) {
  const size_t per_request = std::max<size_t>(kDsv41SwaSize, static_cast<size_t>(GetDecodeTokenNumThreshold()));
  return std::min(runtime_config.max_step_token_num, static_cast<size_t>(runtime_config.max_batch_size) * per_request);
}

void DeepSeekV41TailAttentionMetadata::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                                            const DeepSeekV41SharedAttentionMeta& full_shared, int rank,
                                            int layer_num_on_node,
#ifdef ENABLE_KUNLUN
                                            int layer_start_on_node, size_t max_table_block_num,
                                            BaseModelCacheLayout* cache_layout) {
#else
                                            int /*layer_start_on_node*/, size_t max_table_block_num,
                                            BaseModelCacheLayout* /*cache_layout*/) {
#endif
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
  flash = std::make_unique<FlashAttentionMeta>();
  RuntimeConfig tail_runtime = runtime_config;
  tail_runtime.max_step_token_num = token_capacity;
#  ifdef ENABLE_KUNLUN
  KLLM_CHECK_WITH_INFO(cache_layout != nullptr && layer_num_on_node > 0 && max_table_block_num > 0,
                       "Kunlun tail metadata requires the node layer range and the block cache layout");
  shared->mqa_v41.Init(tail_runtime, model_config, layer_num_on_node, layer_start_on_node, *cache_layout);
#  else
  // Replay owns query storage independently; the SWA cache remains shared.
  shared->rotary_embedding_pos = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {token_capacity});
  auto& mqa = shared->mqa_v41;
  mqa.raw_out_loc_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  mqa.window_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity, kDsv41SwaSize});
#    if defined(HAS_SM120) || defined(HAS_SM120A)
  mqa.reuse_sm120_swa_metadata = full_shared.mqa_v41.reuse_sm120_swa_metadata;
  if (mqa.reuse_sm120_swa_metadata) {
    mqa.sm120_swa_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_capacity});
  }
#    endif
  mqa.c0_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  mqa.c1_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  mqa.c2_num_splits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  // Allocate private scheduler buffers. BuildAttentionMetadata resets their initialization flags before replay.
  mqa.c0_tile_scheduler_metadatas.back() =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, full_shared.mqa_v41.c0_tile_scheduler_metadatas.back().shape);
  mqa.c1_tile_scheduler_metadatas.back() =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, full_shared.mqa_v41.c1_tile_scheduler_metadatas.back().shape);
  mqa.c2_tile_scheduler_metadatas.back() =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, full_shared.mqa_v41.c2_tile_scheduler_metadatas.back().shape);
#  endif
  shared->shared_indexer.Init(tail_runtime, model_config, layer_num_on_node, max_table_block_num, rank);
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
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
    shared->shared_indexer.ResetCursor();
    shared->mqa_v41.ResetCursor();
#endif
  }
}

namespace {

// Builds the row map for the trunk (residual stream) across every attention-DP group.
// `token_indices` are absolute rows in the original full packed batch; the packed trunk is
// ordered as [group0 flash tail | group0 decode | group1 flash tail | group1 decode | ...].
struct GlobalTrunkLayout {
  std::vector<int32_t> token_indices;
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

Status DeepSeekV41TailAttentionMetadata::Build(const FlashAttentionMeta& full_flash,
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
    STATUS_CHECK_RETURN(BuildGlobalTrunkLayout(*all_reqs, kDsv41SwaSize, dp_group_size,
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
    STATUS_CHECK_RETURN(BuildLateLayerTailLayout(full_flash.dp_reqs, kDsv41SwaSize, layout));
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
    const FlashAttentionMeta& full_flash, const DeepSeekV41SharedAttentionMeta& full_shared,
    const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages, Stream& h2d_stream) {
#  ifdef ENABLE_KUNLUN
  // The tail owns an unresolved indexer pointer table. Reuse the full batch's layer-wide cache addresses.
  if (full_shared.dsa.layer_indexer_kv_cache_ptr.GetPtr<void>() == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Tail indexer requires the resolved indexer cache pointer table");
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
  auto& meta = *flash;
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
    const FlashAttentionMeta& full_flash, const DeepSeekV41SharedAttentionMeta& full_shared,
    const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages, Stream& h2d_stream) {
  auto& meta = *flash;
  STATUS_CHECK_RETURN(shared->mqa_v41.BindSwaCacheFrom(full_shared.mqa_v41));
#  ifdef ENABLE_KUNLUN
  shared->shared_indexer.BindBatchViews(meta.dp_reqs, Dsv4IndexerBatchMeta::Type::kPrefill,
                                        shared->shared_indexer.prefill, layout.tail_lens);
  shared->shared_indexer.prefill.layer_kv_cache_ptr_tensor = full_shared.dsa.layer_indexer_kv_cache_ptr;
  shared->mqa_v41.PartitionReplay(meta.dp_reqs, layout, shared->mqa_v41.batch, pages);
  shared->mqa_v41.Prepare(full_shared.layer_kv_cache_ptr, h2d_stream);
  shared->shared_indexer.Prepare(shared->shared_indexer.prefill, h2d_stream);
#  else
  auto& mqa = shared->mqa_v41;
  auto& batch = mqa.batch;
  const auto& source_batch = full_shared.mqa_v41.batch;
  const size_t source_prefill_tokens = full_shared.mqa_v41.prefill.token_num;
  const size_t mixed_tokens = token_indices_host.size();
  const size_t decode_tokens = mixed_tokens - layout.total_tail_tokens;
  const size_t swa_width = kDsv41SwaSize;
  if (decode_tokens > 0 &&
      (!source_batch.prepared || source_batch.token_num != local_full_tokens ||
       local_full_tokens - source_prefill_tokens != decode_tokens ||
       source_batch.raw_out_loc_host.GetElementNumber() != local_full_tokens ||
       source_batch.window_indices_tensor.shape != std::vector<size_t>{local_full_tokens, swa_width})) {
    return Status(RET_INVALID_ARGUMENT, "Missing unified SWA metadata for mixed tail decode rows");
  }
  // Decode rows keep the full step's geometry and scheduler while prefill uses private tail storage.
  mqa.decode = full_shared.mqa_v41.decode;
  STATUS_CHECK_RETURN(
      BuildMqaV41TailHost(meta.dp_reqs, layout, mqa.block_token_num, raw_out_loc_host, swa_indices_host));
  if (decode_tokens > 0) {
    const auto* source_slots = source_batch.raw_out_loc_host.GetPtr<int32_t>();
    raw_out_loc_host.insert(raw_out_loc_host.end(), source_slots + source_prefill_tokens,
                            source_slots + local_full_tokens);
  }
  STATUS_CHECK_RETURN(shared->shared_indexer.PrepareReplay(full_shared.shared_indexer.prefill, layout.token_indices,
                                                           shared->shared_indexer.prefill, h2d_stream));
  UploadTailVector(positions_host, shared->rotary_embedding_pos, meta.rotary_embedding_pos, h2d_stream);
  shared->rotary_embedding_pos.shape = {mixed_tokens};
  meta.rotary_embedding_pos.shape = {layout.total_tail_tokens};
  // Rebase note: the pre-rebase fix set shared->c1_indexer.dp_decode_tokens from layout.total_extend_tokens
  // (not the PCP-narrowed full_flash.total_dp_input_ids_len). Upstream !199 removed c1_indexer and its
  // dp_decode_tokens field from the V41 meta layer; the same decode-row accounting now happens in Build()
  // through layout.total_extend_tokens (see global_full_tokens), so there is nothing left to patch here.
  batch.raw_out_loc_tensor = mqa.raw_out_loc_tensor.GetView({mixed_tokens});
  MemcpyAsync(batch.raw_out_loc_tensor.GetPtr<void>(), raw_out_loc_host.data(), mixed_tokens * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, h2d_stream);
  // The tail owner retains this staging vector across the asynchronous copy and layer calls.
  batch.raw_out_loc_host = Tensor(LOCATION_HOST, TYPE_INT32, {mixed_tokens}, raw_out_loc_host.data());
  batch.window_indices_tensor = mqa.window_indices_tensor.GetView({mixed_tokens, swa_width});
  MemcpyAsync(batch.window_indices_tensor.GetPtr<void>(), swa_indices_host.data(),
              swa_indices_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, h2d_stream);
  batch.c1_num_splits = mqa.c1_num_splits_tensor.GetView({2});
  batch.c0_tile_scheduler_metadata = mqa.c0_tile_scheduler_metadatas.back();
  batch.c1_tile_scheduler_metadata = mqa.c1_tile_scheduler_metadatas.back();
  batch.c2_tile_scheduler_metadata = mqa.c2_tile_scheduler_metadatas.back();
  // Legacy attention kernels use shape[2] as an initialization flag: 0 = recompute, 1 = reuse.
  batch.c0_tile_scheduler_metadata.shape[2] = 0;
  batch.c1_tile_scheduler_metadata.shape[2] = 0;
  // Tail prefill owns its scheduler; decode keeps the full-step SWA rows and plan.
  if (decode_tokens > 0) {
    Tensor source =
        source_batch.window_indices_tensor.GetView({decode_tokens, swa_width}, source_prefill_tokens * swa_width);
    Tensor destination =
        batch.window_indices_tensor.GetView({decode_tokens, swa_width}, layout.total_tail_tokens * swa_width);
    MemcpyAsync(destination.GetPtr<void>(), source.GetPtr<void>(), destination.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                h2d_stream);
  }
  batch.c0_num_splits = mqa.c0_num_splits_tensor.GetView({2});
  batch.c2_num_splits = mqa.c2_num_splits_tensor.GetView({2});
  batch.c2_tile_scheduler_metadata.shape[2] = 0;
  batch.token_num = mixed_tokens;
  batch.prepared = true;
  batch.positions_tensor = shared->rotary_embedding_pos.GetView({mixed_tokens});
  batch.positions_host = Tensor(LOCATION_HOST, TYPE_INT64, {mixed_tokens}, positions_host.data());
  auto& prefill = mqa.prefill;
  prefill = batch;
  prefill.type = Dsv41MqaBatchMeta::Type::kPrefill;
  prefill.token_num = layout.total_tail_tokens;
  prefill.requests.assign(meta.dp_reqs.begin(), meta.dp_reqs.end());
  prefill.positions_tensor = batch.positions_tensor.GetView({prefill.token_num});
  prefill.positions_host = batch.positions_host.GetView({prefill.token_num});
  prefill.raw_out_loc_tensor = batch.raw_out_loc_tensor.GetView({prefill.token_num});
  prefill.raw_out_loc_host = batch.raw_out_loc_host.GetView({prefill.token_num});
  prefill.window_indices_tensor = batch.window_indices_tensor.GetView({prefill.token_num, swa_width});
#    if defined(HAS_SM120) || defined(HAS_SM120A)
  if (mqa.reuse_sm120_swa_metadata && prefill.token_num > 0) {
    // CUDA attends prefill and decode separately. Compact the private tail prefill once in place
    // so every late layer reuses its indices/lengths; decode retains the full step's prepared views.
    prefill.sm120_swa_indices_tensor = prefill.window_indices_tensor;
    prefill.sm120_swa_lengths_tensor = mqa.sm120_swa_lengths_tensor.GetView({prefill.token_num});
    llm_kernels::nvidia::ConvertSwaIndicesToPrefixValid(
        prefill.sm120_swa_indices_tensor.GetPtr<int32_t>(), static_cast<int>(prefill.token_num),
        static_cast<int>(swa_width), prefill.sm120_swa_lengths_tensor.GetPtr<int32_t>(), h2d_stream.Get());
  }
#    endif
#  endif
  // Borrow decode views after prefill preparation, which may reset the tail owner.
  shared->shared_indexer.decode = full_shared.shared_indexer.decode;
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

}  // namespace ksana_llm
