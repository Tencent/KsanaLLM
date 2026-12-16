/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/model_input.h"

#include <torch/csrc/autograd/python_variable.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_map>

#include "cache_manager/block_allocator/block_allocator_interface.h"
#include "configure/environment.h"
#include "device/device_types.h"
#include "models/base/attention_meta/flash_attention_meta_builder.h"
#include "models/base/attention_meta/paged_attention_meta_builder.h"
#include "models/base/cp_coordinator.h"
#include "models/base/gather_index_builder_interface.h"
#include "models/base/layer_creation_context.h"
#include "multimodal/embedding_device_copy.h"
#include "profiler/profile_event.h"
#include "runtime/fast_path_controller.h"
#include "runtime/prompt_score.h"
#include "utils/singleton.h"
#ifdef ENABLE_KUNLUN
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#endif

namespace ksana_llm {

Stream& ModelInput::GetParseH2DStream() { return context_->device->GetH2DStreamForSlot(parse_slot_); }

size_t ModelInput::GetAttnDpGroupOffset() const {
  KLLM_CHECK_WITH_INFO(attn_dp_group_id_ < attn_dp_group_offsets_.size(), "Attention DP group is out of range");
  return static_cast<size_t>(attn_dp_group_offsets_[attn_dp_group_id_]);
}

#if defined(ENABLE_ACL) || defined(ENABLE_KUNLUN)
void ModelInput::BindAtbKvPackDeviceViews() {
  uint8_t* pack = atb_kv_pack_device_.GetPtr<uint8_t>();
  const auto& layout = atb_kv_pack_layout_;
  KLLM_CHECK_WITH_INFO(layout.off_last_token + layout.last_token_bytes <= layout.total_pack_bytes,
                       "ATB pack last_token view exceeds pack");
  KLLM_CHECK_WITH_INFO(layout.off_seq_len + layout.seq_len_bytes <= layout.total_pack_bytes,
                       "ATB pack seq_len view exceeds pack");
  KLLM_CHECK_WITH_INFO(layout.off_slot_mapping + layout.slot_capacity_bytes <= layout.total_pack_bytes,
                       "ATB pack slot_mapping view exceeds pack");
  const size_t max_batch_size = runtime_config_.max_batch_size;
  last_token_index_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_batch_size}, pack + layout.off_last_token);
  // The single seq_len view: MLA (context_len_device) and MHA paged attention decode both read it.
  context_len_device = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size}, pack + layout.off_seq_len);
  const DataType slot_dtype = sizeof(AtbSlotId) == sizeof(int64_t) ? TYPE_INT64 : TYPE_INT32;
  layers_slot_mapping =
      Tensor(MemoryLocation::LOCATION_DEVICE, slot_dtype,
             {static_cast<uint64_t>(layer_num_on_node_), layout.slot_mapping_dim}, pack + layout.off_slot_mapping);
}

#endif

void ModelInput::BindInputPackDeviceViews() {
  uint8_t* pack = input_pack_device_.GetPtr<uint8_t>();
  const auto& layout = input_pack_layout_;
  const size_t max_batch_size = runtime_config_.max_batch_size;
  const size_t max_token_num = runtime_config_.max_step_token_num;
  const size_t max_logits_tokens = layout.logits_idx_bytes / sizeof(uint64_t);

  // shared view：挂到统一 device pack 的固定偏移，析构时不释放底层内存。
  cur_batch_pairs_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {2 * max_batch_size}, pack + layout.off_cur_batch_pairs);
  logits_idx_uint64_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_logits_tokens}, pack + layout.off_logits_idx);
  input_offset_uint64_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_batch_size + 1}, pack + layout.off_input_offset);
  input_prefix_uint64_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_batch_size + 1}, pack + layout.off_input_prefix);
  dp_input_offset_uint64_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_batch_size + 1}, pack + layout.off_dp_input_offset);
  dp_input_prefix_uint64_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_batch_size + 1}, pack + layout.off_dp_input_prefix);
  dp_prefill_q_offset_uint64_tensor =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_batch_size + 1}, pack + layout.off_dp_prefill_q_offset);
  input_ids = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num}, pack + layout.off_input_ids);
#ifdef ENABLE_KUNLUN
  // Kunlun int32 device tensors (packed for unified H2D transfer)
  dp_prefill_q_offset_int32_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1},
                                            pack + layout.off_dp_prefill_q_offset_int32);
  dp_input_offset_int32_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1},
                                        pack + layout.off_dp_input_offset_int32);
  dp_input_prefix_int32_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1},
                                        pack + layout.off_dp_input_prefix_int32);
#endif
}

ModelInput::ModelInput(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context,
                       std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
                       const AttentionMetaCreatorFactory& creator_factory, bool is_speculative_draft)
    : ModelInput(runtime_config, rank, std::move(context), std::move(block_cache_layout), creator_factory,
                 is_speculative_draft, nullptr, PipelineConfig{}) {}

ModelInput::ModelInput(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context,
                       std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
                       const BaseModelConfig& explicit_base_cfg, const PipelineConfig& explicit_pipeline_config)
    : ModelInput(runtime_config, rank, std::move(context), std::move(block_cache_layout), {}, false, &explicit_base_cfg,
                 explicit_pipeline_config) {}

ModelInput::ModelInput(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context,
                       std::shared_ptr<BaseModelCacheLayout> block_cache_layout,
                       const AttentionMetaCreatorFactory& creator_factory, bool is_speculative_draft,
                       const BaseModelConfig* explicit_base_cfg, const PipelineConfig& explicit_pipeline_config)
    : base_cfg_(explicit_base_cfg != nullptr ? explicit_base_cfg
                                             : Singleton<Environment>::GetInstance()->GetBaseModelConfig().get()),
      runtime_config_(runtime_config),
      rank_(rank),
      context_(context),
      block_cache_layout_(block_cache_layout) {
  // AttentionMetaCreator is constructed later, after all Config parameters (e.g. max_table_block_num) are known.

  auto env = Singleton<Environment>::GetInstance();
  env->GetConnectorConfigs(connector_config_);
  PipelineConfig pipeline_config = explicit_pipeline_config;
  const bool use_process_wide_config = explicit_base_cfg == nullptr;
  if (use_process_wide_config) env->GetPipelineConfig(pipeline_config);
  enable_blocked_multi_token_forwarding_kv_ =
      runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv;
  use_flashinfer_for_decode_ = runtime_config.attn_backend_config.use_flashinfer_for_decode;

  // The normal model follows late process-wide runtime updates. A standalone
  // auxiliary model must preserve its explicitly derived BF16 draft config.
  if (use_process_wide_config) env->GetRuntimeConfig(runtime_config_);

  block_size_ = runtime_config_.attn_backend_config.block_size;
  const size_t max_batch_size = runtime_config_.max_batch_size;
  const size_t max_token_num = runtime_config.max_step_token_num;  // max step token num
  // layers_slot_mapping is indexed as [layer_idx * slot_mapping_dim_1 + token_idx] by the attention
  // layers, where slot_mapping_dim_1 is the number of tokens this step forwards: sum(forwarding_tokens)
  // for a multi-token step, or batch_size for a single-token step. Both are bounded by what one forward
  // step can hold -- the same sum that sizes input_ids and rotary_embedding_pos below -- and not by how
  // many requests are admitted. See the layers_block_table comment for why this used to be sized on
  // max_waiting_queue_len and why that was the wrong bound.
  BatchSchedulerConfig batch_config;
  env->GetBatchSchedulerConfig(batch_config);
  token_id_compact_enabled_ = CanUseCompactTokenId(batch_config, runtime_config_);
  layer_num_on_node_ = pipeline_config.upper_layer_idx - pipeline_config.lower_layer_idx + 1;
  KLLM_LOG_INFO << "ModelInput upper_layer_idx:" << pipeline_config.upper_layer_idx
                << ", lower_layer_idx:" << pipeline_config.lower_layer_idx;

  if (pipeline_config.lower_nextn_layer_idx >= static_cast<int>(base_cfg_->num_layer)) {
    layer_num_on_node_ += pipeline_config.upper_nextn_layer_idx - pipeline_config.lower_nextn_layer_idx + 1;
    KLLM_LOG_INFO << "ModelInput add next n, now layer: " << layer_num_on_node_;
  }

  // Pre-compute kv cache types and per-layer offsets once. The layout is fixed at startup,
  // so subsequent forward steps can reuse the cached results instead of recomputing them.
  auto kv_block_layout = block_cache_layout_->GetBlockCacheLayout("kv-cache");
  kv_cache_types_ = kv_block_layout->GetActiveKvCacheTypes();
  const int layer_num_per_block = static_cast<int>(kv_block_layout->GetLayerNumPerBlock());
  for (const auto& kv_cache_type : kv_cache_types_) {
    auto& layer_offsets = kv_cache_layer_offsets_[kv_cache_type];
    layer_offsets.reserve(layer_num_per_block);
    for (int32_t layer_idx = 0; layer_idx < layer_num_per_block; ++layer_idx) {
      layer_offsets.push_back(kv_block_layout->GetKvCacheLayerOffsets(layer_idx, kv_cache_type));
    }
  }
  if (block_cache_layout_->IsBlockCacheTypeExist("draft-kv-cache")) {
    const auto draft_layout = block_cache_layout_->GetBlockCacheLayout("draft-kv-cache");
    draft_block_size_ = draft_layout->GetBlockCacheSize();
    // The physical Draft pool contains one layer even though it executes at
    // the Target's nextn layer index.
    draft_kv_cache_layer_offsets_.push_back(draft_layout->GetKvCacheLayerOffsets(0, "attention"));
#if defined(ENABLE_ACL) || defined(ENABLE_KUNLUN)
    // Cache the draft MHA geometry for PrepareATBDraftKVCache's k/v base shape.
    if (base_cfg_->eagle3 != nullptr && base_cfg_->eagle3->kv_head_num > 0) {
      draft_kv_head_num_ =
          DivRoundUp(base_cfg_->eagle3->kv_head_num, runtime_config.parallel_basic_config.attn_tensor_parallel_size);
      draft_size_per_head_ = base_cfg_->eagle3->size_per_head;
    }
#endif
  }

  // KLLM_PCP_OPT_8CARD_DP: the request-routing DP group is rank / (tp/cp) (= rank/4 under add-card,
  // two groups {0,1,2,3}/{4,5,6,7}), while the KV block allocator stays node-wide (rank / attn_tp,
  // one shared group) so each request's KV remains an 8-rank replica. Computed independently of
  // GetAttentionDataParallelSize(), which must stay 1 so the KV block allocator keeps one node-wide group.
  kv_block_group_id_ = rank_ / runtime_config.parallel_basic_config.attn_tensor_parallel_size;
  kv_block_rank_id_ = static_cast<int>(rank_ % runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  const bool dp_grouping = runtime_config.parallel_basic_config.IsAddCardDpGrouping();
  const size_t route_group_width = dp_grouping ? runtime_config.parallel_basic_config.tensor_parallel_size /
                                                     runtime_config.parallel_basic_config.attn_cp_size
                                               : runtime_config.parallel_basic_config.attn_tensor_parallel_size;
  // Clamp to at least 1: a test-only tp=1/attn_tp=8 config (or any tp < attn_tp) would floor-divide
  // to 0, emptying attn_dp_group_offsets_/dp_input_ids_lens and corrupting the kunlun block table.
  const size_t route_dp_size =
      std::max<size_t>(1, runtime_config.parallel_basic_config.tensor_parallel_size / route_group_width);
  attn_dp_group_id_ = rank_ / route_group_width;
  attn_dp_rank_id_ = rank_ % route_group_width;
  attn_dp_group_size_ = route_dp_size;
  attn_dp_group_offsets_.assign(attn_dp_group_size_, 0);
  KLLM_CHECK_WITH_INFO(!dp_grouping || attn_dp_group_id_ < attn_dp_group_size_,
                       "Attention DP rank exceeds the routing group count");
  KLLM_CHECK_WITH_INFO(!dp_grouping || attn_dp_group_size_ == runtime_config.parallel_basic_config.attn_cp_size,
                       "Decode routing groups must match the CP communicator width");
  KLLM_LOG_INFO << "rank:" << rank_ << ", attn_dp_group_id_: " << attn_dp_group_id_
                << ", attn_dp_rank_id_: " << attn_dp_rank_id_ << ", attn_dp_group_size_: " << attn_dp_group_size_;

  // CP ranks are grouped on tp/cp, so the placement has to come from the CP-specific attn_tp_size.
  const LayerCpPlacement cp_placement =
      ComputeLayerCpPlacement(context_->device->GetDeviceId(), context_->global->GetAttentionTensorParallelSizeForCp(),
                              context_->global->GetContextParallelSize());
  cp_size_ = cp_placement.cp_size;
  cp_rank_ = cp_placement.cp_rank;
  KLLM_LOG_INFO << "rank:" << rank_ << ", cp_size_: " << cp_size_ << ", cp_rank_: " << cp_rank_;

#ifdef ENABLE_KUNLUN
  xpu_graph_mode_ = runtime_config_.enable_cuda_graph;
  if (xpu_graph_mode_ && std::getenv("DISABLE_XPU_GRAPH") != nullptr) {
    xpu_graph_mode_ = false;
  }
#endif
  // Share a single source of truth with AttentionMetaCreator for the per-request block-ID upper bound
  // across prefill two-stage rounding, decode speculative lookahead, and XPU Graph fixed table width.
  const size_t max_blocks_per_seq = attention_meta_builder_detail::ComputeMaxBlocksPerSeq(*base_cfg_, runtime_config_);
  size_t max_table_block_num = max_blocks_per_seq * max_batch_size;
  // layers_block_table is indexed as [layer_idx * batch_size * max_num_blocks_per_query + ...] by the
  // attention layers, so it needs max_batch_size columns of max_blocks_per_seq each. In XPU graph mode
  // max_num_blocks_per_query is pinned to graph_fixed_max_blocks_per_query_, which is exactly
  // max_blocks_per_seq; otherwise it is the block count of the longest request in the step, which is
  // never larger.
  const size_t max_block_table_cols = max_blocks_per_seq * max_batch_size;

  BlockManagerConfig block_manager_config;
  STATUS_CHECK_FAILURE(env->GetBlockManagerConfig(block_manager_config));

  // For prefix caching, the token will be used multiple times, keep the max possible value.
  if (runtime_config_.attn_backend_config.block_size > 0 && !runtime_config.enable_prefix_caching) {
    size_t device_total, device_free;
    Status status = GetDeviceMemoryInfo(MemoryDevice::MEMORY_DEVICE, &device_free, &device_total);
    if (status.OK()) {
      const size_t reserved_memory_size = device_total * block_manager_config.reserved_device_memory_ratio;
      // The max number of blocks that can actually appear in the system.
      const size_t max_block_num =
          (device_free - reserved_memory_size) / runtime_config_.attn_backend_config.block_size;
      max_table_block_num = std::min(max_table_block_num, max_block_num);
    }
  }
  KLLM_LOG_INFO << "max_table_block_num: " << max_table_block_num;

#ifdef ENABLE_KUNLUN
  // Kunlun host tensors (standalone LOCATION_HOST, consumed directly by layer ForwardT)
  dp_prefill_q_offset_int32_host_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_batch_size + 1});
  dp_input_offset_int32_host_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_batch_size + 1});
  dp_input_prefix_int32_host_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_batch_size + 1});
#endif

  BatchSchedulerConfig batch_scheduler_config;
  env->GetBatchSchedulerConfig(batch_scheduler_config);
  const size_t max_logits_tokens = max_batch_size * batch_scheduler_config.max_decode_tokens_per_req;

  // 统一 H2D pack：meta 固定全量在前，input_ids 预留在末尾（传输时按实际长度截断）。
  {
    auto& layout = input_pack_layout_;
    layout.cur_batch_pairs_bytes = 2 * max_batch_size * sizeof(int64_t);
    layout.logits_idx_bytes = max_logits_tokens * sizeof(uint64_t);
    // Compact scoring can select every input row without retaining full logits.
    if (token_id_compact_enabled_) {
      layout.logits_idx_bytes = std::max(max_logits_tokens, max_token_num) * sizeof(uint64_t);
    }
    layout.batch_offset_bytes = (max_batch_size + 1) * sizeof(uint64_t);

    layout.off_cur_batch_pairs = 0;
    layout.off_logits_idx = layout.off_cur_batch_pairs + layout.cur_batch_pairs_bytes;
    layout.off_input_offset = layout.off_logits_idx + layout.logits_idx_bytes;
    layout.off_input_prefix = layout.off_input_offset + layout.batch_offset_bytes;
    layout.off_dp_input_offset = layout.off_input_prefix + layout.batch_offset_bytes;
    layout.off_dp_input_prefix = layout.off_dp_input_offset + layout.batch_offset_bytes;
    layout.off_dp_prefill_q_offset = layout.off_dp_input_prefix + layout.batch_offset_bytes;
    layout.meta_pack_bytes = layout.off_dp_prefill_q_offset + layout.batch_offset_bytes;
#ifdef ENABLE_KUNLUN
    // Kunlun int32 device tensors: appended after uint64 meta region
    layout.int32_offset_bytes = (max_batch_size + 1) * sizeof(int32_t);
    layout.off_dp_prefill_q_offset_int32 = layout.meta_pack_bytes;
    layout.off_dp_input_offset_int32 = layout.off_dp_prefill_q_offset_int32 + layout.int32_offset_bytes;
    layout.off_dp_input_prefix_int32 = layout.off_dp_input_offset_int32 + layout.int32_offset_bytes;
    layout.meta_pack_bytes = layout.off_dp_input_prefix_int32 + layout.int32_offset_bytes;
#endif
    layout.off_input_ids = layout.meta_pack_bytes;
    layout.total_pack_bytes = layout.meta_pack_bytes + max_token_num * sizeof(int32_t);

    input_pack_host_ = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT8, {layout.total_pack_bytes});
    input_pack_device_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {layout.total_pack_bytes});
    BindInputPackDeviceViews();
  }
  if (runtime_config_.enable_batch_shared) {
    shared_idx_from_full_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
    full_idx_from_shared_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  }

  dp_input_offset_uint64_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {max_batch_size + 1});
  dp_prefill_q_offset_uint64_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {max_batch_size + 1});
#ifdef ENABLE_DCU
  graph_dp_prefill_cu_seqlens_int32_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size + 1});
#endif

  const AttentionMetaCreator::Config creator_config = {*base_cfg_,
                                                       runtime_config_,
                                                       layer_num_on_node_,
                                                       max_table_block_num,
                                                       max_token_num,
                                                       GetDecodeTokenNumThreshold(),
                                                       enable_blocked_multi_token_forwarding_kv_,
                                                       rank_,
                                                       pipeline_config.lower_layer_idx,
                                                       block_cache_layout_,
                                                       context_,
                                                       is_speculative_draft};
  attention_meta_creator_ =
      creator_factory ? creator_factory(creator_config) : std::make_unique<AttentionMetaCreator>(creator_config);
  KLLM_CHECK_WITH_INFO(attention_meta_creator_ != nullptr, "Attention metadata creator factory returned null");
  flash_meta = attention_meta_creator_->CreateFlashAttentionMeta();
  shared_attention_meta = attention_meta_creator_->CreateSharedAttentionMeta();

  cpu_input_refit_tensor.pos_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {input_ids.shape[0]});

  CreateVLTensors();

  // Create optional meta if needed (IndexerMeta/C4IndexerMeta removed; now managed via
  // IndexerSharedAttentionMeta/C4IndexerSharedAttentionMeta inside AttentionMetaCreator).

  EventCreateWithFlags(&kvcache_offset_event, EVENT_DISABLE_TIMING);
  EventCreateWithFlags(&rotary_embedding_event, EVENT_DISABLE_TIMING);
  EventCreateWithFlags(&input_ids_event, EVENT_DISABLE_TIMING);
  EventCreateWithFlags(&h2d_atb_event, EVENT_DISABLE_TIMING);
  wait_kvcache_offset_event_ = base_cfg_->dsv41_attn == nullptr;
  track_input_consumption_ = base_cfg_->gdn != nullptr && context_->device->RequiresInputConsumptionFence();
  if (track_input_consumption_) {
    EventCreateWithFlags(&input_consumed_event_, EVENT_DISABLE_TIMING);
    EventCreateWithFlags(&input_staging_event_, EVENT_DISABLE_TIMING);
  }
#ifdef ENABLE_KUNLUN
  EventCreateWithFlags(&graph_meta_h2d_event, EVENT_DISABLE_TIMING);
  wait_kvcache_offset_event_ = false;
  block_table_unused_id_ = 0;
  compact_mixed_decode_block_table_ = true;
  enable_inpage_addone_ = true;
  enable_h2d_atb_event_ = true;
  if (xpu_graph_mode_) {
    graph_fixed_max_blocks_per_query_ = max_blocks_per_seq;
    graph_rotary_pos_buf = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<uint64_t>(max_batch_size)});
    KLLM_LOG_INFO << "[XPU Graph] fixed max_num_blocks_per_query=" << graph_fixed_max_blocks_per_query_;
  }
#endif

  builder_config_ = std::make_unique<AttentionBuilderConfig>(AttentionBuilderConfig{
      *base_cfg_, runtime_config_, enable_blocked_multi_token_forwarding_kv_, use_flashinfer_for_decode_, rank_,
      layer_num_on_node_, block_size_, kv_cache_types_, kv_cache_layer_offsets_, attn_dp_group_id_, attn_dp_rank_id_,
      context_, kvcache_offset_event, rotary_embedding_event, RunMode::kMain
#if defined(ENABLE_KUNLUN)
      ,
      xpu_graph_mode_, &graph_rotary_pos_buf
#endif  // ENABLE_KUNLUN
  });
  builder_config_->kv_block_group_id = kv_block_group_id_;
  builder_config_->kv_block_rank_id = kv_block_rank_id_;
  builder_config_->layer_num_per_block = layer_num_per_block;
  builder_config_->draft_block_size = draft_block_size_;
  builder_config_->draft_kv_cache_layer_offsets = draft_kv_cache_layer_offsets_;
  builder_config_->cp_size = cp_size_;
  builder_config_->cp_rank = cp_rank_;
  builder_config_->kv_cache_block_stride_in_pages = kv_block_layout->GetKvCacheBlockStrideInPages();
  builder_config_->external_kv_cache_block_stride_in_pages = kv_block_layout->GetExternalKvCacheBlockStrideInPages();
  attention_meta_creator_->ConfigureBuilder(*builder_config_);
  flash_builder_ = attention_meta_creator_->CreateFlashBuilder(*builder_config_);
  paged_builder_ = attention_meta_creator_->CreatePagedBuilder(*builder_config_);

#if defined(ENABLE_ACL) || defined(ENABLE_KUNLUN)
  // V4.1 uses dedicated metadata.
  if (base_cfg_->dsv41_attn != nullptr) {
    return;
  }
  // NOTE(karlluo): for ATB, all device blocks locate on a flatten plane memory space.
  // The Ksana kv cache consists of blocks, each of which is an independent storage space. The blocks are not
  // guaranteed to be contiguous in memory. Each block has a shape of [2, layer_num, block_token_num, head_num,
  // head_dim], where 2 represents key and value. The Ascend ATB kv cache consists of kcache and vcache, which are
  // independent contiguous storage spaces. The shapes of kcache and vcache are [num_blocks * layer_num,
  // block_token_num, head_num, head_dim]. Each block has a size of [block_token_num, head_num, head_dim]. To
  // interface with the NPU, Ascend ATB (hereinafter referred to as ATB) needs to be used. In order for the NPU's
  // self/paged attention to utilize Ksana's kv cache and share the underlying memory/GPU memory management
  // capabilities, the Ksana kv cache needs to be converted to the Ascend ATB kv cache format.
  // 1. Change the block allocation method so that the blocks are contiguous in physical memory, while the upper-level
  // pointers point to different storage spaces. Originally, each block in the Ksana kv cache called malloc once. This
  // should be changed to pre-allocate a contiguous storage space of size [num_blocks, 2, layer_num, block_token_num,
  // head_num, head_dim]. The pointers of each block should then point to cache_base_ptr + (block index * 2 *
  // layer_num * block_token_num * head_num * head_dim * sizeof(DTYPE)).
  // 2. During each inference process, each prompt will carry an array of block IDs, which can be used to obtain the
  // pointers to the storage space. For ATB, conversion is required to use these pointers. The conversion process is
  // as follows:
  //    - Given a block ID array [b0, b1, b2, b3, b4] and the base address pointer of the Ksana kv cache after the
  //    modification in step 1, cache_base_ptr.
  //    - For ATB: The Ksana kv cache has a total of num_blocks * 2 * layer_num blocks.
  //    - Therefore, the block ID array for ATB is [b0 * layer_num * 2, b1 * layer_num * 2, b2 * layer_num * 2, b3 *
  //    layer_num * 2, b4 * layer_num * 2].
  //    - Ksana's kv cache swaps memory/GPU memory at the block level, so to reuse Ksana's kv cache's underlying
  //    memory/GPU memory management capabilities, ATB's kcache and vcache share the same Ksana kv cache.
  //    - Since each block in Ksana is divided into K and V parts, each part having a size of [layer_num,
  //    block_token_num, head_num, head_dim].
  //    - To allow ATB's kcache and vcache to share the same block ID array, the kcache pointer is cache_base_ptr, and
  //    the vcache pointer is cache_base_ptr + (layer_num * block_token_num * head_num * head_dim * sizeof(DTYPE)).
  //    - Therefore, the block ID array for kcache/vcache is [b0 * layer_num * 2 + layer_idx, b1 * layer_num * 2 +
  //    layer_idx, b2 * layer_num * 2 + layer_idx, b3 * layer_num * 2 + layer_idx, b4 * layer_num * 2 + layer_idx].
  const size_t max_slot_mapping_dim = std::max(max_token_num, max_batch_size * batch_config.max_decode_tokens_per_req);
  context_len_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<uint64_t>(max_batch_size)});
  // valid_batch: [0,1,...,batch_size-1] prefix sequence for xfa MLA paged attention kernel.
  // Host + device mirrors, populated once per batch in PrepareATBKVCache.
  valid_batch_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<uint64_t>(max_batch_size)});
  valid_batch_device = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<uint64_t>(max_batch_size)});
  layers_block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                              {static_cast<uint64_t>(layer_num_on_node_), static_cast<uint64_t>(max_block_table_cols)});
#  ifdef ENABLE_KUNLUN
  layers_flash_block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                    {static_cast<uint64_t>(layer_num_on_node_), max_block_table_cols});
  layers_flash_block_table_host.reserve(layer_num_on_node_ * max_block_table_cols);
#  endif
  // EAGLE3 draft pool ATB tensors: single layer; same capacity conventions as their target counterparts.
  if (block_cache_layout_->IsBlockCacheTypeExist("draft-kv-cache")) {
    draft_layers_slot_mapping =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<uint64_t>(max_slot_mapping_dim)});
    draft_layers_block_table =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<uint64_t>(max_block_table_cols)});
    // Placeholder shape so PrepareATBDraftKVCache's `.shape[0]` rebuild check is safe on the first
    // call (mirrors the target k/v_cache_blocks_base init below). shape[0]=1 != draft_total_block_num,
    // so the first draft forward rebuilds these with the real pool base pointer.
    draft_k_cache_blocks_base =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
               {1, runtime_config.attn_backend_config.block_token_num, draft_kv_head_num_, draft_size_per_head_});
    draft_v_cache_blocks_base =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
               {1, runtime_config.attn_backend_config.block_token_num, draft_kv_head_num_, draft_size_per_head_});
  }
  // https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/developmentguide/acce/ascendtb/ascendtb_01_0070.html
  // k/v_cache_blocks_base only support float16
  k_cache_blocks_base =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
             {1, runtime_config.attn_backend_config.block_token_num, base_cfg_->head_num, base_cfg_->size_per_head});
  v_cache_blocks_base =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
             {1, runtime_config.attn_backend_config.block_token_num, base_cfg_->head_num, base_cfg_->size_per_head});
  // 0: layers_slot_mapping_dim_1, 1: max_num_blocks_per_query
  atb_attention_attr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  kv_cache_ptrs_tensor =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_POINTER, {static_cast<uint64_t>(max_table_block_num)});
  // last_token | seq_len | slot_mapping share one device pack (context_len_device views the seq_len slot).
  {
    auto& layout = atb_kv_pack_layout_;
    const size_t slot_elem = sizeof(AtbSlotId);
    layout.last_token_bytes = max_batch_size * sizeof(int64_t);
    layout.off_last_token = 0;
    layout.off_seq_len = layout.last_token_bytes;
    layout.seq_len_bytes = max_batch_size * sizeof(int32_t);
    layout.off_slot_mapping = (layout.off_seq_len + layout.seq_len_bytes + 7u) & ~size_t{7};
    layout.header_bytes = layout.off_slot_mapping;
    layout.slot_mapping_dim = max_slot_mapping_dim;
    layout.slot_capacity_bytes = static_cast<size_t>(layer_num_on_node_) * max_slot_mapping_dim * slot_elem;
    layout.total_pack_bytes = layout.off_slot_mapping + layout.slot_capacity_bytes;
    atb_kv_pack_host_ = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT8, {layout.total_pack_bytes});
    atb_kv_pack_device_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {layout.total_pack_bytes});
    BindAtbKvPackDeviceViews();
  }
#endif
}

const AttentionMetaCreator::Config& ModelInput::GetCreatorConfig() const {
  return attention_meta_creator_->GetConfig();
}

void ModelInput::ReplaceAttentionMetaCreator(std::unique_ptr<AttentionMetaCreator> creator) {
  attention_meta_creator_ = std::move(creator);
  flash_meta = attention_meta_creator_->CreateFlashAttentionMeta();
  shared_attention_meta = attention_meta_creator_->CreateSharedAttentionMeta();

  builder_config_ = std::make_unique<AttentionBuilderConfig>(AttentionBuilderConfig{
      *base_cfg_, runtime_config_, enable_blocked_multi_token_forwarding_kv_, use_flashinfer_for_decode_, rank_,
      layer_num_on_node_, block_size_, kv_cache_types_, kv_cache_layer_offsets_, attn_dp_group_id_, attn_dp_rank_id_,
      context_, kvcache_offset_event, rotary_embedding_event, RunMode::kMain
#if defined(ENABLE_KUNLUN)
      ,
      xpu_graph_mode_, &graph_rotary_pos_buf
#endif  // ENABLE_KUNLUN
  });
  builder_config_->kv_block_group_id = kv_block_group_id_;
  builder_config_->kv_block_rank_id = kv_block_rank_id_;
  // A replacement creator must receive the same split-pool geometry as the
  // default creator; otherwise model-specific builders would index layer 61.
  builder_config_->layer_num_per_block =
      static_cast<int>(block_cache_layout_->GetBlockCacheLayout("kv-cache")->GetLayerNumPerBlock());
  builder_config_->draft_block_size = draft_block_size_;
  builder_config_->draft_kv_cache_layer_offsets = draft_kv_cache_layer_offsets_;
  builder_config_->cp_size = cp_size_;
  builder_config_->cp_rank = cp_rank_;
  builder_config_->kv_cache_block_stride_in_pages =
      block_cache_layout_->GetBlockCacheLayout("kv-cache")->GetKvCacheBlockStrideInPages();
  builder_config_->external_kv_cache_block_stride_in_pages =
      block_cache_layout_->GetBlockCacheLayout("kv-cache")->GetExternalKvCacheBlockStrideInPages();
  attention_meta_creator_->ConfigureBuilder(*builder_config_);
  KLLM_LOG_INFO << "Creating model-specific attention builders.";
  flash_builder_ = attention_meta_creator_->CreateFlashBuilder(*builder_config_);
  paged_builder_ = attention_meta_creator_->CreatePagedBuilder(*builder_config_);
}

ModelInput::~ModelInput() {
  if (track_input_consumption_) {
    WaitForInputConsumption();
    EventDestroy(input_consumed_event_);
    EventDestroy(input_staging_event_);
  }
  EventDestroy(kvcache_offset_event);
  EventDestroy(rotary_embedding_event);
  EventDestroy(input_ids_event);
  EventDestroy(h2d_atb_event);
#ifdef ENABLE_KUNLUN
  EventDestroy(graph_meta_h2d_event);
#endif
}

ModelInput::ConsumptionGuard::ConsumptionGuard(ModelInput& input, Stream& stream) : input_(input), stream_(stream) {
  input_.WaitForInputConsumption();
}

ModelInput::ConsumptionGuard::~ConsumptionGuard() { input_.RecordInputConsumption(stream_); }

void ModelInput::WaitForInputConsumption() {
  if (input_consumed_event_valid_) {
    EventSynchronize(input_consumed_event_);
    input_consumed_event_valid_ = false;
  }
}

void ModelInput::RecordInputConsumption(Stream& stream) {
  if (track_input_consumption_) {
    // Also cover a parse failure before a layer could wait for the H2D metadata.
    EventRecord(input_staging_event_, GetParseH2DStream());
    StreamWaitEvent(stream, input_staging_event_);
    EventRecord(input_consumed_event_, stream);
    input_consumed_event_valid_ = true;
  }
}

void ModelInput::CreateVLTensors() {
  if (!base_cfg_->rope_scaling_factor_config.mrope_section.empty()) {
    dp_mrotary_embedding_pos =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {3, runtime_config_.max_step_token_num});
  }
  if (base_cfg_->type == "arc_hunyuan_video") {
    dp_xdrotary_embedding_pos =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {4, runtime_config_.max_step_token_num});
  }
  if (base_cfg_->type == "internlmxcomposer2") {
    im_mask = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {runtime_config_.max_step_token_num});
  }
  // Pre-allocate DeepStack GPU buffers to avoid runtime OOM.
  if (base_cfg_->is_visual && base_cfg_->num_deepstack_layers > 0) {
    deepstack_data.num_layers = base_cfg_->num_deepstack_layers;
    deepstack_data.layer_embeds.reserve(base_cfg_->num_deepstack_layers);
    DataType embed_dtype = base_cfg_->weight_data_type;
    for (int i = 0; i < base_cfg_->num_deepstack_layers; ++i) {
      deepstack_data.layer_embeds.emplace_back(
          MemoryLocation::LOCATION_DEVICE, embed_dtype,
          std::vector<size_t>{runtime_config_.max_step_token_num, static_cast<size_t>(base_cfg_->hidden_units)});
    }
    KLLM_LOG_INFO << fmt::format("Pre-allocated {} DeepStack GPU buffers, each [{}, {}]",
                                 base_cfg_->num_deepstack_layers, runtime_config_.max_step_token_num,
                                 base_cfg_->hidden_units);
  }
}

void ModelInput::PrepareInputInfo(const std::vector<ForwardRequest>& forward_reqs) {
  auto& shared_attention_meta = static_cast<StandardSharedAttentionMeta&>(*this->shared_attention_meta);

  if (runtime_config_.parallel_basic_config.IsAddCardDpGrouping()) {
    KLLM_CHECK_WITH_INFO(shared_attention_meta.decode_group_offsets_host.size() == attn_dp_group_size_,
                         "Decode merge metadata has an inconsistent routing group count");
    const Status status = attention_meta_builder_detail::BuildDecodeGroupMergeHost(
        forward_reqs, shared_attention_meta.decode_group_token_capacity,
        shared_attention_meta.decode_group_offsets_host, shared_attention_meta.decode_group_reverse_index_host,
        shared_attention_meta.decode_group_max_tokens);
    KLLM_CHECK_WITH_INFO(status.OK(), status.GetMessage());
    KLLM_CHECK_WITH_INFO(shared_attention_meta.decode_group_offsets_host.front() == 0,
                         "Decode routing offsets must start at zero");
    const auto& indices = shared_attention_meta.decode_group_reverse_index_host;
    KLLM_CHECK_WITH_INFO(indices.size() <= shared_attention_meta.decode_group_token_capacity,
                         "Decode merge upload exceeds the device tensor capacity");
    shared_attention_meta.decode_group_reverse_index.shape = {indices.size()};
    if (!indices.empty()) {
      MemcpyAsync(shared_attention_meta.decode_group_reverse_index.GetPtr<void>(), indices.data(),
                  indices.size() * sizeof(int), MEMCPY_HOST_TO_DEVICE, GetParseH2DStream());
    }
  }

  shared_attention_meta.input_length.shape = {0};
  shared_attention_meta.kv_list.shape = {0};
  shared_attention_meta.kv_cache_offset.shape = {0};
  shared_attention_meta.rotary_embedding_pos.shape = {0};
  shared_attention_meta.cp_full_rotary_embedding_pos.shape = {0};
  shared_attention_meta.rotary_embedding_mask.shape = {0};
  shared_attention_meta.cp_token_reverse_index.shape = {0};
  shared_attention_meta.cp_local_abs_positions.shape = {0};
  shared_attention_meta.block_table.shape = {0};
  if (runtime_config_.eagle3_step_num > 0) {
    shared_attention_meta.eagle3_draft_kv_list.shape = {0};
    shared_attention_meta.eagle3_draft_block_table.shape = {0};
  }
  if (base_cfg_->dsa != nullptr) {
    auto& dsa_shared = *shared_attention_meta.GetDSA();
    dsa_shared.expanded_block_table.shape = {0};
    dsa_shared.store_out_loc.shape = {0};
  }
  if (auto* mla_shared = shared_attention_meta.GetMLA()) {
    mla_shared->num_splits.shape = {0};
  }

  // Delegate request routing to creator; flash_meta / page_metas are replaced each step.
  // Model-specific shared-meta resets (e.g. MQA tensors) are performed inside BuildAttentionMetas.
  auto arrays =
      attention_meta_creator_->BuildAttentionMetas(forward_reqs, attn_dp_group_id_, *this->shared_attention_meta);
  flash_meta = std::move(arrays.flash_meta);
  page_metas = std::move(arrays.page_metas);
  multi_token_request_num = arrays.multi_token_request_num;
  dp_multi_token_request_num = arrays.dp_multi_token_request_num;
  single_token_request_num = arrays.single_token_request_num;
  dp_single_token_request_num = arrays.dp_single_token_request_num;
  dp_batch_size = dp_single_token_request_num + dp_multi_token_request_num;

  PrepareCpFlashSlots(*flash_meta);
}

void ModelInput::PrepareCpFlashSlots(FlashAttentionMeta& flash_meta) {
  flash_meta.slots.clear();
  flash_meta.local_abs_positions.clear();
  flash_meta.local_abs_position_offsets.clear();
  flash_meta.slot_q_offsets.clear();
  flash_meta.slot_kv_offsets.clear();
  if (cp_size_ <= 1 || flash_meta.dp_reqs.empty()) {
    return;
  }

  std::vector<int> seq_lens, skip_lens;
  seq_lens.reserve(flash_meta.dp_reqs.size());
  skip_lens.reserve(flash_meta.dp_reqs.size());
  for (const auto* req_ptr : flash_meta.dp_reqs) {
    const ForwardRequest& req = *req_ptr;
    const int skip_len = static_cast<int>(req.GetSkipTokenNum());
    // new_len must be the NEW-token-only count (excluding the already-cached/prefix-hit prefix), to
    // match every downstream consumer's "new-token-only zigzag" assumption (see the comment on
    // ZigzagChunkGeometry's call below). req.forwarding_tokens->size() is the FULL sequence length
    // (cached prefix + new tokens, see ForwardRequest::forwarding_tokens's doc comment), so it must
    // not be used directly here: doing so silently zigzag-splits the cached prefix as if it were new
    // Q/KV rows to write/attend, even though the actual Q/KV buffers this step only hold the new
    // tokens -- corrupting attention output as soon as a request has any prefix-cache hit
    // (skip_len > 0). GetInputIdsLength() is forwarding_tokens->size() - GetSkipTokenNum(), exactly
    // the new-token count.
    const int new_len = static_cast<int>(req.GetInputIdsLength());
    seq_lens.push_back(new_len);
    skip_lens.push_back(skip_len);
  }

  // cp_reverse_index restores the whole dp batch's all-gathered KV to sequence-major absolute order
  // (CpCommunicator::AllGatherKv consumes it directly), so it must come from a single PartitionZigzag call
  // over every sequence's length: the all-gather's per-rank padding stride (max_rank_token) is a
  // batch-wide quantity, not a per-request one, and computing it per request would silently corrupt the
  // reverse index whenever more than one request is in the batch.
  std::vector<int> split_list, cp_reverse_index, per_rank_logical_token, per_rank_actual_token, local_abs_positions;
  const Status status =
      CpCoordinator::PartitionZigzag(seq_lens, cp_size_, cp_rank_, split_list, cp_reverse_index, per_rank_logical_token,
                                     per_rank_actual_token, local_abs_positions);
  KLLM_CHECK_WITH_INFO(status.OK(), "CpCoordinator::PartitionZigzag failed: " + status.GetMessage());

  // Every entry of per_rank_actual_token is the same padded-to-max value (see PartitionZigzag); the
  // CpCommunicator all-gather calls below need it to pad this rank's local input to a uniform count.
  flash_meta.cp_max_rank_tokens = per_rank_actual_token.empty() ? 0 : static_cast<size_t>(per_rank_actual_token[0]);
  flash_meta.local_abs_position_offsets.push_back(0);
  flash_meta.slot_q_offsets.clear();
  flash_meta.slot_kv_offsets.clear();
  size_t running_q_offset = 0;
  size_t running_kv_offset = 0;
  for (size_t req_index = 0; req_index < flash_meta.dp_reqs.size(); ++req_index) {
    const int seq_len = seq_lens[req_index];
    const int skip_len = skip_lens[req_index];
    int low_size = 0, high_size = 0, low_causal_len = 0, high_causal_len = 0;
    CpCoordinator::ZigzagChunkGeometry(seq_len, cp_size_, cp_rank_, low_size, high_size, low_causal_len,
                                       high_causal_len);
    const int low_chunk_start = low_causal_len - low_size;
    const int high_chunk_start = high_causal_len - high_size;
    // With new-token-only zigzag (seq_lens[i] = new_len), every position in each chunk is a new
    // token, so q_size equals the chunk size directly. Slots use full-sequence causal_len
    // (skip_len + new-token causal end) so the attention kernel applies the correct causal mask.
    const int low_q_size = low_size;
    const int high_q_size = high_size;
    flash_meta.slots.push_back({req_index, low_size, skip_len + low_causal_len});
    flash_meta.slots.push_back({req_index, high_size, skip_len + high_causal_len});
    // Both of this request's slots read from the same gathered full-sequence KV (see the
    // FlashAttentionMeta::slot_kv_offsets comment), so they repeat running_kv_offset; only
    // running_q_offset advances between them (their query rows are disjoint in the CP-local layout).
    flash_meta.slot_q_offsets.push_back(running_q_offset);
    flash_meta.slot_kv_offsets.push_back(running_kv_offset);
    running_q_offset += low_q_size;
    flash_meta.slot_q_offsets.push_back(running_q_offset);
    flash_meta.slot_kv_offsets.push_back(running_kv_offset);
    running_q_offset += high_q_size;
    flash_meta.local_abs_position_offsets.push_back(flash_meta.local_abs_position_offsets.back() + low_q_size +
                                                    high_q_size);
    // Build local_abs_positions for this rank's new tokens. With new-token-only zigzag, all
    // positions in each chunk are new tokens -- no skip_len filter needed. ScatterToLocal uses
    // these indices to select this rank's hidden states from the AllGatherHidden output.
    const size_t global_offset = running_kv_offset;
    for (int pos = low_chunk_start; pos < low_causal_len; ++pos) {
      flash_meta.local_abs_positions.push_back(static_cast<int>(global_offset) + pos);
    }
    for (int pos = high_chunk_start; pos < high_causal_len; ++pos) {
      flash_meta.local_abs_positions.push_back(static_cast<int>(global_offset) + pos);
    }
    running_kv_offset += seq_len;
  }

  // BuildAttentionMetas sized this from the global forwarding_tokens length; PrepareFlashRotary's blocked
  // branch (always taken for MLA models) uses it to size the rotary position/mask host buffers, so it must
  // reflect this rank's zigzag-local token count instead.
  flash_meta.total_dp_input_ids_len = flash_meta.local_abs_positions.size();

  // Stage cp_reverse_index into the persistent shared scratch buffer, following the same
  // preallocate-once + GetView + advance-write-cursor pattern as rotary_embedding_pos (see
  // PrepareFlashRotary): this lets every dp group's Build() call within one step write its own
  // non-overlapping region without a per-step allocation.
  auto& standard_shared = static_cast<StandardSharedAttentionMeta&>(*this->shared_attention_meta);
  flash_meta.token_reverse_index = standard_shared.cp_token_reverse_index.GetView(
      {cp_reverse_index.size()}, standard_shared.cp_token_reverse_index.shape[0]);
  standard_shared.cp_token_reverse_index.shape[0] += flash_meta.token_reverse_index.GetElementNumber();
  MemcpyAsync(flash_meta.token_reverse_index.GetPtr<void>(), cp_reverse_index.data(),
              cp_reverse_index.size() * sizeof(int), MEMCPY_HOST_TO_DEVICE, context_->device->GetH2DStream());

  // Same staging pattern for this rank's local_abs_positions: the inverse-direction index used by
  // CpCommunicator::ScatterToLocal to select local rows back out of a full-sequence tensor (see
  // FlashAttentionMeta::local_abs_positions_dev).
  flash_meta.local_abs_positions_dev = standard_shared.cp_local_abs_positions.GetView(
      {flash_meta.local_abs_positions.size()}, standard_shared.cp_local_abs_positions.shape[0]);
  standard_shared.cp_local_abs_positions.shape[0] += flash_meta.local_abs_positions_dev.GetElementNumber();
  MemcpyAsync(flash_meta.local_abs_positions_dev.GetPtr<void>(), flash_meta.local_abs_positions.data(),
              flash_meta.local_abs_positions.size() * sizeof(int), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetH2DStream());
}

void ModelInput::SetInflightResourceManager(InflightResourceManager* mgr) {
  if (attention_meta_creator_) {
    attention_meta_creator_->WireInflightResources(mgr, shared_attention_meta.get());
  }
}

void ModelInput::ParseFromRequests(const std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode) {
  // Builders reference this config during PreparePrefill/PrepareDecode. Refresh the
  // mode before any builder runs; the next Parse overwrites it for this input slot.
  KLLM_CHECK_WITH_INFO(!IsLateLayerTailActive(), "Cannot parse requests while a late-layer tail view is active");
  builder_config_->run_mode = run_mode;
  this->run_mode = run_mode;
  nextn_index_share_step = -1;
  nextn_index_share_req_ids.clear();
  // NOTE(karlluo): check batch size
  PROFILE_EVENT_SCOPE(StartPrepareReqs, "StartPrepareReqs", rank_);
  batch_size = forward_reqs.size();
#ifdef ENABLE_DCU
  use_precomputed_dense_cu_seqlens = false;
#endif
  KLLM_CHECK_WITH_INFO(batch_size > 0, "ModelInput empty forward requests, batch_size == 0");
  KLLM_CHECK_WITH_INFO(
      !(connector_config_.group_role == GroupRole::DECODE && batch_size > runtime_config_.max_step_token_num),
      fmt::format("ModelInput batch_size exceed max_step_token_num at PD disaggregation. {} > {}", batch_size,
                  runtime_config_.max_step_token_num));
  KLLM_CHECK_WITH_INFO(
      !(connector_config_.group_role == GroupRole::NONE &&
        batch_size > static_cast<size_t>(runtime_config_.max_batch_size)),
      fmt::format("ModelInput batch_size exceed max_batch_size. {} > {}", batch_size, runtime_config_.max_batch_size));

  infer_stage = forward_reqs.front().infer_stage;  // for NPU

  // 本步 forward 类型下发；需要它的模型（GDN）据此区分主 forward 与 MTP 草稿步。
  shared_attention_meta->SetRunMode(run_mode);

  PrepareInputInfo(forward_reqs);

  dp_context_tokens = 0;
  dp_decode_tokens = 0;
  dp_total_prefix_len = 0;
  total_sampling_token_num_ = 0;
  context_kv_cache_block_num = 0;
  decode_kv_cache_block_num = 0;
  has_request_target = false;
  const bool dp_grouping = runtime_config_.parallel_basic_config.IsAddCardDpGrouping();
  for (const auto& req : forward_reqs) {
    const bool group_match = req.attn_dp_group_id == attn_dp_group_id_;
    if (req.GetType() == ForwardRequestType::kFlash) {
      // Prefill is GLOBAL only under add-card CP; other configs filter prefill by group like decode.
      if (dp_grouping || group_match) {
        dp_context_tokens += req.GetInputIdsLength();
        dp_total_prefix_len += req.prefix_cache_len;
        context_kv_cache_block_num += req.kv_cache_ptrs.size();
      }
    } else if (group_match) {  // req.GetType() == ForwardRequestType::kPage
      dp_decode_tokens += req.GetInputIdsLength();
      decode_kv_cache_block_num += req.kv_cache_ptrs.size();
    }
    total_sampling_token_num_ += req.own_logits_row_num;
    has_request_target |= (req.request_target != nullptr && !req.request_target->empty());
  }

  KLLM_LOG_DEBUG << fmt::format(
      "dp_multi_token_request_num: {}, dp_context_tokens: {}, dp_single_token_request_num: {}, "
      "dp_decode_tokens: {}, dp_total_prefix_len: {}, page_metas.size(): {}",
      dp_multi_token_request_num, dp_context_tokens, dp_single_token_request_num, dp_decode_tokens, dp_total_prefix_len,
      page_metas.size());

  PrepareInputIds(forward_reqs, run_mode);
  PrepareVLInputRefit(forward_reqs);
  PrepareInputRefit(forward_reqs);

  // Performed after input_ids and input_refit
  PrepareBatchShared(forward_reqs);

  PrepareVLRequest(forward_reqs);
  PrepareCutoffLayer(forward_reqs);
  // Full-model NextN decoders such as EAGLE3 pass through this normal parse pipeline. Build their gather tensor here
  // instead of overwriting the positions recorded by the preceding main forward.
  if (run_mode == RunMode::kNextN) {
    PrepareDraftGatherIndices(forward_reqs);
  } else {
    PrepareMainForwardGather(forward_reqs);
  }

  PreparePrefill();
  PrepareDecode();
  if (runtime_config_.enable_decoder_swa_bounded_replay && run_mode == RunMode::kMain) {
    attention_meta_creator_->PrepareLateLayerTailMetadata(*flash_meta, *shared_attention_meta, *builder_config_,
                                                          page_metas, forward_reqs);
  }

#ifdef ENABLE_CUDA
  if (base_cfg_->dsv4_attn != nullptr) {
    EventRecord(rotary_embedding_event, context_->device->GetH2DStream());
  }
  PrepareCudagraphParams(forward_reqs);
#endif

#if defined(ENABLE_ACL) || defined(ENABLE_KUNLUN)
  // NOTE(karlluo): please keep PrepareATBKVCache at the last of prepare process
  // EAGLE3 kNextN.
  if (run_mode == RunMode::kNextN && runtime_config_.eagle3_step_num > 0) {
    PrepareATBDraftKVCache(forward_reqs, multi_token_request_num > 0);
  } else {
    PrepareATBKVCache(forward_reqs, multi_token_request_num > 0);
  }
#endif
#ifdef ENABLE_KUNLUN
  if (xpu_graph_mode_ && single_token_request_num > 0) {
    // Paged kpool lengths/state indices and the standard block table are
    // enqueued on H2D before this point. A compute-stream ATB AddOne alone
    // does not establish their order before graph replay.
    EventRecord(graph_meta_h2d_event, context_->device->GetH2DStream());
  }
#endif
}

// TODO(ttsybyweng): VL_Model :Prepare moved into each Model Class
void ModelInput::PrepareVLInputRefit(const std::vector<ForwardRequest>& forward_reqs) {
  if (!base_cfg_->rope_scaling_factor_config.mrope_section.empty()) {
    PrepareMRopePos(forward_reqs);
  }
  if (base_cfg_->type == "arc_hunyuan_video") {
    PrepareXDRopePos(forward_reqs);
  }
  if (base_cfg_->type == "qwen3_vl") {
    PrepareDeepstack(forward_reqs);
  }
}

void ModelInput::PrepareCutoffLayer(const std::vector<ForwardRequest>& forward_reqs) {
  if (base_cfg_->type != "minicpm") {
    return;
  }
  cutoff_layer = 0;
  for (const ForwardRequest& req : forward_reqs) {
    if (req.request_target == nullptr) {
      continue;
    }
    const auto it = req.request_target->find("lm_head");
    if (it != req.request_target->end()) {
      std::vector<int> cutoff_layers = it->second.cutoff_layer;
      if (cutoff_layers.empty()) {
        cutoff_layer = base_cfg_->num_layer;
        continue;
      }
      auto max_layer = std::max_element(cutoff_layers.begin(), cutoff_layers.end());
      cutoff_layer = std::max((*max_layer), cutoff_layer);
    }
  }
}

void ModelInput::PrepareVLRequest(const std::vector<ForwardRequest>& forward_reqs) {
  PROFILE_EVENT_SCOPE(PrepareVLRequest, "PrepareVLRequest", rank_);
  if (base_cfg_->type == "internlmxcomposer2") {
    is_mask = false;
    size_t pos_num = cpu_input_refit_tensor.pos_tensor.shape[0];
    if ((multi_token_request_num > 0) && (pos_num > 0)) {
#ifdef ENABLE_CUDA
      DataType weight_data_type_ = base_cfg_->weight_data_type;
      if (weight_data_type_ == TYPE_FP16) {
        PrepareImgMask<half>(pos_num);
      } else if (weight_data_type_ == TYPE_BF16) {
        PrepareImgMask<bfloat16>(pos_num);
      }
#endif
    }
  }
}

// Split from the former is_mtp_step flag:
// - PrepareMainForwardGather: kMain records per-request hidden rows.
// - PrepareDraftGatherIndices: kNextN (MTP and EAGLE3) builds the gather tensor from those rows.
void ModelInput::PrepareMainForwardGather(const std::vector<ForwardRequest>& forward_reqs) {
  if (external_gather_idx_builder_) {
    external_gather_idx_builder_->UpdateMainForward(forward_reqs);
  }
}

void ModelInput::PrepareDraftGatherIndices(const std::vector<ForwardRequest>& forward_reqs) {
  if (external_gather_idx_builder_) {
    external_gather_idx_builder_->BuildGatherIndices(forward_reqs);
  }
}

Tensor* ModelInput::GetEffectiveNextNGatherIdxTensor() {
  KLLM_CHECK_WITH_INFO(external_gather_idx_builder_ != nullptr,
                       "GetEffectiveNextNGatherIdxTensor called without external builder injected");
  return external_gather_idx_builder_->GetGatherTensor();
}

#ifdef ENABLE_CUDA
void ModelInput::PrepareCudagraphParams(const std::vector<ForwardRequest>& forward_reqs) {
  is_cudagraph_batchsize_matched = false;
  if (multi_token_request_num == 0 &&
      (single_token_request_num == 1 || single_token_request_num == 2 || single_token_request_num == 3)) {
    is_cudagraph_batchsize_matched = true;
  }
}
#endif

/**
 * Process the input refit information for the current batch of requests.
 *
 * Inputs:
 * 1. input_refit_embeddings (`std::vector<std::vector<float>>`) is obtained from the user request and placed on the
 * CPU.
 * 2. input_refit_embedding_tensors (`std::vector<py::object>)` is obtained from the Python plugin, which can be placed
 * on the CPU or GPU (not supported yet).
 *
 * Outputs:
 * 1. input_refit_pos_pair contains pairs of (start refit position offset in this batch, embedding length) for each
 * input refit. e.g., [(emb_pos_offset1, emb_length1), (emb_pos_offset2, emb_length2), ...]
 * 2. input_refit_emb_fp32_ptr contains pointers to all input refit on the CPU. e.g., [emb_ptr1, emb_ptr2, ...]
 *
 * After embedding lookup, the input refit embeddings will be placed to their respective intervals according to the
 * above outputs (by `input_refit_layer`).
 */
void ModelInput::PrepareInputRefit(const std::vector<ForwardRequest>& forward_reqs) {
  size_t pos_offset = 0;
  size_t cpu_input_refit_pos_idx = 0;

  int64_t* cpu_input_refit_pos_pair = cpu_input_refit_tensor.pos_tensor.GetPtr<int64_t>();
  std::vector<Tensor>& emb_tensors = cpu_input_refit_tensor.emb_tensors;
  emb_tensors.clear();

  for (const auto& forward_req : forward_reqs) {
    // Only handle input refit for prefill requests
    if (forward_req.GetType() == ForwardRequestType::kFlash) {
      const std::vector<int>& input_refit_pos = (*forward_req.input_refit_embedding).pos;
      const std::vector<Tensor>& input_refit_embedding_tensors = (*forward_req.input_refit_embedding).embedding_tensors;
      KLLM_CHECK_WITH_INFO(input_refit_pos.size() == input_refit_embedding_tensors.size(),
                           "`input_refit_pos.size()` should be equal to `input_refit_embedding_tensors.size()`.");

      // Only inject embeddings that fall within the current forward window [skip, forwarding_tokens).
      // Prefix-cached or already-injected tokens are skipped; tokens past the window tail are deferred.
      const size_t win_begin = forward_req.GetSkipTokenNum();
      const size_t win_end = forward_req.forwarding_tokens->size();
      for (size_t input_refit_idx = 0; input_refit_idx < input_refit_pos.size(); input_refit_idx++) {
        const Tensor& emb = input_refit_embedding_tensors[input_refit_idx];
        KLLM_CHECK_WITH_INFO(!emb.shape.empty() && emb.shape[0] > 0, "input refit embedding has empty shape");
        const size_t emb_tokens = emb.shape[0];
        const size_t stride = emb.GetElementNumber() / emb_tokens;
        const RefitTailSlice slice = ClipRefitToTail(input_refit_pos[input_refit_idx], emb_tokens, win_begin, win_end);
        if (slice.drop || slice.keep_tokens == 0) {
          continue;
        }
        std::vector<size_t> view_shape = emb.shape;
        view_shape[0] = slice.keep_tokens;
        const int64_t dst = static_cast<int64_t>(slice.dst_token + pos_offset);
        cpu_input_refit_pos_pair[cpu_input_refit_pos_idx++] = dst;
        emb_tensors.push_back(emb.GetView(view_shape, slice.src_token * stride));
        KLLM_LOG_INFO << "mm_split_refit win_begin=" << win_begin << " win_end=" << win_end
                      << " abs_pos=" << input_refit_pos[input_refit_idx] << " dst_in_req=" << slice.dst_token
                      << " kept_tokens=" << slice.keep_tokens;
      }
    }
    pos_offset += forward_req.GetInputIdsLength();
  }

  cpu_input_refit_tensor.pos_tensor.shape = {cpu_input_refit_pos_idx};
}

/**
 * The MRope position information (position and offset) of qwen2_vl is computed by the `_get_input_positions` function
 * in the Python plugin and is passed as additional tensors.
 * Before model inference, copy the position tensor (`additional_tensors[0]`) to the corresponding GPU tensor
 * (`dp_mrotary_embedding_pos`), and record the offset value (`additional_tensors[1]`).
 */
// mrope 位置三元组（t/h/w）的展开系数；每 token 固定 3 行。
constexpr int kMRotaryEmbeddingPosFactor = 3;

namespace {

// 追加 [first_pos, first_pos + num_tokens) 的 3 行/token 位置展开（+offset）。
void AppendMRotaryPositions(std::vector<int64_t>& dst, size_t first_pos, size_t num_tokens, int64_t offset) {
  dst.reserve(dst.size() + num_tokens * kMRotaryEmbeddingPosFactor);
  for (size_t i = 0; i < num_tokens; ++i) {
    for (int t = 0; t < kMRotaryEmbeddingPosFactor; ++t) {
      dst.emplace_back(static_cast<int64_t>(first_pos + i) + offset);
    }
  }
}

}  // namespace

void ModelInput::PrepareMRopePos(const std::vector<ForwardRequest>& forward_reqs) {
  std::vector<int64_t> mrotary_embedding_pos_host;

  for (size_t bs_idx = 0; bs_idx < forward_reqs.size(); ++bs_idx) {
    const std::vector<Tensor>& additional_tensors = (*forward_reqs[bs_idx].input_refit_embedding).additional_tensors;
    if (additional_tensors.empty()) {
      *forward_reqs[bs_idx].mrotary_embedding_pos_offset = 0;
    } else {
      KLLM_CHECK_WITH_INFO(
          additional_tensors.size() >= 2,
          "For visual inputs, additional_tensors must contain at least 2 tensors: position tensor and offset tensor.");
      *forward_reqs[bs_idx].mrotary_embedding_pos_offset = additional_tensors[1].GetPtr<int64_t>()[0];
    }
    // only needs to handle the prefill requests in its dp group
    if (forward_reqs[bs_idx].GetType() != ForwardRequestType::kFlash ||
        forward_reqs[bs_idx].attn_dp_group_id != attn_dp_group_id_) {
      continue;
    }
    if (forward_reqs[bs_idx].kv_cached_token_num == 0) {  // 首token的prefill情况
      if (additional_tensors.empty()) {                   // This is a plain text input.
        AppendMRotaryPositions(mrotary_embedding_pos_host, /*first_pos=*/0,
                               forward_reqs[bs_idx].forwarding_tokens->size(), /*offset=*/0);
        continue;
      } else {  // This is a input with visual information.
        // split fuse 首块只算前 forwarding_tokens 个 token；插件给的是整段位置，只取本块那一截。
        const size_t tensor_size =
            FirstChunkMRopeElems(additional_tensors[0].GetElementNumber(),
                                 forward_reqs[bs_idx].forwarding_tokens->size(), kMRotaryEmbeddingPosFactor);
        const size_t mrotart_embedding_pos_index = mrotary_embedding_pos_host.size();
        mrotary_embedding_pos_host.resize(mrotary_embedding_pos_host.size() + tensor_size);
        std::memcpy(mrotary_embedding_pos_host.data() + mrotart_embedding_pos_index,
                    additional_tensors[0].GetPtr<void>(), sizeof(int64_t) * tensor_size);
      }
    } else {  // decode/续传情况，对应get_next_input_positions
      // blocked 不展开 prefix（kernel 只读 GetInputIdsLength() 行）；非 blocked 需先补
      // kv_cached 行 0 占位（kernel 按全局 q 行号读 positions[3 * token_idx]，prefix 行
      // mask=0 跳过），再生成有效行。视觉请求的尾段含图像时，位置必须从插件算好的
      // 3D 序列里按 skip 截取，不能改用 1D 续传。
      const size_t token_len = forward_reqs[bs_idx].forwarding_tokens->size();
      const size_t skip = forward_reqs[bs_idx].GetSkipTokenNum();
      const size_t full_pos_elems = token_len * static_cast<size_t>(kMRotaryEmbeddingPosFactor);
      const bool has_visual_pos =
          !additional_tensors.empty() && additional_tensors[0].GetElementNumber() >= full_pos_elems && skip < token_len;
      if (has_visual_pos) {
        const size_t pad_len = enable_blocked_multi_token_forwarding_kv_ ? 0 : skip * kMRotaryEmbeddingPosFactor;
        mrotary_embedding_pos_host.insert(mrotary_embedding_pos_host.end(), pad_len, 0);
        const size_t src_off = skip * static_cast<size_t>(kMRotaryEmbeddingPosFactor);
        const size_t tail_elems = (token_len - skip) * static_cast<size_t>(kMRotaryEmbeddingPosFactor);
        const int64_t* src = additional_tensors[0].GetPtr<int64_t>();
        mrotary_embedding_pos_host.insert(mrotary_embedding_pos_host.end(), src + src_off, src + src_off + tail_elems);
        KLLM_LOG_INFO << "mm_prefix_mrope skip=" << skip << " tail_tokens=" << (token_len - skip);
      } else {
        const size_t kv_cached = static_cast<size_t>(forward_reqs[bs_idx].kv_cached_token_num);
        const size_t first_pos =
            enable_blocked_multi_token_forwarding_kv_
                ? forward_reqs[bs_idx].forwarding_tokens->size() - forward_reqs[bs_idx].GetInputIdsLength()
                : kv_cached;
        const size_t pad_len = enable_blocked_multi_token_forwarding_kv_ ? 0 : kv_cached * kMRotaryEmbeddingPosFactor;
        mrotary_embedding_pos_host.insert(mrotary_embedding_pos_host.end(), pad_len, 0);
        AppendMRotaryPositions(mrotary_embedding_pos_host, first_pos,
                               forward_reqs[bs_idx].forwarding_tokens->size() - first_pos,
                               *forward_reqs[bs_idx].mrotary_embedding_pos_offset);
      }
    }
  }
  MemcpyAsync(dp_mrotary_embedding_pos.GetPtr<void>(), mrotary_embedding_pos_host.data(),
              sizeof(int64_t) * mrotary_embedding_pos_host.size(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetD2HStream());

#if defined(ENABLE_ACL)
  StreamSynchronize(context_->device->GetD2HStream());
#endif
}

/**
 * Prepare DeepStack injection data for Qwen3-VL.
 *
 * additional_tensors layout from Python plugin:
 *   [2]: visual_segment_starts  (INT32, [S])
 *   [3]: visual_segment_lengths (INT32, [S])
 *   [4]: deepstack_layer_ids    (INT32, [N])
 *   [5..5+N-1]: per-layer visual embeddings (model dtype, [total_visual_tokens, hidden_size])
 */
void ModelInput::PrepareDeepstack(const std::vector<ForwardRequest>& forward_reqs) {
  deepstack_data.Reset();
  if (deepstack_data.layer_embeds.empty()) return;

  size_t batch_offset = 0;
  size_t global_embed_rows = 0;
  size_t hidden_size = base_cfg_->hidden_units;

  for (const auto& req : forward_reqs) {
    const auto& additional_tensors = (*req.input_refit_embedding).additional_tensors;

    if (req.GetType() == ForwardRequestType::kFlash && additional_tensors.size() >= 5) {
      const int32_t* seg_starts = additional_tensors[2].GetPtr<int32_t>();
      const int32_t* seg_lengths = additional_tensors[3].GetPtr<int32_t>();
      size_t num_segments = additional_tensors[2].GetElementNumber();
      const int32_t* layer_ids = additional_tensors[4].GetPtr<int32_t>();
      size_t num_deepstack_layers = additional_tensors[4].GetElementNumber();
      KLLM_CHECK_WITH_INFO(additional_tensors.size() >= 5 + num_deepstack_layers,
                           "additional_tensors must have at least 5 + num_deepstack_layers elements.");

      // Build layer-to-index mapping on first visual request.
      if (deepstack_data.layer_to_deepstack_idx.empty()) {
        for (size_t i = 0; i < num_deepstack_layers; ++i) {
          deepstack_data.layer_to_deepstack_idx[static_cast<int>(layer_ids[i])] = static_cast<int>(i);
        }
      }

      // 段起点是整段绝对下标；只保留与本次 forward 窗口相交的部分，按块内下标注入。
      const size_t win_begin = req.GetSkipTokenNum();
      const size_t win_end = req.forwarding_tokens->size();
      size_t src_row_offset = 0;
      size_t kept_rows = 0;
      for (size_t seg_idx = 0; seg_idx < num_segments; ++seg_idx) {
        const size_t seg_len = static_cast<size_t>(seg_lengths[seg_idx]);
        const RefitTailSlice slice = ClipRefitToTail(seg_starts[seg_idx], seg_len, win_begin, win_end);
        if (!slice.drop && slice.keep_tokens > 0) {
          const size_t src_row = src_row_offset + slice.src_token;
          const size_t dst_row = global_embed_rows + kept_rows;
          deepstack_data.segments.push_back({static_cast<int>(batch_offset + slice.dst_token),
                                             static_cast<int>(dst_row), static_cast<int>(slice.keep_tokens)});
          for (size_t layer_idx = 0; layer_idx < num_deepstack_layers; ++layer_idx) {
            const Tensor& embed_tensor = additional_tensors[5 + layer_idx];
            KLLM_CHECK(embed_tensor.shape.size() == 2 && embed_tensor.shape[1] == hidden_size);
            const size_t row_bytes = hidden_size * embed_tensor.GetDTypeSize();
            Tensor& gpu_tensor = deepstack_data.layer_embeds[layer_idx];
            CopyEmbeddingToDevice(gpu_tensor.GetPtr<uint8_t>() + dst_row * row_bytes, embed_tensor, src_row * row_bytes,
                                  slice.keep_tokens * row_bytes, context_->device->GetD2HStream());
          }
          kept_rows += slice.keep_tokens;
        }
        src_row_offset += seg_len;
      }
      global_embed_rows += kept_rows;
    }
    batch_offset += req.GetInputIdsLength();
  }

  if (global_embed_rows == 0) return;

  deepstack_data.active = true;
  KLLM_LOG_DEBUG << fmt::format("PrepareDeepstack: active={} num_layers={} segments={} total_rows={} hidden_size={}",
                                deepstack_data.active, deepstack_data.num_layers, deepstack_data.segments.size(),
                                global_embed_rows, hidden_size);
}

/**
 * xdrope
 * # https://github.com/TencentARC/ARC-Hunyuan-Video-7B/model_vllm/hunyuan.py
 * 实现上与mrope比较类似
 */
void ModelInput::PrepareXDRopePos(const std::vector<ForwardRequest>& forward_reqs) {
  constexpr int kXDRotaryEmbeddingPosFactor = 4;
  std::vector<int64_t> xdrotary_embedding_pos_host;

  for (size_t bs_idx = 0; bs_idx < forward_reqs.size(); ++bs_idx) {
    const std::vector<Tensor>& additional_tensors = (*forward_reqs[bs_idx].input_refit_embedding).additional_tensors;
    if (additional_tensors.empty()) {
      *forward_reqs[bs_idx].xdrotary_embedding_pos_offset = 0;
    } else {
      KLLM_CHECK_WITH_INFO(
          additional_tensors.size() == 2,
          "For visual inputs, additional_tensors must contain 2 tensors: position tensor and offset tensor.");
      *forward_reqs[bs_idx].xdrotary_embedding_pos_offset = additional_tensors[1].GetPtr<int64_t>()[0];
    }
    // only needs to handle the prefill requests in its dp group
    if (forward_reqs[bs_idx].GetType() != ForwardRequestType::kFlash ||
        forward_reqs[bs_idx].attn_dp_group_id != attn_dp_group_id_) {
      continue;
    }
    if (forward_reqs[bs_idx].kv_cached_token_num == 0) {  // 首token的prefill情况
      if (additional_tensors.empty()) {                   // This is a plain text input.
        int64_t list_size = forward_reqs[bs_idx].forwarding_tokens->size() * kXDRotaryEmbeddingPosFactor;
        xdrotary_embedding_pos_host.reserve(xdrotary_embedding_pos_host.size() + list_size);
        for (int64_t i = 0; i < list_size; i += kXDRotaryEmbeddingPosFactor) {
          for (int t = 0; t < kXDRotaryEmbeddingPosFactor; ++t) {
            xdrotary_embedding_pos_host.emplace_back(i);
          }
        }
        continue;
      } else {  // This is a input with visual information.
        int64_t tensor_size = additional_tensors[0].GetElementNumber();
        int64_t xdrotart_embedding_pos_index = xdrotary_embedding_pos_host.size();
        xdrotary_embedding_pos_host.resize(xdrotary_embedding_pos_host.size() + tensor_size);
        std::memcpy(xdrotary_embedding_pos_host.data() + xdrotart_embedding_pos_index,
                    additional_tensors[0].GetPtr<void>(), sizeof(int64_t) * tensor_size);
      }
    } else {  // decode情况，对应get_next_input_positions
      const size_t input_len =
          forward_reqs[bs_idx].forwarding_tokens->size() - forward_reqs[bs_idx].kv_cached_token_num;
      const auto pos_offset = *forward_reqs[bs_idx].xdrotary_embedding_pos_offset;
      xdrotary_embedding_pos_host.reserve(xdrotary_embedding_pos_host.size() + kXDRotaryEmbeddingPosFactor * input_len);
      for (size_t i = 0; i < input_len; ++i) {
        for (int t = 0; t < kXDRotaryEmbeddingPosFactor; ++t) {
          xdrotary_embedding_pos_host.emplace_back(forward_reqs[bs_idx].kv_cached_token_num + pos_offset + i);
        }
      }
    }
  }
  MemcpyAsync(dp_xdrotary_embedding_pos.GetPtr<void>(), xdrotary_embedding_pos_host.data(),
              sizeof(int64_t) * xdrotary_embedding_pos_host.size(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetD2HStream());

#if defined(ENABLE_ACL)
  StreamSynchronize(context_->device->GetD2HStream());
#endif
}

#if defined(ENABLE_ACL) || defined(ENABLE_KUNLUN)
bool ModelInput::PrepareMixedDecodeBlockTable(const std::vector<ForwardRequest>& forward_reqs,
                                              size_t& max_num_blocks_per_query) {
  std::vector<size_t> decode_req_indices;
  size_t decode_max_blocks = 0;
  for (size_t req_idx = 0; req_idx < forward_reqs.size(); ++req_idx) {
    const auto& req = forward_reqs[req_idx];
    if (req.attn_dp_group_id == attn_dp_group_id_ && req.GetType() != ForwardRequestType::kFlash) {
      decode_req_indices.push_back(req_idx);
      decode_max_blocks = std::max(decode_max_blocks, req.atb_kv_cache_base_blk_ids.size());
    }
  }
  if (decode_req_indices.empty() || decode_max_blocks == 0) {
    return false;
  }

  max_num_blocks_per_query = decode_max_blocks;
  layers_block_table_host.assign(layer_num_on_node_ * decode_req_indices.size() * max_num_blocks_per_query,
                                 block_table_unused_id_);
  for (size_t decode_idx = 0; decode_idx < decode_req_indices.size(); ++decode_idx) {
    const auto& block_ids = forward_reqs[decode_req_indices[decode_idx]].atb_kv_cache_base_blk_ids;
    for (size_t layer_idx = 0; layer_idx < layer_num_on_node_; ++layer_idx) {
      int32_t* row = layers_block_table_host.data() +
                     (layer_idx * decode_req_indices.size() + decode_idx) * max_num_blocks_per_query;
      for (size_t block_idx = 0; block_idx < block_ids.size(); ++block_idx) {
        row[block_idx] = block_ids[block_idx] + static_cast<int32_t>(layer_idx);
      }
    }
  }

  MemcpyAsync(layers_block_table.GetPtr<void>(), layers_block_table_host.data(),
              layers_block_table_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetH2DStream());

  const int32_t* seq_len = context_len_host.GetPtr<int32_t>();
  std::vector<int32_t> compact_seq_len;
  compact_seq_len.reserve(decode_req_indices.size());
  for (size_t req_idx : decode_req_indices) {
    compact_seq_len.push_back(seq_len[req_idx]);
  }
  std::copy(compact_seq_len.begin(), compact_seq_len.end(), context_len_host.GetPtr<int32_t>());
  decode_seq_len_cache_ = compact_seq_len;
  return true;
}

#  ifdef ENABLE_KUNLUN
void ModelInput::PrepareCachedFlashBlockTable(const std::vector<ForwardRequest>& forward_reqs) {
  flash_max_blocks_per_seq_ = 0;
  size_t flash_batch_size = 0;
  bool has_cached_prefix = false;
  for (const auto& req : forward_reqs) {
    if (req.attn_dp_group_id != attn_dp_group_id_ || req.GetType() != ForwardRequestType::kFlash) {
      continue;
    }
    ++flash_batch_size;
    has_cached_prefix |= req.GetSkipTokenNum() > 0;
    flash_max_blocks_per_seq_ = std::max(flash_max_blocks_per_seq_, req.atb_kv_cache_base_blk_ids.size());
  }
  if (!has_cached_prefix) {
    flash_max_blocks_per_seq_ = 0;
    return;
  }
  KLLM_CHECK_WITH_INFO(flash_max_blocks_per_seq_ > 0, "Cached Flash requires a nonempty block table");
  const size_t table_size = layer_num_on_node_ * flash_batch_size * flash_max_blocks_per_seq_;
  KLLM_CHECK_WITH_INFO(table_size * sizeof(int32_t) <= layers_flash_block_table.GetTotalBytes(),
                       "Cached Flash block table exceeds allocated capacity");
  layers_flash_block_table_host.assign(table_size, block_table_unused_id_);
  size_t flash_idx = 0;
  for (const auto& req : forward_reqs) {
    if (req.attn_dp_group_id != attn_dp_group_id_ || req.GetType() != ForwardRequestType::kFlash) {
      continue;
    }
    const auto& block_ids = req.atb_kv_cache_base_blk_ids;
    KLLM_CHECK_WITH_INFO(
        block_ids.size() * runtime_config_.attn_backend_config.block_token_num >= req.GetSkipTokenNum(),
        "Cached Flash prefix exceeds available KV blocks");
    for (size_t layer_idx = 0; layer_idx < layer_num_on_node_; ++layer_idx) {
      int32_t* row =
          layers_flash_block_table_host.data() + (layer_idx * flash_batch_size + flash_idx) * flash_max_blocks_per_seq_;
      for (size_t block_idx = 0; block_idx < block_ids.size(); ++block_idx) {
        row[block_idx] = block_ids[block_idx] + static_cast<int32_t>(layer_idx);
      }
      // Empty columns are layer L's dummy page: same base id + layer_idx rule as the real columns.
      std::fill(row + block_ids.size(), row + flash_max_blocks_per_seq_, static_cast<int32_t>(layer_idx));
    }
    ++flash_idx;
  }
  MemcpyAsync(layers_flash_block_table.GetPtr<void>(), layers_flash_block_table_host.data(),
              table_size * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, context_->device->GetH2DStream());
}
#  endif

// ATB per-token slot convention shared by PrepareATBKVCache and PrepareATBDraftKVCache (the draft
// path is the num_layers=1 / layer_stride=0 specialization):
// slot = (pages[block_of_token] + layer_idx) * block_token_num + inner, at req-major column
// 'offset + (token_idx - token_begin)'. 'pages' is used directly — the K/V factor is already baked
// in upstream (BuildFlatKVCacheBlkIds for target, UpdateDraftFields for draft). Returns #tokens.
size_t ModelInput::BuildPerTokenSlotRows(const ForwardRequest& req, const std::vector<int32_t>& pages,
                                         size_t block_token_num, size_t num_layers, size_t layer_stride,
                                         size_t token_begin, size_t offset, int32_t* out) {
  const size_t total_tokens = req.forwarding_tokens->size();
  for (size_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
    for (size_t token_idx = token_begin; token_idx < total_tokens; ++token_idx) {
      const int32_t inner_block_offset = static_cast<int32_t>(token_idx % block_token_num);
      const int32_t base_blk = pages[token_idx / block_token_num];
      out[layer_idx * layer_stride + offset + (token_idx - token_begin)] =
          (base_blk + static_cast<int32_t>(layer_idx)) * static_cast<int32_t>(block_token_num) + inner_block_offset;
    }
  }
  return total_tokens - token_begin;
}

// NOTE(zhongzhicao): attention dp not supported
void ModelInput::PrepareATBKVCache(const std::vector<ForwardRequest>& forward_reqs, bool is_multi_token_forward) {
  // V4.1 uses its own cache metadata.
  if (base_cfg_->dsv41_attn != nullptr) {
    return;
  }
#  ifdef ENABLE_KUNLUN
  PrepareCachedFlashBlockTable(forward_reqs);
#  endif
  std::shared_ptr<BlockAllocatorManager> block_allocator_manager = forward_reqs.front().block_allocator_manager;

  const auto block_allocator_group = block_allocator_manager->GetBlockAllocatorGroup(kv_block_group_id_);
  std::shared_ptr<BlockAllocatorInterface> device_allocator = block_allocator_group->GetDeviceBlockAllocator(rank_);
  size_t device_block_num = block_allocator_group->GetBlockAllocatorGroupConfig().device_block_num;

  // NOTE(karlluo): block manager will change the block number in
  // ResetPreAllocatedBlocks, block_manager's allocator's blocks_num is difference from the allocator's member config,
  // so we need get it from allocator instance.
  const size_t kv_multiplier = base_cfg_->mla != nullptr ? 1 : 2;
  size_t total_block_num = device_block_num * kv_multiplier * layer_num_on_node_;
  if (total_block_num != k_cache_blocks_base.shape[0]) {
    void* cur_rank_block_base_ptr = device_allocator->GetBlocksBasePtr();
    void* k_cache_base_ptr = cur_rank_block_base_ptr;
    // Use uintptr_t arithmetic to avoid void* pointer arithmetic issues on some compilers
    uintptr_t base_addr = reinterpret_cast<uintptr_t>(cur_rank_block_base_ptr);
    void* v_cache_base_ptr = reinterpret_cast<void*>(base_addr + block_size_ / 2);
    KLLM_LOG_INFO << "PrepareATBKVCache: base=" << cur_rank_block_base_ptr << " v_base=" << v_cache_base_ptr
                  << " block_size_=" << block_size_;
    k_cache_blocks_base = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                                 {total_block_num, runtime_config_.attn_backend_config.block_token_num,
                                  base_cfg_->head_num, base_cfg_->size_per_head},
                                 k_cache_base_ptr);
    v_cache_blocks_base = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                                 {total_block_num, runtime_config_.attn_backend_config.block_token_num,
                                  base_cfg_->head_num, base_cfg_->size_per_head},
                                 v_cache_base_ptr);
  }

  uint32_t batch_size = forward_reqs.size();
  size_t max_num_blocks_per_query = 0;
  last_token_index_tensor.shape = {batch_size};
  last_token_index_tensor.dtype = TYPE_UINT64;
  std::vector<int64_t> last_token_index_host(batch_size, 0);
  // for multi-token forwarding: slot_mapping shape is [num_layers, all_reqs_tokens]
  // for single-token forwarding: slot_mapping shape is [num_layers, batch_size]
  size_t all_seq_len = 0;
  // EAGLE3 / MTP target verification runs on the kPage (decode) path but carries q_seq_len =
  // draft_num + 1 query tokens per request (GetInputIdsLength() > 1). On that path the KV write
  // must map one slot PER new token at its logical position (like the multi-token/prefill branch),
  // not a single slot for the last token. decode_multi_token_write flags that case so the slot
  // construction below emits per-token slots and the single-token device +1 fast path is skipped.
  bool decode_multi_token_write = false;
  size_t slot_mapping_dim_1 = 0ul;
  for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
    const auto& req = forward_reqs[f_req_idx];
    context_len_host.GetPtr<int32_t>()[f_req_idx] = req.forwarding_tokens->size();
    if (is_multi_token_forward) {
      // slot_mapping only covers new tokens (skip prefix/kv_cached),
      // because the layer's cache-write kernel only processes new tokens.
      const size_t total_tokens = req.forwarding_tokens->size();
      const size_t skip_tokens = req.GetSkipTokenNum();
      slot_mapping_dim_1 += total_tokens - skip_tokens;
      last_token_index_host[f_req_idx] = all_seq_len + req.forwarding_tokens->size() - 1;
      max_num_blocks_per_query = std::max(max_num_blocks_per_query, req.atb_kv_cache_base_blk_ids.size());
    } else {
      max_num_blocks_per_query = std::max(max_num_blocks_per_query, req.atb_kv_cache_base_blk_ids.size());
      last_token_index_host[f_req_idx] = f_req_idx;
      // Plain decode contributes 1 new token; a verify request contributes draft_num + 1. Summing
      // GetInputIdsLength() keeps dim_1 == batch_size for plain decode (unchanged) and grows it to
      // batch_size * q_seq_len for the verify.
      const size_t new_tokens = req.GetInputIdsLength();
      slot_mapping_dim_1 += new_tokens;
      if (new_tokens > 1) {
        decode_multi_token_write = true;
      }
    }
    all_seq_len += req.forwarding_tokens->size();
  }
  // 钉死表宽，方便 replay 时 seq_len 变长；空列保持 0（dummy ATB page 0）。
  if (xpu_graph_mode_ && !is_multi_token_forward && graph_fixed_max_blocks_per_query_ > 0) {
    max_num_blocks_per_query = graph_fixed_max_blocks_per_query_;
  }
  // NOTE(karlluo): for ATB, all device blocks locate on a flatten plane memory space.
  // The Ksana kv cache consists of blocks, each of which is an independent storage space. The blocks are not
  // guaranteed to be contiguous in memory. Each block has a shape of [2, layer_num, block_token_num, head_num,
  // head_dim], where 2 represents key and value. The Ascend ATB kv cache consists of kcache and vcache, which are
  // independent contiguous storage spaces. The shapes of kcache and vcache are [num_blocks * layer_num,
  // block_token_num, head_num, head_dim]. Each block has a size of [block_token_num, head_num, head_dim]. To
  // interface with the NPU, Ascend ATB (hereinafter referred to as ATB) needs to be used. In order for the NPU's
  // self/paged attention to utilize Ksana's kv cache and share the underlying memory/GPU memory management
  // capabilities, the Ksana kv cache needs to be converted to the Ascend ATB kv cache format.
  // 1. Change the block allocation method so that the blocks are contiguous in physical memory, while the upper-level
  // pointers point to different storage spaces. Originally, each block in the Ksana kv cache called malloc once. This
  // should be changed to pre-allocate a contiguous storage space of size [num_blocks, 2, layer_num, block_token_num,
  // head_num, head_dim]. The pointers of each block should then point to cache_base_ptr + (block index * 2 *
  // layer_num * block_token_num * head_num * head_dim * sizeof(DTYPE)).
  // 2. During each inference process, each prompt will carry an array of block IDs, which can be used to obtain the
  // pointers to the storage space. For ATB, conversion is required to use these pointers. The conversion process is
  // as follows:
  //    - Given a block ID array [b0, b1, b2, b3, b4] and the base address pointer of the Ksana kv cache after the
  //    modification in step 1, cache_base_ptr.
  //    - For ATB: The Ksana kv cache has a total of num_blocks * 2 * layer_num blocks.
  //    - Therefore, the block ID array for ATB is [b0 * layer_num * 2, b1 * layer_num * 2, b2 * layer_num * 2, b3 *
  //    layer_num * 2, b4 * layer_num * 2].
  //    - Ksana's kv cache swaps memory/GPU memory at the block level, so to reuse Ksana's kv cache's underlying
  //    memory/GPU memory management capabilities, ATB's kcache and vcache share the same Ksana kv cache.
  //    - Since each block in Ksana is divided into K and V parts, each part having a size of [layer_num,
  //    block_token_num, head_num, head_dim].
  //    - To allow ATB's kcache and vcache to share the same block ID array, the kcache pointer is cache_base_ptr, and
  //    the vcache pointer is cache_base_ptr + (layer_num * block_token_num * head_num * head_dim * sizeof(DTYPE)).
  //    - Therefore, the block ID array for kcache/vcache is [b0 * layer_num * 2 + layer_idx, b1 * layer_num * 2 +
  //    layer_idx, b2 * layer_num * 2 + layer_idx, b3 * layer_num * 2 + layer_idx, b4 * layer_num * 2 + layer_idx].
  // More detail refer to docs/Technology/kvcache-relationship-between-ascend-atb-and-ksana.md

  kv_cache_ptrs.clear();
  for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
    if (forward_reqs[f_req_idx].attn_dp_group_id == attn_dp_group_id_) {
      kv_cache_ptrs.insert(kv_cache_ptrs.end(), forward_reqs[f_req_idx].kv_cache_ptrs.begin(),
                           forward_reqs[f_req_idx].kv_cache_ptrs.end());
    }
  }
  if (!kv_cache_ptrs.empty()) {
    memcpy(kv_cache_ptrs_tensor.GetPtr<void>(), kv_cache_ptrs.data(), kv_cache_ptrs.size() * sizeof(void*));
  }

  bool can_device_inc = false;
  bool did_table_h2d = false;
  if (is_multi_token_forward) {
    decode_seq_len_cache_.clear();
    block_table_cache_sig_.clear();
    layers_slot_mapping_host.assign(layer_num_on_node_ * slot_mapping_dim_1, 0);
    size_t layers_slot_mapping_offset = 0;
    for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
      const auto& req = forward_reqs[f_req_idx];
      if (req.attn_dp_group_id == attn_dp_group_id_) {
        // slot_mapping only covers new tokens (skip prefix/kv_cached),
        // matching the layer's cache-write which only processes new tokens.
        const size_t total_tokens = req.forwarding_tokens->size();
        const size_t skip_tokens = req.GetSkipTokenNum();

        KLLM_LOG_DEBUG << "PrepareATBKVCache req=" << f_req_idx << " forwarding_tokens=" << total_tokens
                       << " skip_tokens=" << skip_tokens << " new_tokens=" << (total_tokens - skip_tokens)
                       << " slot_mapping_dim_1=" << slot_mapping_dim_1;

        layers_slot_mapping_offset += BuildPerTokenSlotRows(
            req, req.atb_kv_cache_base_blk_ids, runtime_config_.attn_backend_config.block_token_num, layer_num_on_node_,
            slot_mapping_dim_1, skip_tokens, layers_slot_mapping_offset, layers_slot_mapping_host.data());
      }
    }
    // Mixed prefill+decode needs a compact table for paged-attention requests.
    if (compact_mixed_decode_block_table_) {
      did_table_h2d = PrepareMixedDecodeBlockTable(forward_reqs, max_num_blocks_per_query);
    }
  } else {
    // Signature of everything that determines layers_block_table_host content (and its batch_size-dependent
    // stride). Unchanged blk_ids: skip host rebuild and H2D (graph captures the pointer).
    bool block_table_unchanged = false;
    std::vector<int32_t> sig;
    sig.reserve(static_cast<size_t>(batch_size) + 3);
    sig.push_back(static_cast<int32_t>(batch_size));
    const uint64_t table_width = static_cast<uint64_t>(max_num_blocks_per_query);
    sig.push_back(static_cast<int32_t>(table_width));
    sig.push_back(static_cast<int32_t>(table_width >> 32));
    for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
      if (forward_reqs[f_req_idx].attn_dp_group_id == attn_dp_group_id_) {
        const auto& req = forward_reqs[f_req_idx];
        const auto& blk_ids = req.atb_kv_cache_base_blk_ids;
        sig.push_back(static_cast<int32_t>(f_req_idx));
        const uint64_t req_id = static_cast<uint64_t>(req.req_id);
        sig.push_back(static_cast<int32_t>(req_id));
        sig.push_back(static_cast<int32_t>(req_id >> 32));
        // Dummy pad ids carry no content: on Kunlun `block_table_unused_id_ == 0` and physical page 0
        // is reserved, so only non-zero ids are shareable.
        if (block_table_unused_id_ == 0) {
          size_t shareable_n = 0;
          for (int32_t id : blk_ids) {
            if (id != 0) ++shareable_n;
          }
          sig.push_back(static_cast<int32_t>(shareable_n));
          for (int32_t id : blk_ids) {
            if (id != 0) sig.push_back(id);
          }
        } else {
          sig.push_back(static_cast<int32_t>(blk_ids.size()));
          sig.insert(sig.end(), blk_ids.begin(), blk_ids.end());
        }
      }
    }
    block_table_unchanged = !block_table_cache_sig_.empty() && block_table_cache_sig_ == sig;
    block_table_cache_sig_.swap(sig);

    if (!block_table_unchanged) {
      // 空列：昇腾 -1，昆仑 0（dummy ATB page 0）。真列仍加 layer_idx。
      layers_block_table_host.assign(layer_num_on_node_ * batch_size * max_num_blocks_per_query,
                                     block_table_unused_id_);
      for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
        if (forward_reqs[f_req_idx].attn_dp_group_id != attn_dp_group_id_) {
          continue;
        }
        const auto& blk_ids = forward_reqs[f_req_idx].atb_kv_cache_base_blk_ids;
        const size_t cur_query_blocks_num = blk_ids.size();
        for (size_t layer_idx = 0; layer_idx < layer_num_on_node_; ++layer_idx) {
          int32_t* row =
              layers_block_table_host.data() + (layer_idx * batch_size + f_req_idx) * max_num_blocks_per_query;
          for (size_t i = 0; i < cur_query_blocks_num; ++i) {
            // K/V factor already baked into the block id by BuildFlatKVCacheBlkIds; use it directly.
            row[i] = blk_ids[i] + static_cast<int32_t>(layer_idx);
          }
        }
      }
      if (!layers_block_table_host.empty()) {
        MemcpyAsync(layers_block_table.GetPtr<void>(), layers_block_table_host.data(),
                    layers_block_table_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                    context_->device->GetH2DStream());
        did_table_h2d = true;
      }
    }
    // In-page decode: device +1 of seq_len/slot. New page / first step / new request: H2D.
    // 只有昆仑走 XpuAddOne；昇腾保持整包 H2D。
    // The device +1 shortcut advances a single slot per request; it is invalid for a verify batch
    // (q_seq_len > 1), which must rebuild the full per-token slot mapping every step.
    if (enable_inpage_addone_ && !decode_multi_token_write) {
      const int32_t page_size = runtime_config_.attn_backend_config.block_token_num;
      const int32_t* seq = context_len_host.GetPtr<int32_t>();
      can_device_inc = block_table_unchanged && decode_seq_len_cache_.size() == batch_size;
      if (can_device_inc) {
        for (size_t i = 0; i < batch_size; ++i) {
          if (seq[i] != decode_seq_len_cache_[i] + 1 || page_size <= 0 || ((seq[i] - 1) % page_size) == 0) {
            can_device_inc = false;
            break;
          }
        }
      }
    }
    if (!can_device_inc) {
      layers_slot_mapping_host.assign(layer_num_on_node_ * slot_mapping_dim_1, 0);
      if (decode_multi_token_write) {
        // EAGLE3 / MTP verify on the kPage path: each request forwards q_seq_len (= draft_num + 1)
        // query tokens, so map one slot per NEW token at its logical position, req-major — matching
        // both the multi-token branch and the [total_tokens, ...] order the paged_mla layer hands to
        // XpuMlaReshapeCachedKV. Emitting a single slot here (the old decode assumption) wrote only
        // the last verify token's KV and, because the layer reads total_tokens slots per layer,
        // over-ran the slot array into adjacent layers — corrupting the target KV cache.
        const int32_t block_token_num = runtime_config_.attn_backend_config.block_token_num;
        size_t layers_slot_mapping_offset = 0;
        for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
          const auto& req = forward_reqs[f_req_idx];
          if (req.attn_dp_group_id != attn_dp_group_id_) {
            continue;
          }
          layers_slot_mapping_offset += BuildPerTokenSlotRows(
              req, req.atb_kv_cache_base_blk_ids, block_token_num, layer_num_on_node_, slot_mapping_dim_1,
              req.GetSkipTokenNum(), layers_slot_mapping_offset, layers_slot_mapping_host.data());
        }
      } else {
        for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
          if (forward_reqs[f_req_idx].attn_dp_group_id == attn_dp_group_id_) {
            for (size_t layer_idx = 0; layer_idx < layer_num_on_node_; ++layer_idx) {
              const int32_t seq_len = context_len_host.GetPtr<int32_t>()[f_req_idx];
              int32_t block_id =
                  forward_reqs[f_req_idx]
                      .atb_kv_cache_base_blk_ids[(seq_len - 1) / runtime_config_.attn_backend_config.block_token_num];
              int32_t adjusted_blk = block_id;  // K/V factor already baked in by BuildFlatKVCacheBlkIds.
              layers_slot_mapping_host[layer_idx * slot_mapping_dim_1 + f_req_idx] =
                  (adjusted_blk + layer_idx) * runtime_config_.attn_backend_config.block_token_num +
                  ((seq_len - 1) % runtime_config_.attn_backend_config.block_token_num);
            }
          }
        }
      }
    }
    decode_seq_len_cache_.assign(context_len_host.GetPtr<int32_t>(), context_len_host.GetPtr<int32_t>() + batch_size);
  }
  atb_attention_attr.GetPtr<uint64_t>()[0] = slot_mapping_dim_1;
  atb_attention_attr.GetPtr<uint64_t>()[1] = max_num_blocks_per_query;
  // Prepare valid_batch [0,1,...,batch_size-1] host + device once per batch.
  // xfa::speculative_multi_latent_attention's VectorParam::to_xpu() would otherwise auto-alloc+copy
  // on every layer forward; pre-uploading the device mirror eliminates that per-forward H2D.
  int32_t* valid_batch_host_ptr = valid_batch_host.GetPtr<int32_t>();
  for (size_t i = 0; i < batch_size; ++i) {
    valid_batch_host_ptr[i] = static_cast<int32_t>(i);
  }
  valid_batch_host.shape = {batch_size};
  valid_batch_device.shape = {batch_size};
  MemcpyAsync(valid_batch_device.GetPtr<void>(), valid_batch_host.GetPtr<void>(), batch_size * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetH2DStream());

  last_token_index_tensor.shape = {batch_size};
  context_len_device.shape = {batch_size};

  // DMA packs stay on H2D; only the in-page AddOne kernels run on compute during graph decode.
  const bool pack_addone_on_compute = xpu_graph_mode_ && !is_multi_token_forward && can_device_inc;
  Stream& pack_stream =
      pack_addone_on_compute ? context_->device->GetPrimaryComputeStream() : context_->device->GetH2DStream();
  if (can_device_inc) {
#  ifdef ENABLE_KUNLUN
    XpuAddOneI32(pack_stream.Get(), context_len_device.GetPtr<int32_t>(), static_cast<int64_t>(batch_size));
    XpuAddOneI32(pack_stream.Get(), layers_slot_mapping.GetPtr<int32_t>(),
                 static_cast<int64_t>(layer_num_on_node_) * static_cast<int64_t>(batch_size));
#  endif
  } else {
    const auto& layout = atb_kv_pack_layout_;
    uint8_t* host_pack = atb_kv_pack_host_.GetPtr<uint8_t>();
    const size_t last_token_bytes = batch_size * sizeof(int64_t);
    const size_t seq_bytes = batch_size * sizeof(int32_t);
    const size_t slot_bytes = layer_num_on_node_ * slot_mapping_dim_1 * sizeof(layers_slot_mapping_host[0]);
    KLLM_CHECK_WITH_INFO(last_token_bytes <= layout.last_token_bytes, "ATB pack last_token overflow");
    KLLM_CHECK_WITH_INFO(seq_bytes <= layout.seq_len_bytes, "ATB pack seq_len overflow");
    KLLM_CHECK_WITH_INFO(slot_bytes <= layout.slot_capacity_bytes, "ATB pack slot_mapping overflow");
    if (last_token_bytes > 0) {
      memcpy(host_pack + layout.off_last_token, last_token_index_host.data(), last_token_bytes);
    }
    if (seq_bytes > 0) {
      memcpy(host_pack + layout.off_seq_len, context_len_host.GetPtr<void>(), seq_bytes);
    }
    if (slot_bytes > 0 && !layers_slot_mapping_host.empty()) {
      memcpy(host_pack + layout.off_slot_mapping, layers_slot_mapping_host.data(), slot_bytes);
    }
    const size_t transfer_bytes = layout.header_bytes + slot_bytes;
    MemcpyAsync(atb_kv_pack_device_.GetPtr<void>(), host_pack, transfer_bytes, MEMCPY_HOST_TO_DEVICE, pack_stream);
  }
  // valid_batch is uploaded on H2D every step, including the in-page AddOne path.
  EventRecord(h2d_atb_event, context_->device->GetH2DStream());
  // 昇腾仍用 ParseFromRequests 里的 D2H StreamSynchronize；只有昆仑靠这个 event。
  h2d_atb_wait_h2d_stream_ = enable_h2d_atb_event_;
#  ifdef ENABLE_KUNLUN
  // Opt-in T2b probe: device context_len vs host seq. Default off.
  // Set KLLM_KUNLUN_D2H_CTXLEN=1. Syncs pack_stream then D2H; graph-off pack is H2D.
  {
    const char* d2h_env = std::getenv("KLLM_KUNLUN_D2H_CTXLEN");
    const bool d2h_on = d2h_env != nullptr && d2h_env[0] == '1';
    if (d2h_on && !is_multi_token_forward && batch_size > 0) {
      StreamSynchronize(pack_stream);
      std::vector<int32_t> dev_seq(batch_size, 0);
      Memcpy(dev_seq.data(), context_len_device.GetPtr<void>(), batch_size * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
      const int32_t* host_seq = context_len_host.GetPtr<int32_t>();
      static std::atomic<uint32_t> mismatch_logs{0};
      static std::atomic<uint32_t> step_count{0};
      const uint32_t step = step_count.fetch_add(1);
      int n_high = 0, n_ne = 0;
      for (uint32_t i = 0; i < batch_size; ++i) {
        if (dev_seq[i] != host_seq[i]) {
          ++n_ne;
          if (dev_seq[i] > host_seq[i]) {
            ++n_high;
          }
          if (mismatch_logs.fetch_add(1) < 64) {
            KLLM_LOG_WARNING << "[CTXLEN] mismatch step=" << step << " req=" << i << " device=" << dev_seq[i]
                             << " host=" << host_seq[i] << " inc=" << can_device_inc << " graph=" << xpu_graph_mode_;
          }
        }
      }
      if (step < 2 || (step % 256) == 0) {
        KLLM_LOG_INFO << "[CTXLEN] probe step=" << step << " bs=" << batch_size << " ne=" << n_ne
                      << " device_gt_host=" << n_high << " inc=" << can_device_inc;
      }
      if (did_table_h2d && !layers_block_table_host.empty() && max_num_blocks_per_query > 0) {
        std::vector<int32_t> dev_table(layers_block_table_host.size(), 0);
        Memcpy(dev_table.data(), layers_block_table.GetPtr<void>(), layers_block_table_host.size() * sizeof(int32_t),
               MEMCPY_DEVICE_TO_HOST);
        int table_ne = 0, dummy_dirty = 0;
        for (size_t layer_idx = 0; layer_idx < layer_num_on_node_; ++layer_idx) {
          for (size_t req_idx = 0; req_idx < batch_size; ++req_idx) {
            const size_t row = (layer_idx * batch_size + req_idx) * max_num_blocks_per_query;
            size_t real_n = 0;
            if (req_idx < forward_reqs.size() && forward_reqs[req_idx].attn_dp_group_id == attn_dp_group_id_) {
              real_n = forward_reqs[req_idx].atb_kv_cache_base_blk_ids.size();
            }
            for (size_t b = 0; b < max_num_blocks_per_query; ++b) {
              const size_t idx = row + b;
              if (idx >= dev_table.size()) {
                break;
              }
              if (dev_table[idx] != layers_block_table_host[idx]) {
                ++table_ne;
              }
              if (b >= real_n && dev_table[idx] != 0) {
                ++dummy_dirty;
              }
            }
          }
        }
        if (table_ne > 0 || dummy_dirty > 0) {
          KLLM_LOG_WARNING << "[CTXLEN] table step=" << step << " host_ne=" << table_ne
                           << " dummy_dirty=" << dummy_dirty;
        }
      }
    }
  }
#  endif
}

// EAGLE3 draft MHA pool ATB inputs; the header comment on PrepareATBDraftKVCache covers the gating
// and the page-id convention. Deliberately simpler than PrepareATBKVCache: no signature cache, no
// in-page +1, no graph-pinned table width and no ATB pack — the single-layer draft table is tiny
// and the draft forwards are not graph-captured in this iteration.
void ModelInput::PrepareATBDraftKVCache(const std::vector<ForwardRequest>& forward_reqs, bool is_multi_token_forward) {
  const auto& draft_req = forward_reqs.front();
  if (draft_req.draft_block_base_addr == nullptr) {
    // Draft pool geometry absent (inactive discovery) — nothing to prepare.
    return;
  }
  // EAGLE3 draft_step=0 flash-extend contract: any request with q_seq_len>1 (accepted draft tokens
  // last step) must run the multi-token branch below, which emits one draft slot per NEW token. That
  // branch is selected by is_multi_token_forward (= multi_token_request_num>0), which in turn requires
  // GetType()==kFlash. ModelBuilder::BuildModelInput forces force_flash on the whole batch BEFORE
  // BuildAttentionMetas counts multi_token_request_num, so this invariant should always hold; assert
  // it to catch an ordering regression (would otherwise silently write only the last token's slot).
  for (const auto& req : forward_reqs) {
    KLLM_CHECK_WITH_INFO(
        is_multi_token_forward || req.GetInputIdsLength() <= 1,
        "EAGLE3 draft q_seq_len>1 requires the per-token draft slot mapping (is_multi_token_forward); "
        "force_flash_attention must be applied before BuildAttentionMetas so multi_token_request_num>0.");
  }
  const size_t block_token_num = static_cast<size_t>(runtime_config_.attn_backend_config.block_token_num);

  // k/v base over the draft pool. The draft is a 1-layer MHA pool, so kv_multiplier=2 and
  // layer_num=1: total virtual blocks = draft_pool_block_num × 2 (one K page + one V page per
  // physical block), and v starts at +draft_block_size_/2 — exactly the target formula.
  const size_t draft_total_block_num = static_cast<size_t>(draft_req.draft_pool_block_num) * 2;
  if (draft_total_block_num != draft_k_cache_blocks_base.shape[0]) {
    void* draft_pool_base = draft_req.draft_block_base_addr;
    void* draft_v_base = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(draft_pool_base) + draft_block_size_ / 2);
    KLLM_LOG_INFO << "PrepareATBDraftKVCache: base=" << draft_pool_base << " draft_block_size_=" << draft_block_size_
                  << " blocks=" << draft_req.draft_pool_block_num << " kv_heads=" << draft_kv_head_num_
                  << " head_dim=" << draft_size_per_head_;
    draft_k_cache_blocks_base =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
               {draft_total_block_num, block_token_num, draft_kv_head_num_, draft_size_per_head_}, draft_pool_base);
    draft_v_cache_blocks_base =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
               {draft_total_block_num, block_token_num, draft_kv_head_num_, draft_size_per_head_}, draft_v_base);
  }

  // seq_len / dims / widths — same request token stream as the target path; only slot and table
  // VALUES differ (draft page ids instead of target atb ids).
  const uint32_t batch_size = forward_reqs.size();
  size_t slot_mapping_dim_1 = is_multi_token_forward ? 0u : batch_size;
  size_t max_num_blocks_per_query = 0;
  for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
    const auto& req = forward_reqs[f_req_idx];
    context_len_host.GetPtr<int32_t>()[f_req_idx] = req.forwarding_tokens->size();
    if (is_multi_token_forward) {
      // slot_mapping only covers new tokens (skip prefix/kv_cached), like the target path.
      slot_mapping_dim_1 += req.forwarding_tokens->size() - req.GetSkipTokenNum();
    }
    max_num_blocks_per_query = std::max(max_num_blocks_per_query, req.eagle3_draft_kv_page_ids.size());
  }
  if (max_num_blocks_per_query == 0) {
    max_num_blocks_per_query = 1;  // keep the table width non-zero for the H2D below
  }

  // Slot mapping — single row for the one-layer draft pool. slot = page × block_token_num + inner,
  // with page taken from eagle3_draft_kv_page_ids (already (blk - base) × 2, the ATB layer_num=1
  // convention). Multi-token covers new tokens only; decode addresses the last token of each req.
  draft_layers_slot_mapping_host.assign(slot_mapping_dim_1, 0);
  if (is_multi_token_forward) {
    size_t offset = 0;
    for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
      const auto& req = forward_reqs[f_req_idx];
      if (req.attn_dp_group_id != attn_dp_group_id_) {
        continue;
      }
      offset += BuildPerTokenSlotRows(req, req.eagle3_draft_kv_page_ids, block_token_num,
                                      /*num_layers=*/1, /*layer_stride=*/0, req.GetSkipTokenNum(), offset,
                                      draft_layers_slot_mapping_host.data());
    }
  } else {
    // Decode: only the last token of each request; column = f_req_idx (batch-major, not compacted
    // across the dp group), matching the target decode path's per-request column.
    for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
      const auto& req = forward_reqs[f_req_idx];
      if (req.attn_dp_group_id != attn_dp_group_id_) {
        continue;
      }
      BuildPerTokenSlotRows(req, req.eagle3_draft_kv_page_ids, block_token_num,
                            /*num_layers=*/1, /*layer_stride=*/0, req.forwarding_tokens->size() - 1, f_req_idx,
                            draft_layers_slot_mapping_host.data());
    }
  }

  // Block table — single row with the draft page ids, straight copy of the same values the
  // CUDA-side eagle3_draft_block_table carries (attention_meta_builder). No layer offset.
  draft_layers_block_table_host.assign(batch_size * max_num_blocks_per_query, block_table_unused_id_);
  for (size_t f_req_idx = 0; f_req_idx < batch_size; ++f_req_idx) {
    const auto& req = forward_reqs[f_req_idx];
    if (req.attn_dp_group_id != attn_dp_group_id_) {
      continue;
    }
    const auto& page_ids = req.eagle3_draft_kv_page_ids;
    std::copy(page_ids.begin(), page_ids.end(),
              draft_layers_block_table_host.begin() + f_req_idx * max_num_blocks_per_query);
  }

  // H2D both tensors on the H2D stream, then publish the same event the target path records so the
  // layer-side waits (StreamWaitEvent on h2d_atb_event) keep ordering for the draft forward too.
  MemcpyAsync(draft_layers_slot_mapping.GetPtr<void>(), draft_layers_slot_mapping_host.data(),
              draft_layers_slot_mapping_host.size() * sizeof(AtbSlotId), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetH2DStream());
  MemcpyAsync(draft_layers_block_table.GetPtr<void>(), draft_layers_block_table_host.data(),
              draft_layers_block_table_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetH2DStream());
  MemcpyAsync(context_len_device.GetPtr<void>(), context_len_host.GetPtr<void>(), batch_size * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetH2DStream());
  context_len_device.shape = {batch_size};

  atb_attention_attr.GetPtr<uint64_t>()[0] = slot_mapping_dim_1;
  atb_attention_attr.GetPtr<uint64_t>()[1] = max_num_blocks_per_query;

  EventRecord(h2d_atb_event, context_->device->GetH2DStream());
  h2d_atb_wait_h2d_stream_ = enable_h2d_atb_event_;
}
#endif

#ifdef ENABLE_CUDA
template <typename T>
void ModelInput::PrepareImgMask(size_t pos_num) {
  std::vector<T> mask(input_ids.shape[0], 0.0f);
  int64_t* cpu_input_refit_pos_pair = reinterpret_cast<int64_t*>(cpu_input_refit_tensor.pos_tensor.GetPtr<void>());
  size_t hidden_size = base_cfg_->hidden_units;
  for (size_t i = 0; i < pos_num; i++) {
    int64_t pos = cpu_input_refit_pos_pair[i * 2];
    int64_t len = cpu_input_refit_pos_pair[i * 2 + 1] / hidden_size;
    KLLM_LOG_DEBUG << "PrepareImgMask mask : " << static_cast<int>(input_ids.shape[0]) << " , start pos : " << pos
                   << " , pos len : " << len;

    if (pos + len > static_cast<int64_t>(input_ids.shape[0])) {
      KLLM_LOG_INFO << "pos + len exceeds input_ids length, set is_mask -> False";
      return;
    }
    for (int64_t j = pos; j < pos + len; j++) {
      mask[j] = 1.0f;
    }
  }
  is_mask = true;
  im_mask.shape = {input_ids.shape[0], 1};
  MemcpyAsync(im_mask.GetPtr<void>(), mask.data(), input_ids.shape[0] * sizeof(T), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetH2DStream());
}
#endif

void ModelInput::PreparePrefill() {
  auto& shared_attention_meta = *this->shared_attention_meta->GetStandard();
  auto& flash_meta = *this->flash_meta;

  shared_attention_meta.dp_dst_flexible_kv_cache_tensor.shape = {0};
  if (flash_meta.dp_reqs.empty()) {
    return;
  }

  PROFILE_EVENT_SCOPE(PreparePrefill, "PreparePrefill", rank_);
  flash_builder_->Build(flash_meta, shared_attention_meta, dp_total_prefix_len);
  use_cache = flash_meta.use_cache;
}

void ModelInput::PrepareDecode() {
  PROFILE_EVENT_SCOPE(PrepareDecode, "PrepareDecode", rank_);
  for (auto& page_meta : page_metas) {
    paged_builder_->Build(*page_meta, *shared_attention_meta);
  }
}

// DSpark ForwardHead expects step-major logits layout [block_size, batch_size, V].
// The standard logits_idx is batch-major [req0_s0, req0_s1, ..., req1_s0, ...];
// it must be transposed to step-major [req0_s0, req1_s0, req0_s1, req1_s1, ...]
// for the DSpark forward path to correctly slice per-step logits rows.
// Only applies when run_mode is explicitly kDSpark (not kMain or kNextN),
// the batch has multiple requests, and multi-step sampling is active.
inline bool ShouldTransposeDsparkLogitsIdx(RunMode run_mode, size_t batch_size,
                                           const std::vector<ForwardRequest>& forward_reqs) {
  return run_mode == RunMode::kDSpark && batch_size > 1 && !forward_reqs.empty() &&
         forward_reqs.front().sampling_token_num > 1;
}

void ModelInput::PrepareBatchShared(const std::vector<ForwardRequest>& forward_reqs) {
  shared_idx_from_full.clear();
  full_idx_from_shared.clear();

  // If requests have input refit, do not use batch shared, because token indices may change.
  // refit 批的正确性同时由 ReorderInferRequests 单点决策保证，清空全批 shared_req_ids
  if (!runtime_config_.enable_batch_shared || !cpu_input_refit_tensor.emb_tensors.empty()) {
    return;
  }

  auto GetSharedTokenLen = [](const std::vector<int64_t>* shared_req_ids) -> size_t {
    return shared_req_ids == nullptr ? 0 : shared_req_ids->size();
  };

  std::vector<int> input_shared_list = {0};          // Prefix sum of batch shared length
  std::unordered_map<int64_t, int> req_id_to_index;  // Record mapping from request ID to index
  req_id_to_index.reserve(multi_token_request_num);
  for (size_t idx = 0; idx < multi_token_request_num; ++idx) {
    const auto& req = forward_reqs[idx];
    req_id_to_index.emplace(req.req_id, idx);
    input_shared_list.push_back(input_shared_list.back() + GetSharedTokenLen(req.shared_req_ids));
  }
  if (input_shared_list.back() == 0) {
    return;
  }

  // 打分请求与共享区重叠时（slice 起点落在共享前缀内）只支持 [(0, R)] 形态：消费端与源都必须是从 0 起
  // 的单一连续区间（R 任意），采样阶段才能按 row = src.logits_offset + (index - src_shared) gather 到概率行。
  auto is_valid_scoring = [](const ForwardRequest& req) -> bool {
    if (req.request_target == nullptr) return false;
    auto it = req.request_target->find("logits");
    return it != req.request_target->end() && it->second.slice_pos.size() == 1 &&
           it->second.slice_pos.front().first == 0;
  };

  // 消费端（带 shared_req_ids 的请求）是否会在采样阶段真正 gather 共享概率行：仅 custom-logits 打分请求会
  // （见 sampler.cpp CopyProbsOutput，条件 logits_custom_length>0）。普通生成请求即便带 shared_req_ids，
  // 也只做隐藏态去重、采样阶段绝不跨请求 gather。仅当消费端会 gather 时才校验。
  auto consumer_gathers = [this](const ForwardRequest& req) -> bool {
    if (req.logits_custom_length == 0 || req.request_target == nullptr) return false;
    // Compact scoring expands by logical output position and does not gather another request's probability rows.
    if (token_id_compact_enabled_ && CanUseCompactPromptScore(*req.request_target, req.sampling_config,
                                                              token_id_compact_enabled_, req.input_refit_embedding)) {
      return false;
    }
    auto it = req.request_target->find("logits");
    return it != req.request_target->end() && !it->second.slice_pos.empty();
  };

  int full_index = 0;
  int shared_index = 0;
  // Iterate through all multi-token requests to build prefix sharing mapping
  for (size_t idx = 0; idx < multi_token_request_num; ++idx) {
    const auto& req = forward_reqs[idx];
    // 消费端是否会 gather：逐 req 不变量，外提出内层逐 token 循环。
    const bool req_gathers = consumer_gathers(req);
    const size_t shared_token_len = GetSharedTokenLen(req.shared_req_ids);
    // slice 起点落在共享前缀内即发生重叠。共享前缀是 [prefix_cache_len, prefix_cache_len +
    // shared_token_len)（shared_req_ids 的第 i 个元素对应绝对位置 prefix_cache_len + i），
    // 判据必须带上 prefix 偏移。重叠时消费端与其源都必须是 [(0, R)]（从 0 起的单一连续区间）；
    // 不重叠则无需跨请求 gather。
    const bool req_overlaps =
        req_gathers && req.request_target->at("logits").slice_pos.front().first <
                           static_cast<int64_t>(req.prefix_cache_len) + static_cast<int64_t>(shared_token_len);
    // 仅在断言失败时才求值（见 KLLM_CHECK_WITH_INFO 宏），此时 req_overlaps 必为真，"logits" target 存在。
    const auto format_slices = [](const ForwardRequest& r) -> std::string {
      std::string desc;
      for (const auto& slice : r.request_target->at("logits").slice_pos) {
        if (!desc.empty()) desc += ", ";
        desc += fmt::format("[{}, {}]", slice.first, slice.second);
      }
      return desc.empty() ? "empty" : desc;
    };
    KLLM_CHECK_WITH_INFO(
        !req_overlaps || is_valid_scoring(req),
        fmt::format("BatchShared scoring req {} overlaps its shared prefix [{}, {}), but its logits slice is {} "
                    "while only a single contiguous slice starting from position 0 is supported "
                    "(prefix_cache_len = {}, shared_token_len = {}, logits_custom_length = {}, "
                    "forwarding_tokens size = {})",
                    req.req_id, req.prefix_cache_len, req.prefix_cache_len + shared_token_len, format_slices(req),
                    req.prefix_cache_len, shared_token_len, req.logits_custom_length, req.forwarding_tokens->size()));
    // 已校验合法的源索引备忘：一段共享前缀通常指向同一个源，避免逐 token 重复校验。
    int validated_src_index = -1;
    // Process each shared token in current request (from other requests' prefixes)
    for (size_t shared_token_index = 0; shared_token_index < shared_token_len; ++shared_token_index) {
      const int shared_req_index = req_id_to_index.at((*req.shared_req_ids)[shared_token_index]);
      if (req_overlaps && shared_req_index != validated_src_index) {
        KLLM_CHECK_WITH_INFO(
            is_valid_scoring(forward_reqs[shared_req_index]),
            fmt::format("BatchShared source req {} (prefix pos {} of req {}) must run custom-logits with a single "
                        "contiguous logits slice from position 0",
                        forward_reqs[shared_req_index].req_id, shared_token_index, req.req_id));
        validated_src_index = shared_req_index;
      }
      // Calculate shared request's start position in input sequence (excluding prefix and shared parts)
      const int shared_start_index =
          static_cast<int>(input_offset_list_uint64[shared_req_index] - input_prefix_list_uint64[shared_req_index] -
                           input_shared_list[shared_req_index]);
      // Calculate actual index position in full sequence, considering prefix cache length differences
      const int shared_actual_index =
          shared_start_index + req.prefix_cache_len + static_cast<int>(shared_token_index) -
          forward_reqs[shared_req_index].prefix_cache_len -
          static_cast<int>(GetSharedTokenLen(forward_reqs[shared_req_index].shared_req_ids));
      KLLM_CHECK_WITH_INFO(shared_actual_index >= shared_start_index,
                           fmt::format("Expected shared_actual_index >= shared_start_index, but got {} < {}",
                                       shared_actual_index, shared_start_index));
      // Record mapping from full sequence to shared sequence:
      // full_index position maps to index position in shared sequence
      full_idx_from_shared.push_back(shared_actual_index);
      ++full_index;
    }
    // Process non-shared tokens in current request (skip shared parts and prefix cache)
    for (size_t i = req.prefix_cache_len + shared_token_len; i < req.forwarding_tokens->size(); i++) {
      shared_idx_from_full.push_back(full_index++);
      full_idx_from_shared.push_back(shared_index++);
    }
  }
  KLLM_CHECK(shared_idx_from_full.size() + input_shared_list.back() == full_idx_from_shared.size());

  // Process single-token requests by simply appending to the end of mapping relationships
  for (size_t idx = 0; idx < single_token_request_num; ++idx) {
    shared_idx_from_full.push_back(shared_idx_from_full.back() + 1);
    full_idx_from_shared.push_back(full_idx_from_shared.back() + 1);
  }
  KLLM_LOG_DEBUG << "PrepareBatchShared multi_token_request_num: " << multi_token_request_num
                 << ", batch_shared_len: " << input_shared_list.back()
                 << ", full_idx_from_shared_size: " << full_idx_from_shared.size()
                 << ", shared_idx_from_full_size: " << shared_idx_from_full.size();

  shared_idx_from_full_tensor.shape = {shared_idx_from_full.size()};
  full_idx_from_shared_tensor.shape = {full_idx_from_shared.size()};
  MemcpyAsync(shared_idx_from_full_tensor.GetPtr<void>(), shared_idx_from_full.data(),
              shared_idx_from_full.size() * sizeof(decltype(shared_idx_from_full)::value_type), MEMCPY_HOST_TO_DEVICE,
              GetParseH2DStream());
  MemcpyAsync(full_idx_from_shared_tensor.GetPtr<void>(), full_idx_from_shared.data(),
              full_idx_from_shared.size() * sizeof(decltype(full_idx_from_shared)::value_type), MEMCPY_HOST_TO_DEVICE,
              GetParseH2DStream());
}

void ModelInput::PrepareInputIds(const std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode) {
  PROFILE_EVENT_SCOPE(PrepareInputIds, "PrepareInputIds", rank_);
  BatchSchedulerConfig batch_scheduler_config;
  Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);
  uint32_t vocab_size = 0;
  const std::shared_ptr<BaseModelConfig>& base_model_config =
      Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  int mm_prefix_image_token_id = -1;
  if (base_model_config) {
    vocab_size = base_model_config->vocab_size;
    mm_prefix_image_token_id = base_model_config->mm_prefix_image_token_id;
  }
  const bool fill_cur_batch_pairs = FastPathController::GetInstance().IsEnabledAtStartup();

  input_ids_cpu.clear();
  cur_batch_pairs_cpu_.clear();
  if (fill_cur_batch_pairs) {
    cur_batch_pairs_cpu_.reserve(2 * forward_reqs.size());
  }
  input_offset_list_uint64.assign(1, 0);
  input_prefix_list_uint64.assign(1, 0);
  dp_input_prefix_list_uint64.assign(1, 0);
  multi_token_request_max_tokens = 0;
  single_token_request_max_tokens = 0;
  dp_multi_token_request_max_tokens = 0;
  dp_single_token_request_max_tokens = 0;
  dp_max_forwarding_tokens = 0;                  // used for blocked_prefill
  dp_multi_token_request_max_prefix_tokens = 0;  // max prefix_len among flash dp requests
  dp_multi_token_request_max_new_tokens = 0;     // max q_len (new tokens) among flash dp requests

  // The scoring plan needs full logical positions, including shared prefix rows.
  // Ordinary LM Head indices below continue to refer to deduplicated hidden rows.
  prompt_score_logits_idx_list.clear();
  std::vector<size_t> logits_idx_list(total_sampling_token_num_);
  size_t logits_idx_list_idx = 0;
  // BatchShared 采样 gather（性能优化）：residual_buffer 全程保持 dedup 布局，节省 lmhead_proj + softmax计算量。
  // logits_idx 必须按 dedup 行号登记（而非 full input_ids_cpu 行号），且只登记自有位置 (i >= skip + shared_r)，
  // 共享前缀不占 lm_head/softmax 行，采样阶段由 CopyProbsOutput 从源请求 gather。
  // dedup_row_offset 逐请求累加"自有 token 数"(input_ids_len - shared_r)，与 shared_idx_from_full 同序、同计数。
  size_t dedup_row_offset = 0;
  size_t* dp_prefill_q_offset_uint64_ptr = dp_prefill_q_offset_uint64_host.GetPtr<size_t>();
  dp_prefill_q_offset_uint64_ptr[0] = 0;
  size_t* dp_input_offset_uint64_ptr = dp_input_offset_uint64_host.GetPtr<size_t>();
  dp_input_offset_uint64_ptr[0] = 0;
  const bool routed_decode = runtime_config_.parallel_basic_config.IsAddCardDpGrouping();
  std::vector<size_t> dp_input_ids_lens(routed_decode ? 0 : attn_dp_group_size_, 0);

  auto process_func = [&](const ForwardRequest& req) {
    const auto& forwarding_tokens = *(req.forwarding_tokens);
    const size_t input_length = forwarding_tokens.size();
    const bool in_dp_group = req.attn_dp_group_id == attn_dp_group_id_;
    // PCP walking-skeleton scope guards: the trunk carries the full sequence (see the comment where
    // input_ids_cpu is populated below), but the attention module's internal local-chunk reduction
    // still only supports these cases.
    const bool cp_local_prefill = cp_size_ > 1 && req.GetType() == ForwardRequestType::kFlash && in_dp_group;
    if (cp_local_prefill) {
      // Kunlun V4.1 restores the full packed trunk after each PCP attention block.
      // Verification/warmup can therefore select every trailing logits row on all
      // ranks, including rows owned by different zigzag shards. Other model
      // backends retain the single-row restriction outside the DSpark draft forward.
      bool supports_multi_row_logits = false;
#ifdef ENABLE_KUNLUN
      supports_multi_row_logits = base_cfg_->model_arch == ModelArchitecture::ARCH_DEEPSEEK_V41;
#endif
      // Multi-row sampling is additionally admitted for the DSpark draft forward (RunMode::kDSpark).
      // That pass forwards 1 real token + block_size draft rows as one short flash step and samples every
      // row, and it is the only multi-row flash step the tree produces (the pd_v2 Prefill role proposes
      // the drafts Decode then verifies). It is sound under PCP because CP never changes which rows a
      // rank can sample: every attention block scatters this rank's zigzag rows out of the full-sequence
      // trunk, attends them, then all-gathers the shard back to full width before the FFN (see
      // DeepSeekV41DecoderLayer::ForwardAttention), so after every layer all cp_ranks hold the identical
      // full-sequence trunk. The logits rows registered below are the last own_logits_row_num rows of
      // the request's own token span, gathered from that same trunk -- exactly how a multi-row paged
      // decode step already samples 1 + draft rows under CP (see
      // ModelInputTest.CpFullRotaryPosMatchesPrefillAndDecode). The draft layers are also pure SWA
      // (compress_ratio == 0), so no CP compressor/indexer path is involved.
      //
      // Any other multi-row flash step under CP keeps failing loudly: nothing in the tree produces one,
      // and the custom-logits / batch-shared guards below still gate every CP prefill step.
      const bool dspark_draft = run_mode == RunMode::kDSpark;
      // The second producer of a multi-row flash step is the adaptive-MTP (dynamic DSpark) cost profiler
      // that runs before external traffic: its synthetic requests are prefix + N new tokens with N logits
      // rows, so the startup curve can be measured per draft width. It samples the same trailing rows of
      // each request's own span out of the identical full-sequence trunk, which is why the multi-row case
      // is sound for it for exactly the reasons above.
      const bool adaptive_mtp_profile = runtime_config_.enable_adaptive_mtp;
      KLLM_CHECK_WITH_INFO(supports_multi_row_logits || dspark_draft || adaptive_mtp_profile ||
                               req.own_logits_row_num <= 1,
                           "PCP (prefill context parallelism) only supports sampling the last token, not "
                           "speculative/multi-row logits on this model backend");
      KLLM_CHECK_WITH_INFO(req.own_logits_row_num <= req.GetInputIdsLength(),
                           "PCP logits rows must belong to the uncached forward input");
      KLLM_CHECK_WITH_INFO(req.logits_custom_length == 0,
                           "PCP (prefill context parallelism) does not yet support custom logits ranges "
                           "(echo/prompt_logprobs)");
      KLLM_CHECK_WITH_INFO(
          !(runtime_config_.enable_batch_shared && req.shared_req_ids != nullptr && !req.shared_req_ids->empty()),
          "PCP (prefill context parallelism) does not yet support batch-shared prefix dedup requests");
    }

    // Skip prefix tokens (saturate so prefix_cache_len cannot underflow).
    const size_t skip_token_num = req.GetSkipTokenNum();
    size_t input_ids_len = input_length - skip_token_num;
    KLLM_LOG_DEBUG << "forwarding_tokens_num " << input_length << ", skip_token_num " << skip_token_num
                   << ", kv_cached_token_num " << req.kv_cached_token_num << ", prefix_cache_len "
                   << req.prefix_cache_len;

    // PCP: the trunk (embedding/MLP/MoE) always sees the full sequence on every rank -- only the
    // attention module's own compute is reduced to this cp_rank's local zigzag chunk, internally,
    // using flash_meta->local_abs_positions (see DeepSeekV3DecoderLayer::Forward's cp_size_ > 1
    // branch). So input_ids_cpu/input_ids_len need no CP-specific handling here at all; every
    // cp_rank computes the same full-sequence logits row below too -- no forcing it to 0 on
    // cp_rank != 0.
    // 只夹查表副本。prefix 匹配仍读未夹紧的 forwarding_tokens。
    const auto token_begin = forwarding_tokens.begin() + static_cast<std::ptrdiff_t>(skip_token_num);
    for (auto token_it = token_begin; token_it != forwarding_tokens.end(); ++token_it) {
      input_ids_cpu.push_back(ClampEmbeddingTokenId(*token_it, vocab_size, mm_prefix_image_token_id));
    }
    const size_t effective_own_logits_row_num = req.own_logits_row_num;

    // Keep ring pairs in the same order as the sampled output (= 自有 logits 行；全复用共享前缀的请求
    // own_logits_row_num==0，不占输出行，须排除以保持与采样输出对齐）。
    if (fill_cur_batch_pairs && input_ids_len > 0 && effective_own_logits_row_num > 0) {
      const int64_t last_offset = static_cast<int64_t>(input_ids_cpu.size() - 1);
      cur_batch_pairs_cpu_.push_back(req.req_id);
      cur_batch_pairs_cpu_.push_back(last_offset);
    }
    dp_max_forwarding_tokens = std::max(dp_max_forwarding_tokens, input_ids_len);
    // Add-card decode offsets were prepared together with the merge indices.
    if (!routed_decode) {
      dp_input_ids_lens[req.attn_dp_group_id] += input_ids_len;
    }
    input_offset_list_uint64.emplace_back(input_offset_list_uint64.back() + input_length);
    input_prefix_list_uint64.emplace_back(input_prefix_list_uint64.back() + skip_token_num);

    if (req.GetType() == ForwardRequestType::kFlash) {
      multi_token_request_max_tokens = std::max(multi_token_request_max_tokens, input_length);
      if (in_dp_group) {
        const size_t dp_local_input_length = input_length;
        const size_t dp_local_skip_token_num = skip_token_num;
        dp_multi_token_request_max_tokens = std::max(dp_multi_token_request_max_tokens, dp_local_input_length);
        *(dp_prefill_q_offset_uint64_ptr + 1) = *dp_prefill_q_offset_uint64_ptr + input_ids_len;
        ++dp_prefill_q_offset_uint64_ptr;
        *(dp_input_offset_uint64_ptr + 1) = *dp_input_offset_uint64_ptr + dp_local_input_length;
        ++dp_input_offset_uint64_ptr;
        dp_input_prefix_list_uint64.emplace_back(dp_input_prefix_list_uint64.back() + dp_local_skip_token_num);
        // total_len = prefix_len + q_len triplet maxima (flash dp group). input_length = total_len,
        // skip_token_num = prefix_len, input_ids_len = q_len (new tokens).
        dp_multi_token_request_max_prefix_tokens =
            std::max(dp_multi_token_request_max_prefix_tokens, dp_local_skip_token_num);
        dp_multi_token_request_max_new_tokens = std::max(dp_multi_token_request_max_new_tokens, input_ids_len);
      }
    } else {
      single_token_request_max_tokens = std::max(single_token_request_max_tokens, input_length);
      if (in_dp_group) {
        dp_single_token_request_max_tokens = std::max(dp_single_token_request_max_tokens, input_length);
      }
    }

    // BatchShared 自有前缀长度（共享段 [0, shared_r) 不算自有行）。仅在 batch shared 开启时生效。
    const size_t shared_r =
        (runtime_config_.enable_batch_shared && req.shared_req_ids != nullptr) ? req.shared_req_ids->size() : 0;

    // 本请求 dedup 自有 token 数（= residual_buffer dedup 段中本请求占的行数）。input_ids_len is always
    // the full sequence length now (see the PCP comment above), so this needs no CP-specific case.
    const size_t own_token_num = input_ids_len - shared_r;

    if (req.GetType() == ForwardRequestType::kFlash &&
        req.logits_custom_length > 0) {  // Specify the range of logits required
      const bool compact_scoring =
          token_id_compact_enabled_ && CanUseCompactPromptScore(*req.request_target, req.sampling_config,
                                                                token_id_compact_enabled_, req.input_refit_embedding);
      for (const auto& [l, r] : req.request_target->at("logits").slice_pos) {
        for (int i = l; i <= r; ++i) {
          if (compact_scoring) {
            KLLM_CHECK_WITH_INFO(
                i >= 0 && static_cast<size_t>(i) >= skip_token_num && static_cast<size_t>(i) < input_length,
                "Prompt-score position must belong to this forward input.");
            prompt_score_logits_idx_list.push_back(input_ids_cpu.size() - input_ids_len + i - skip_token_num);
          }
          // 只登记自有位置；共享位置 (i < skip+shared_r) 由源请求负责，采样时 gather。
          if (static_cast<size_t>(i) >= skip_token_num + shared_r) {
            logits_idx_list[logits_idx_list_idx++] = dedup_row_offset + (i - skip_token_num - shared_r);
          }
        }
      }
    } else {
      // In the standard case, only the logits of the last token are needed
      // In the case of speculative decoding, logits are required for both the last token and the predicted token.
      // 采样位置恒为末尾 token（永不共享），普通生成 own_logits_row_num == sampling_token_num。
      const size_t start_row = dedup_row_offset + (own_token_num - effective_own_logits_row_num);
      std::iota(logits_idx_list.begin() + logits_idx_list_idx,
                logits_idx_list.begin() + logits_idx_list_idx + effective_own_logits_row_num, start_row);
      logits_idx_list_idx += effective_own_logits_row_num;
    }
    // per-request 推进 dedup 行偏移，保持与 residual_buffer dedup 段同序。
    dedup_row_offset += own_token_num;
  };

  for (const auto& req : forward_reqs) {
    process_func(req);
  }

  // 收尾一致性：logits 行登记数必须恰好走满预留 buffer (total_sampling_token_num_ = Σ own_logits_row_num)。
  // 此一条断言兜住 own_logits_row_num 的三处口径漂移（model_builder 收缩 / 此处 dedup 行登记 / sampler 换算）。
  KLLM_CHECK_WITH_INFO(
      logits_idx_list_idx == logits_idx_list.size(),
      fmt::format("PrepareInputIds logits row registration mismatch: registered {} rows but reserved {} "
                  "(= sum of own_logits_row_num); own_logits_row_num accounting drifted across model_builder / "
                  "PrepareInputIds / sampler, or a custom-logits slice fell before skip_token_num",
                  logits_idx_list_idx, logits_idx_list.size()));

  KLLM_LOG_DEBUG << "input_ids_cpu " << input_ids_cpu;
  KLLM_LOG_DEBUG << "logits_idx_list " << logits_idx_list;
  KLLM_LOG_DEBUG << "input_offset_list_uint64 " << input_offset_list_uint64;
  KLLM_LOG_DEBUG << "input_prefix_list_uint64 " << input_prefix_list_uint64;
  KLLM_LOG_DEBUG << "dp_input_prefix_list_uint64 " << dp_input_prefix_list_uint64;

  // 更新各 view 的本步有效 shape（底层仍指向统一 device pack）。
  input_ids.shape = {input_ids_cpu.size()};
  input_ids.dtype = TYPE_INT32;

  if (fill_cur_batch_pairs) {
    cur_batch_pairs_tensor.shape = {cur_batch_pairs_cpu_.size()};
    cur_batch_pairs_tensor.dtype = TYPE_INT64;
  } else {
    cur_batch_pairs_tensor.shape = {0};
  }

  // DSpark ForwardHead slices logits as [block_size, batch_size, V] (step-major).
  // Standard logits_idx fills batch-major: [req0_steps..., req1_steps..., ...].
  // Transpose to step-major: [step0_all_reqs, step1_all_reqs, ...].
  if (ShouldTransposeDsparkLogitsIdx(run_mode, batch_size, forward_reqs)) {
    const size_t block_size = forward_reqs.front().own_logits_row_num;
    KLLM_CHECK_WITH_INFO(logits_idx_list.size() == batch_size * block_size,
                         fmt::format("DSpark logits_idx size mismatch: got {}, expect {} "
                                     "(= batch_size {} * block_size {})",
                                     logits_idx_list.size(), batch_size * block_size, batch_size, block_size));
    std::vector<size_t> transposed(logits_idx_list.size());
    for (size_t req_idx = 0; req_idx < batch_size; ++req_idx) {
      for (size_t step = 0; step < block_size; ++step) {
        transposed[step * batch_size + req_idx] = logits_idx_list[req_idx * block_size + step];
      }
    }
    logits_idx_list.swap(transposed);
  }

  logits_idx_uint64_tensor.shape = {logits_idx_list.size()};
  logits_idx_uint64_tensor.dtype = TYPE_UINT64;

  dp_prefill_q_offset_uint64_host.shape = {forward_reqs.size() + 1};
  dp_prefill_q_offset_uint64_tensor.shape = {dp_prefill_q_offset_uint64_host.shape[0]};
#ifdef ENABLE_KUNLUN
  // Prepare int32 qlod from uint64 host tensor (data upload via copy_into_pack below)
  {
    const size_t* src = dp_prefill_q_offset_uint64_host.GetPtr<size_t>();
    const size_t count = dp_prefill_q_offset_uint64_host.shape[0];
    dp_prefill_q_offset_int32_tensor.shape = {count};
    dp_prefill_q_offset_int32_tensor.dtype = TYPE_INT32;
    dp_prefill_q_offset_int32_host_tensor.shape = {count};
    dp_prefill_q_offset_int32_host_tensor.dtype = TYPE_INT32;
    int32_t* dst_host = dp_prefill_q_offset_int32_host_tensor.GetPtr<int32_t>();
    for (size_t i = 0; i < count; ++i) {
      dst_host[i] = static_cast<int32_t>(src[i]);
    }
  }
#endif

  input_offset_uint64_tensor.shape = {input_offset_list_uint64.size()};
  input_offset_uint64_tensor.dtype = TYPE_UINT64;

  dp_input_offset_uint64_host.shape = {forward_reqs.size() + 1};
  dp_input_offset_uint64_tensor.shape = {dp_input_offset_uint64_host.shape[0]};
#ifdef ENABLE_KUNLUN
  // Prepare int32 kvlod from uint64 host tensor (data upload via copy_into_pack below)
  {
    const size_t* src = dp_input_offset_uint64_host.GetPtr<size_t>();
    const size_t count = dp_input_offset_uint64_host.shape[0];
    dp_input_offset_int32_tensor.shape = {count};
    dp_input_offset_int32_tensor.dtype = TYPE_INT32;
    dp_input_offset_int32_host_tensor.shape = {count};
    dp_input_offset_int32_host_tensor.dtype = TYPE_INT32;
    int32_t* dst_host = dp_input_offset_int32_host_tensor.GetPtr<int32_t>();
    for (size_t i = 0; i < count; ++i) {
      dst_host[i] = static_cast<int32_t>(src[i]);
    }

    // Build prefix_kvlod: cumulative prefix lengths for cross-attention on prefix cache
    // dp_input_prefix_list_uint64 = [0, prefix_len_0, prefix_len_0 + prefix_len_1, ...]
    {
      std::vector<int32_t> prefix_int32(dp_input_prefix_list_uint64.size());
      for (size_t i = 0; i < dp_input_prefix_list_uint64.size(); ++i) {
        prefix_int32[i] = static_cast<int32_t>(dp_input_prefix_list_uint64[i]);
      }
      // host copy
      dp_input_prefix_int32_host_tensor.shape = {prefix_int32.size()};
      dp_input_prefix_int32_host_tensor.dtype = TYPE_INT32;
      memcpy(dp_input_prefix_int32_host_tensor.GetPtr<void>(), prefix_int32.data(),
             prefix_int32.size() * sizeof(int32_t));
      // device tensor shape (data upload via copy_into_pack below)
      dp_input_prefix_int32_tensor.shape = {prefix_int32.size()};
      dp_input_prefix_int32_tensor.dtype = TYPE_INT32;
    }
  }
#endif

  input_prefix_uint64_tensor.shape = {input_prefix_list_uint64.size()};
  input_prefix_uint64_tensor.dtype = TYPE_UINT64;

  dp_input_prefix_uint64_tensor.shape = {dp_input_prefix_list_uint64.size()};
  dp_input_prefix_uint64_tensor.dtype = TYPE_UINT64;

  // CPU 侧结果拼进固定布局 host_pack，再一次 H2D（meta 全量 + 实际 input_ids）。
  // device view 为 TYPE_UINT64；host 上对应缓冲目前仍是 size_t，须与 uint64_t 等宽才能按字节直拷。
  {
    static_assert(sizeof(size_t) == sizeof(uint64_t),
                  "PrepareInputIds pack requires size_t == uint64_t for TYPE_UINT64 views");
    const auto& layout = input_pack_layout_;
    uint8_t* host_pack = input_pack_host_.GetPtr<uint8_t>();

    auto copy_into_pack = [&](size_t offset, const void* src, size_t bytes, size_t capacity_bytes) {
      if (src == nullptr || bytes == 0) {
        return;
      }
      KLLM_CHECK_WITH_INFO(bytes <= capacity_bytes, "PrepareInputIds pack region overflow");
      std::memcpy(host_pack + offset, src, bytes);
    };

    copy_into_pack(layout.off_cur_batch_pairs, cur_batch_pairs_cpu_.data(),
                   cur_batch_pairs_cpu_.size() * sizeof(int64_t), layout.cur_batch_pairs_bytes);
    copy_into_pack(layout.off_logits_idx, logits_idx_list.data(), logits_idx_list.size() * sizeof(uint64_t),
                   layout.logits_idx_bytes);
    copy_into_pack(layout.off_input_offset, input_offset_list_uint64.data(),
                   input_offset_list_uint64.size() * sizeof(uint64_t), layout.batch_offset_bytes);
    copy_into_pack(layout.off_input_prefix, input_prefix_list_uint64.data(),
                   input_prefix_list_uint64.size() * sizeof(uint64_t), layout.batch_offset_bytes);
    copy_into_pack(layout.off_dp_input_offset, dp_input_offset_uint64_host.GetPtr<void>(),
                   dp_input_offset_uint64_host.shape[0] * sizeof(uint64_t), layout.batch_offset_bytes);
    copy_into_pack(layout.off_dp_input_prefix, dp_input_prefix_list_uint64.data(),
                   dp_input_prefix_list_uint64.size() * sizeof(uint64_t), layout.batch_offset_bytes);
    copy_into_pack(layout.off_dp_prefill_q_offset, dp_prefill_q_offset_uint64_host.GetPtr<void>(),
                   dp_prefill_q_offset_uint64_host.shape[0] * sizeof(uint64_t), layout.batch_offset_bytes);
#ifdef ENABLE_KUNLUN
    // Kunlun int32 device tensors: copy from host tensor to pack
    copy_into_pack(layout.off_dp_prefill_q_offset_int32, dp_prefill_q_offset_int32_host_tensor.GetPtr<void>(),
                   dp_prefill_q_offset_int32_host_tensor.shape[0] * sizeof(int32_t), layout.int32_offset_bytes);
    copy_into_pack(layout.off_dp_input_offset_int32, dp_input_offset_int32_host_tensor.GetPtr<void>(),
                   dp_input_offset_int32_host_tensor.shape[0] * sizeof(int32_t), layout.int32_offset_bytes);
    copy_into_pack(layout.off_dp_input_prefix_int32, dp_input_prefix_int32_host_tensor.GetPtr<void>(),
                   dp_input_prefix_int32_host_tensor.shape[0] * sizeof(int32_t), layout.int32_offset_bytes);
#endif

    const size_t input_ids_bytes = input_ids_cpu.size() * sizeof(decltype(input_ids_cpu)::value_type);
    copy_into_pack(layout.off_input_ids, input_ids_cpu.data(), input_ids_bytes,
                   layout.total_pack_bytes - layout.meta_pack_bytes);

    const size_t transfer_bytes = layout.meta_pack_bytes + input_ids_bytes;
    Stream& pack_h2d_stream = GetParseH2DStream();
    MemcpyAsync(input_pack_device_.GetPtr<void>(), host_pack, transfer_bytes, MEMCPY_HOST_TO_DEVICE, pack_h2d_stream);
  }

  if (routed_decode) {
    const auto& offsets = shared_attention_meta->GetStandard()->decode_group_offsets_host;
    std::copy(offsets.begin(), offsets.end(), attn_dp_group_offsets_.begin());
  } else {
    size_t attn_dp_group_offset = 0;
    for (size_t i = 0; i < attn_dp_group_size_; ++i) {
      attn_dp_group_offsets_[i] = attn_dp_group_offset;
      attn_dp_group_offset += dp_input_ids_lens[i];
    }
  }
  KLLM_LOG_DEBUG << "attn_dp_group_offsets_ " << attn_dp_group_offsets_;

  EventRecord(input_ids_event, GetParseH2DStream());
  input_ids_wait_h2d_stream_ = true;
#if defined(ENABLE_ACL)
  // ACL: keep the historical host sync — cross-stream event ordering has not been
  // validated on this platform.
  StreamSynchronize(GetParseH2DStream());
#elif defined(ENABLE_KUNLUN)
#  ifdef KLLM_KUNLUN_FORCE_H2D_SYNC
  StreamSynchronize(GetParseH2DStream());
#  endif
#endif
}

bool ModelInput::PcpMixedStage3Enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("KSANA_DISABLE_PCP_MIXED_OPT");
    return value == nullptr || std::strcmp(value, "1") != 0;
  }();
  return enabled;
}

size_t ModelInput::BuildCpFullRotaryPosHost(const std::vector<ForwardRequest*>& dp_reqs,
                                            std::vector<int64_t>& host) {
  size_t idx = 0;
  for (const auto* req : dp_reqs) {
    if (req == nullptr) {
      continue;
    }
    const size_t seq_len = req->forwarding_tokens != nullptr ? req->forwarding_tokens->size() : 0;
    const size_t extend_len = req->GetInputIdsLength();
    const size_t prefix_len = SaturatingSub(seq_len, extend_len);
    for (size_t p = prefix_len; p < seq_len && idx < host.size(); ++p) {
      host[idx++] = static_cast<int64_t>(p);
    }
  }
  return idx;
}

Status ModelInput::PrepareCpFullRotaryPos(const Tensor& dst) {
  ClearCpFullRotaryPos();
  if (context_ == nullptr || context_->device == nullptr) {
    return Status();
  }
  const auto& flash = GetFlashMeta();
  if (flash.token_reverse_index.shape.empty()) {
    return Status();
  }
  // Row count is the CP group's full-sequence prefill row space -- the same value the per-layer
  // fallback builds, so the two uploads are byte-identical.
  const size_t rows = flash.token_reverse_index.shape[0];
  if (rows == 0 || dst.GetPtr<void>(false) == nullptr) {
    return Status();
  }
  KLLM_CHECK_WITH_INFO(dst.GetTotalBytes() >= rows * sizeof(int64_t),
                       fmt::format("CP full rotary scratch too small: {} bytes for {} rows",
                                   dst.GetTotalBytes(), rows));
  cp_full_rotary_pos_host_.assign(rows, 0);
  const size_t filled = BuildCpFullRotaryPosHost(flash.dp_reqs, cp_full_rotary_pos_host_);
  KLLM_CHECK_WITH_INFO(filled == rows,
                       fmt::format("PrepareCpFullRotaryPos filled {} rows, expected {}", filled, rows));
  Tensor view = dst.GetView({rows}, 0);
  if (filled > 0) {
    MemcpyAsync(view.GetPtr<void>(), cp_full_rotary_pos_host_.data(), filled * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetPrimaryComputeStream());
  }
  cp_full_rotary_pos = view;
  return Status();
}

void ModelInput::SetGraphCapturing(bool capturing) {
  if (builder_config_ != nullptr) {
    builder_config_->graph_capturing = capturing;
  }
}

#ifdef ENABLE_KUNLUN
void ModelInput::UploadDecodeRotaryPos(const std::vector<ForwardRequest>& forward_reqs) {
  rotary_embedding_wait_h2d_stream_ = false;
  if (!xpu_graph_mode_ || graph_rotary_pos_buf.GetPtr<void>() == nullptr || shared_attention_meta == nullptr) {
    return;
  }
  auto* standard = shared_attention_meta->GetStandard();
  if (standard == nullptr) {
    return;
  }
  size_t total_input_len = 0;
  for (const auto& req : forward_reqs) {
    if (req.attn_dp_group_id != attn_dp_group_id_) {
      continue;
    }
    total_input_len += req.forwarding_tokens->size() - req.kv_cached_token_num;
  }
  if (total_input_len == 0) {
    return;
  }
  auto& rotary_pos_host = standard->decode_rotary_pos_host;
  if (rotary_pos_host.size() < total_input_len) {
    rotary_pos_host.resize(total_input_len, 1);
  }
  size_t rotary_data_offset = 0;
  for (const auto& req : forward_reqs) {
    if (req.attn_dp_group_id != attn_dp_group_id_) {
      continue;
    }
    const size_t input_len = req.forwarding_tokens->size() - req.kv_cached_token_num;
    auto pos_offset =
        !base_cfg_->rope_scaling_factor_config.mrope_section.empty() ? *req.mrotary_embedding_pos_offset : 0;
    pos_offset = base_cfg_->type == "arc_hunyuan_video" ? *req.xdrotary_embedding_pos_offset : pos_offset;
    std::iota(rotary_pos_host.begin() + rotary_data_offset, rotary_pos_host.begin() + rotary_data_offset + input_len,
              req.kv_cached_token_num + pos_offset);
    rotary_data_offset += input_len;
  }
  Stream& rotary_stream = context_->device->GetH2DStream();
  MemcpyAsync(graph_rotary_pos_buf.GetPtr<void>(), rotary_pos_host.data(), sizeof(int64_t) * total_input_len,
              MEMCPY_HOST_TO_DEVICE, rotary_stream);
  const auto pos_end = rotary_pos_host.begin() + static_cast<std::ptrdiff_t>(total_input_len);
  standard->decode_rotary_pos_cache.assign(rotary_pos_host.begin(), pos_end);
  EventRecord(rotary_embedding_event, rotary_stream);
  rotary_embedding_wait_h2d_stream_ = true;
}
#endif

#ifndef ENABLE_KUNLUN
void ModelInput::UploadDecodeRotaryPos(const std::vector<ForwardRequest>&) {}
#endif

}  // namespace ksana_llm
