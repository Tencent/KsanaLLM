/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_runtime.h"

#include "configure/environment.h"
#include "device/device_utils.h"
#ifdef ENABLE_DCU
#  include "kernels/hygon/dflash_context_kv.h"
#  include "kernels/hygon/dflash_selector.h"
#  include "kernels/hygon/flash_attn_hygon_wrapper.h"
#endif
#include "models/base/model_delegate.h"
#include "runtime/executor_infer_request.h"
#include "runtime/model_instance.h"
#include "runtime/speculative/dflash/dflash_cache_layout.h"
#include "runtime/speculative/dflash/dflash_model_config.h"
#include "runtime/speculative/dflash/dflash_weight_loader.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"

namespace ksana_llm {

DFlashRuntime::~DFlashRuntime() {
#ifdef ENABLE_DCU
  if (context_metadata_upload_event_created_) {
    if (context_metadata_upload_pending_ && !EventQuery(context_metadata_upload_event_)) {
      EventSynchronize(context_metadata_upload_event_);
    }
    EventDestroy(context_metadata_upload_event_);
  }
#endif
}

Status DFlashRuntime::Init(const DFlashConfig& config, const std::shared_ptr<Context>& context,
                           const std::shared_ptr<ModelInstance>& target_model) {
#ifdef ENABLE_DCU
  if (context == nullptr || context->device == nullptr || context->global == nullptr || target_model == nullptr ||
      target_model->GetBaseModel() == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 runtime requires an initialized target model and device context");
  }
  auto target_layout = target_model->GetBlockCacheLayout();
  if (target_layout == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 runtime requires the target KV cache layout");
  }
  const size_t target_context_rows = target_model->GetRuntimeConfig().max_step_token_num;
  if (target_context_rows == 0) {
    return Status(RET_MODEL_INVALID, "DFlash2 target max_step_token_num must be positive");
  }

  config_ = config;
  context_ = context;
  base_config_ = CreateDFlashBaseModelConfig(config_);
  runtime_config_ = CreateDFlashRuntimeConfig(target_model->GetRuntimeConfig());
  // Draft decode always processes one fixed block. Do not inherit the target
  // model's 32K prefill workspace here: that would also create 32K rows of
  // full-vocabulary logits and consume tens of GB per rank.
  runtime_config_.max_step_token_num =
      std::max(config_.block_size, std::min<size_t>(1024, runtime_config_.max_step_token_num));
  const size_t attention_tp = runtime_config_.parallel_basic_config.attn_tensor_parallel_size;
  if (attention_tp == 0 || config_.num_attention_heads % attention_tp != 0 ||
      config_.num_key_value_heads % attention_tp != 0 ||
      !ReserveDasPagedBlockQScratch(config_.block_size,
                                    static_cast<int32_t>(config_.num_attention_heads / attention_tp),
                                    static_cast<int32_t>(config_.head_dim), context_->device->GetDeviceId(),
                                    context_->device->GetPrimaryComputeStream().Get()) ||
      !PrewarmDasPagedAttention(static_cast<int32_t>(config_.num_attention_heads / attention_tp),
                                static_cast<int32_t>(config_.num_key_value_heads / attention_tp),
                                static_cast<int32_t>(config_.head_dim), HygonKvCacheDtype::kActivation,
                                context_->device->GetDeviceId(), context_->device->GetPrimaryComputeStream().Get())) {
    return Status(RET_RUNTIME_FAILED, "DFlash2 native paged block attention initialization failed");
  }
  PipelineConfig target_pipeline;
  Singleton<Environment>::GetInstance()->GetPipelineConfig(target_pipeline);
  pipeline_config_ = CreateDFlashPipelineConfig(config_, target_pipeline);
  cache_layout_ = std::make_shared<DFlashModelCacheLayoutView>(target_layout, config_.num_hidden_layers);
  target_base_model_ = target_model->GetBaseModel();
  target_weight_ = target_model->GetModelWeight();
  if (target_weight_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 runtime requires loaded target weights");
  }
  auto* target_delegate = dynamic_cast<ModelDelegate*>(target_model->GetBaseModel().get());
  if (target_delegate == nullptr || target_delegate->GetForwardingContext() == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 target model must expose a forwarding context");
  }
  target_forwarding_context_ = target_delegate->GetForwardingContext();

  DFlashWeightLoader loader(Singleton<Environment>::GetInstance(), context_);
  STATUS_CHECK_RETURN(loader.Load(config_, &weight_));

  const int rank = context_->device->GetDeviceId();
  BufferManager* buffer_manager = target_model->GetBaseModel()->GetBufferManager();
  forwarding_buffers_.InitStandalone(context_, rank, runtime_config_, *base_config_, buffer_manager, "dflash_");
  // Share the target's communicator: the draft runs on the same ranks/NCCL communicator, and the
  // AITER custom-collective IPC handles were exchanged for the target communicator's buffers only.
  forwarding_context_.InitStandalone(context_, rank, *base_config_, runtime_config_, pipeline_config_,
                                     &forwarding_buffers_, buffer_manager, cache_layout_,
                                     target_forwarding_context_->GetModelCommunicator());

  TensorBuffer* cos_sin_buffer = buffer_manager->CreateBufferTensor(
      "dflash_cos_sin_cache",
      {static_cast<size_t>(base_config_->rotary_embedding), static_cast<size_t>(base_config_->max_position_embeddings)},
      TYPE_BF16);
  cos_sin_cache_ = cos_sin_buffer->GetTensors()[0];

  LayerCreationContext creation_context;
  creation_context.InitStandalone(weight_, base_config_.get(), context_, rank, pipeline_config_, runtime_config_,
                                  buffer_manager);
  ModelCreationConfig model_creation_config;
  model_creation_config.InitStandalone(*base_config_, runtime_config_, cos_sin_cache_, PositionEncoding::ROPE,
                                       /*reuse_prefix_caching=*/true, static_cast<int>(config_.num_hidden_layers));
  backbone_ = std::make_unique<DFlashBackbone>(config_, creation_context, model_creation_config);

  // DFlash intentionally has neither embeddings nor an LM head. Independent
  // wrappers borrow the target weights without touching CommonModel's mutable
  // forwarding buffers (draft execution runs in the postprocess thread).
  auto target_base_config = target_model->GetBaseModelConfig();
  LayerCreationContext target_creation_context;
  target_creation_context.InitStandalone(target_weight_, target_base_config.get(), context_, rank, target_pipeline,
                                         target_model->GetRuntimeConfig(), buffer_manager);
  target_embedding_ = std::make_shared<EmbLookupLayer>();
  STATUS_CHECK_RETURN(target_embedding_->Init({false, 1.0f}, target_model->GetRuntimeConfig(), context_, rank));
  Tensor target_embedding_weight = target_weight_->GetModelWeights("model.embed_tokens.weight");
  if (target_embedding_weight.shape.size() != 2 ||
      target_embedding_weight.shape[1] * runtime_config_.parallel_basic_config.tensor_parallel_size !=
          config_.hidden_size) {
    return Status(RET_MODEL_INVALID, "DFlash2 target embedding TP shard does not match draft hidden size");
  }
  local_embeddings_ = Tensor(MemoryLocation::LOCATION_DEVICE, target_embedding_weight.dtype,
                             {config_.block_size, target_embedding_weight.shape[1]}, nullptr,
                             &context_->device->GetMemoryManageStream(), "dflash_local_embeddings");
  embedding_gather_workspace_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, target_embedding_weight.dtype, {config_.block_size, config_.hidden_size},
             nullptr, &context_->device->GetMemoryManageStream(), "dflash_embedding_gather_workspace");
  target_lm_head_ = std::make_unique<Linear>("lm_head.weight", target_creation_context, DEFAULT_LINEAR_BACKEND);

  const size_t max_rows = config_.DraftTokenNum();
  const size_t tp_size = runtime_config_.parallel_basic_config.tensor_parallel_size;
  const size_t vocab_pad = DivRoundUp(config_.vocab_size, tp_size) * tp_size;
  const size_t local_vocab = vocab_pad / tp_size;
  local_logits_ = Tensor(MemoryLocation::LOCATION_DEVICE, runtime_config_.inter_data_type, {max_rows, local_vocab},
                         nullptr, &context_->device->GetMemoryManageStream(), "dflash_local_logits");
  constexpr size_t kPackedWordsPerCandidate = 3;
  const size_t packed_width = config_.selector_top_k * kPackedWordsPerCandidate;
  local_topk_packed_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_rows, packed_width}, nullptr,
                              &context_->device->GetMemoryManageStream(), "dflash_local_topk_packed");
  const size_t local_topk_workspace_words = GetDFlashLocalTopKWorkspaceWords(
      static_cast<int>(max_rows), static_cast<int>(local_vocab), static_cast<int>(config_.selector_top_k));
  local_topk_workspace_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {local_topk_workspace_words}, nullptr,
                                 &context_->device->GetMemoryManageStream(), "dflash_local_topk_workspace");
  topk_gather_workspace_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_rows, tp_size * packed_width},
                                  nullptr, &context_->device->GetMemoryManageStream(), "dflash_topk_gather_workspace");
  gathered_topk_packed_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_rows, tp_size * packed_width},
                                 nullptr, &context_->device->GetMemoryManageStream(), "dflash_gathered_topk_packed");
  const size_t context_rows = runtime_config_.max_step_token_num;
  const size_t local_kv_width = config_.num_key_value_heads / tp_size * config_.head_dim;
  context_projected_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {context_rows, config_.hidden_size}, nullptr,
                              &context_->device->GetMemoryManageStream(), "dflash_context_projected");
  context_hidden_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {context_rows, config_.hidden_size}, nullptr,
                           &context_->device->GetMemoryManageStream(), "dflash_context_hidden");
  context_kv_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {context_rows, config_.num_hidden_layers * 2 * local_kv_width},
             nullptr, &context_->device->GetMemoryManageStream(), "dflash_context_kv");
  context_positions_host_ =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {target_context_rows}, "dflash_context_positions_host");
  context_slots_host_ =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {target_context_rows}, "dflash_context_slots_host");
  EventCreate(&context_metadata_upload_event_);
  context_metadata_upload_event_created_ = true;
  context_positions_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {context_rows}, nullptr,
                              &context_->device->GetMemoryManageStream(), "dflash_context_positions");
  context_slots_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {context_rows}, nullptr,
                          &context_->device->GetMemoryManageStream(), "dflash_context_slots");
  return Status();
#else
  static_cast<void>(config);
  static_cast<void>(context);
  static_cast<void>(target_model);
  return Status(RET_RUNTIME_FAILED, "DFlash2 runtime is currently implemented only for DCU");
#endif
}

Status DFlashRuntime::PrepareForward(std::vector<ForwardRequest>& forward_reqs) {
  if (!IsInitialized()) return Status(RET_RUNTIME_FAILED, "DFlash2 runtime is not initialized");
  // These are private draft copies. Route the fixed multi-token block through
  // paged attention; target verification keeps its independent request type.
  for (auto& req : forward_reqs) {
    req.force_flash_attention = false;
    req.force_paged_attention = true;
  }
  forwarding_context_.UpdateBeforeForward(forward_reqs, RunMode::kMain);
  const auto& draft_input = forwarding_context_.GetModelInput();
  if (draft_input->multi_token_request_num != 0 || draft_input->single_token_request_num != forward_reqs.size()) {
    return Status(
        RET_RUNTIME_FAILED,
        fmt::format("DFlash2 paged routing failed: flash_reqs={}, paged_reqs={}, expected={}",
                    draft_input->multi_token_request_num, draft_input->single_token_request_num, forward_reqs.size()));
  }
  return Status();
}

Status DFlashRuntime::LookupTargetEmbedding(Tensor& output) {
  if (!target_embedding_ || !target_weight_) {
    return Status(RET_RUNTIME_FAILED, "DFlash2 target embedding is not initialized");
  }
  auto input = forwarding_context_.GetModelInput();
  Tensor embedding_weight = target_weight_->GetModelWeights("model.embed_tokens.weight");
  if (embedding_weight.location != MemoryLocation::LOCATION_DEVICE) {
    return Status(RET_RUNTIME_FAILED, "DFlash2 currently requires target embeddings on device");
  }
  STATUS_CHECK_RETURN(target_embedding_->Forward(&input->input_ids, &input->input_offset_uint64_tensor,
                                                 &input->input_prefix_uint64_tensor, &embedding_weight,
                                                 &local_embeddings_));

  const size_t rows = local_embeddings_.shape[0];
  if (rows > config_.block_size) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 embedding token count exceeds fixed draft block");
  }

  if (auto& communicator = forwarding_context_.GetModelCommunicator()) {
    // The second BF16 tensor is only RCCL's gather destination and the AITER
    // custom path ignores its contents. RCCL overwrites the whole buffer, so a
    // pre-copy of the local shard is unnecessary.
    Tensor workspace = embedding_gather_workspace_.GetView({rows, local_embeddings_.shape[1]});
    std::vector<Tensor> inputs{local_embeddings_, workspace};
    std::vector<Tensor> outputs{output};
    STATUS_CHECK_RETURN(communicator->AllGather(inputs, outputs));
  } else {
    // Single-rank: just copy
    MemcpyAsync(output.GetPtr<void>(), local_embeddings_.GetPtr<void>(), local_embeddings_.GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
  }

  return Status();
}

Status DFlashRuntime::ForwardBackbone(const Tensor& input_embeddings, Tensor& output) {
  // The standalone draft backbone does not own CommonModel's GraphExecutor;
  // draft execution intentionally remains eager until it has a dedicated graph path.
  std::vector<Tensor> outputs{output};
  STATUS_CHECK_RETURN(backbone_->Forward(input_embeddings, outputs,
                                         forwarding_context_.GetModelInput()->multi_token_request_num > 0,
                                         forwarding_context_));
  output = outputs[0];
  return Status();
}

Status DFlashRuntime::ForwardTargetLmHeadCandidates(const Tensor& hidden_states, Tensor& candidate_ids,
                                                    Tensor& unary_logits) {
#ifdef ENABLE_DCU
  if (!target_lm_head_) {
    return Status(RET_RUNTIME_FAILED, "DFlash2 target LM head is not initialized");
  }
  if (hidden_states.shape.size() != 2 || hidden_states.shape[0] > local_logits_.shape[0]) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 LM-head input has invalid shape");
  }
  const size_t rows = hidden_states.shape[0];
  const size_t local_vocab = local_logits_.shape[1];
  Tensor local = local_logits_.GetView({rows, local_vocab});
  STATUS_CHECK_RETURN(target_lm_head_->Forward(hidden_states, local));

  const size_t top_k = config_.selector_top_k;
  if (candidate_ids.dtype != TYPE_UINT32 || unary_logits.dtype != TYPE_FP32 ||
      candidate_ids.shape != std::vector<size_t>({rows, top_k}) ||
      unary_logits.shape != std::vector<size_t>({rows, top_k})) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 candidate outputs must be [rows, top_k]");
  }
  constexpr size_t kPackedWordsPerCandidate = 3;
  const size_t packed_width = top_k * kPackedWordsPerCandidate;
  const size_t tp_size = runtime_config_.parallel_basic_config.tensor_parallel_size;
  const size_t rank = static_cast<size_t>(forwarding_context_.GetCurrentRank()) % tp_size;
  const size_t vocab_offset = rank * local_vocab;
  const size_t valid_local_vocab =
      vocab_offset < config_.vocab_size ? std::min(local_vocab, config_.vocab_size - vocab_offset) : 0;
  Tensor local_packed = local_topk_packed_.GetView({rows, packed_width});
  hipError_t error = InvokeDFlashLocalLogitsTopKPackedBf16(
      local.GetPtr<void>(), local_packed.GetPtr<void>(), local_topk_workspace_.GetPtr<void>(), static_cast<int>(rows),
      static_cast<int>(local_vocab), static_cast<int>(local_vocab), static_cast<int>(packed_width),
      static_cast<int>(top_k), static_cast<uint32_t>(vocab_offset), static_cast<int>(valid_local_vocab),
      context_->device->GetPrimaryComputeStream().Get());
  if (error != hipSuccess) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("DFlash2 local logits top-k launch failed: {}", hipGetErrorString(error)));
  }

  Tensor* packed_candidates = &local_packed;
  if (auto& communicator = forwarding_context_.GetModelCommunicator()) {
    // Keep communication BF16 so the graph-safe AITER last-dimension
    // all-gather remains eligible. The second tensor is RCCL fallback scratch.
    Tensor workspace = topk_gather_workspace_.GetView({rows, packed_width});
    Tensor gathered = gathered_topk_packed_.GetView({rows, tp_size * packed_width});
    std::vector<Tensor> inputs{local_packed, workspace};
    std::vector<Tensor> outputs{gathered};
    STATUS_CHECK_RETURN(communicator->AllGather(inputs, outputs));
    packed_candidates = &gathered_topk_packed_;
  }

  error = InvokeDFlashMergePackedTopK(packed_candidates->GetPtr<void>(), unary_logits.GetPtr<float>(),
                                      candidate_ids.GetPtr<uint32_t>(), static_cast<int>(rows),
                                      static_cast<int>(tp_size * top_k), static_cast<int>(tp_size * packed_width),
                                      static_cast<int>(top_k), context_->device->GetPrimaryComputeStream().Get());
  if (error != hipSuccess) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("DFlash2 global top-k merge launch failed: {}", hipGetErrorString(error)));
  }
  return Status();
#else
  static_cast<void>(hidden_states);
  static_cast<void>(candidate_ids);
  static_cast<void>(unary_logits);
  return Status(RET_RUNTIME_FAILED,
                "DFlash2 target LM-head candidate selection is currently implemented only for DCU");
#endif
}

Status DFlashRuntime::MaterializeTargetContext(const std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs) {
#ifdef ENABLE_DCU
  // The first correctness path deliberately rejects batching. This preserves
  // exact packed-row/allocator-slot correspondence while the multi-request
  // gather kernel is added, instead of silently writing another request's KV.
  if (reqs.size() != 1) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 correctness path currently requires max_batch_size=1");
  }
  Tensor* captured = target_base_model_->GetDFlashTargetHiddenStates();
  if (captured == nullptr || captured->shape.size() != 2) {
    return Status(RET_RUNTIME_FAILED, "DFlash2 target hidden capture is unavailable");
  }
  auto target_input = target_forwarding_context_->GetModelInput();
  if (target_input->input_offset_list_uint64.size() != 2 || target_input->input_prefix_list_uint64.size() != 2) {
    return Status(RET_RUNTIME_FAILED, "DFlash2 target packed metadata is invalid");
  }
  const size_t rows = target_input->input_offset_list_uint64[1];
  const size_t prefix = target_input->input_prefix_list_uint64[1];
  if (prefix > rows) {
    return Status(RET_RUNTIME_FAILED, fmt::format("DFlash2 target prefix {} exceeds packed rows {}", prefix, rows));
  }
  // input_offset_list stores the full logical sequence length, while the
  // captured target tensor contains only the rows computed by this forward.
  // They differ during split/chunked prefill, where prefix rows already have
  // KV state and only [prefix, rows) is forwarded through the target model.
  const size_t forwarded_rows = rows - prefix;
  size_t commit_rows = forwarded_rows;
  if (reqs[0]->infer_stage == InferStage::kDecode) {
    commit_rows = std::min(forwarded_rows, reqs[0]->spec_state.accepted_tokens.size() + 1);
  }
  if (commit_rows == 0) return Status();
  if (captured->shape[0] < commit_rows) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("DFlash2 captured target rows are incomplete: captured_rows={}, "
                              "commit_rows={}, packed_rows={}, prefix={}, infer_stage={}, accepted_tokens={}",
                              captured->shape[0], commit_rows, rows, prefix, static_cast<int>(reqs[0]->infer_stage),
                              reqs[0]->spec_state.accepted_tokens.size()));
  }

  const size_t block_tokens = runtime_config_.attn_backend_config.block_token_num;
  const size_t attn_tp_size = runtime_config_.parallel_basic_config.attn_tensor_parallel_size;
  const size_t attn_dp_rank_id = static_cast<size_t>(target_forwarding_context_->GetCurrentRank()) % attn_tp_size;
  const size_t blocks_base_id = reqs[0]
                                    ->block_allocator_manager->GetBlockAllocatorGroup(reqs[0]->attn_dp_group_id)
                                    ->GetDeviceBlockAllocator(attn_dp_rank_id)
                                    ->GetBlocksBaseId();
  auto& stream = context_->device->GetPrimaryComputeStream();
  if (context_metadata_upload_pending_) {
    if (!EventQuery(context_metadata_upload_event_)) {
      EventSynchronize(context_metadata_upload_event_);
    }
    context_metadata_upload_pending_ = false;
  }
  if (commit_rows > context_positions_host_.shape[0] || commit_rows > context_slots_host_.shape[0]) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("DFlash2 target context rows {} exceed host metadata capacity {}", commit_rows,
                              context_positions_host_.shape[0]));
  }
  int64_t* positions = context_positions_host_.GetPtr<int64_t>();
  int64_t* slots = context_slots_host_.GetPtr<int64_t>();
  for (size_t i = 0; i < commit_rows; ++i) {
    const size_t position = prefix + i;
    const size_t logical_block = position / block_tokens;
    if (logical_block >= reqs[0]->kv_cache_blocks.size()) {
      return Status(RET_RUNTIME_FAILED, "DFlash2 target KV block table is too short");
    }
    positions[i] = static_cast<int64_t>(position);
    const size_t global_block_id = reqs[0]->kv_cache_blocks[logical_block];
    if (global_block_id < blocks_base_id) {
      return Status(RET_RUNTIME_FAILED, "DFlash2 target KV block id precedes allocator base id");
    }
    // kv_cache_blocks stores allocator-global ids.  The cache base pointer used
    // by the scatter kernel starts at this rank's allocator base, so its block
    // coordinate must be rank-local, just like AppendFlatKVCacheBlkIds().
    slots[i] = static_cast<int64_t>(global_block_id - blocks_base_id) * static_cast<int64_t>(block_tokens) +
               static_cast<int64_t>(position % block_tokens);
  }
  auto* standard = forwarding_context_.GetModelInput()->shared_attention_meta->GetStandard();
  void** cache_ptrs = standard->layer_kv_cache_ptr.GetPtr<void*>();
  const size_t tp_size = runtime_config_.parallel_basic_config.tensor_parallel_size;
  const size_t local_kv_heads = config_.num_key_value_heads / tp_size;
  const size_t local_kv_width = local_kv_heads * config_.head_dim;
  const size_t target_features = config_.target_layer_ids.size() * config_.hidden_size;
  const size_t physical_stride_elements =
      cache_layout_->GetBlockCacheLayout("kv-cache")->GetBlockCacheSize() / sizeof(uint16_t);
  const size_t chunk_capacity = context_positions_.shape[0];
  for (size_t row_begin = 0; row_begin < commit_rows; row_begin += chunk_capacity) {
    const size_t chunk_rows = std::min(chunk_capacity, commit_rows - row_begin);
    Tensor pos = context_positions_.GetView({chunk_rows});
    Tensor slot = context_slots_.GetView({chunk_rows});
    MemcpyAsync(pos.GetPtr<void>(), positions + row_begin, chunk_rows * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE, stream);
    MemcpyAsync(slot.GetPtr<void>(), slots + row_begin, chunk_rows * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE, stream);
    EventRecord(context_metadata_upload_event_, stream);
    context_metadata_upload_pending_ = true;

    Tensor target_view = captured->GetView({chunk_rows, target_features}, row_begin * target_features);
    Tensor projected = context_projected_.GetView({chunk_rows, config_.hidden_size});
    Tensor hidden = context_hidden_.GetView({chunk_rows, config_.hidden_size});
    STATUS_CHECK_RETURN(backbone_->ProjectTargetHidden(target_view, projected, hidden));

    Tensor stacked_kv = context_kv_.GetView({chunk_rows, config_.num_hidden_layers * 2 * local_kv_width});
    STATUS_CHECK_RETURN(backbone_->ProjectContextKv(hidden, pos, stacked_kv, forwarding_context_));
    for (size_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
      const hipError_t error = InvokeDFlashScatterStackedContextKv(
          stacked_kv.GetPtr<void>(), layer, config_.num_hidden_layers, cache_ptrs[1 + 2 * layer],
          cache_ptrs[2 + 2 * layer], slot.GetPtr<int64_t>(), chunk_rows, local_kv_heads, config_.head_dim, block_tokens,
          physical_stride_elements, stream.Get());
      if (error != hipSuccess) {
        return Status(RET_RUNTIME_FAILED,
                      fmt::format("DFlash2 context KV scatter launch failed at layer {}: {}", layer,
                                  hipGetErrorString(error)));
      }
    }
  }
  return Status();
#else
  static_cast<void>(reqs);
  return Status(RET_RUNTIME_FAILED, "DFlash2 target context materialization is currently implemented only for DCU");
#endif
}

}  // namespace ksana_llm
