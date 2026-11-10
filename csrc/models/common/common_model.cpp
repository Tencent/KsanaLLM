/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/common/common_model.h"
#ifdef ENABLE_KUNLUN
#  include "device/kunlun/kunlun_device_context_impl.h"
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#endif

#include <algorithm>
#include <cstdlib>

#include <memory>
#include <vector>

#ifdef ENABLE_KUNLUN
#  include <cuda_runtime.h>
#  include "device/device_context.h"
#  include "runtime/fast_path_controller.h"
#endif

#include "device/common_device.h"
#include "device/device_types.h"
#include "fmt/core.h"
#include "profiler/profile_event.h"
#include "profiler/timer.h"
#include "runtime/infer_stage.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/request.h"
#include "utils/singleton.h"
#include "utils/string_utils.h"

#ifdef ENABLE_CUDA
#  include "layers/nvidia/replace_last_token.h"
#endif

#include "layers/assemble_tokens_hidden_layer.h"
#include "layers/cast_layer.h"
#include "layers/emb_lookup_layer.h"
#include "layers/gather_first_dim_layer.h"
#include "layers/input_refit_layer.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "modules/basic/mhc.h"

namespace ksana_llm {

CommonModel::CommonModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context) {
  base_model_config_ = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  runtime_config_ = runtime_config;
  context_ = context;
  rank_ = rank;
  GetBufferManager()->SetRank(rank_);

  KLLM_LOG_DEBUG << "Working mode info, is_standalone:" << context_->global->IsStandalone()
                 << ", is_distributed_master:" << context_->global->IsDistributedMaster();
}

CommonModel::~CommonModel() {
#ifdef ENABLE_KUNLUN
  for (auto& kv : decode_graph_execs_) {
    if (kv.second) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(kv.second));
  }
  decode_graph_execs_.clear();
#endif
}

void CommonModel::InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight,
                                std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  prefix_caching_enabled_ = runtime_config_.enable_prefix_caching;
  speculative_decoding_enabled_ = runtime_config_.enable_speculative_decoding;

#ifdef ENABLE_KUNLUN
  xpu_graph_enabled_ = runtime_config_.enable_cuda_graph;
  cuda_graph_bs_ = runtime_config_.cuda_graph_bs;
  if (xpu_graph_enabled_ && std::getenv("DISABLE_XPU_GRAPH") != nullptr) {
    KLLM_LOG_WARNING << "[XPU Graph] disabled by DISABLE_XPU_GRAPH=1; running eager decode.";
    xpu_graph_enabled_ = false;
  }
  if (xpu_graph_enabled_) {
    std::string bs_str;
    for (size_t i = 0; i < cuda_graph_bs_.size(); ++i) {
      bs_str += std::to_string(cuda_graph_bs_[i]);
      if (i + 1 < cuda_graph_bs_.size()) bs_str += ",";
    }
    KLLM_LOG_INFO << "[XPU Graph] enabled, bs=[" << bs_str << "]";
  }
#endif

  size_t free_device_mem_before_init, free_device_mem_after_init, total_device_mem;
  MemGetInfo(&free_device_mem_before_init, &total_device_mem);

  Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline_config_);

  Singleton<Environment>::GetInstance()->GetExpertParallelConfig(expert_parallel_config_);
  model_run_config_ = model_run_config;

  // Init expert_local_rank
  expert_parallel_config_.local_expert_rank = rank_;
  Singleton<Environment>::GetInstance()->SetExpertParallelConfig(expert_parallel_config_);

  model_buffers_.Init(context_, rank_, runtime_config_, GetBufferManager());

  {
    // Initialize all forwarding contexts in the buffer
    forwarding_context_ = std::make_unique<ForwardingContext>();
    forwarding_context_->Init(context_, rank_, runtime_config_, pipeline_config_, model_buffers_.buffers_.get(),
                              GetBufferManager(), block_cache_layout);
    KLLM_LOG_DEBUG << "Initialized forwarding context buffer.";

    // Allow model subclasses to inject a model-specific AttentionMetaCreator.
    // 所有已分配槽位都要换（含投机草稿槽），否则草稿 forward 会用通用 creator 建出
    // 与该模型 kernel 不匹配的 attention meta。
    for (size_t slot = 0; slot < ForwardingContext::kModelInputSlotCount; ++slot) {
      auto& slot_model_input = forwarding_context_->GetModelInput(slot);
      if (slot_model_input == nullptr) {
        continue;
      }
      auto creator_config = slot_model_input->GetCreatorConfig();
      creator_config.is_speculative_draft = (slot == ForwardingContext::kDraftModelInputSlot);
      auto custom_creator = CreateCustomAttentionMetaCreator(creator_config);
      if (custom_creator) {
        slot_model_input->ReplaceAttentionMetaCreator(std::move(custom_creator));
      }
    }
  }

  int layer_num_on_node = pipeline_config_.upper_layer_idx - pipeline_config_.lower_layer_idx + 1;
  if (pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(base_model_config_->num_layer)) {
    layer_num_on_node += pipeline_config_.upper_nextn_layer_idx - pipeline_config_.lower_nextn_layer_idx + 1;
  }

  const int hidden_units = base_model_config_->size_per_head * base_model_config_->head_num;

  BlockManagerConfig block_manager_config;
  STATUS_CHECK_FAILURE(Singleton<Environment>::GetInstance()->GetBlockManagerConfig(block_manager_config));

  // Initialize instances for each layer.
  layer_creation_context_.Init(base_weight, context_, rank_, pipeline_config_, runtime_config_, GetBufferManager());

  emb_lookup_layer_ = std::make_shared<EmbLookupLayer>();
  if (model_run_config_.position_encoding == PositionEncoding::LEARNED_ABSOLUTE) {
    Tensor position_weight = base_weight->GetModelWeights("model.embed_positions.weight");
    // The 4th/5th Init params are the position table's row count (pos_num) and hidden dim (pos_hidden),
    // consumed by Kunlun only (NVIDIA ignores both); both are validated below against the model config.
    KLLM_CHECK_WITH_INFO(position_weight.shape[1] == static_cast<size_t>(hidden_units),
                         fmt::format("EmbLookupLayer: position_weight hidden dim ({}) must equal model "
                                     "hidden_units ({}).",
                                     position_weight.shape[1], hidden_units));
    KLLM_CHECK_WITH_INFO(
        position_weight.shape[0] == static_cast<size_t>(base_model_config_->max_position_embeddings),
        fmt::format("EmbLookupLayer: position_weight row count ({}) must equal max_position_embeddings ({}).",
                    position_weight.shape[0], base_model_config_->max_position_embeddings));
    emb_lookup_layer_->Init({model_run_config_.use_emb_scale, model_run_config_.emb_scale,
                             position_weight.GetPtr<void>(), position_weight.shape[0], position_weight.shape[1]},
                            runtime_config_, context_, rank_);
  } else {
    emb_lookup_layer_->Init({model_run_config_.use_emb_scale, model_run_config_.emb_scale}, runtime_config_, context_,
                            rank_);
  }

  cpu_emb_lookup_layer_ = std::make_shared<CpuEmbLookupLayer>();
  cpu_emb_lookup_layer_->Init({}, runtime_config_, context_, rank_);

  assemble_tokens_hidden_layer_ = std::make_shared<AssembleTokensHiddenLayer>();
  assemble_tokens_hidden_layer_->Init({}, runtime_config_, context_, rank_);

  cast_layer_ = std::make_shared<CastLayer>();
  cast_layer_->Init({}, runtime_config_, context_, rank_);

  input_refit_layer_ = std::make_shared<InputRefitLayer>();
  input_refit_layer_->Init({}, runtime_config_, context_, rank_);

  if (runtime_config_.embed_tokens_use_cpu) {
    DataType input_data_type = TYPE_INT32;
    size_t max_token_num = runtime_config_.max_step_token_num;
    cpu_input_tokens_tensor_ = Tensor(MemoryLocation::LOCATION_HOST, input_data_type, {max_token_num});
    cpu_tokens_emb_tensor_ = Tensor(MemoryLocation::LOCATION_HOST, input_data_type, {max_token_num * hidden_units});
  }

  KLLM_LOG_DEBUG << "Total buffer tensors memory used: " << (GetBufferTensorsMemoryUsed() >> 20) << " MB";

  ModelCreationConfig model_creation_config;
  model_creation_config.layernorm_config.layernorm_eps = base_model_config_->layernorm_eps;

  // Flash Attention requires the input shape to match the actual token length.
  // When dealing with prefix_cache or speculative decoding, it is necessary to
  // first fill in the missing parts
  // NOTE(jinxcwu) 只有qwen2/2.5/3-vl模型使用mrope，有mrope_section字段的内容
  if (!base_model_config_->rope_scaling_factor_config.mrope_section.empty()) {
    mrotary_section_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {3});
    MemcpyAsync(mrotary_section_tensor_.GetPtr<void>(),
                base_model_config_->rope_scaling_factor_config.mrope_section.data(), 3 * sizeof(int),
                MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  }
  if (base_model_config_->type == "arc_hunyuan_video") {
    xdrotary_section_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {4});
    MemcpyAsync(xdrotary_section_tensor_.GetPtr<void>(),
                base_model_config_->rope_scaling_factor_config.xdrope_section.data(), 4 * sizeof(int),
                MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  }
  bool reuse_prefix_config = prefix_caching_enabled_ || speculative_decoding_enabled_;
  model_creation_config.Init(runtime_config_, context_, model_buffers_.cos_sin_cache_tensor_,
                             model_buffers_.compress_cos_sin_cache_tensor_, model_run_config_.position_encoding,
                             reuse_prefix_config, layer_num_on_node, mrotary_section_tensor_.GetPtr<const int>(false),
                             xdrotary_section_tensor_.GetPtr<const int>(false));

  // create matmul layer
  CreateLayers(layer_creation_context_, model_creation_config);

  if (context_->global->IsSamplingNode()) {
    lm_head_ = std::make_shared<Linear>("lm_head.weight", layer_creation_context_,
                                        model_creation_config.attn_config.layer_info.quant_backend);
    if (model_run_config_.layernorm_position == LayerNormPosition::PRE_NORM) {
      lm_head_prenorm_ =
          std::make_shared<Layernorm>("model.norm.weight", base_model_config_->layernorm_eps, layer_creation_context_,
                                      model_run_config_.norm_type == NormType::RMSNORM ? "rmsnorm" : "layernorm");
    }

    gather_first_dim_layer_ = std::make_unique<GatherFirstDimLayer>();
    gather_first_dim_layer_->Init({}, runtime_config_, context_, rank_);
  }

  MemGetInfo(&free_device_mem_after_init, &total_device_mem);
  KLLM_LOG_INFO << "rank=" << rank_ << ": BufferManager used "
                << GetBufferManager()->GetBufferTensorsMemoryUsed() / (1024 * 1024)
                << "MB, total_device_mem=" << total_device_mem / (1024 * 1024)
                << "MB, free_device_mem_before_init=" << free_device_mem_before_init / (1024 * 1024)
                << "MB, free_device_mem_after_init=" << free_device_mem_after_init / (1024 * 1024) << "MB";
}

float* CommonModel::GetLogitsPtr() {
  return forwarding_context_->GetModelOutput()->logits_tensor.template GetPtr<float>(false);
}

void CommonModel::SetInflightResourceManager(InflightResourceManager* mgr) {
  if (forwarding_context_) {
    forwarding_context_->SetInflightResourceManager(mgr);
  }
}

ForwardingContext* CommonModel::GetForwardingContext() { return forwarding_context_.get(); }

void CommonModel::SaveNextStepHiddenBuffer(ForwardingContext& forwarding_context) {
  if (forwarding_context.GetForwardingBuffers()->HasExternalNextStepHiddenBuffer()) {
    if (model_run_config_.return_hidden_states_before_norm) {
      std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
      auto& next_step_hidden_tensor = forwarding_context.GetForwardingBuffers()->GetNextStepHiddenBuffer()[0];
      next_step_hidden_tensor.shape = residual_buffer[0].shape;
      next_step_hidden_tensor.dtype = residual_buffer[0].dtype;
      MemcpyAsync(next_step_hidden_tensor.template GetPtr<void>(), residual_buffer[0].template GetPtr<void>(),
                  residual_buffer[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                  context_->device->GetPrimaryComputeStream());
    }
  }
}

Status CommonModel::SaveNextStepNormedHiddenBuffer(ForwardingContext& forwarding_context) {
  if (forwarding_context.GetForwardingBuffers()->HasExternalNextStepHiddenBuffer()) {
    if (!model_run_config_.return_hidden_states_before_norm) {
      std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
      auto& next_step_hidden_tensor = forwarding_context.GetForwardingBuffers()->GetNextStepHiddenBuffer()[0];
      next_step_hidden_tensor.shape = residual_buffer[0].shape;
      next_step_hidden_tensor.dtype = residual_buffer[0].dtype;
      size_t byte_offset = 0;
#ifdef ENABLE_KUNLUN
      const size_t row_offset = forwarding_context.GetModelInput()->mtp_hidden_row_offset;
      next_step_hidden_tensor.shape[0] += row_offset;
      byte_offset = row_offset * residual_buffer[0].shape[1] * GetTypeSize(residual_buffer[0].dtype);
#endif
#ifdef ENABLE_KUNLUN
      // Kernel copy, not DMA: the source row block is reused by the following head/next-step
      // kernels, and xpu_memcpy_async is not ordered with kernel launches (CopyLayer and the
      // MLA qa-save path use XpuCopy for the same reason).
      if (residual_buffer[0].dtype == TYPE_BF16) {
        auto* copy_ctx = static_cast<xpytorch::xpu::api::Context*>(
            context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));
        auto* dst = reinterpret_cast<bfloat16*>(next_step_hidden_tensor.GetPtr<uint8_t>() + byte_offset);
        const int64_t elems = static_cast<int64_t>(residual_buffer[0].GetElementNumber());
        const int copy_rc = XpuCopy<bfloat16>(copy_ctx, residual_buffer[0].GetPtr<bfloat16>(), dst, elems);
        if (copy_rc != 0) {
          // The NextN draft reads this buffer, so silently continuing would feed it a stale or uninitialized row
          // block and surface later as unexplained output drift.
          return Status(RET_RUNTIME_FAILED, fmt::format("NextN hidden copy failed, ret={}, elems={}, row_offset={}",
                                                       copy_rc, elems, row_offset));
        }
        return Status();
      }
#endif
      MemcpyAsync(next_step_hidden_tensor.GetPtr<uint8_t>() + byte_offset, residual_buffer[0].template GetPtr<void>(),
                  residual_buffer[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                  context_->device->GetPrimaryComputeStream());
    }
  }
  return Status();
}

Status CommonModel::LmHeadPost(ForwardingContext& forwarding_context,
                               std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                               std::vector<ForwardRequest>& forward_reqs, bool assemble_already_done,
                               std::vector<Tensor>& hidden_buffer_tensors_0) {
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);

  if (!assemble_already_done) {
#ifdef ENABLE_CUDA
    const Tensor& logits_idx = forwarding_context.GetModelInput()->logits_idx_uint64_tensor;
    if (logits_idx.GetElementNumber() == 0) {
      // PCP: a CP rank that does not own this step's sampled position legitimately has zero accepted
      // tokens here (ModelInput::PrepareInputIds only registers a logits row on cp_rank 0). Every
      // other caller of AssembleTokensHiddenLayer always has at least one accepted token, so its
      // kernel is not guaranteed to handle batch_size == 0 -- skip the launch and produce the
      // (correctly empty) output shape by hand instead of exercising that untested path.
      hidden_buffer_tensors_0[0].shape = {0, residual_buffer[0].shape[1]};
      hidden_buffer_tensors_0[0].dtype = residual_buffer[0].dtype;
    } else {
      auto* typed = static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get());
      STATUS_CHECK_RETURN(typed->Forward(&residual_buffer[0], &logits_idx, &hidden_buffer_tensors_0[0]));
    }
#elif defined(ENABLE_ACL)
    STATUS_CHECK_RETURN(static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get())
                            ->Forward(&residual_buffer[0], &forwarding_context.GetModelInput()->last_token_index_tensor,
                                      &hidden_buffer_tensors_0[0]));
#elif defined(ENABLE_KUNLUN)
    auto* typed = static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get());
    STATUS_CHECK_RETURN(typed->Forward(&residual_buffer[0],
                                       &forwarding_context.GetModelInput()->logits_idx_uint64_tensor,
                                       &hidden_buffer_tensors_0[0]));
#endif
  }

  PROFILE_EVENT_SCOPE(CommonModel_LmHead_, "CommonModel_LmHead", forwarding_context.GetCurrentRank());

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
  if (forwarding_context.GetModelCommunicator() && runtime_config_.enable_full_shared_expert) {
    forwarding_context.GetModelCommunicator()->ReduceSum(hidden_buffer_tensors_0, hidden_buffer_tensors_1,
                                                         is_multi_token_forward, /*use_custom*/ false);
    std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  }

  STATUS_CHECK_RETURN(lm_head_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));
  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!context_->global->IsRunContextDecodeAndDecodeSerially() && !forwarding_context.IsGraphCapturing()) {
    EventRecord(forwarding_context.GetModelOutput()->compute_ready_event, context_->device->GetPrimaryComputeStream());
    StreamWaitEvent(context_->device->GetCommStream(), forwarding_context.GetModelOutput()->compute_ready_event);
  }

  if (forwarding_context.GetModelCommunicator()) {
    forwarding_context.GetModelCommunicator()->AllGather({hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]},
                                                         hidden_buffer_tensors_0);
  }

  if (is_multi_token_forward) {
    if (UpdateResponse(forward_reqs, hidden_buffer_tensors_0[0], "logits")) {
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
      return Status();
    }
  }

  PROFILE_EVENT_SCOPE(CommonModel_Cast_, fmt::format("CommonModel_Cast"), forwarding_context.GetCurrentRank());
  forwarding_context.UpdateAfterForward(forward_reqs);
  std::vector<Tensor> logits_buffer{forwarding_context.GetModelOutput()->logits_tensor};
  const auto& fs = forwarding_context.GetAttentionForwardContext().forward_shape;
  auto* typed_cast_layer = static_cast<CastLayer*>(cast_layer_.get());
  STATUS_CHECK_RETURN(
      typed_cast_layer->Forward(&hidden_buffer_tensors_0[0], fs.shape[0], fs.shape[1], fs.shape[2], &logits_buffer[0]));

#ifndef ENABLE_CUDA
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
#endif
  return Status();
}

void CommonModel::SetForwardProfileMetrics(ProfileMetrics* pm, ForwardPerfMetrics* current) {
  if (forwarding_context_) {
    forwarding_context_->profile_metrics = pm;
    forwarding_context_->current_forward_metrics = current;
  }
}

void CommonModel::SetModelPerfTensorSaveContext(const ModelPerfTensorSaveContext& context) {
  if (forwarding_context_) forwarding_context_->SetModelPerfTensorSaveContext(context);
}

Status CommonModel::EmbedTokensUseCpu(Tensor& embedding_weight, std::vector<ForwardRequest>& forward_reqs,
                                      ForwardingContext& forwarding_context, Tensor& emb_output) {
  void* input_tokens_ptr = cpu_input_tokens_tensor_.GetPtr<void>();
  memcpy(input_tokens_ptr, forwarding_context.GetModelInput()->input_ids_cpu.data(),
         forwarding_context.GetModelInput()->input_ids_cpu.size() * sizeof(int));
  cpu_input_tokens_tensor_.shape = {forwarding_context.GetModelInput()->input_ids_cpu.size()};

  auto* typed = static_cast<CpuEmbLookupLayer*>(cpu_emb_lookup_layer_.get());
  typed->Forward(&cpu_input_tokens_tensor_, &cpu_tokens_emb_tensor_, &embedding_weight, &emb_output);
  return Status();
}

Status CommonModel::EmbedTokensUseGpu(Tensor& embedding_weight, ForwardingContext& forwarding_context,
                                      Tensor& emb_output) {
  // Cross-stream waits cannot be recorded into ModeRelaxed graphs; replay re-arms them.
  if (!forwarding_context.IsGraphCapturing()) {
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), forwarding_context.GetModelInput()->input_ids_event);
    if (model_run_config_.emb_lookup_use_rotary_embedding_pos) {
      StreamWaitEvent(context_->device->GetPrimaryComputeStream(),
                      forwarding_context.GetModelInput()->rotary_embedding_event);
    }
  }

  KLLM_LOG_DEBUG << "CommonModel::EmbedTokensUseGpu before emb emb_output.shape:" << Vector2Str(emb_output.shape);
  auto* typed_emb = static_cast<EmbLookupLayer*>(emb_lookup_layer_.get());
  if (model_run_config_.emb_lookup_use_rotary_embedding_pos) {
    // NOTE(zhongzhicao): steps 取共享 attention meta 的 rotary_embedding_pos 整段视图，而非
    // flash_meta->rotary_embedding_pos（后者仅为 prefill 视图）。该共享 tensor 的 base 指向偏移 0，
    // shape[0] 在 BuildAttentionMetas 之后已累加为本 step 写入的总 token 数（顺序为 prefill 在前、
    // decode 在后），恰好是 [0, token_num) 视图。flash_meta 视图在纯 decode step 为空/悬空，会导致
    // warmup 的 DECODE 阶段 index_select 读到空指针（[INVALID-MEMORY]）。对纯 prefill step，该整段
    // 视图与原 flash_meta 视图完全一致（同 base、同长度），因此不改变 prefill 的原有行为，
    // 仅为保证 warmup（含 decode）通过。
    auto& shared_rotary_embedding_pos =
        forwarding_context.GetModelInput()->shared_attention_meta->GetStandard()->rotary_embedding_pos;
    STATUS_CHECK_RETURN(typed_emb->Forward(&forwarding_context.GetModelInput()->input_ids,
                                           &forwarding_context.GetModelInput()->input_offset_uint64_tensor,
                                           &forwarding_context.GetModelInput()->input_prefix_uint64_tensor,
                                           &embedding_weight, &emb_output, &shared_rotary_embedding_pos));
    KLLM_LOG_DEBUG << "CommonModel::EmbedTokensUseGpu after emb emb_output.shape:" << Vector2Str(emb_output.shape);
  } else {
    STATUS_CHECK_RETURN(typed_emb->Forward(
        &forwarding_context.GetModelInput()->input_ids, &forwarding_context.GetModelInput()->input_offset_uint64_tensor,
        &forwarding_context.GetModelInput()->input_prefix_uint64_tensor, &embedding_weight, &emb_output));
    KLLM_LOG_DEBUG << "CommonModel::EmbedTokensUseGpu after emb emb_output.shape:" << Vector2Str(emb_output.shape);
  }

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!context_->global->IsRunContextDecodeAndDecodeSerially() && !forwarding_context.IsGraphCapturing()) {
    EventRecord(forwarding_context.GetModelOutput()->compute_ready_event, context_->device->GetPrimaryComputeStream());
    StreamWaitEvent(context_->device->GetCommStream(), forwarding_context.GetModelOutput()->compute_ready_event);
  }

  if (forwarding_context.GetModelCommunicator()) {
    CREATE_BUFFER_SCOPE(shared_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);
    std::vector<Tensor> emb_output_tensors{emb_output};
    forwarding_context.GetModelCommunicator()->AllGather({emb_output, shared_buffer_tensors[0]}, emb_output_tensors);
    emb_output = emb_output_tensors[0];
  }
  return Status();
}

bool CommonModel::UpdateResponse(std::vector<ForwardRequest>& forward_reqs, Tensor& output, const std::string& stage) {
  bool ret = true;
  int req_offset = 0;
  for (ForwardRequest& req : forward_reqs) {
    int output_token_num = req.forwarding_tokens->size();
    if (!req.request_target) {
      ret = false;
      continue;
    }
    const auto it = req.request_target->find(stage);
    if (it == req.request_target->end()) {
      ret = false;
      continue;
    } else if (it->second.token_reduce_mode != TokenReduceMode::GATHER_ALL) {
      // GATHER_TOKEN_ID for "logits"
      ret = false;
      continue;
    }
    // Determine whether to exit early
    ret &= req.request_target->size() == req.response->size();
    if (rank_ != 0) continue;
    int output_len = 0;
    std::vector<std::pair<int, int>> slice_pos = it->second.slice_pos;
    // If specific token IDs are provided, add their positions to slice_pos.
    if (it->second.token_id.size() != 0) {
      std::set<int> token_id_set(it->second.token_id.begin(), it->second.token_id.end());
      for (int i = 0; i < output_token_num; i++) {
        if (token_id_set.count(req.forwarding_tokens->at(i)) > 0) {
          slice_pos.push_back({i, i});
        }
      }
    }
    // Calculate the total output length based on slice positions.
    for (auto [l, r] : slice_pos) {
      output_len += r - l + 1;
    }
    // Calculate the size of each chunk based on the output tensor's data type and shape.
    size_t chunk_size = GetTypeSize(output.dtype) * output.shape[1];
    // Update the response tensor with the sliced data.
    PythonTensor& ret_tensor = (*req.response)[stage];
    ret_tensor.shape = {static_cast<size_t>(output_len), output.shape[1]};
    ret_tensor.dtype = GetTypeString(output.dtype);
    ret_tensor.data.resize(output_len * chunk_size);
    if (stage == "logits") {
      // Update slice_pos as {[0, output_len - 1]} to skip cutting.
      slice_pos = {{0, output_len - 1}};
      output_token_num = output_len;
    }
    req_offset += output_token_num;
    output_len = 0;
    // Copy data from the output tensor to the output_data buffer based on slice positions.
    for (auto [l, r] : slice_pos) {
      MemcpyAsync(ret_tensor.data.data() + output_len * chunk_size,
                  output.GetPtr<void>() + (req_offset - output_token_num + l) * chunk_size, (r - l + 1) * chunk_size,
                  MEMCPY_DEVICE_TO_HOST, context_->device->GetPrimaryComputeStream());
      output_len += r - l + 1;
    }
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }
  return ret;
}

std::vector<Tensor>& CommonModel::GetHiddenUnitBufferTensors(ForwardingContext& forwarding_context) {
#ifdef ENABLE_ACL
  if (forwarding_context.GetModelInput()->infer_stage == InferStage::kContext) {
    return distributed_device_buffer_prefill_;
  } else {
#endif
    return distributed_device_buffer_;
#ifdef ENABLE_ACL
  }
#endif
}

void CommonModel::SetHiddenUnitBufferTensors(HiddenUnitDeviceBuffer* const hidden_unit) {
#ifdef ENABLE_ACL
  if (forwarding_context.GetModelInput()->infer_stage == InferStage::kContext) {
    distributed_device_buffer_prefill_ = {hidden_unit->prefill_tensor};
  } else {
#endif
    distributed_device_buffer_ = {hidden_unit->tensor};
#ifdef ENABLE_ACL
  }
#endif
}

Status CommonModel::PrepareModelInputGpu(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode,
                                         size_t model_input_slot) {
  forwarding_context_->PrepareModelInputGpu(forward_reqs, run_mode, model_input_slot);
  return Status();
}

void CommonModel::GetCurBatchPairs(size_t model_input_slot, const int64_t** out_pairs_dev, int* out_batch_size) {
  if (out_pairs_dev) {
    *out_pairs_dev = nullptr;
  }
  if (out_batch_size) {
    *out_batch_size = 0;
  }
  if (forwarding_context_ == nullptr || model_input_slot > 1) {
    return;
  }
  auto& mi = forwarding_context_->GetModelInput(model_input_slot);
  if (mi == nullptr || mi->cur_batch_pairs_tensor.shape.empty()) {
    return;
  }
  const int64_t total_elems = static_cast<int64_t>(mi->cur_batch_pairs_tensor.shape[0]);
  if (total_elems <= 0 || (total_elems & 1) != 0) {
    return;
  }
  if (out_pairs_dev) {
    *out_pairs_dev = mi->cur_batch_pairs_tensor.GetPtr<int64_t>();
  }
  if (out_batch_size) {
    *out_batch_size = static_cast<int>(total_elems / 2);
  }
}

Status CommonModel::Forward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                            std::vector<ForwardRequest>& forward_reqs, HiddenUnitDeviceBuffer* hidden_unit,
                            RunMode run_mode, const int64_t* prev_ring_dev) {
  return Forward(base_weight, forward_reqs, hidden_unit, run_mode, /*model_input_slot=*/0, prev_ring_dev,
                 /*gpu_input_already_prepared=*/false);
}

Status CommonModel::Forward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                            std::vector<ForwardRequest>& forward_reqs, HiddenUnitDeviceBuffer* hidden_unit,
                            RunMode run_mode, size_t model_input_slot, const int64_t* prev_ring_dev,
                            bool gpu_input_already_prepared) {
  // Serialize against concurrent Forward() invocations on the same CommonModel instance.
  // Required on the sampling rank where HandleExecute (main, RunMode::kMain) and
  // HandlePostprocess -> MtpForward (RunMode::kNextN) can otherwise overlap under
  // max_pp_batch_num >= 2 and race on the shared forwarding_context_ state
  // (ModelInput / *_meta host vectors, ForwardingBuffers TensorBuffer in-use flags).
  // Released on function return, after all device kernels have been launched; H2D copies from the
  // host vectors are issued synchronously w.r.t. the host (pageable memory is staged inside
  // cudaMemcpyAsync before return), so the lock does not need to span StreamSynchronize.
  std::lock_guard<std::mutex> forward_lock(forward_mutex_);
  SetHiddenUnitBufferTensors(hidden_unit);

  time_t start_time_ms = ProfileTimer::GetCurrentTimeInMs();
  KLLM_LOG_DEBUG << "start forward, rank=" << rank_;

  PROFILE_EVENT_SCOPE(CommonModel_Forward,
                      fmt::format("CommonModel_Forward_rank{}", forwarding_context_->GetCurrentRank()),
                      forwarding_context_->GetCurrentRank());

  forwarding_context_->UpdateBeforeForward(forward_reqs, run_mode, model_input_slot, gpu_input_already_prepared);

#ifdef ENABLE_CUDA
  // build-ahead: prev_ring_dev 非空时在 Embed 前 launch ReplaceLastTokenKernel 回填 placeholder。
  if (prev_ring_dev != nullptr) {
    auto& mi = forwarding_context_->GetModelInput();
    KLLM_CHECK_WITH_INFO(mi != nullptr, "prev_ring_dev != nullptr but ModelInput is null in CommonModel::Forward.");
    KLLM_CHECK_WITH_INFO(!forward_reqs.empty(),
                         "prev_ring_dev != nullptr but forward_reqs is empty in CommonModel::Forward.");
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), mi->input_ids_event);
    PROFILE_EVENT_SCOPE(ReplaceLastToken_, fmt::format("ReplaceLastToken_slot{}", model_input_slot),
                        forwarding_context_->GetCurrentRank());
    const int pair_count = static_cast<int>(mi->cur_batch_pairs_tensor.shape[0] / 2);
    LaunchReplaceLastTokenKernel(mi->input_ids.GetPtr<int32_t>(), mi->cur_batch_pairs_tensor.GetPtr<int64_t>(),
                                 prev_ring_dev, pair_count, context_->device->GetPrimaryComputeStream().Get());
  }
#endif

#ifdef ENABLE_KUNLUN
  // Build-ahead (Phase 1): before the embedding reads input_ids, backfill the -1 placeholder in
  // the last slot with the previous step's sampled token (published in prev_ring). Enqueued on the
  // primary compute stream after waiting on input_ids_event, so it runs after this step's input_ids
  // + cur_batch_pairs H2D completed and before emb_lookup reads input_ids (same stream, FIFO). No-op
  // unless build-ahead passed the startup gate and prev_ring is set; the kernel self-guards on
  // placeholder (only -1 slots) and ring count (cold start count==0 => vacuous), so it is idempotent.
  if (FastPathController::GetInstance().IsEnabledAtStartup() && prev_ring_dev != nullptr &&
      (!context_->global->IsDistributedWorker() ||
       (run_mode == RunMode::kNextN && context_->global->IsSamplingNode()))) {
    auto& model_input = forwarding_context_->GetModelInput();
    const int64_t pair_elems = static_cast<int64_t>(model_input->cur_batch_pairs_tensor.shape[0]);
    const int64_t pair_count = pair_elems / 2;
    if (model_input->input_ids.shape[0] > 0) {
      StreamWaitEvent(context_->device->GetPrimaryComputeStream(), model_input->input_ids_event);
      auto* xpu_ctx = static_cast<xpytorch::xpu::api::Context*>(
          GetXpuKernelCtxPtr(context_->device.get(), context_->device->GetPrimaryComputeStream()));
      const int64_t ids_len = static_cast<int64_t>(model_input->input_ids.shape[0]);
      XpuReplaceLastToken(xpu_ctx, model_input->input_ids.template GetPtr<int32_t>(false),
                          model_input->cur_batch_pairs_tensor.template GetPtr<int64_t>(false), prev_ring_dev,
                          pair_count, ids_len);
    }
  }
#endif

#ifdef ENABLE_KUNLUN
  // Decode XPU graph (embed+layers+lm_head on TP=1). Prefill / profile / CPU-embed stay eager.
  // Decode-only batch: replay XPU graph. Mixed batch (prefix miss-tail prefill /
  // any multi-token req) stays eager — prefix-prefill is kFlash.
  if (!runtime_config_.is_profile_mode && xpu_graph_enabled_ && !graph_replay_disabled_ &&
      !forwarding_context_->IsModelPerfTensorSaveEnabled() &&
      forwarding_context_->GetModelInput()->multi_token_request_num == 0 && !runtime_config_.embed_tokens_use_cpu) {
    STATUS_CHECK_RETURN(DecodeForwardWithGraph(base_weight, forward_reqs, run_mode));
    time_t end_time_ms = ProfileTimer::GetCurrentTimeInMs();
    KLLM_LOG_DEBUG << "CommonModel Forward, time cost=" << end_time_ms - start_time_ms << "ms";
    return Status();
  }
#endif

  if (!context_->global->IsDistributedWorker() || (run_mode != RunMode::kMain && context_->global->IsSamplingNode())) {
    STATUS_CHECK_RETURN(LookupEmbedding(*forwarding_context_, base_weight, forward_reqs, run_mode));
  }

  forwarding_context_->SetIsForwardingLayers(true);
  Status layers_status;
  try {
    if (!runtime_config_.is_profile_mode) {
      layers_status = LayerForward(*forwarding_context_, run_mode);
    } else {
      // Used for layer forwarding performance profile
      for (size_t idx = 0; idx < g_profile_layer_forwarding_round; idx++) {
        layers_status = LayerForward(*forwarding_context_, run_mode);
        if (!layers_status.OK()) break;
      }
    }
  } catch (...) {
    forwarding_context_->SetIsForwardingLayers(false);
    throw;
  }
  forwarding_context_->SetIsForwardingLayers(false);
  STATUS_CHECK_RETURN(layers_status);

  bool save_middle_prefill_hidden = false;
  if (run_mode == RunMode::kMain && runtime_config_.mtp_step_num > 0 &&
      forwarding_context_->GetModelInput()->logits_idx_uint64_tensor.shape[0] == 0) {
    for (const auto& req : forward_reqs) {
      if (req.infer_stage == InferStage::kContext && !req.is_last_prefill_step) {
        save_middle_prefill_hidden = true;
        break;
      }
    }
  }
  if (context_->global->IsSamplingNode() &&
      (forwarding_context_->GetModelInput()->logits_idx_uint64_tensor.shape[0] != 0 || save_middle_prefill_hidden)) {
    STATUS_CHECK_RETURN(LmHead(*forwarding_context_, base_weight, forward_reqs, run_mode));
  }

  time_t end_time_ms = ProfileTimer::GetCurrentTimeInMs();
  KLLM_LOG_DEBUG << "CommonModel Forward, time cost=" << end_time_ms - start_time_ms << "ms";
  return Status();
}

Status CommonModel::LookupEmbedding(ForwardingContext& forwarding_context,
                                    std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                    std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode) {
  KLLM_LOG_DEBUG << "start lookup embedding, rank=" << rank_ << "";

  PROFILE_EVENT_SCOPE(CommonModel_LookupEmbedding, "CommonModel_LookupEmbedding", forwarding_context.GetCurrentRank());
  Tensor embedding_weight = base_weight->GetModelWeights("model.embed_tokens.weight");
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
  const bool batch_shared_active = forwarding_context.GetModelInput()->IsBatchSharedActive();

  // The initial mhc expand consumes the [t, d] embedding from hidden_buffer_1;
  // staging it there directly in the main/DSpark passes avoids the D2D copy.
  Tensor* emb_dest = &residual_buffer[0];
  if (initial_mhc_ && run_mode != RunMode::kNextN) {
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
    emb_dest = &hidden_buffer_tensors_1[0];
  }

  // Batch shared: the embedding is staged into the hidden_buffer_0 scratch buffer and
  // dedup-gathered into `emb_dest` below.
  Tensor* emb_output = emb_dest;
  if (batch_shared_active) {
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
    emb_output = &hidden_buffer_tensors_0[0];
  }

  // CPU embedding lookup
  // The output is stored in `residual_buffer` for residual connection in common
  // decoder.
  if (embedding_weight.location == MemoryLocation::LOCATION_HOST) {
    EmbedTokensUseCpu(embedding_weight, forward_reqs, forwarding_context, *emb_output);
  }

  // GPU embedding lookup
  // The output is stored in `residual_buffer` for residual connection in common
  // decoder.
  if (embedding_weight.location == MemoryLocation::LOCATION_DEVICE) {
    EmbedTokensUseGpu(embedding_weight, forwarding_context, *emb_output);
  }

  // Remove the batch shared prefix after embedding lookup
  if (batch_shared_active) {
    auto* typed_gather_first_dim_layer = static_cast<GatherFirstDimLayer*>(gather_first_dim_layer_.get());
    STATUS_CHECK_RETURN(typed_gather_first_dim_layer->Forward(
        emb_output, &forwarding_context.GetModelInput()->shared_idx_from_full_tensor, emb_dest));
  }

  // refit input needs to be processed only in the multi-token forwarding.
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  if (is_multi_token_forward && run_mode == RunMode::kMain) {
    std::vector<Tensor>& emb_tensors = forwarding_context.GetModelInput()->cpu_input_refit_tensor.emb_tensors;
    const Tensor& pos_tensor = forwarding_context.GetModelInput()->cpu_input_refit_tensor.pos_tensor;
    std::vector<const Tensor*> emb_ptrs;
    emb_ptrs.reserve(emb_tensors.size());
    for (const Tensor& t : emb_tensors) emb_ptrs.push_back(&t);
    input_refit_layer_->Forward(emb_ptrs, &pos_tensor, emb_dest);
  }

  if (initial_mhc_ && run_mode != RunMode::kNextN) {
    // Expand the [t, d] embedding to [t, hc, d]
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
    initial_mhc_->InitialForward(hidden_buffer_tensors_1, residual_buffer);
  }
  return Status();
}

Status CommonModel::LmHead(ForwardingContext& forwarding_context, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                           std::vector<ForwardRequest>& forward_reqs, RunMode run_mode) {
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);

  const bool save_next_step_hidden = forwarding_context.GetForwardingBuffers()->HasExternalNextStepHiddenBuffer();

  // save unnormed hidden result if next-step speculative decoder needs it
  if (save_next_step_hidden) {
    if (model_run_config_.return_hidden_states_before_norm) {
      auto& next_step_hidden_tensor = forwarding_context.GetForwardingBuffers()->GetNextStepHiddenBuffer()[0];
      next_step_hidden_tensor.shape = residual_buffer[0].shape;
      next_step_hidden_tensor.dtype = residual_buffer[0].dtype;
      MemcpyAsync(next_step_hidden_tensor.template GetPtr<void>(), residual_buffer[0].template GetPtr<void>(),
                  residual_buffer[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                  context_->device->GetPrimaryComputeStream());
    }
  }

  // Assemble early when there is no need to save next-step hidden and no need for request_target
  // and without shift-mHC.
  const bool assemble_early = (base_model_config_->mhc == nullptr || !base_model_config_->mhc->hc_use_shift) &&
                              (!save_next_step_hidden || model_run_config_.return_hidden_states_before_norm) &&
                              !forwarding_context.GetModelInput()->has_request_target;

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  if (assemble_early) {
    // assemble last token
    // The input is stored in `residual_buffer`.
#ifdef ENABLE_CUDA
    const Tensor& logits_idx = forwarding_context.GetModelInput()->logits_idx_uint64_tensor;
    if (logits_idx.GetElementNumber() == 0) {
      // PCP: a CP rank that does not own this step's sampled position legitimately has zero accepted
      // tokens here (ModelInput::PrepareInputIds only registers a logits row on cp_rank 0). Every
      // other caller of AssembleTokensHiddenLayer always has at least one accepted token, so its
      // kernel is not guaranteed to handle batch_size == 0 -- skip the launch and produce the
      // (correctly empty) output shape by hand instead of exercising that untested path.
      hidden_buffer_tensors_0[0].shape = {0, residual_buffer[0].shape[1]};
      hidden_buffer_tensors_0[0].dtype = residual_buffer[0].dtype;
    } else {
      auto* typed = static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get());
      STATUS_CHECK_RETURN(typed->Forward(&residual_buffer[0], &logits_idx, &hidden_buffer_tensors_0[0]));
    }
#elif defined(ENABLE_ACL)
    STATUS_CHECK_RETURN(static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get())
                            ->Forward(&residual_buffer[0], &forwarding_context.GetModelInput()->last_token_index_tensor,
                                      &hidden_buffer_tensors_0[0]));
#else
    // Kunlun / other backends: same as CUDA path (typed pointer-param style)
    auto* typed = static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get());
    STATUS_CHECK_RETURN(typed->Forward(&residual_buffer[0],
                                       &forwarding_context.GetModelInput()->logits_idx_uint64_tensor,
                                       &hidden_buffer_tensors_0[0]));
#endif
  }

  auto& input_tensors = assemble_early ? hidden_buffer_tensors_0 : residual_buffer;
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);

  // Squeeze residual_buffer from [t, hc, d] to [t, d].
  // Model-specific: the default is the learned hc_head fold, DeepSeek-V4.1 reuses the
  // shift-mHC coefficients because its checkpoint ships no hc_head weights.
  FoldHiddenBeforeLmHead(input_tensors, hidden_buffer_tensors_1, run_mode);

  if (is_multi_token_forward && run_mode == RunMode::kMain) {
    if (UpdateResponse(forward_reqs, residual_buffer[0], "transformer")) {
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
      input_refit_layer_->Clear();
      return Status();
    }
  }

  // final norm
  // Only pre norm model performs final norm.
  // Both input and output are in `residual_buffer`.
  if (run_mode != RunMode::kMain && nextn_shared_head_norm_) {
    // Use spec-specific shared_head.norm for non-main run modes (MTP/DSpark).
    nextn_shared_head_norm_->Forward(input_tensors[0], input_tensors[0]);
  } else if (lm_head_prenorm_) {
    lm_head_prenorm_->Forward(input_tensors[0], input_tensors[0]);
  }

  // Use the same save contract as NextN: Kunlun GLM stages append at their running row base.
  if (save_next_step_hidden) {
    STATUS_CHECK_RETURN(SaveNextStepNormedHiddenBuffer(forwarding_context));
  }
  if (forwarding_context.GetModelInput()->logits_idx_uint64_tensor.GetElementNumber() == 0) {
    // Split-fuse middle chunks have no sampled token. The normed rows are the NextN cache-fill input.
    return Status();
  }

  if (is_multi_token_forward && run_mode == RunMode::kMain) {
    if (UpdateResponse(forward_reqs, residual_buffer[0], "layernorm")) {
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
      input_refit_layer_->Clear();
      return Status();
    }
  }

  if (!assemble_early) {
    // assemble last token
    // The input is stored in `residual_buffer`.
#ifdef ENABLE_CUDA
    const Tensor& logits_idx = forwarding_context.GetModelInput()->logits_idx_uint64_tensor;
    if (logits_idx.GetElementNumber() == 0) {
      // PCP: see the assemble_early branch above for why this is a legitimate zero-batch case.
      hidden_buffer_tensors_0[0].shape = {0, residual_buffer[0].shape[1]};
      hidden_buffer_tensors_0[0].dtype = residual_buffer[0].dtype;
    } else {
      auto* typed = static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get());
      STATUS_CHECK_RETURN(typed->Forward(&residual_buffer[0], &logits_idx, &hidden_buffer_tensors_0[0]));
    }
#elif defined(ENABLE_ACL)
    STATUS_CHECK_RETURN(static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get())
                            ->Forward(&residual_buffer[0], &forwarding_context.GetModelInput()->last_token_index_tensor,
                                      &hidden_buffer_tensors_0[0]));
#else
    // Kunlun / other backends: same as CUDA path (typed pointer-param style)
    auto* typed = static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get());
    STATUS_CHECK_RETURN(typed->Forward(&residual_buffer[0],
                                       &forwarding_context.GetModelInput()->logits_idx_uint64_tensor,
                                       &hidden_buffer_tensors_0[0]));
#endif
  }

  // lm_head
  PROFILE_EVENT_SCOPE(CommonModel_LmHead_, "CommonModel_LmHead", forwarding_context.GetCurrentRank());

  if (forwarding_context.GetModelCommunicator() && NeedAllReduceBeforeLmHead()) {
    forwarding_context.GetModelCommunicator()->ReduceSum(hidden_buffer_tensors_0, hidden_buffer_tensors_1,
                                                         is_multi_token_forward, /*use_custom*/ false);
    std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  }

  if (run_mode != RunMode::kMain && nextn_lm_head_) {
    STATUS_CHECK_RETURN(nextn_lm_head_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));
  } else {
    STATUS_CHECK_RETURN(lm_head_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));
  }
  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!context_->global->IsRunContextDecodeAndDecodeSerially() && !forwarding_context.IsGraphCapturing()) {
    EventRecord(forwarding_context.GetModelOutput()->compute_ready_event, context_->device->GetPrimaryComputeStream());
    StreamWaitEvent(context_->device->GetCommStream(), forwarding_context.GetModelOutput()->compute_ready_event);
  }

  if (forwarding_context.GetModelCommunicator()) {
    forwarding_context.GetModelCommunicator()->AllGather({hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]},
                                                         hidden_buffer_tensors_0);
  }

  if (is_multi_token_forward && run_mode == RunMode::kMain) {
    if (UpdateResponse(forward_reqs, hidden_buffer_tensors_0[0], "logits")) {
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
      return Status();
    }
  }

  forwarding_context.UpdateAfterForward(forward_reqs, run_mode);
  if (run_mode != RunMode::kDSpark) {
    PROFILE_EVENT_SCOPE(CommonModel_Cast_, fmt::format("CommonModel_Cast"), forwarding_context.GetCurrentRank());
    std::vector<Tensor> logits_buffer{forwarding_context.GetModelOutput()->logits_tensor};
    const auto& fs = forwarding_context.GetAttentionForwardContext().forward_shape;
    auto* typed_cast_layer = static_cast<CastLayer*>(cast_layer_.get());
    STATUS_CHECK_RETURN(typed_cast_layer->Forward(&hidden_buffer_tensors_0[0], fs.shape[0], fs.shape[1], fs.shape[2],
                                                  &logits_buffer[0]));
  }

#if defined(ENABLE_KUNLUN)
  // Keep the host wait for split sub-forwards; mixed forward is ordered with sampling on the stream.
  // GLM MTP runs context/decode split sub-forwards even with the mixed switch on, so it still needs the
  // wait: the switch alone does not tell which routing this step actually took.
  const bool split_sub_forwards =
      !runtime_config_.enable_kunlun_mixed_forward ||
      (base_model_config_->type == "glm5_next" && runtime_config_.mtp_step_num > 0);
  if (split_sub_forwards && !forwarding_context.IsGraphCapturing()) {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }
#elif !defined(ENABLE_CUDA)
  if (!forwarding_context.IsGraphCapturing()) {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }
#endif
  input_refit_layer_->Clear();
  return Status();
}

Status CommonModel::ForwardHead(std::vector<ForwardRequest>& /*forward_reqs*/, size_t /*step_index*/,
                                const uint32_t* /*prev_step_tokens_dev*/) {
  // Default: no-op. Models that need per-step head correction override this.
  return Status();
}

}  // namespace ksana_llm
