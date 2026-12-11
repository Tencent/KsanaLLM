/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/common/common_model.h"
#ifdef ENABLE_KUNLUN
#  include "device/kunlun/kunlun_device_context_impl.h"
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#endif

#include <algorithm>
#include <cstdlib>

#include <limits>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef ENABLE_KUNLUN
#  include <cuda_runtime.h>
#  include "device/device_context.h"
#  include "runtime/fast_path_controller.h"
#endif

#include "device/common_device.h"
#include "device/device_types.h"
#include "fmt/core.h"
#include "kernels/prompt_score.h"
#include "profiler/profile_event.h"
#include "profiler/timer.h"
#include "runtime/infer_stage.h"
#ifdef ENABLE_DCU
#  include "device/hygon/graph/dcu_graph_eligibility.h"
#  include "device/hygon/graph/graph_executor.h"
#  include "kernels/hygon/kernel_wrapper.h"
#endif
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/request.h"
#ifdef ENABLE_CUDA
#  include <c10/cuda/CUDACachingAllocator.h>
#endif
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
#include "runtime/prompt_score.h"

namespace ksana_llm {

namespace {

#ifdef ENABLE_DCU
// Blocked prefill does not force KV writes on Hygon; dense-varlen can skip
// them only for complete one-shot prompts.
class HygonAttentionMetaCreator : public AttentionMetaCreator {
 public:
  using AttentionMetaCreator::AttentionMetaCreator;

 protected:
  bool ShouldFlashUseCache(const FlashAttentionMeta& flash_meta) const override {
    const bool requires_complete_prefill =
        config_.runtime_config.attn_backend_config.prefill_attention_mode == PrefillAttentionMode::DENSE_VARLEN;
    return ShouldFlashUseCacheForLayout(flash_meta, /*blocked_forward_requires_cache=*/false,
                                        requires_complete_prefill);
  }
};
#endif

struct PromptScorePlan {
  bool enabled{false};
  bool batch_shared{false};
  size_t output_rows{0};
  size_t hidden_rows{0};
};

Status PreparePromptScorePlan(const std::vector<ForwardRequest>& forward_reqs, RunMode run_mode,
                              bool token_id_compact_enabled, size_t tensor_parallel_size, size_t vocab_size,
                              const Tensor& compact_hidden, ModelInput& model_input, ModelOutput& model_output,
                              Stream& stream, int rank, PromptScorePlan& plan) {
  if (!token_id_compact_enabled) {
    return Status();
  }
  const auto is_compact_score = [token_id_compact_enabled](const ForwardRequest& req) {
    return req.request_target != nullptr &&
           CanUseCompactPromptScore(*req.request_target, req.sampling_config, token_id_compact_enabled,
                                    req.input_refit_embedding);
  };
  const size_t score_request_count = std::count_if(forward_reqs.begin(), forward_reqs.end(), is_compact_score);
  if (score_request_count > 0 && score_request_count != forward_reqs.size()) {
    return Status(RET_INVALID_ARGUMENT,
                  "Prompt scoring cannot share a forward batch with generation or another request target.");
  }
  if (score_request_count == 0 || run_mode != RunMode::kMain || tensor_parallel_size != 1) {
    return Status();
  }

  plan.enabled = true;
  std::vector<int32_t> target_ids;
  target_ids.reserve(model_input.prompt_score_logits_idx_list.size());
  for (const ForwardRequest& req : forward_reqs) {
    if (req.forwarding_tokens == nullptr || req.logits_custom_length == 0) {
      return Status(RET_INVALID_ARGUMENT, "Prompt scoring requires forwarding tokens and non-empty logits slices.");
    }
    const auto& target = req.request_target->at("logits");
    size_t request_rows = 0;
    for (const auto& [slice_begin, slice_end] : target.slice_pos) {
      if (slice_begin < 0 || slice_end < slice_begin) {
        return Status(RET_INVALID_ARGUMENT, "Prompt scoring received an invalid logits slice.");
      }
      for (int position = slice_begin; position <= slice_end; ++position) {
        if (static_cast<size_t>(position) >= req.forwarding_tokens->size()) {
          return Status(RET_INVALID_ARGUMENT, "Prompt scoring position has no corresponding input row.");
        }
        target_ids.push_back(PromptScoreTargetToken(*req.forwarding_tokens, position, vocab_size));
        ++request_rows;
      }
    }
    if (request_rows != req.logits_custom_length) {
      return Status(RET_INVALID_ARGUMENT, "Prompt scoring slice size does not match logits_custom_length.");
    }
  }

  plan.output_rows = target_ids.size();
  plan.hidden_rows = plan.output_rows;
  if (plan.output_rows != model_input.prompt_score_logits_idx_list.size()) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("Prompt scoring assembled {} hidden rows but received {} targets.",
                                                    model_input.prompt_score_logits_idx_list.size(), plan.output_rows));
  }
  const size_t capacity = model_output.prompt_scores_tensor.GetElementNumber();
  if (plan.output_rows == 0 || plan.output_rows > capacity) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("Prompt scoring needs {} rows, but the step capacity is {}.",
                                                    plan.output_rows, capacity));
  }

  if (model_output.prompt_score_inputs_copy_pending) {
    if (!EventQuery(model_output.prompt_score_inputs_copy_event)) {
      PROFILE_EVENT_SCOPE(PromptScoreInputsReuseWait_, "CommonModel.PromptScoreInputsReuseWait", rank);
      EventSynchronize(model_output.prompt_score_inputs_copy_event);
    }
    model_output.prompt_score_inputs_copy_pending = false;
  }

  plan.batch_shared = model_input.IsBatchSharedActive();
  std::vector<uint64_t> unique_rows;
  std::vector<int32_t> unique_target_ids;
  std::vector<int32_t> output_to_unique(plan.output_rows);
  if (plan.batch_shared) {
    std::unordered_map<uint64_t, int32_t> score_to_unique;
    score_to_unique.reserve(plan.output_rows);
    const size_t compact_rows = compact_hidden.shape.empty() ? 0 : compact_hidden.shape[0];
    for (size_t output_index = 0; output_index < plan.output_rows; ++output_index) {
      const size_t full_row = model_input.prompt_score_logits_idx_list[output_index];
      if (full_row >= model_input.full_idx_from_shared.size()) {
        return Status(RET_INVALID_ARGUMENT, "Prompt-score full row is outside the batch-shared mapping.");
      }
      const int shared_row = model_input.full_idx_from_shared[full_row];
      if (shared_row < 0 || static_cast<size_t>(shared_row) >= compact_rows) {
        return Status(RET_INVALID_ARGUMENT, "Prompt-score shared row is outside the compact hidden tensor.");
      }
      // A shared hidden row can be paired with different target tokens.
      const uint64_t score_key = (static_cast<uint64_t>(static_cast<uint32_t>(shared_row)) << 32) |
                                 static_cast<uint32_t>(target_ids[output_index]);
      const auto [it, inserted] = score_to_unique.emplace(score_key, static_cast<int32_t>(unique_rows.size()));
      if (inserted) {
        unique_rows.push_back(static_cast<uint64_t>(shared_row));
        unique_target_ids.push_back(target_ids[output_index]);
      }
      output_to_unique[output_index] = it->second;
    }
    plan.hidden_rows = unique_rows.size();
  }

  if (plan.batch_shared) {
    std::copy(unique_rows.begin(), unique_rows.end(),
              model_output.prompt_unique_row_indices_host_tensor.GetPtr<uint64_t>());
    std::copy(output_to_unique.begin(), output_to_unique.end(),
              model_output.prompt_output_to_unique_host_tensor.GetPtr<int32_t>());
  }
  const auto& compact_target_ids = plan.batch_shared ? unique_target_ids : target_ids;
  std::copy(compact_target_ids.begin(), compact_target_ids.end(),
            model_output.prompt_target_ids_host_tensor.GetPtr<int32_t>());

  MemcpyAsync(model_output.prompt_target_ids_tensor.GetPtr<void>(),
              model_output.prompt_target_ids_host_tensor.GetPtr<void>(), plan.hidden_rows * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, stream);
  if (plan.batch_shared) {
    MemcpyAsync(model_output.prompt_unique_row_indices_tensor.GetPtr<void>(),
                model_output.prompt_unique_row_indices_host_tensor.GetPtr<void>(), plan.hidden_rows * sizeof(uint64_t),
                MEMCPY_HOST_TO_DEVICE, stream);
    MemcpyAsync(model_output.prompt_output_to_unique_tensor.GetPtr<void>(),
                model_output.prompt_output_to_unique_host_tensor.GetPtr<void>(), plan.output_rows * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, stream);
  }
  EventRecord(model_output.prompt_score_inputs_copy_event, stream);
  model_output.prompt_score_inputs_copy_pending = true;
  return Status();
}

}  // namespace

CommonModel::CommonModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context) {
  base_model_config_ = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  runtime_config_ = runtime_config;
  if (GetPromptScoreKernels() != nullptr) {
    BatchSchedulerConfig scheduler_config;
    Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(scheduler_config);
    token_id_compact_enabled_ = CanUseCompactTokenId(scheduler_config, runtime_config);
  }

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

std::unique_ptr<AttentionMetaCreator> CommonModel::CreateCustomAttentionMetaCreator(
    const AttentionMetaCreator::Config& config) {
#ifdef ENABLE_DCU
  return std::make_unique<HygonAttentionMetaCreator>(config);
#else
  return nullptr;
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
#ifdef ENABLE_CUDA
  // 权重加载（含 wo_a 反量化）期间的临时 tensor 释放后仍滞留在 PyTorch caching
  // allocator 中，会让 Pre-init/Init 边界账本低估真实占用；采样前先归还驱动。
  c10::cuda::CUDACachingAllocator::emptyCache();
#endif
  MemGetInfo(&free_device_mem_before_init, &total_device_mem);

  Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline_config_);

  Singleton<Environment>::GetInstance()->GetExpertParallelConfig(expert_parallel_config_);
  model_run_config_ = model_run_config;

#ifdef ENABLE_DCU
  STATUS_CHECK_FAILURE(ValidateDcuModelConfig(*base_model_config_, runtime_config_, context_->global->IsStandalone()));
  InitDcuGraph();
#endif

  // Init expert_local_rank
  expert_parallel_config_.local_expert_rank = rank_;
  Singleton<Environment>::GetInstance()->SetExpertParallelConfig(expert_parallel_config_);

  model_buffers_.Init(context_, rank_, runtime_config_, GetBufferManager());

  {
    // Initialize all forwarding contexts in the buffer
    forwarding_context_ = std::make_unique<ForwardingContext>();
    ModelInput::AttentionMetaCreatorFactory creator_factory;
    if (base_model_config_->dsv41_attn != nullptr) {
      // Select V4.1 metadata before allocating its device tensors.
      creator_factory = [this](const AttentionMetaCreator::Config& config) {
        return CreateCustomAttentionMetaCreator(config);
      };
    }
    forwarding_context_->Init(context_, rank_, runtime_config_, pipeline_config_, model_buffers_.buffers_.get(),
                              GetBufferManager(), block_cache_layout, creator_factory);
    KLLM_LOG_DEBUG << "Initialized forwarding context buffer.";

    // Other models retain their existing creator replacement path for every allocated slot.
    if (!creator_factory) {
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

#if defined(ENABLE_CUDA) && (defined(HAS_SM120) || defined(HAS_SM120A))
  // Attach after every layer has requested workspace, before KV memory budgeting.
  // The primary compute/comm event chain protects reuse across all layers.
  if (const auto& communicator = forwarding_context_->GetModelCommunicator()) {
    STATUS_CHECK_FAILURE(communicator->InitializeWorkspace(layer_creation_context_.workspace_mgr));
  }
#endif
#ifdef ENABLE_CUDA
  // 模型层初始化期间（如 DeepGEMM/Humming 的 JIT 预热和 profile）会通过 PyTorch
  // 分配大量不同尺寸的临时 CUDA tensor；释放后空闲显存仍滞留在 PyTorch caching
  // allocator 中，导致后续 cudaMemGetInfo 计算 KV cache block 数时少算数 GB 显存。
  // 在采样显存余量前把空缓存归还 CUDA 驱动，不影响已分配权重和永久张量。
  c10::cuda::CUDACachingAllocator::emptyCache();
#endif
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

float* CommonModel::GetPromptScoresPtr() {
  if (!token_id_compact_enabled_) return nullptr;
  return forwarding_context_->GetModelOutput()->prompt_scores_tensor.template GetPtr<float>(false);
}

size_t CommonModel::GetPromptScoresCapacity() const {
  if (!token_id_compact_enabled_) return 0;
  return forwarding_context_->GetModelOutput()->prompt_scores_tensor.GetElementNumber();
}

void CommonModel::SetInflightResourceManager(InflightResourceManager* mgr) {
  if (forwarding_context_) {
    forwarding_context_->SetInflightResourceManager(mgr);
  }
}

ForwardingContext* CommonModel::GetForwardingContext() { return forwarding_context_.get(); }

CommonModel::HiddenStateSaveConfig CommonModel::GetHiddenStateSaveConfig(ForwardingContext& forwarding_context,
                                                                         RunMode /*run_mode*/) {
  auto* buffers = forwarding_context.GetForwardingBuffers();
  if (!buffers->HasExternalNextStepHiddenBuffer()) return {};
  HiddenStateSaveConfig config{&buffers->GetNextStepHiddenBuffer()[0],
                               model_run_config_.return_hidden_states_before_norm
                                   ? HiddenStateSaveStage::kBeforeHeadFold
                                   : HiddenStateSaveStage::kAfterHeadNorm};
#ifdef ENABLE_KUNLUN
  if (config.stage == HiddenStateSaveStage::kAfterHeadNorm) {
    config.row_offset = forwarding_context.GetModelInput()->mtp_hidden_row_offset;
  }
#endif
  return config;
}

Status CommonModel::CopyHiddenState(const HiddenStateSaveConfig& config, const Tensor& hidden,
                                    const Tensor* logits_indices) {
  if (config.buffer == nullptr) return Status();
  if (config.assemble_logits_rows && logits_indices != nullptr) {
    return static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get())
        ->Forward(&hidden, logits_indices, config.buffer);
  }
  config.buffer->shape = hidden.shape;
  config.buffer->dtype = hidden.dtype;
  config.buffer->shape[0] += config.row_offset;
  const size_t byte_offset = config.row_offset * hidden.shape[1] * GetTypeSize(hidden.dtype);
#ifdef ENABLE_KUNLUN
  // Kernel copy preserves ordering with the head/NextN kernels that reuse the source rows.
  if (config.stage == HiddenStateSaveStage::kAfterHeadNorm && hidden.dtype == TYPE_BF16) {
    auto* copy_ctx = static_cast<xpytorch::xpu::api::Context*>(
        context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));
    auto* dst = reinterpret_cast<bfloat16*>(config.buffer->GetPtr<uint8_t>() + byte_offset);
    const int64_t elems = static_cast<int64_t>(hidden.GetElementNumber());
    const int copy_rc = XpuCopy<bfloat16>(copy_ctx, hidden.GetPtr<bfloat16>(), dst, elems);
    if (copy_rc != 0) {
      // A failed copy would feed the NextN draft stale or uninitialized hidden rows.
      return Status(RET_RUNTIME_FAILED, fmt::format("NextN hidden copy failed, ret={}, elems={}, row_offset={}",
                                                    copy_rc, elems, config.row_offset));
    }
    return Status();
  }
#endif
  MemcpyAsync(config.buffer->GetPtr<uint8_t>() + byte_offset, hidden.GetPtr<void>(), hidden.GetTotalBytes(),
              MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
  return Status();
}

Status CommonModel::SaveHiddenState(ForwardingContext& forwarding_context, HiddenStateSaveStage stage) {
  const auto config = GetHiddenStateSaveConfig(forwarding_context, RunMode::kNextN);
  if (config.buffer != nullptr && config.stage == stage) {
    return CopyHiddenState(config, GetHiddenUnitBufferTensors(forwarding_context)[0]);
  }
  return Status();
}

Status CommonModel::ExportLogits(ForwardingContext& forwarding_context, std::vector<ForwardRequest>& forward_reqs,
                                 std::vector<Tensor>& logits, std::vector<Tensor>& workspace, RunMode run_mode,
                                 bool target_head_only, bool& response_handled) {
  auto& output = *forwarding_context.GetModelOutput();
  const auto& input = *forwarding_context.GetModelInput();
  const size_t rows = logits[0].shape.empty() ? 0 : logits[0].shape[0];
  const size_t local_vocab = logits[0].shape.size() < 2 ? 0 : logits[0].shape[1];
  const size_t gathered_vocab = local_vocab * runtime_config_.parallel_basic_config.tensor_parallel_size;
  bool use_bf16 = false;
  if (SupportsBf16GreedyLogits() && logits[0].dtype == TYPE_BF16 &&
      (run_mode == RunMode::kMain || run_mode == RunMode::kNextN) &&
      input.single_token_request_num + input.multi_token_request_num > 0 &&
      gathered_vocab == base_model_config_->vocab_size && rows <= output.logits_capacity_rows &&
      gathered_vocab <= output.logits_capacity_vocab) {
    const auto greedy_rows = GetContiguousGreedyLogitsRows(forward_reqs);
    use_bf16 = greedy_rows && *greedy_rows == rows &&
               std::all_of(forward_reqs.begin(), forward_reqs.end(),
                           [](const ForwardRequest& req) { return req.allow_bf16_greedy_logits; });
  }
  if (use_bf16) {
    Tensor bf16_logits(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {rows, gathered_vocab},
                       output.logits_tensor.GetPtr<void>());
    if (forwarding_context.GetModelCommunicator()) {
      std::vector<Tensor> gathered{bf16_logits};
      STATUS_CHECK_RETURN(forwarding_context.GetModelCommunicator()->AllGather({logits[0], workspace[0]}, gathered));
    } else {
      MemcpyAsync(bf16_logits.GetPtr<void>(), logits[0].GetPtr<void>(), rows * gathered_vocab * sizeof(uint16_t),
                  MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
    }
    logits_dtype_ = TYPE_BF16;
  } else if (forwarding_context.GetModelCommunicator()) {
    STATUS_CHECK_RETURN(forwarding_context.GetModelCommunicator()->AllGather({logits[0], workspace[0]}, logits));
  }

  response_handled = input.multi_token_request_num > 0 && (target_head_only || run_mode == RunMode::kMain) &&
                     UpdateResponse(forward_reqs, logits[0], "logits");
  if (response_handled) {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    return Status();
  }
  forwarding_context.UpdateAfterForward(forward_reqs, target_head_only ? RunMode::kMain : run_mode);
  if (logits_dtype_ == TYPE_FP32 && (target_head_only || run_mode != RunMode::kDSpark)) {
    const auto& shape = forwarding_context.GetAttentionForwardContext().forward_shape.shape;
    PROFILE_EVENT_SCOPE(CommonModel_Cast_, "CommonModel_Cast", forwarding_context.GetCurrentRank());
    // Cast updates output metadata; preserve the persistent buffer shape for DSpark step views.
    Tensor logits_buffer = output.logits_tensor;
    auto* cast = static_cast<CastLayer*>(cast_layer_.get());
    STATUS_CHECK_RETURN(cast->Forward(&logits[0], shape[0], shape[1], shape[2], &logits_buffer));
  }
  return Status();
}

Status CommonModel::LmHeadPost(ForwardingContext& forwarding_context,
                               std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                               std::vector<ForwardRequest>& forward_reqs, bool assemble_already_done,
                               std::vector<Tensor>& hidden_buffer_tensors_0) {
  logits_dtype_ = TYPE_FP32;
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);

  if (!assemble_already_done) {
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN) || defined(ENABLE_DCU)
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

  bool response_handled = false;
  STATUS_CHECK_RETURN(ExportLogits(forwarding_context, forward_reqs, hidden_buffer_tensors_0, hidden_buffer_tensors_1,
                                   RunMode::kNextN, true, response_handled));
  if (response_handled) return Status();

#ifndef ENABLE_CUDA
  if (!forwarding_context.GetModelInput()->TracksInputConsumption()) {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }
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
                  static_cast<char*>(output.GetPtr<void>()) + (req_offset - output_token_num + l) * chunk_size,
                  (r - l + 1) * chunk_size, MEMCPY_DEVICE_TO_HOST, context_->device->GetPrimaryComputeStream());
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
  logits_dtype_ = TYPE_FP32;
#ifdef ENABLE_DCU
  if (graph_executor_) STATUS_CHECK_RETURN(graph_executor_->CheckUsable());
#endif
  SetHiddenUnitBufferTensors(hidden_unit);

  time_t start_time_ms = ProfileTimer::GetCurrentTimeInMs();
  KLLM_LOG_DEBUG << "start forward, rank=" << rank_;

  PROFILE_EVENT_SCOPE(CommonModel_Forward,
                      fmt::format("CommonModel_Forward_rank{}", forwarding_context_->GetCurrentRank()),
                      forwarding_context_->GetCurrentRank());

  auto input_consumption = forwarding_context_->TrackInputConsumption(model_input_slot);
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
#elif defined(ENABLE_DCU)
  if (prev_ring_dev != nullptr) {
    auto& mi = forwarding_context_->GetModelInput();
    const int pair_count = static_cast<int>(mi->cur_batch_pairs_tensor.shape[0] / 2);
    STATUS_CHECK_RETURN(ReplaceLastToken(mi->input_ids.GetPtr<int32_t>(), mi->cur_batch_pairs_tensor.GetPtr<int64_t>(),
                                         prev_ring_dev, pair_count, context_->device->GetPrimaryComputeStream().Get()));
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
  Status layer_status;
  try {
#ifdef ENABLE_DCU
    layer_status = ForwardLayersWithDcuGraph(forward_reqs, run_mode, model_input_slot);
#else
    if (!runtime_config_.is_profile_mode) {
      layer_status = LayerForward(*forwarding_context_, run_mode);
    } else {
      // Used for layer forwarding performance profile
      for (size_t idx = 0; idx < g_profile_layer_forwarding_round; idx++) {
        layer_status = LayerForward(*forwarding_context_, run_mode);
        if (!layer_status.OK()) break;
      }
    }
#endif
  } catch (const std::exception& e) {
    forwarding_context_->SetIsForwardingLayers(false);
    KLLM_LOG_ERROR << "CommonModel::Forward layer exception: " << e.what();
    throw;
  } catch (...) {
    forwarding_context_->SetIsForwardingLayers(false);
    KLLM_LOG_ERROR << "CommonModel::Forward layer exception: unknown (non-std::exception)";
    throw;
  }
  forwarding_context_->SetIsForwardingLayers(false);
  STATUS_CHECK_RETURN(layer_status);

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
  const auto& model_input = forwarding_context_->GetModelInput();
  const bool has_lm_head_output =
      model_input->logits_idx_uint64_tensor.shape[0] != 0 || !model_input->prompt_score_logits_idx_list.empty();
  if (context_->global->IsSamplingNode() && (has_lm_head_output || save_middle_prefill_hidden)) {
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
    STATUS_CHECK_RETURN(input_refit_layer_->Forward(emb_ptrs, &pos_tensor, emb_dest));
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
  logits_dtype_ = TYPE_FP32;
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);

  auto& model_input = *forwarding_context.GetModelInput();
  auto& model_output = *forwarding_context.GetModelOutput();
  PromptScorePlan prompt_score_plan;
  STATUS_CHECK_RETURN(PreparePromptScorePlan(
      forward_reqs, run_mode, token_id_compact_enabled_, runtime_config_.parallel_basic_config.tensor_parallel_size,
      base_model_config_->vocab_size, residual_buffer[0], model_input, model_output,
      context_->device->GetPrimaryComputeStream(), rank_, prompt_score_plan));

  const auto hidden_save = GetHiddenStateSaveConfig(forwarding_context, run_mode);
  if (hidden_save.stage == HiddenStateSaveStage::kBeforeHeadFold) {
    STATUS_CHECK_RETURN(CopyHiddenState(hidden_save, residual_buffer[0]));
  }

  // Assemble early when a later hidden save only needs logits rows, or the full hidden
  // has already been saved. Shift-mHC and request targets require the full residual rows.
  const bool assemble_early = (base_model_config_->mhc == nullptr || !base_model_config_->mhc->hc_use_shift) &&
                              (hidden_save.buffer == nullptr || hidden_save.assemble_logits_rows ||
                               hidden_save.stage == HiddenStateSaveStage::kBeforeHeadFold) &&
                              !forwarding_context.GetModelInput()->has_request_target;

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  if (assemble_early) {
    // assemble last token
    // The input is stored in `residual_buffer`.
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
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
    // Other backends: same as CUDA path (typed pointer-param style)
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
  const bool head_norm_applied = FoldHiddenBeforeLmHead(input_tensors, hidden_buffer_tensors_1, run_mode);

  if (hidden_save.stage == HiddenStateSaveStage::kBeforeHeadNorm) {
    STATUS_CHECK_RETURN(
        CopyHiddenState(hidden_save, input_tensors[0],
                        assemble_early ? nullptr : &forwarding_context.GetModelInput()->logits_idx_uint64_tensor));
  }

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
  if (!head_norm_applied && run_mode != RunMode::kMain && nextn_shared_head_norm_) {
    // Use spec-specific shared_head.norm for non-main run modes (MTP/DSpark).
    nextn_shared_head_norm_->Forward(input_tensors[0], input_tensors[0]);
  } else if (!head_norm_applied && lm_head_prenorm_) {
    STATUS_CHECK_RETURN(lm_head_prenorm_->Forward(input_tensors[0], input_tensors[0]));
  }

  if (hidden_save.stage == HiddenStateSaveStage::kAfterHeadNorm) {
    STATUS_CHECK_RETURN(
        CopyHiddenState(hidden_save, input_tensors[0],
                        assemble_early ? nullptr : &forwarding_context.GetModelInput()->logits_idx_uint64_tensor));
  }

  if (model_input.logits_idx_uint64_tensor.GetElementNumber() == 0 &&
      model_input.prompt_score_logits_idx_list.empty()) {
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
    const Tensor* logits_idx = &model_input.logits_idx_uint64_tensor;
    if (prompt_score_plan.batch_shared) {
      model_output.prompt_unique_row_indices_tensor.shape = {prompt_score_plan.hidden_rows};
      logits_idx = &model_output.prompt_unique_row_indices_tensor;
    }
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
    if (logits_idx->GetElementNumber() == 0) {
      // PCP: see the assemble_early branch above for why this is a legitimate zero-batch case.
      hidden_buffer_tensors_0[0].shape = {0, residual_buffer[0].shape[1]};
      hidden_buffer_tensors_0[0].dtype = residual_buffer[0].dtype;
    } else {
      auto* typed = static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get());
      STATUS_CHECK_RETURN(typed->Forward(&residual_buffer[0], logits_idx, &hidden_buffer_tensors_0[0]));
    }
#elif defined(ENABLE_ACL)
    STATUS_CHECK_RETURN(static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get())
                            ->Forward(&residual_buffer[0], &forwarding_context.GetModelInput()->last_token_index_tensor,
                                      &hidden_buffer_tensors_0[0]));
#else
    // Other backends: same as CUDA path (typed pointer-param style)
    auto* typed = static_cast<AssembleTokensHiddenLayer*>(assemble_tokens_hidden_layer_.get());
    STATUS_CHECK_RETURN(typed->Forward(&residual_buffer[0], logits_idx, &hidden_buffer_tensors_0[0]));
#endif
  }

  // lm_head
  PROFILE_EVENT_SCOPE(CommonModel_LmHead_, "CommonModel_LmHead", forwarding_context.GetCurrentRank());

  if (forwarding_context.GetModelCommunicator() && NeedAllReduceBeforeLmHead()) {
    forwarding_context.GetModelCommunicator()->ReduceSum(hidden_buffer_tensors_0, hidden_buffer_tensors_1,
                                                         is_multi_token_forward, /*use_custom*/ false);
    std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  }

  if (prompt_score_plan.enabled) {
    const size_t total_rows = hidden_buffer_tensors_0[0].shape.empty() ? 0 : hidden_buffer_tensors_0[0].shape[0];
    const size_t hidden_units = hidden_buffer_tensors_0[0].shape.size() < 2 ? 0 : hidden_buffer_tensors_0[0].shape[1];
    const size_t chunk_rows = model_output.logits_capacity_rows;
    const size_t vocab_size = base_model_config_->vocab_size;
    const size_t vocab_size_pad = model_output.logits_capacity_vocab;

    const size_t max_kernel_rows = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (total_rows != prompt_score_plan.hidden_rows || hidden_units == 0 || chunk_rows == 0 || vocab_size == 0 ||
        vocab_size_pad < vocab_size || chunk_rows > max_kernel_rows || vocab_size_pad > max_kernel_rows ||
        prompt_score_plan.output_rows > max_kernel_rows) {
      return Status(RET_INVALID_ARGUMENT, "Invalid tensor shape for chunked prompt-scoring LM Head.");
    }

    const PromptScoreKernels* prompt_score_kernels = GetPromptScoreKernels();
    if (prompt_score_kernels == nullptr || prompt_score_kernels->probabilities == nullptr ||
        prompt_score_kernels->expand == nullptr) {
      return Status(RET_NOT_IMPLEMENTED, "Compact prompt-score operations are unavailable.");
    }
    Stream& stream = context_->device->GetPrimaryComputeStream();
    PROFILE_EVENT_SCOPE(
        prompt_score_head,
        ProfileEvent::IsEnabled()
            ? fmt::format("CommonModel.PromptScore.mode={}_batch_shared={}_rows={}_outputs={}_chunk={}",
                          static_cast<int>(TokenReduceMode::GATHER_TOKEN_ID), prompt_score_plan.batch_shared,
                          total_rows, prompt_score_plan.output_rows, chunk_rows)
            : "CommonModel.PromptScore",
        rank_);
    struct RestoreLogitsShape {
      Tensor& tensor;
      std::vector<size_t> shape;
      ~RestoreLogitsShape() { tensor.shape = std::move(shape); }
    } restore_logits_shape{model_output.logits_tensor, {chunk_rows, vocab_size_pad}};
    auto* typed_cast_layer = static_cast<CastLayer*>(cast_layer_.get());
    for (size_t row_offset = 0; row_offset < total_rows; row_offset += chunk_rows) {
      const size_t current_rows = std::min(chunk_rows, total_rows - row_offset);
      Tensor hidden_chunk = hidden_buffer_tensors_0[0].GetView({current_rows, hidden_units}, row_offset * hidden_units);
      Tensor lm_head_chunk = hidden_buffer_tensors_1[0].GetView({current_rows, vocab_size_pad});

      STATUS_CHECK_RETURN(lm_head_->Forward(hidden_chunk, lm_head_chunk));
      float* chunk_output = prompt_score_plan.batch_shared
                                ? model_output.prompt_unique_scores_tensor.GetPtr<float>() + row_offset
                                : model_output.prompt_scores_tensor.GetPtr<float>() + row_offset;
      if (lm_head_chunk.dtype == TYPE_FP16) {
        STATUS_CHECK_RETURN(prompt_score_kernels->probabilities(
            lm_head_chunk.GetPtr<void>(), TYPE_FP16,
            model_output.prompt_target_ids_tensor.GetPtr<int32_t>() + row_offset, static_cast<int32_t>(current_rows),
            static_cast<int32_t>(vocab_size), static_cast<int32_t>(vocab_size_pad), chunk_output, stream));
      } else {
        STATUS_CHECK_RETURN(
            typed_cast_layer->Forward(&lm_head_chunk, 0, vocab_size, vocab_size_pad, &model_output.logits_tensor));
        STATUS_CHECK_RETURN(prompt_score_kernels->probabilities(
            model_output.logits_tensor.GetPtr<float>(), TYPE_FP32,
            model_output.prompt_target_ids_tensor.GetPtr<int32_t>() + row_offset, static_cast<int32_t>(current_rows),
            static_cast<int32_t>(vocab_size), static_cast<int32_t>(vocab_size), chunk_output, stream));
      }
    }
    if (prompt_score_plan.batch_shared) {
      STATUS_CHECK_RETURN(prompt_score_kernels->expand(model_output.prompt_unique_scores_tensor.GetPtr<float>(),
                                                       model_output.prompt_output_to_unique_tensor.GetPtr<int32_t>(),
                                                       static_cast<int32_t>(prompt_score_plan.output_rows),
                                                       model_output.prompt_scores_tensor.GetPtr<float>(), stream));
    }

    // CastLayer changes the logical output shape. The scope guard restores the
    // persistent workspace on success and on any early error return.

    // Sampler fences the compact result before CPU consumption, allowing the
    // queued LM-head work to remain asynchronous here.
    input_refit_layer_->Clear();
    return Status();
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

  bool response_handled = false;
  STATUS_CHECK_RETURN(ExportLogits(forwarding_context, forward_reqs, hidden_buffer_tensors_0, hidden_buffer_tensors_1,
                                   run_mode, false, response_handled));
  if (response_handled) return Status();

#if defined(ENABLE_KUNLUN)
  // Keep the host wait for split sub-forwards; mixed forward is ordered with sampling on the stream.
  // GLM MTP keeps the host wait so CPU scheduling does not over-queue Prefill/Verify steps ahead of XPU.
  const bool split_sub_forwards = !runtime_config_.enable_kunlun_mixed_forward ||
                                  (base_model_config_->type == "glm5_next" && runtime_config_.mtp_step_num > 0);
  if (split_sub_forwards && !forwarding_context.IsGraphCapturing()) {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }
#elif !defined(ENABLE_CUDA)
  if (!forwarding_context.GetModelInput()->TracksInputConsumption() && !forwarding_context.IsGraphCapturing()) {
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
