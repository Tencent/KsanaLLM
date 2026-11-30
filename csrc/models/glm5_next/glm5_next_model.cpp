/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/glm5_next_model.h"

#include "device/device_utils.h"
#include "executor/inflight_resource.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/glm5_next/glm5_next_config.h"
#include "models/glm5_next/glm5_next_mtp_draft_model.h"
#include "models/kimi_k3/attention_meta/kimi_k3_compressor_slot_resource.h"
#include "profiler/profile_event.h"
#include "runtime/profile_metrics.h"
#ifdef ENABLE_KUNLUN
#  include "models/communicator/sp_communicator.h"
#  include "runtime/speculative/mtp/mtp_gather_index_builder.h"
#endif

namespace ksana_llm {

Glm5NextDecoderLayer::Glm5NextDecoderLayer(int layer_idx, LayerCreationContext& creation_context,
                                           ModelCreationConfig& model_creation_config, MhcBuffers& mhc_buffers,
                                           MlaBuffers& mla_buffers, TensorBuffer* moe_buffer,
                                           TensorBuffer* shared_expert_buffer, SpCommunicator* sp_communicator)
    : layer_idx_(layer_idx),
      rank_(creation_context.rank),
      enable_full_shared_expert_(creation_context.runtime_config.enable_full_shared_expert),
      moe_buffer_(moe_buffer),
      shared_expert_buffer_(shared_expert_buffer),
      sp_communicator_(sp_communicator) {
  MoeScaleNormMode moe_scale_norm_mode = MoeScaleNormMode::RE_NORM;

  const auto& layer_info = model_creation_config.attn_config.layer_info;
  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  if (layer_idx < static_cast<int>(layer_info.base_cfg->num_layer)) {
    pre_attention_mhc_ = std::make_unique<Mhc>(layer_prefix + ".hc_attn", creation_context, mhc_buffers,
                                               layer_prefix + ".input_layernorm.weight");
    post_attention_mhc_ = std::make_unique<Mhc>(layer_prefix + ".hc_ffn", creation_context, mhc_buffers,
                                                layer_prefix + ".post_attention_layernorm.weight");
  } else {
    // NextN uses ordinary RMSNorm and residual addition instead of mHC.
    input_layernorm_ = std::make_unique<Layernorm>(layer_prefix + ".input_layernorm.weight",
                                                   layer_info.base_cfg->layernorm_eps, creation_context, "rmsnorm");
    post_attention_layernorm_ =
        std::make_unique<Layernorm>(layer_prefix + ".post_attention_layernorm.weight",
                                    layer_info.base_cfg->layernorm_eps, creation_context, "rmsnorm");
  }

  add_ = std::make_shared<Add>(creation_context);

  // The first `first_k_dense_replace` layers are dense; the rest are MoE.
  if (!pre_attention_mhc_ || layer_idx >= static_cast<int>(layer_info.moe->first_k_dense_replace)) {
    shared_expert_ = std::make_shared<SharedExpertLayer>(layer_idx, creation_context, model_creation_config,
                                                         ".mlp.shared_expert.{}.weight", shared_expert_buffer_);
#ifdef ENABLE_KUNLUN
    if (shared_expert_buffer_) {
      KLLM_CHECK_WITH_INFO(creation_context.secondary_workspace_mgr &&
                               creation_context.secondary_workspace_mgr != creation_context.workspace_mgr,
                           "Glm5Next MoE overlap requires independent shared-expert workspace");
      creation_context.context->device->ext->GetXdnnContext(
          creation_context.context->device->GetSecondaryComputeStream().Get());
    }
#endif
    expert_gate_ =
        std::make_shared<Linear>(layer_prefix + ".mlp.gate.weight", creation_context, layer_info.quant_backend);
#ifdef ENABLE_KUNLUN
    expert_gate_->DisableFastBfp16Fc();
#endif
    if (layer_info.moe->use_e_score_correction_bias) {
      moe_ = std::make_shared<MoE>(
          layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight", layer_prefix + ".mlp.experts.down_proj.weight",
          layer_prefix + ".mlp.gate.e_score_correction_bias", creation_context, moe_scale_norm_mode);
    } else {
      moe_ =
          std::make_shared<MoE>(layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                layer_prefix + ".mlp.experts.down_proj.weight", creation_context, moe_scale_norm_mode);
    }
  } else {
    mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config);
  }

  if (pre_attention_mhc_ &&
      static_cast<const Glm5NextConfig*>(layer_info.base_cfg)->kimi_linear_config.IsKdaLayer(layer_idx)) {
    kda_ = std::make_unique<KimiDeltaAttention>(layer_idx, creation_context, model_creation_config);
  } else {
    mla_ = std::make_unique<MultiHeadLatentAttention>(layer_idx, /*is_neox*/ false, creation_context,
                                                      model_creation_config, mla_buffers);
  }

  tp_comm_ = std::make_shared<TpCommunicator>();
}

#ifdef ENABLE_KUNLUN
Status Glm5NextDecoderLayer::ForwardSequenceParallel(const bool is_multi_token_forward,
                                                     ForwardingContext& forwarding_context) {
  auto& sp = *sp_communicator_;
  const size_t rows = sp.Rows();
  const size_t valid_rows = sp.ValidRows();
  Tensor local_input = sp.InputBuffer();
  Tensor local_output = sp.OutputBuffer();

  std::vector<Tensor> local_residual{local_input.GetView({valid_rows, local_input.shape[1]})};
  std::vector<Tensor> local_hidden{local_output.GetView({valid_rows, local_output.shape[1]})};

  PROFILE_EVENT_SCOPE(decoder_layer_forward,
                      fmt::format("glm5_next_decoder_layer{}_sp_seq{}", layer_idx_, valid_rows), rank_);

  CREATE_BUFFER_SCOPE(full_hidden, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(partial, forwarding_context.GetForwardingBuffers()->shared_buffer);

  // ==================== ATTN block start ====================
  if (valid_rows) {
    if (pre_attention_mhc_) {
      STATUS_CHECK_RETURN(pre_attention_mhc_->PreForwardWithNorm(local_residual, local_hidden));
    } else {
      STATUS_CHECK_RETURN(input_layernorm_->Forward(local_residual[0], local_hidden[0]));
    }
  }

  MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, attn_t);
  full_hidden[0].shape = {rows, local_output.shape[1]};
  full_hidden[0].dtype = local_output.dtype;
  if (mla_) {
    STATUS_CHECK_RETURN(mla_->Forward(full_hidden, partial, tp_comm_, /*cp_communicator*/ nullptr,
                                      is_multi_token_forward, forwarding_context, sp_communicator_));
  } else {
    STATUS_CHECK_RETURN(sp.AllGather(local_output, full_hidden[0]));
    STATUS_CHECK_RETURN(CommonAttn(full_hidden, partial, is_multi_token_forward, forwarding_context));
  }
  partial[0].shape = {rows, local_output.shape[1]};
  STATUS_CHECK_RETURN(sp.ReduceScatter(partial[0], local_output));
  MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kAttn, attn_t);

  if (valid_rows) {
    if (pre_attention_mhc_) {
      STATUS_CHECK_RETURN(pre_attention_mhc_->PostForward(local_hidden, local_residual));
    } else {
      STATUS_CHECK_RETURN(add_->Forward(local_residual[0], local_hidden[0], local_residual));
    }
  }
  // ==================== ATTN block end ======================

  // ==================== FFN block start ====================
  if (valid_rows) {
    if (post_attention_mhc_) {
      STATUS_CHECK_RETURN(post_attention_mhc_->PreForwardWithNorm(local_residual, local_hidden));
    } else {
      STATUS_CHECK_RETURN(post_attention_layernorm_->Forward(local_residual[0], local_hidden[0]));
    }
  }

  MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, ffn_t);
  full_hidden[0].shape = {rows, local_output.shape[1]};
  full_hidden[0].dtype = local_output.dtype;
  STATUS_CHECK_RETURN(sp.AllGather(local_output, full_hidden[0]));
  STATUS_CHECK_RETURN(CommonMlp(full_hidden, partial, is_multi_token_forward, forwarding_context));
  partial[0].shape = {rows, local_output.shape[1]};
  STATUS_CHECK_RETURN(sp.ReduceScatter(partial[0], local_output));
  MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kFfn, ffn_t);

  if (valid_rows) {
    if (post_attention_mhc_) {
      STATUS_CHECK_RETURN(post_attention_mhc_->PostForward(local_hidden, local_residual));
    } else {
      STATUS_CHECK_RETURN(add_->Forward(local_residual[0], local_hidden[0], local_residual));
    }
  }
  // ==================== FFN block end ====================
  return Status();
}
#endif

Status Glm5NextDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                     ForwardingContext& forwarding_context) {
#ifdef ENABLE_KUNLUN
  if (sp_communicator_ && sp_communicator_->IsActive()) {
    return ForwardSequenceParallel(is_multi_token_forward, forwarding_context);
  }
#endif
  PROFILE_EVENT_SCOPE(decoder_layer_forward,
                      fmt::format("glm5_next_decoder_layer{}_seq{}", layer_idx_, residual_buffer[0].shape[0]), rank_);
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);

  // ==================== ATTN block start ====================
  // ATTN normalization
  if (pre_attention_mhc_) {
    STATUS_CHECK_RETURN(pre_attention_mhc_->PreForwardWithNorm(residual_buffer, hidden_buffer_tensors_0));
  } else {
    STATUS_CHECK_RETURN(input_layernorm_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0]));
  }

  // ATTN core
  MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, attn_t);
  STATUS_CHECK_RETURN(
      CommonAttn(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  STATUS_CHECK_RETURN(
      tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context));
  MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kAttn, attn_t);

  // ATTN residual
  if (pre_attention_mhc_) {
    STATUS_CHECK_RETURN(pre_attention_mhc_->PostForward(hidden_buffer_tensors_0, residual_buffer));
  } else {
    STATUS_CHECK_RETURN(add_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0], residual_buffer));
  }
  // ==================== ATTN block end ======================

  // ==================== FFN block start ====================
  // FFN normalization
  if (post_attention_mhc_) {
    STATUS_CHECK_RETURN(post_attention_mhc_->PreForwardWithNorm(residual_buffer, hidden_buffer_tensors_0));
  } else {
    STATUS_CHECK_RETURN(post_attention_layernorm_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0]));
  }

  // FFN core — routed-expert gating + MoE + shared MLP + fusion add.
  MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, ffn_t);
  STATUS_CHECK_RETURN(
      CommonMlp(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));

  STATUS_CHECK_RETURN(
      tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context));
  MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kFfn, ffn_t);

  // FFN residual
  if (post_attention_mhc_) {
    STATUS_CHECK_RETURN(post_attention_mhc_->PostForward(hidden_buffer_tensors_0, residual_buffer));
  } else {
    STATUS_CHECK_RETURN(add_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0], residual_buffer));
  }
  // ==================== FFN block end ====================
  return Status();
}

Status Glm5NextDecoderLayer::CommonAttn(std::vector<Tensor>& hidden_buffer_tensors_0,
                                        std::vector<Tensor>& reduce_buffer_tensors, const bool is_multi_token_forward,
                                        ForwardingContext& forwarding_context) {
  if (mla_) {
    return mla_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, tp_comm_, /*cp_communicator*/ nullptr,
                         is_multi_token_forward, forwarding_context);
  } else {
    return kda_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context);
  }
}

Status Glm5NextDecoderLayer::CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0,
                                       std::vector<Tensor>& reduce_buffer_tensors, const bool is_multi_token_forward,
                                       ForwardingContext& forwarding_context) {
  size_t seq_len = hidden_buffer_tensors_0[0].shape[0];
  size_t hidden_units = hidden_buffer_tensors_0[0].shape[1];

  PROFILE_EVENT_SCOPE(GLM5_CommonMlp, fmt::format("GLM5_CommonMlp_seq_len_{}_hidden_units_{}", seq_len, hidden_units),
                      forwarding_context.GetCurrentRank());

  if (mlp_) {
    PROFILE_EVENT_SCOPE(CommonMlp, "CommonMlp", forwarding_context.GetCurrentRank());
    STATUS_CHECK_RETURN(
        mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  } else {
    CREATE_BUFFER_SCOPE(moe_buffer_tensors, moe_buffer_);
    auto& gated_buffer_ = moe_buffer_tensors;
    const bool has_tp_comm = forwarding_context.GetModelCommunicator() != nullptr;
    const bool add_shared_this_rank = !has_tp_comm || !enable_full_shared_expert_ || rank_ == 0;

#ifdef ENABLE_KUNLUN
    if (shared_expert_buffer_ && !forwarding_context.IsGraphCapturing()) {
      PROFILE_EVENT_SCOPE(moe_shared_overlap, "glm5_moe_shared_overlap", forwarding_context.GetCurrentRank());
      auto& device = *forwarding_context.GetContext()->device;
      auto& primary = device.GetPrimaryComputeStream();
      auto& secondary = device.GetSecondaryComputeStream();
      auto& sync_event = device.GetComputeSyncEvent();
      Tensor shared_output;
      struct Join {
        Stream& primary;
        Stream& secondary;
        Event& done;
        bool active = false;
        bool joined = false;
        ~Join() {
          if (active && !joined) {
            EventRecord(done, secondary);
            StreamWaitEvent(primary, done);
          }
        }
      } join{primary, secondary, sync_event};

      if (add_shared_this_rank) {
        EventRecord(sync_event, primary);
        StreamWaitEvent(secondary, sync_event);
        join.active = true;
        {
          PROFILE_EVENT_SCOPE(CommonShareMlp, "CommonShareMlp", forwarding_context.GetCurrentRank());
          STATUS_CHECK_RETURN(shared_expert_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors,
                                                      is_multi_token_forward, forwarding_context,
                                                      LayerExecContext(secondary)));
        }
        CREATE_BUFFER_SCOPE(shared_expert_output, shared_expert_buffer_);
        shared_output = shared_expert_output[0];
        EventRecord(sync_event, secondary);
      }

      {
        PROFILE_EVENT_SCOPE(expert_gate, "expert_gate", forwarding_context.GetCurrentRank());
        STATUS_CHECK_RETURN(expert_gate_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0]));
      }
      {
        PROFILE_EVENT_SCOPE(moe, "MOE", forwarding_context.GetCurrentRank());
        auto& fused_output = has_tp_comm ? reduce_buffer_tensors : hidden_buffer_tensors_0;
        STATUS_CHECK_RETURN(moe_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0], reduce_buffer_tensors[0],
                                          fused_output, /*input_ids=*/nullptr,
                                          add_shared_this_rank ? &shared_output : nullptr));
      }
      join.joined = true;
      return Status();
    }
#endif

    {
      PROFILE_EVENT_SCOPE(expert_gate, "expert_gate", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(expert_gate_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0]));
    }
    {
      PROFILE_EVENT_SCOPE(moe, "MOE", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(
          moe_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0], reduce_buffer_tensors[0], moe_buffer_tensors));
    }
    if (add_shared_this_rank) {
      PROFILE_EVENT_SCOPE(CommonShareMlp, "CommonShareMlp", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(shared_expert_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors,
                                                  is_multi_token_forward, forwarding_context));
    }

    if (!has_tp_comm) {
      // 单卡，未开启TP：输出 tensor = shared + routed。
      PROFILE_EVENT_SCOPE(add_layer, "add_layer", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], hidden_buffer_tensors_0));
    } else if (!add_shared_this_rank) {
      // enable_full_shared_expert 在多卡 TP/SP4 下只在 rank 0 累加 shared 输出，其余 rank 仅贡献 routed。
      MemcpyAsync(reduce_buffer_tensors[0].GetPtr<void>(), moe_buffer_tensors[0].GetPtr<void>(),
                  moe_buffer_tensors[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                  forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    } else if (enable_full_shared_expert_) {
      // enable_full_shared_expert 下 SharedExpertLayer::Forward 写入 hidden_buffer_tensors_0[0]（或单 rank
      // 非 sharded 输出）；将其与 moe_buffer_tensors[0] 之和写入 reduce_buffer_tensors 供后续 AllReduce/ReduceScatter。
      PROFILE_EVENT_SCOPE(add_layer, "add_layer_with_comm", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], reduce_buffer_tensors));
    } else {
      // 多卡，开启TP（sharded shared）：每卡 reduce += routed。
      PROFILE_EVENT_SCOPE(add_layer, "add_layer_with_comm", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(add_->Forward(reduce_buffer_tensors[0], moe_buffer_tensors[0], reduce_buffer_tensors));
    }
  }
  return Status();
}

/**********************************************************
 * Glm5NextMtpLayer
 ***********************************************************/

Glm5NextMtpLayer::Glm5NextMtpLayer(int layer_idx, LayerCreationContext& creation_context,
                                   ModelCreationConfig& model_creation_config,
                                   std::shared_ptr<Glm5NextDecoderLayer> decoder_layer)
    : decoder_layer_(std::move(decoder_layer)) {
  const auto& info = model_creation_config.attn_config.layer_info;
  const std::string prefix = fmt::format("model.layers.{}", layer_idx);
  eh_norm_ = std::make_unique<Layernorm>(prefix + ".enorm.weight", prefix + ".hnorm.weight",
                                         info.base_cfg->layernorm_eps, creation_context);
  eh_proj_ = std::make_unique<Linear>(prefix + ".eh_proj.weight", creation_context, info.quant_backend, true);
#ifdef ENABLE_KUNLUN
  if (creation_context.base_weight->ContainsWeight(prefix + ".eh_proj.weight.replicated")) {
    eh_proj_sharded_ = false;
  } else {
    const Tensor& eh_weight = creation_context.base_weight->GetModelWeights(prefix + ".eh_proj.weight");
    eh_proj_sharded_ = eh_weight.shape.size() == 2 && eh_weight.shape[0] < info.base_cfg->hidden_units;
  }
#endif
  gather_layer_ = std::make_unique<AssembleTokensHiddenLayer>();
  gather_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
  concat_layer_ = std::make_unique<ConcatLayer>();
  concat_layer_->Init({size_t{1}}, creation_context.runtime_config, creation_context.context, creation_context.rank);
  tp_comm_ = std::make_shared<TpCommunicator>();
}

Status Glm5NextMtpLayer::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) {
  const auto& model_input = forwarding_context.GetModelInput();
  auto* buffers = forwarding_context.GetForwardingBuffers();
  {
    CREATE_BUFFER_SCOPE(gathered, buffers->hidden_buffer_0);
    CREATE_BUFFER_SCOPE(concatenated, buffers->shared_buffer);
    // Gather first so both paths share token count for fused RMSNorm.
    STATUS_CHECK_RETURN(gather_layer_->Forward(&buffers->GetNextStepHiddenBuffer()[0],
                                               model_input->GetEffectiveNextNGatherIdxTensor(), &gathered[0]));
    STATUS_CHECK_RETURN(eh_norm_->ForwardParallel(residual_buffer[0], gathered[0], residual_buffer[0], gathered[0]));
    // Checkpoint ordering is embedding first; history must not be overwritten in place.
    STATUS_CHECK_RETURN(concat_layer_->Forward(&residual_buffer[0], &gathered[0], &concatenated[0]));
    STATUS_CHECK_RETURN(eh_proj_->Forward(concatenated[0], residual_buffer[0]));
    if (eh_proj_sharded_) {
      STATUS_CHECK_RETURN(tp_comm_->AllGather(residual_buffer[0], gathered[0], forwarding_context));
    }
  }
  return decoder_layer_->Forward(residual_buffer, model_input->multi_token_request_num > 0, forwarding_context);
}

Glm5NextModel::Glm5NextModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                             std::shared_ptr<BaseWeight> base_weight,
                             std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding =
      base_model_config_->mla->mla_use_nope ? PositionEncoding::NO_ROPE : PositionEncoding::ROPE;

  if (runtime_config_.mtp_step_num > 0) {
    KLLM_CHECK_WITH_INFO(base_model_config_->num_nextn_predict_layers == 1,
                         "GLM MTP requires exactly one NextN layer; set mtp_step_num=0 to disable MTP.");
    model_run_config.return_hidden_states_before_norm = false;
  }

  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
}

Glm5NextModel::~Glm5NextModel() = default;

#ifdef ENABLE_KUNLUN
void Glm5NextModel::SetDraftRowOffset(size_t row_offset) {
  auto& model_input = GetForwardingContext()->GetModelInput();
  model_input->mtp_hidden_row_offset = row_offset;
  if (auto* builder = dynamic_cast<MtpGatherIndexBuilder*>(model_input->GetExternalGatherIdxBuilder())) {
    builder->SetMainRowOffset(row_offset);
  }
}
#endif

void Glm5NextModel::RegisterInflightResources(InflightResourceManager& mgr) {
  // Register mamba slot (for KDA layers).
  auto mamba_res = std::make_shared<KimiK3CompressorSlotResource>();
  mamba_res->Init(runtime_config_);
  mgr.RegisterResource("mamba_slot", std::move(mamba_res));

  // Register kpool slot (for DSA kpool layers).
  auto kpool_res = std::make_shared<CompressorSlotResource>();
  kpool_res->Init(runtime_config_);
  mgr.RegisterResource("kpool_slot", std::move(kpool_res));
}

Status Glm5NextModel::CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) {
  const auto& layer_info = model_creation_config.attn_config.layer_info;
  const DataType weight_type = layer_info.base_cfg->weight_data_type;
  const size_t max_token_num = creation_context.runtime_config.max_step_token_num;
  const size_t moe_buffer_size = max_token_num * layer_info.base_cfg->hidden_units;

  // GLM-5-next runs pure-nope MLA (mla_use_nope defaults true), whose softmax
  // scale is not derived inside the NO_ROPE path; set it to the standard scale.
  model_creation_config.attn_config.layer_info.attn_scale =
      1.0f / std::sqrt(static_cast<float>(layer_info.base_cfg->size_per_head));

  Mhc::CreateBuffers(CommonModel::GetBufferManager(), *base_model_config_->mhc, creation_context,
                     mhc_buffers_);

  MultiHeadLatentAttention::CreateBuffers(CommonModel::GetBufferManager(), model_creation_config.attn_config,
                                          creation_context.runtime_config, mla_buffers_);

  moe_buffer_ = CommonModel::GetBufferManager()->CreateBufferTensor("moe_buffer_", {moe_buffer_size}, weight_type);

  if (creation_context.runtime_config.enable_shared_expert_moe_overlap) {
    shared_expert_buffer_ =
        SharedExpertLayer::CreateParallelBuffer(CommonModel::GetBufferManager(), creation_context,
                                                model_creation_config, creation_context.runtime_config.inter_data_type);
  }

#ifdef ENABLE_KUNLUN
  // P800 SP4 gains from 128 tokens per step (4x smaller mHC Pre/Post/Norm on backbone layers).
  constexpr size_t kSpMinTokens = 128;
  const size_t tp_size = creation_context.runtime_config.parallel_basic_config.tensor_parallel_size;
  if (creation_context.base_cfg->mhc != nullptr && (max_token_num % tp_size == 0)) {
    sp_communicator_ = std::make_unique<SpCommunicator>(
        creation_context.runtime_config, *creation_context.base_cfg->mhc, creation_context.context, kSpMinTokens,
        /*require_shift_mhc=*/false);
    STATUS_CHECK_RETURN(sp_communicator_->Reserve(
        max_token_num, creation_context.base_cfg->mhc->hc_mult * layer_info.base_cfg->hidden_units,
        layer_info.base_cfg->hidden_units));
  }
#endif

  initial_mhc_ = std::make_unique<Mhc>("", creation_context, mhc_buffers_);

  SpCommunicator* sp_ptr = nullptr;
#ifdef ENABLE_KUNLUN
  sp_ptr = sp_communicator_.get();
#endif
  for (int layer_idx = pipeline_config_.lower_layer_idx; layer_idx <= pipeline_config_.upper_layer_idx; ++layer_idx) {
    layers_[layer_idx] = std::make_shared<Glm5NextDecoderLayer>(
        layer_idx, creation_context, model_creation_config, mhc_buffers_, mla_buffers_, moe_buffer_,
        shared_expert_buffer_, sp_ptr);
  }

  if (context_->global->IsSamplingNode()) {
    // GLM5-next has no hc_head weights; the final squeeze averages over the
    // hc axis (x.unflatten(-1, (hc, -1)).mean(dim=-2)).
    final_mhc_ = std::make_unique<Mhc>("", creation_context, mhc_buffers_);
    if (runtime_config_.mtp_step_num > 0) {
      const int nextn_idx = pipeline_config_.lower_nextn_layer_idx;
      const std::string prefix = fmt::format("model.layers.{}", nextn_idx);
      layers_[nextn_idx] = std::make_shared<Glm5NextDecoderLayer>(
          nextn_idx, creation_context, model_creation_config, mhc_buffers_, mla_buffers_, moe_buffer_,
          shared_expert_buffer_);
      nextn_layers_[nextn_idx] =
          std::make_shared<Glm5NextMtpLayer>(nextn_idx, creation_context, model_creation_config, layers_[nextn_idx]);
      nextn_shared_head_norm_ = std::make_unique<Layernorm>(
          prefix + ".shared_head.norm.weight", base_model_config_->layernorm_eps, creation_context, "rmsnorm");
      next_step_hidden_tensors_.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                                             std::vector<size_t>{max_token_num * base_model_config_->hidden_units});
      GetForwardingContext()->GetForwardingBuffers()->SetExternalNextStepHiddenBuffer(&next_step_hidden_tensors_);
      draft_model_ = std::make_unique<Glm5NextMtpDraftModel>(&nextn_layers_, nextn_shared_head_norm_.get(),
                                                             pipeline_config_.lower_nextn_layer_idx,
                                                             pipeline_config_.upper_nextn_layer_idx);
    }
  }

  return Status();
}

Status Glm5NextModel::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
  PROFILE_EVENT_SCOPE(GLM5_LayerForward_, "GLM5_LayerForward", forwarding_context.GetCurrentRank());
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
#ifdef ENABLE_KUNLUN
  SpCommunicator::StepScope sp_scope(sp_communicator_.get());
  if (run_mode == RunMode::kMain && sp_communicator_ &&
      sp_communicator_->Active(residual_buffer[0].shape[0], forwarding_context.IsGraphCapturing())) {
    Tensor local_input = sp_communicator_->InputBuffer();
    STATUS_CHECK_RETURN(sp_communicator_->ScatterToLocal(residual_buffer[0], local_input));
  }
#endif

  for (int layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
       layer_idx <= forwarding_context.GetPipelineConfig().upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context));
  }

#ifdef ENABLE_KUNLUN
  if (sp_communicator_ && sp_communicator_->IsActive()) {
    STATUS_CHECK_RETURN(sp_communicator_->AllGather(sp_communicator_->InputBuffer(), residual_buffer[0]));
  }
#endif

  return Status();
}

}  // namespace ksana_llm
