/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/deepseek_v3/deepseek_v3_model.h"

#include <vector>

#include "ksana_llm/layers/assemble_tokens_hidden_layer.h"
#include "ksana_llm/layers/concat_layer.h"
#include "ksana_llm/layers/emb_lookup_layer.h"
#include "ksana_llm/profiler/sched_event_tracer.h"
#include "ksana_llm/profiler/profile_event.h"
#include "ksana_llm/utils/common_device.h"
#include "ksana_llm/utils/device_utils.h"

namespace ksana_llm {

template <typename T>
DeepSeekV3DecoderLayer<T>::DeepSeekV3DecoderLayer(int layer_idx, bool is_moe, LayerCreationContext<T>& creation_context,
                                                  ModelCreationConfig& model_creation_config, MlaBuffers& mla_buffers,
                                                  TensorBuffer* moe_buffer)
    : is_moe_(is_moe), mla_buffers_(mla_buffers), moe_buffer_(moe_buffer) {
  bool is_neox = false;
  layer_idx_ = layer_idx;
  rank_ = creation_context.rank;
  enable_full_shared_expert_ = model_creation_config.attn_config.model_config.enable_full_shared_expert;

  MoeScaleNormMode moe_scale_norm_mode;
  if (model_creation_config.attn_config.model_config.mla_config.q_lora_rank != 0) {
    moe_scale_norm_mode = MoeScaleNormMode::RE_NORM;
  } else {
    moe_scale_norm_mode = MoeScaleNormMode::NO_NORM;
  }

  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  pre_attention_add_norm_ = std::make_shared<AddNorm<T>>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);

  input_layernorm_ = std::make_shared<Layernorm<T>>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);

  add_ = std::make_shared<Add<T>>(creation_context);

  post_attention_add_norm_ =
      std::make_shared<AddNorm<T>>(layer_prefix + ".post_attention_layernorm.weight",
                                   model_creation_config.layernorm_config.layernorm_eps, creation_context);

  if (is_moe) {
    shared_mlp_ = std::make_shared<TwoLayeredFFN<T>>(layer_idx, creation_context, model_creation_config,
                                                     ".mlp.shared_expert.{}.weight");
    expert_gate_ = std::make_shared<Linear<T>>(layer_prefix + ".mlp.gate.weight", creation_context,
                                               model_creation_config.attn_config.model_config.quant_config.backend);
    if (model_creation_config.attn_config.model_config.moe_config.use_e_score_correction_bias) {
      moe_ = std::make_shared<MoE<T>>(
          layer_prefix + ".mlp.experts.up_gate_proj.weight", layer_prefix + ".mlp.experts.down_proj.weight",
          layer_prefix + ".mlp.gate.e_score_correction_bias", creation_context, moe_scale_norm_mode);
    } else {
      moe_ = std::make_shared<MoE<T>>(layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                      layer_prefix + ".mlp.experts.down_proj.weight", creation_context,
                                      moe_scale_norm_mode);
    }
  } else {
    mlp_ = std::make_shared<TwoLayeredFFN<T>>(layer_idx, creation_context, model_creation_config);
  }

  // mla should be init after linear, because mla will reuse workspace buffer which is created by linear layers
  mla_ = std::make_shared<MultiHeadLatentAttention<T>>(layer_idx, is_neox, creation_context, model_creation_config,
                                                       mla_buffers_);

  tp_comm_ = std::make_shared<TpCommunicator<T>>();

  attn_dp_comm_ = std::make_unique<AttnDpCommunicator<T>>();
}

template <typename T>
Status DeepSeekV3DecoderLayer<T>::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                          ForwardingContext<T>& forwarding_context, bool need_add_residual_before_attn,
                                          bool need_add_residual_after_mlp) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.buffers_->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.buffers_->shared_buffer);
  CREATE_BUFFER_SCOPE(dp_input_buffer_tensors, forwarding_context.buffers_->dp_input_buffer);
  if (need_add_residual_before_attn) {  // Adding the residual should have been done after mlp in the previous layer for
                                        // better performance.
    pre_attention_add_norm_->Forward({hidden_buffer_tensors_0[0], residual_buffer[0]}, hidden_buffer_tensors_0);
  } else {
    input_layernorm_->Forward(residual_buffer, hidden_buffer_tensors_0);
  }

  attn_dp_comm_->PrepareInput(dp_input_buffer_tensors, hidden_buffer_tensors_0, forwarding_context);

  // Common attention
  mla_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context);

  ProfileEvent::PushEvent("DS_PostAttentionAllReduce", forwarding_context.rank_);
  if (forwarding_context.attn_data_parallel_size_ > 1) {
    // NOTE(karlluo): for attention data parallel, we need to do allreduce inner attention dp and then allgather the
    // alreduce result. for example, if we have 4 GPUs(tensor_para_size = 4), and each 2 GPUs relate to 1 attention
    // dp(attn_data_para_size = 2).
    // |-----------------TP 4------------------|
    // |  GPU 0  |  GPU 1  |  GPU 2  |  GPU 3  |
    // |  attn dp size = 2 |  attn dp size = 2 |
    // |  dp group id = 0  |  dp group id = 1  |
    // |    embedding tensor para forward      |
    // |              all gather               |
    // |----------------barrier----------------|
    // |    layernorm tensor para forward      |
    // |---------------------------------------|
    // |   attn data para  |   attn data para  |
    // |---------------------------------------|
    // | group all reduce  | group all reduce  |
    // |---------------------------------------|
    // |              all gather               |
    // |----------------barrier----------------|
    // |       MOE tensor para forward         |
    // |---------------------------------------|
    attn_dp_comm_->ReorderOutput(reduce_buffer_tensors, hidden_buffer_tensors_0, dp_input_buffer_tensors,
                                 forwarding_context);
  } else {
    tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
  }
  ProfileEvent::PopEvent();

  post_attention_add_norm_->Forward({hidden_buffer_tensors_0[0], residual_buffer[0]}, hidden_buffer_tensors_0);

  // Common mlp
  STATUS_CHECK_RETURN(
      CommonMlp(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));

  // Mlp all reduce
  if (!enable_full_shared_expert_ || !is_moe_) {
    ProfileEvent::PushEvent("DS_CommonAllReduce", forwarding_context.rank_);
    tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
    ProfileEvent::PopEvent();
  }

  // Mlp residual add
  // need_add_residual_after_mlp==false: residual is expected to be added before attn in the next layer for better
  // performance.
  if (need_add_residual_after_mlp) {
    STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], residual_buffer[0], residual_buffer));
  }
  return Status();
}

template <typename T>
Status DeepSeekV3DecoderLayer<T>::CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0,
                                            std::vector<Tensor>& reduce_buffer_tensors,
                                            const bool is_multi_token_forward,
                                            ForwardingContext<T>& forwarding_context) {
  size_t seq_len = hidden_buffer_tensors_0[0].shape[0];
  size_t hidden_units = hidden_buffer_tensors_0[0].shape[1];

  ProfileEvent::PushEvent(fmt::format("DS_CommonMlp_seq_len_{}_hidden_units_{}", seq_len, hidden_units),
                          forwarding_context.rank_);

  if (!is_moe_) {
    ProfileEvent::PushEvent("CommonMlp", forwarding_context.rank_);
    mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context);
    ProfileEvent::PopEvent();
  } else {
    CREATE_BUFFER_SCOPE(common_mlp_buffer_tensors, moe_buffer_);
    auto& gated_buffer_ = common_mlp_buffer_tensors;
    // Expert gating MatMul
    ProfileEvent::PushEvent("gate", forwarding_context.rank_);
    STATUS_CHECK_RETURN(expert_gate_->Forward(hidden_buffer_tensors_0, gated_buffer_));
    ProfileEvent::PopEvent();

    ProfileEvent::PushEvent("MOE", forwarding_context.rank_);
    STATUS_CHECK_RETURN(moe_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0], reduce_buffer_tensors));
    ProfileEvent::PopEvent();

    ProfileEvent::PushEvent("CommonShareMlp", forwarding_context.rank_);
    STATUS_CHECK_RETURN(shared_mlp_->Forward(hidden_buffer_tensors_0, common_mlp_buffer_tensors, is_multi_token_forward,
                                             forwarding_context));
    ProfileEvent::PopEvent();

    if (enable_full_shared_expert_) {
      ProfileEvent::PushEvent("DS_CommonAllReduce", forwarding_context.rank_);
      tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
      ProfileEvent::PopEvent();
    }

    /*
     * Add moe output and share_expert output:
     *
     * When model_communicator_ is False, which means device_num = 1:
     *     MoeOutput          saved in reduce_buffer_tensors
     *     SharedExpertOutput saved in hidden_buffer_tensors_0
     *     CommonMlp Output = reduce_buffer_tensors + hidden_buffer_tensors_0
     *
     * When model_communicator_ is True, and enable_full_shared_expert_ is False:
     *     MoeOutput          saved in reduce_buffer_tensors
     *     SharedExpertOutput saved in common_mlp_buffer_tensors
     *     CommonMlp Output = reduce_buffer_tensors + common_mlp_buffer_tensors
     *
     * When model_communicator_ is True, and enable_full_shared_expert_ is True:
     *     MoeOutput          saved in hidden_buffer_tensors_0
     *     SharedExpertOutput saved in common_mlp_buffer_tensors
     *     CommonMlp Output = hidden_buffer_tensors_0 + common_mlp_buffer_tensors
     */
    ProfileEvent::PushEvent("add_layer", forwarding_context.rank_);
    if (forwarding_context.model_communicator_) {
      if (enable_full_shared_expert_) {
        STATUS_CHECK_RETURN(
            add_->Forward(hidden_buffer_tensors_0[0], common_mlp_buffer_tensors[0], hidden_buffer_tensors_0));
      } else {
        STATUS_CHECK_RETURN(
            add_->Forward(reduce_buffer_tensors[0], common_mlp_buffer_tensors[0], reduce_buffer_tensors));
      }
    } else {
      STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0], hidden_buffer_tensors_0));
    }
    ProfileEvent::PopEvent();
  }

  ProfileEvent::PopEvent();
  return Status();
}

template <typename T>
DeepSeekV3MtpLayer<T>::DeepSeekV3MtpLayer(const int layer_idx, LayerCreationContext<T>& creation_context,
                                          ModelCreationConfig& model_creation_config,
                                          std::shared_ptr<DeepSeekV3DecoderLayer<T>> decoder_layer) {
  enorm_ =
      std::make_shared<Layernorm<T>>(fmt::format("model.layers.{}.enorm.weight", layer_idx),
                                     model_creation_config.attn_config.model_config.layernorm_eps, creation_context);
  hnorm_ =
      std::make_shared<Layernorm<T>>(fmt::format("model.layers.{}.hnorm.weight", layer_idx),
                                     model_creation_config.attn_config.model_config.layernorm_eps, creation_context);

  concat_layer_ = std::make_shared<ConcatLayer<T>>();
  concat_layer_->Init({size_t{1}}, creation_context.context, creation_context.rank);

  gather_layer_ = std::make_shared<AssembleTokensHiddenLayer<T>>();
  gather_layer_->Init({}, creation_context.context, creation_context.rank);

  emb_lookup_layer_ = std::make_shared<EmbLookupLayer<T>>();
  emb_lookup_layer_->Init({}, creation_context.context, creation_context.rank);

  eh_proj_ = std::make_shared<Linear<T>>(fmt::format("model.layers.{}.eh_proj.weight", layer_idx), creation_context,
                                         model_creation_config.attn_config.model_config.quant_config.backend);

  decoder_layer_ = decoder_layer;

  tp_comm_ = std::make_shared<TpCommunicator<T>>();
}

template <typename T>
Status DeepSeekV3MtpLayer<T>::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext<T>& forwarding_context) {
  RecordRequestSchedEvents(forwarding_context.batch_event_info, forwarding_context.rank_,
                           forwarding_context.model_input_->attn_dp_group_id_, "MTP", RequestEventPhase::Begin);
  auto& mtp_hidden_buffer = forwarding_context.buffers_->mtp_hidden_buffer_tensors;
  const auto& model_input = forwarding_context.model_input_;
  {
    CREATE_BUFFER_SCOPE(shared_buffer, forwarding_context.buffers_->shared_buffer);

    // Embedding Norm
    enorm_->Forward(residual_buffer, residual_buffer);

    // gather last token hidden
    STATUS_CHECK_RETURN(gather_layer_->Forward(
        {mtp_hidden_buffer[0], forwarding_context.model_input_->nextn_hidden_idx_uint64_tensor}, shared_buffer));

    // last token hidden norm
    hnorm_->Forward(shared_buffer, mtp_hidden_buffer);

    // concat embedding_norm and hidden norm
    concat_layer_->Forward({residual_buffer[0], mtp_hidden_buffer[0]}, shared_buffer);

    // linear, no bias. hidden_units * 2 -> hidden_units
    STATUS_CHECK_RETURN(eh_proj_->Forward(shared_buffer[0], residual_buffer));
    tp_comm_->AllGather(residual_buffer[0], mtp_hidden_buffer[0], forwarding_context);
  }
  const bool is_multi_token_forward = model_input->multi_token_request_num > 0;
  STATUS_CHECK_RETURN(decoder_layer_->Forward(residual_buffer, is_multi_token_forward, forwarding_context,
                                              /* need_add_residual_before_attn */ false,
                                              /* need_add_residual_after_mlp */ true));

  StreamSynchronize(forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_]);
  RecordRequestSchedEvents(forwarding_context.batch_event_info, forwarding_context.rank_,
                           forwarding_context.model_input_->attn_dp_group_id_, "MTP", RequestEventPhase::End);
  return Status();
}

/**********************************************************
 * DeepSeekV3Model
 ***********************************************************/

template <typename T>
DeepSeekV3Model<T>::DeepSeekV3Model(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                                    std::shared_ptr<BaseWeight> base_weight)
    : CommonModel<T>(model_config, rank, context),
      first_k_dense_replace_(model_config.moe_config.first_k_dense_replace) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;

  CommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status DeepSeekV3Model<T>::CreateLayers(LayerCreationContext<T>& creation_context,
                                        ModelCreationConfig& model_creation_config) {
  MultiHeadLatentAttention<T>::CreateBuffers(CommonModel<T>::GetBufferManager(), model_creation_config.attn_config,
                                             mla_buffers_);
  const DataType weight_type = model_creation_config.attn_config.model_config.weight_data_type;
  const size_t max_token_num = model_creation_config.attn_config.model_config.max_step_token_num;
  size_t moe_buffer_size = max_token_num * model_creation_config.attn_config.model_config.hidden_units;
  if (model_creation_config.attn_config.model_config.enable_full_shared_expert) {
    moe_buffer_size = std::max(
        moe_buffer_size, max_token_num * model_creation_config.attn_config.model_config.moe_config.moe_inter_size *
                             model_creation_config.attn_config.model_config.moe_config.num_shared_experts);
    KLLM_LOG_DEBUG << fmt::format("when using enable_full_shared_expert, moe_buffer_size = {} * max({}, {} * {})",
                                  max_token_num, model_creation_config.attn_config.model_config.hidden_units,
                                  model_creation_config.attn_config.model_config.moe_config.moe_inter_size,
                                  model_creation_config.attn_config.model_config.moe_config.num_shared_experts);
  }
  moe_buffer_ = CommonModel<T>::GetBufferManager()->CreateBufferTensor("moe_buffer_", {moe_buffer_size}, weight_type);

  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; ++layer_idx) {
    const bool is_moe = layer_idx >= first_k_dense_replace_;
    layers_[layer_idx] = std::make_shared<DeepSeekV3DecoderLayer<T>>(layer_idx, is_moe, creation_context,
                                                                     model_creation_config, mla_buffers_, moe_buffer_);
  }

  if (creation_context.pipeline_config.lower_nextn_layer_idx >=
      static_cast<int>(model_creation_config.attn_config.model_config.num_layer)) {
    for (int layer_idx = creation_context.pipeline_config.lower_nextn_layer_idx;
         layer_idx <= creation_context.pipeline_config.upper_nextn_layer_idx; ++layer_idx) {
      const bool is_moe = layer_idx >= first_k_dense_replace_;
      layers_[layer_idx] = std::make_shared<DeepSeekV3DecoderLayer<T>>(
          layer_idx, is_moe, creation_context, model_creation_config, mla_buffers_, moe_buffer_);

      // create nextn layer, give decoder layer
      nextn_layers_[layer_idx] = std::make_shared<DeepSeekV3MtpLayer<T>>(layer_idx, creation_context,
                                                                         model_creation_config, layers_[layer_idx]);
    }
  }
  return Status();
}

template <typename T>
Status DeepSeekV3Model<T>::LayerForward(ForwardingContext<T>& forwarding_context, const RunMode run_mode) {
  ProfileEvent::PushEvent("DS_LayerForward", forwarding_context.rank_);
  const bool is_multi_token_forward = forwarding_context.model_input_->multi_token_request_num > 0;
  const bool need_recv = !forwarding_context.context_->IsChief() && run_mode == RunMode::kMain;

  if (run_mode == RunMode::kMain) {
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBuffer(forwarding_context, need_recv);
    for (int layer_idx = forwarding_context.pipeline_config_.lower_layer_idx;
         layer_idx <= forwarding_context.pipeline_config_.upper_layer_idx; ++layer_idx) {
      STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(
          residual_buffer, is_multi_token_forward, forwarding_context,
          /* need_add_residual_before_attn */ layer_idx != forwarding_context.pipeline_config_.lower_layer_idx,
          /* need_add_residual_after_mlp */ layer_idx == forwarding_context.pipeline_config_.upper_layer_idx));
    }
    SetHiddenUnitBuffer(residual_buffer, forwarding_context);
  } else if (run_mode == RunMode::kNextN && !nextn_layers_.empty()) {
    forwarding_context.is_forwarding_layers = false;  // Don't record ForwardingLayers event
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBuffer(forwarding_context, need_recv);
    for (int layer_idx = forwarding_context.pipeline_config_.lower_nextn_layer_idx;
         layer_idx <= forwarding_context.pipeline_config_.upper_nextn_layer_idx; ++layer_idx) {
      STATUS_CHECK_RETURN(nextn_layers_[layer_idx]->Forward(residual_buffer, forwarding_context));
    }
  }

  ProfileEvent::PopEvent();
  return Status();
}

template class DeepSeekV3Model<float>;
template class DeepSeekV3Model<float16>;
#ifdef ENABLE_BFLOAT16
template class DeepSeekV3Model<bfloat16>;
#endif
}  // namespace ksana_llm
