/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models_new/deepseek_v3/new_deepseek_v3_model.h"

#include "ksana_llm/layers/assemble_tokens_hidden_layer.h"
#include "ksana_llm/layers/concat_layer.h"
#include "ksana_llm/layers/emb_lookup_layer.h"

namespace ksana_llm {

template <typename T>
DeepSeekV3DecoderLayer<T>::DeepSeekV3DecoderLayer(int layer_idx, bool is_moe, LayerCreationContext<T>& creation_context,
                                                  ModelCreationConfig& model_creation_config, MlaBuffers& mla_buffers,
                                                  std::vector<Tensor>& moe_buffer)
    : is_moe_(is_moe), mla_buffers_(mla_buffers), moe_buffer_(moe_buffer) {
  bool is_neox = false;

  MoeScaleNormMode moe_scale_norm_mode;
  if (model_creation_config.attn_config.model_config.mla_config.q_lora_rank != 0) {
    moe_scale_norm_mode = MoeScaleNormMode::RE_NORM;
  } else {
    moe_scale_norm_mode = MoeScaleNormMode::NO_NORM;
  }

  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  input_layernorm_ = std::make_shared<Layernorm<T>>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);

  post_attention_layernorm_ =
      std::make_shared<Layernorm<T>>(layer_prefix + ".post_attention_layernorm.weight",
                                     model_creation_config.layernorm_config.layernorm_eps, creation_context);

  add_ = std::make_shared<Add<T>>(creation_context);

  if (is_moe) {
    std::vector<std::string> shared_expert_weight_names = {".mlp.shared_expert.gate_proj.weight",
                                                           ".mlp.shared_expert.up_proj.weight",
                                                           ".mlp.shared_expert.down_proj.weight"};
    shared_mlp_ = std::make_shared<TwoLayeredFFN<T>>(layer_idx, creation_context, model_creation_config,
                                                     shared_expert_weight_names);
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
}

template <typename T>
Status DeepSeekV3DecoderLayer<T>::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                          ForwardingContext<T>& forwarding_context_) {
  // Pre attn layernorm
  input_layernorm_->Forward(residual_buffer, forwarding_context_.f_buffers_.hidden_buffer_0_);

  // Common attention
  mla_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_, forwarding_context_);

  forwarding_context_.perf_profiler_->PushProfileEvent("CommonAllReduce");
  tp_comm_->AllReduce(is_multi_token_forward, forwarding_context_);
  forwarding_context_.perf_profiler_->PopProfileEvent();
  // Attn residual add
  STATUS_CHECK_RETURN(
      add_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0], residual_buffer[0], residual_buffer));

  // Pre mlp layernorm
  post_attention_layernorm_->Forward(residual_buffer, forwarding_context_.f_buffers_.hidden_buffer_0_);

  // Common mlp
  STATUS_CHECK_RETURN(
      CommonMlp(forwarding_context_.f_buffers_.hidden_buffer_0_, is_multi_token_forward, forwarding_context_));

  forwarding_context_.perf_profiler_->PushProfileEvent("CommonAllReduce");
  tp_comm_->AllReduce(is_multi_token_forward, forwarding_context_);
  forwarding_context_.perf_profiler_->PopProfileEvent();

  // Mlp residual add
  STATUS_CHECK_RETURN(
      add_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0], residual_buffer[0], residual_buffer));

  return Status();
}

template <typename T>
Status DeepSeekV3DecoderLayer<T>::CommonMlp(const std::vector<Tensor>& mlp_input, const bool is_multi_token_forward,
                                            ForwardingContext<T>& forwarding_context_) {
  size_t seq_len = mlp_input[0].shape[0];
  size_t hidden_units = mlp_input[0].shape[1];

  forwarding_context_.perf_profiler_->PushProfileEvent(
      fmt::format("CommonMlp_seq_len_{}_hidden_units_{}", seq_len, hidden_units));

  if (!is_moe_) {
    forwarding_context_.perf_profiler_->PushProfileEvent("CommonMlp");
    mlp_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_, is_multi_token_forward, forwarding_context_);
    forwarding_context_.perf_profiler_->PopProfileEvent();
  } else {
    // Expert gating MatMul
    forwarding_context_.perf_profiler_->PushProfileEvent("gate");
    STATUS_CHECK_RETURN(expert_gate_->Forward(mlp_input, forwarding_context_.f_buffers_.gated_buffer_));
    forwarding_context_.perf_profiler_->PopProfileEvent();

    forwarding_context_.perf_profiler_->PushProfileEvent("MOE");
    STATUS_CHECK_RETURN(moe_->Forward(mlp_input[0], forwarding_context_.f_buffers_.gated_buffer_[0], moe_buffer_));
    forwarding_context_.perf_profiler_->PopProfileEvent();

    forwarding_context_.perf_profiler_->PushProfileEvent("CommonShareMlp");
    STATUS_CHECK_RETURN(shared_mlp_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_, is_multi_token_forward,
                                             forwarding_context_));
    forwarding_context_.perf_profiler_->PopProfileEvent();

    // Add moe output and share_expert output
    if (forwarding_context_.model_communicator_) {
      STATUS_CHECK_RETURN(add_->Forward(forwarding_context_.f_buffers_.reduce_buffer_[0], moe_buffer_[0],
                                        forwarding_context_.f_buffers_.reduce_buffer_));

    } else {
      forwarding_context_.perf_profiler_->PushProfileEvent("add_layer_");
      STATUS_CHECK_RETURN(add_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0], moe_buffer_[0],
                                        forwarding_context_.f_buffers_.hidden_buffer_0_));

      forwarding_context_.perf_profiler_->PopProfileEvent();
    }
  }

  forwarding_context_.perf_profiler_->PopProfileEvent();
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
Status DeepSeekV3MtpLayer<T>::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext<T>& forwarding_context_) {
  auto& mtp_hidden_buffer = forwarding_context_.f_buffers_.mtp_hidden_buffer_;
  auto& shared_buffer = forwarding_context_.f_buffers_.shared_buffer_;
  const auto& model_input = forwarding_context_.model_input_;

  // Embedding Norm
  enorm_->Forward(residual_buffer, residual_buffer);

  // gather last token hidden
  STATUS_CHECK_RETURN(gather_layer_->Forward(
      {mtp_hidden_buffer[0], forwarding_context_.model_input_->nextn_hidden_idx_uint64_tensor}, shared_buffer));

  // last token hidden norm
  hnorm_->Forward(shared_buffer, mtp_hidden_buffer);

  // concat embedding_norm and hidden norm
  concat_layer_->Forward({residual_buffer[0], mtp_hidden_buffer[0]}, shared_buffer);

  // linear, no bias. hidden_units * 2 -> hidden_units
  STATUS_CHECK_RETURN(eh_proj_->Forward(shared_buffer[0], residual_buffer));
  tp_comm_->AllGather(residual_buffer[0], mtp_hidden_buffer[0], forwarding_context_);

  const bool is_multi_token_forward = model_input->multi_token_request_num > 0;
  STATUS_CHECK_RETURN(decoder_layer_->Forward(residual_buffer, is_multi_token_forward, forwarding_context_));

  return Status();
}

/**********************************************************
 * NewDeepSeekV3Model
 ***********************************************************/

template <typename T>
NewDeepSeekV3Model<T>::NewDeepSeekV3Model(const ModelConfig& model_config, const int rank,
                                          std::shared_ptr<Context> context, std::shared_ptr<BaseWeight> base_weight)
    : NewCommonModel<T>(model_config, rank, context),
      first_k_dense_replace_(model_config.moe_config.first_k_dense_replace) {
  NewModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;

  NewCommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status NewDeepSeekV3Model<T>::CreateLayers(LayerCreationContext<T>& creation_context,
                                           ModelCreationConfig& model_creation_config) {
  MultiHeadLatentAttention<T>::CreateBuffers(NewCommonModel<T>::GetBufferManager(), model_creation_config.attn_config,
                                             mla_buffers_);
  const DataType weight_type = model_creation_config.attn_config.model_config.weight_data_type;
  const size_t max_token_num = model_creation_config.attn_config.model_config.max_scheduler_token_num;
  const size_t moe_buffer_size = max_token_num * model_creation_config.attn_config.model_config.hidden_units;
  STATUS_CHECK_FAILURE(NewCommonModel<T>::CreateBufferTensor(moe_buffer_[0], {moe_buffer_size}, weight_type));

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
Status NewDeepSeekV3Model<T>::LayerForward(ForwardingContext<T>& forwarding_context_, const RunMode run_mode) {
  const bool is_multi_token_forward = forwarding_context_.model_input_->multi_token_request_num > 0;
  const bool need_recv = !forwarding_context_.context_->IsChief() && run_mode == RunMode::kMain;
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBuffer(forwarding_context_, need_recv);

  if (run_mode == RunMode::kMain) {
    for (int layer_idx = forwarding_context_.pipeline_config_.lower_layer_idx;
         layer_idx <= forwarding_context_.pipeline_config_.upper_layer_idx; ++layer_idx) {
      STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context_));
    }
    SetHiddenUnitBuffer(residual_buffer, forwarding_context_);
  } else if (run_mode == RunMode::kNextN && !nextn_layers_.empty()) {
    for (int layer_idx = forwarding_context_.pipeline_config_.lower_nextn_layer_idx;
         layer_idx <= forwarding_context_.pipeline_config_.upper_nextn_layer_idx; ++layer_idx) {
      STATUS_CHECK_RETURN(nextn_layers_[layer_idx]->Forward(residual_buffer, forwarding_context_));
    }
  }

  return Status();
}

template class NewDeepSeekV3Model<float>;
template class NewDeepSeekV3Model<float16>;
#ifdef ENABLE_BFLOAT16
template class NewDeepSeekV3Model<bfloat16>;
#endif
}  // namespace ksana_llm
