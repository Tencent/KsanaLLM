/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/deepseek_v3/deepseek_v3_model.h"

namespace ksana_llm {

template <typename T>
DeepSeekV3Model<T>::DeepSeekV3Model(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                                    std::shared_ptr<BaseWeight> base_weight)
    : CommonModel<T>(model_config, rank, context),
      CommonMlaModel<T>(model_config, rank, context),
      CommonMoeModel<T>(model_config, rank, context) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  if (model_config_.mla_config.q_lora_rank != 0) {
    model_run_config.moe_scale_norm_mode = MoeScaleNormMode::RE_NORM;
  } else {
    model_run_config.moe_scale_norm_mode = MoeScaleNormMode::NO_NORM;
  }
  model_run_config.qkv_add_bias = true;
  InitRunConfig(model_run_config, base_weight);
}

template <typename T>
void DeepSeekV3Model<T>::InitRunConfig(const ModelRunConfig& model_run_config,
                                       std::shared_ptr<BaseWeight> base_weight) {
  ModelRunConfig deep_seek_v3_model_run_config = model_run_config;
  deep_seek_v3_model_run_config.is_neox = false;
  GetBlockManager()->SetDeviceId(rank_);
  CommonMoeModel<T>::InitRunConfig(deep_seek_v3_model_run_config, base_weight);
  CommonMlaModel<T>::InitRunConfig(deep_seek_v3_model_run_config, base_weight);
  CommonMoeModel<T>::CreateShareProjLayer(base_weight);
}
template <typename T>
Status DeepSeekV3Model<T>::CommonAttention(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                           const std::vector<Tensor>& attention_input,
                                           const bool is_multi_token_forward) {
  CommonMlaModel<T>::CommonAttention(layer_idx, base_weight, attention_input, is_multi_token_forward);
  return Status();
}
template <typename T>
Status DeepSeekV3Model<T>::CommonMlp(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                     const std::vector<Tensor>& mlp_input, const bool is_multi_token_forward) {
  size_t seq_len = mlp_input[0].shape[0];
  size_t hidden_units = mlp_input[0].shape[1];

  BaseModel::PushProfileEvent(fmt::format("CommonMlp_seq_len_{}_hidden_units_{}", seq_len, hidden_units));
  // const_cast<Tensor&>(mlp_input[0]).SaveToFile(fmt::format("d.{}.mlp_input", layer_idx));
  if (layer_idx < model_config_.moe_config.first_k_dense_replace) {
    // DeviceSynchronize();
    // KLLM_LOG_DEBUG <<"";
    BaseModel::PushProfileEvent("CommonMlp");
    CommonModel<T>::CommonMlp(layer_idx, base_weight, mlp_input, is_multi_token_forward);
    BaseModel::PopProfileEvent();
    // hidden_buffer_0_[0].SaveToFile(fmt::format("d.{}.mlp_final_o_rank_{}", layer_idx, rank_));
    // DeviceSynchronize();
    // KLLM_LOG_DEBUG <<"";
  } else {
#ifdef ENABLE_CUDA
    // Expert gating MatMul
    Tensor expert_gating_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate.weight", layer_idx));
    // expert_gating_weight.SaveToFile(fmt::format("d.{}.gate.weight", layer_idx));
    BaseModel::PushProfileEvent("gate");
    STATUS_CHECK_RETURN(expert_gating_layer_->Forward({mlp_input[0], expert_gating_weight}, gated_buffer_));
    BaseModel::PopProfileEvent();
    // DeviceSynchronize();
    // KLLM_LOG_DEBUG <<"";
    // gated_buffer_[0].SaveToFile(fmt::format("d.{}.router_logits", layer_idx));
    // const_cast<Tensor&>(mlp_input[0]).SaveToFile(fmt::format("d.{}.hidden_states", layer_idx));
    // MOE layer
    Tensor expert_up_gate_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.experts.up_gate_proj.weight", layer_idx));
    Tensor expert_down_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.experts.down_proj.weight", layer_idx));
    Tensor e_score_correction_bias_weight;
    if (model_config_.moe_config.use_e_score_correction_bias) {
      e_score_correction_bias_weight =
          base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate.e_score_correction_bias", layer_idx));
    }
    // expert_up_gate_weight.SaveToFile(fmt::format("d.{}.expert_up_gate_weight", layer_idx));
    // expert_down_weight.SaveToFile(fmt::format("d.{}.expert_down_weight", layer_idx));
    BaseModel::PushProfileEvent("MOE");
    STATUS_CHECK_RETURN(moe_layer_->Forward(
        {mlp_input[0], gated_buffer_[0], expert_up_gate_weight, expert_down_weight, e_score_correction_bias_weight},
        moe_buffer_));
    BaseModel::PopProfileEvent();
    // DeviceSynchronize();
    // KLLM_LOG_DEBUG <<"";
    // moe_buffer_[0].SaveToFile(fmt::format("d.{}.final_hidden_states", layer_idx));
    BaseModel::PushProfileEvent("CommonShareMlp");
    CommonMoeModel<T>::CommonShareMlp(layer_idx, base_weight, mlp_input);
    BaseModel::PopProfileEvent();
    // hidden_buffer_0_[0].SaveToFile(fmt::format("d.{}.shared_output", layer_idx));

    // Add moe output and share_expert output
    if (model_communicator_) {
      STATUS_CHECK_RETURN(add_layer_->Forward({reduce_buffer_[0], moe_buffer_[0]}, reduce_buffer_));

      // DeviceSynchronize();
      // KLLM_LOG_DEBUG <<"";
      // reduce_buffer_[0].SaveToFile(fmt::format("d.{}.final_hidden_states_add", layer_idx));
    } else {
      BaseModel::PushProfileEvent("add_layer_");
      STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_0_[0], moe_buffer_[0]}, hidden_buffer_0_));
      BaseModel::PopProfileEvent();
      // DeviceSynchronize();
      // KLLM_LOG_DEBUG <<"";
      // hidden_buffer_0_[0].SaveToFile(fmt::format("d.{}.final_hidden_states_add", layer_idx));
    }
    BaseModel::PushProfileEvent("CommonAllReduce");
    CommonModel<T>::CommonAllReduce(is_multi_token_forward);
    BaseModel::PopProfileEvent();
    // hidden_buffer_0_[0].SaveToFile(fmt::format("d.{}.final_hidden_states_add_reduce", layer_idx));
    // DeviceSynchronize();
    // KLLM_LOG_DEBUG <<"";
#endif
  }
  BaseModel::PopProfileEvent();
  return Status();
}

template class DeepSeekV3Model<float>;
template class DeepSeekV3Model<float16>;
#ifdef ENABLE_BFLOAT16
template class DeepSeekV3Model<bfloat16>;
#endif
}  // namespace ksana_llm
