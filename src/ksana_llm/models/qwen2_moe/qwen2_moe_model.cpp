/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/qwen2_moe/qwen2_moe_model.h"

namespace ksana_llm {

template <typename T>
Qwen2MoeModel<T>::Qwen2MoeModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                                std::shared_ptr<BaseWeight> base_weight)
    : CommonModel<T>(model_config, rank, context), CommonMoeModel<T>(model_config, rank, context) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.moe_scale_norm_mode = MoeScaleNormMode::NO_NORM;
  model_run_config.qkv_add_bias = true;
  InitRunConfig(model_run_config, base_weight);
}

template <typename T>
void Qwen2MoeModel<T>::InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight) {
  GetBlockManager()->SetDeviceId(rank_);
  CommonMoeModel<T>::InitRunConfig(model_run_config, base_weight);
#ifdef ENABLE_CUDA
  if (model_config_.has_shared_experts) {
    DataType weight_type = model_config_.weight_data_type;
    DataType input_type = weight_type;
    DataType output_type = weight_type;

    size_t max_token_num = model_config_.max_scheduler_token_num;
    STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(share_gating_buffer_[0], {max_token_num}, weight_type));

    if (model_config_.has_shared_experts) {
      CommonMoeModel<T>::CreateShareProjLayer(base_weight);
    }
    share_expert_gating_layer_ =
        matmul_layer_factory_->AutoCreateLayer(base_weight, "model.layers.0.mlp.shared_expert_gate.weight", weight_type,
                                               input_type, output_type, model_config_.quant_config.backend, {});
    sigmoid_layer_ = std::make_shared<SigmoidLayer<T>>();
    sigmoid_layer_->Init({}, context_, rank_);
    mul_layer_ = std::make_shared<MulLayer<T>>();
    mul_layer_->Init({}, context_, rank_);
  }
#endif
}

template <typename T>
Status Qwen2MoeModel<T>::CommonMlp(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                   const std::vector<Tensor>& mlp_input, const bool is_multi_token_forward) {
  if (model_config_.has_shared_experts) {
#ifdef ENABLE_CUDA
    // Expert gating MatMul
    Tensor expert_gating_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate.weight", layer_idx));
    STATUS_CHECK_RETURN(expert_gating_layer_->Forward({mlp_input[0], expert_gating_weight}, gated_buffer_));

    // MOE layer
    Tensor expert_up_gate_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.experts.up_gate_proj.weight", layer_idx));
    Tensor expert_down_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.experts.down_proj.weight", layer_idx));
    STATUS_CHECK_RETURN(
        moe_layer_->Forward({mlp_input[0], gated_buffer_[0], expert_up_gate_weight, expert_down_weight}, moe_buffer_));

    // Expert share gating MatMul
    Tensor share_expert_gating_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.shared_expert_gate.weight", layer_idx));
    STATUS_CHECK_RETURN(
        share_expert_gating_layer_->Forward({mlp_input[0], share_expert_gating_weight}, share_gating_buffer_));

    CommonMoeModel<T>::CommonShareMlp(layer_idx, base_weight, mlp_input);

    // Expert share gating sigmoid
    STATUS_CHECK_RETURN(sigmoid_layer_->Forward(share_gating_buffer_, share_gating_buffer_));
    // Expert share gating mul
    if (model_communicator_) {
      STATUS_CHECK_RETURN(mul_layer_->Forward({share_gating_buffer_[0], reduce_buffer_[0]}, hidden_buffer_1_));
      STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_1_[0], moe_buffer_[0]}, reduce_buffer_));
    } else {
      STATUS_CHECK_RETURN(mul_layer_->Forward({share_gating_buffer_[0], hidden_buffer_0_[0]}, hidden_buffer_1_));
      STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_1_[0], moe_buffer_[0]}, hidden_buffer_0_));
    }

    CommonModel<T>::CommonAllReduce(is_multi_token_forward);
#endif
  } else {
    CommonMoeModel<T>::CommonMlp(layer_idx, base_weight, mlp_input, is_multi_token_forward);
  }
  return Status();
}

template class Qwen2MoeModel<float>;
template class Qwen2MoeModel<float16>;
#ifdef ENABLE_BFLOAT16
template class Qwen2MoeModel<bfloat16>;
#endif
}  // namespace ksana_llm
