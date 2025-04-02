/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/common_moe/common_moe_model.h"

namespace ksana_llm {

template <typename T>
CommonMoeModel<T>::CommonMoeModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context)
    : CommonModel<T>(model_config, rank, context) {}

template <typename T>
void CommonMoeModel<T>::InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight) {
  CommonModel<T>::InitRunConfig(model_run_config, base_weight);
  GetBlockManager()->SetDeviceId(rank_);
  first_k_dense_replace_ = model_config_.moe_config.first_k_dense_replace;
#ifdef ENABLE_CUDA
  DataType weight_type = model_config_.weight_data_type;
  DataType input_type = weight_type;
  DataType output_type = weight_type;

  const bool exist_nextn = pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(model_config_.num_layer);
  const std::string layer_prefix = fmt::format(
      "model.layers.{}", exist_nextn ? pipeline_config_.upper_nextn_layer_idx : pipeline_config_.upper_layer_idx);
  if (model_config_.moe_config.first_k_dense_replace <= pipeline_config_.upper_layer_idx || exist_nextn) {
    moe_layer_ = matmul_layer_factory_->AutoCreateMoeLayer(
        base_weight,
        std::vector<std::string>{layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                 layer_prefix + ".mlp.experts.down_proj.weight"},
        weight_type, input_type, output_type, {model_run_config.moe_scale_norm_mode});

    expert_gating_layer_ =
        matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".mlp.gate.weight", weight_type, input_type,
                                               output_type, model_config_.quant_config.backend, {});
  }
#endif

  // CommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status CommonMoeModel<T>::CreateShareProjLayer(std::shared_ptr<BaseWeight>& base_weight) {
  DataType weight_type = model_config_.weight_data_type;
  DataType input_type = weight_type;
  DataType output_type = weight_type;

  size_t max_token_num = model_config_.max_scheduler_token_num;
  size_t moe_buffer_size = max_token_num * model_config_.hidden_units;
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(moe_buffer_[0], {moe_buffer_size}, weight_type));

#ifdef ENABLE_CUDA
  const bool exist_nextn = pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(model_config_.num_layer);
  const std::string layer_prefix = fmt::format(
      "model.layers.{}", exist_nextn ? pipeline_config_.upper_nextn_layer_idx : pipeline_config_.upper_layer_idx);
  if (model_config_.moe_config.first_k_dense_replace <= pipeline_config_.upper_layer_idx || exist_nextn) {
    share_expert_gate_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(
        base_weight, layer_prefix + ".mlp.shared_expert.gate_proj.weight", weight_type, input_type, output_type,
        model_config_.quant_config.backend, {});

    share_expert_up_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(
        base_weight, layer_prefix + ".mlp.shared_expert.up_proj.weight", weight_type, input_type, output_type,
        model_config_.quant_config.backend, {});

    share_expert_down_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(
        base_weight, layer_prefix + ".mlp.shared_expert.down_proj.weight", weight_type, input_type, output_type,
        model_config_.quant_config.backend, {});
  }
#endif
  return Status();
}

template <typename T>
Status CommonMoeModel<T>::CommonMlp(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                    const std::vector<Tensor>& mlp_input, const bool is_multi_token_forward) {
#ifdef ENABLE_CUDA
  // Expert share gating MatMul
  Tensor expert_gating_weight = base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate.weight", layer_idx));
  STATUS_CHECK_RETURN(expert_gating_layer_->Forward({mlp_input[0], expert_gating_weight}, gated_buffer_));

  // MOE layer
  Tensor expert_up_gate_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.experts.up_gate_proj.weight", layer_idx));
  Tensor expert_down_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.experts.down_proj.weight", layer_idx));
  STATUS_CHECK_RETURN(moe_layer_->Forward({mlp_input[0], gated_buffer_[0], expert_up_gate_weight, expert_down_weight},
                                          hidden_buffer_1_));

  CommonModel<T>::CommonAllReduce(is_multi_token_forward);
#endif
  return Status();
}

template <typename T>
Status CommonMoeModel<T>::CommonShareMlp(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                         const std::vector<Tensor>& mlp_input) {
  // Expert gate_proj MatMul
  Tensor share_expert_gate_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.shared_expert.gate_proj.weight", layer_idx));
  STATUS_CHECK_RETURN(
      share_expert_gate_proj_layer_->Forward({mlp_input[0], share_expert_gate_proj_weight}, hidden_buffer_1_));
  // Expert up_proj MatMul
  Tensor share_expert_up_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.shared_expert.up_proj.weight", layer_idx));
  STATUS_CHECK_RETURN(share_expert_up_proj_layer_->Forward({mlp_input[0], share_expert_up_proj_weight}, gated_buffer_));
  std::swap(hidden_buffer_1_, hidden_buffer_0_);

  // Activation is an in-place operation, just put the output in `hidden_buffer_0_`, the same as the input.
  STATUS_CHECK_RETURN(silu_mul_layer_->Forward({hidden_buffer_0_[0], gated_buffer_[0]}, hidden_buffer_0_));

  // Expert down_proj MatMul
  Tensor share_expert_down_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.shared_expert.down_proj.weight", layer_idx));
  if (model_communicator_) {
    // Put output to `reduce_buffer_` to ensure that the input for custom reduce sum is always in `reduce_buffer_`.
    STATUS_CHECK_RETURN(
        share_expert_down_proj_layer_->Forward({hidden_buffer_0_[0], share_expert_down_proj_weight}, reduce_buffer_));
  } else {
    STATUS_CHECK_RETURN(
        share_expert_down_proj_layer_->Forward({hidden_buffer_0_[0], share_expert_down_proj_weight}, hidden_buffer_1_));
    std::swap(hidden_buffer_1_, hidden_buffer_0_);
  }
  return Status();
}

template class CommonMoeModel<float>;
template class CommonMoeModel<float16>;
#ifdef ENABLE_BFLOAT16
template class CommonMoeModel<bfloat16>;
#endif

}  // namespace ksana_llm
