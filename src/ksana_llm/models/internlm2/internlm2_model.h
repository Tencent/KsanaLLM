/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/common/common_model.h"
#include "ksana_llm/models/common/common_weight.h"
#include "ksana_llm/layers/mul_layer.h"
#include "ksana_llm/runtime/forward_request.h"
#include "ksana_llm/utils/environment.h"
#include "ksana_llm/utils/status.h"
#include "ksana_llm/utils/utils.h"

namespace ksana_llm {

template <typename T>
class __attribute__((visibility("hidden"))) Internlm2Model : public CommonModel<T> {
 public:
  Internlm2Model(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                 std::shared_ptr<BaseWeight> base_weight);

  // Initialize the run config.
  void InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight);

 protected:
  Status CommonAttention(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                 const std::vector<Tensor>& attention_input, const bool is_context_stage) override;

  Status CommonMlp(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                   const std::vector<Tensor>& mlp_input, const bool is_context_stage) override;
 protected:
  using CommonModel<T>::context_;
  using CommonModel<T>::rank_;

  using CommonModel<T>::model_config_;
  using CommonModel<T>::model_run_config_;
  using CommonModel<T>::model_input_;
  using CommonModel<T>::model_output_;
  using CommonModel<T>::model_communicator_;

  using CommonModel<T>::matmul_layer_factory_;
  using CommonModel<T>::add_layer_;
  using CommonModel<T>::silu_mul_layer_;
  using CommonModel<T>::attn_qkv_proj_layer_;
  using CommonModel<T>::attn_o_proj_layer_;
  using CommonModel<T>::mlp_gate_proj_layer_;
  using CommonModel<T>::mlp_up_proj_layer_;
  using CommonModel<T>::mlp_down_proj_layer_;

  using CommonModel<T>::hidden_buffer_0_;
  using CommonModel<T>::hidden_buffer_1_;
  using CommonModel<T>::reduce_buffer_;
  using CommonModel<T>::gated_buffer_;

 private:
  std::vector<Tensor> plora_a_buffer_{1};
  std::vector<Tensor> plora_b_buffer_{1};

  std::shared_ptr<BaseLayer> attn_qkv_lora_a_proj_layer_;
  std::shared_ptr<BaseLayer> attn_qkv_lora_b_proj_layer_;
  std::shared_ptr<BaseLayer> attn_o_lora_a_proj_layer_;
  std::shared_ptr<BaseLayer> attn_o_lora_b_proj_layer_;
  std::shared_ptr<BaseLayer> mlp_gate_lora_a_proj_layer_;
  std::shared_ptr<BaseLayer> mlp_gate_lora_b_proj_layer_;
  std::shared_ptr<BaseLayer> mlp_up_lora_a_proj_layer_;
  std::shared_ptr<BaseLayer> mlp_up_lora_b_proj_layer_;
  std::shared_ptr<BaseLayer> mlp_down_lora_a_proj_layer_;
  std::shared_ptr<BaseLayer> mlp_down_lora_b_proj_layer_;

  std::shared_ptr<BaseLayer> mask_mul_layer_;
};

}  // namespace ksana_llm
