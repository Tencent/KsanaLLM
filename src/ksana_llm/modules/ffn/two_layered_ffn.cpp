/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/modules/ffn/two_layered_ffn.h"

namespace ksana_llm {

template <typename T>
TwoLayeredFFN<T>::TwoLayeredFFN(int layer_idx, LayerCreationContext<T>& creation_context,
                                ModelCreationConfig& model_creation_config) {
  std::vector<std::string> weight_names = {".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight"};
  InitLayers(layer_idx, creation_context, model_creation_config, weight_names);
}

template <typename T>
TwoLayeredFFN<T>::TwoLayeredFFN(int layer_idx, LayerCreationContext<T>& creation_context,
                                ModelCreationConfig& model_creation_config, std::vector<std::string>& weight_names) {
  InitLayers(layer_idx, creation_context, model_creation_config, weight_names);
}

template <typename T>
void TwoLayeredFFN<T>::InitLayers(int layer_idx, LayerCreationContext<T>& creation_context,
                                  ModelCreationConfig& model_creation_config, std::vector<std::string>& weight_names) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  GroupQuantBackend linear_group_quant_backend = model_creation_config.attn_config.model_config.quant_config.backend;
  mlp_gate_projs_ =
      std::make_shared<Linear<T>>(layer_prefix + weight_names[0], creation_context, linear_group_quant_backend);
  mlp_up_projs_ =
      std::make_shared<Linear<T>>(layer_prefix + weight_names[1], creation_context, linear_group_quant_backend);
  mlp_down_projs_ =
      std::make_shared<Linear<T>>(layer_prefix + weight_names[2], creation_context, linear_group_quant_backend);

  adds_ = std::make_shared<Add<T>>(creation_context);
  silu_muls_ = std::make_shared<SiluMul<T>>(creation_context);
}

template <typename T>
Status TwoLayeredFFN<T>::Forward(const std::vector<Tensor>& mlp_input, const bool is_multi_token_forward,
                                 ForwardingContext<T>& forwarding_context_) {
  // Mlp gate_proj MatMul
  STATUS_CHECK_RETURN(mlp_gate_projs_->Forward(mlp_input, forwarding_context_.f_buffers_.hidden_buffer_1_));
  // Mlp up_proj MatMul 由于 gate_proj 与 up_proj 为并行关系,因此此处使用额外空间存储 matmul 结果
  STATUS_CHECK_RETURN(mlp_up_projs_->Forward(mlp_input, forwarding_context_.f_buffers_.gated_buffer_));
  std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);

  // Activation is an in-place operation, just put the output in `forwarding_context_.f_buffers_.hidden_buffer_0_`, the
  // same as the input.
  STATUS_CHECK_RETURN(silu_muls_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_[0],
                                          forwarding_context_.f_buffers_.gated_buffer_[0],
                                          forwarding_context_.f_buffers_.hidden_buffer_0_));

  // Mlp down_proj MatMul
  if (forwarding_context_.model_communicator_) {
    // Put output to `forwarding_context_.f_buffers_.reduce_buffer_` to ensure that the input for custom reduce sum is
    // always in `forwarding_context_.f_buffers_.reduce_buffer_`.
    STATUS_CHECK_RETURN(mlp_down_projs_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_,
                                                 forwarding_context_.f_buffers_.reduce_buffer_));
  } else {
    STATUS_CHECK_RETURN(mlp_down_projs_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_,
                                                 forwarding_context_.f_buffers_.hidden_buffer_1_));
    std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);
  }

  return Status();
}

template class TwoLayeredFFN<float>;
template class TwoLayeredFFN<float16>;
#ifdef ENABLE_BFLOAT16
template class TwoLayeredFFN<bfloat16>;
#endif

}  // namespace ksana_llm
