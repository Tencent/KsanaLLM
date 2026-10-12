/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/multihead_attention.h"

#include <memory>
#include <optional>
#include <vector>

#include "device/common_device.h"
#include "fmt/core.h"
#include "runtime/infer_stage.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/request.h"
#include "utils/singleton.h"
#include "utils/string_utils.h"

namespace ksana_llm {

MultiHeadAttention::MultiHeadAttention(int layer_idx, bool is_neox, bool add_qkv_bias, bool use_qk_norm,
                                       LayerCreationContext& creation_context,
                                       ModelCreationConfig& model_creation_config)
    : add_qkv_bias_(add_qkv_bias) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  attn_qkv_projs_ = std::make_shared<Linear>(layer_prefix + ".self_attn.query_key_value.weight", creation_context,
                                             model_creation_config.attn_config.layer_info.quant_backend);
  if (add_qkv_bias_) {
    qkv_bais_ = creation_context.base_weight->GetModelWeights(layer_prefix + ".self_attn.query_key_value.bias");
    adds_ = std::make_shared<Add>(creation_context);
  }

  attentions_ =
      std::make_shared<CommonAttention>(layer_idx, is_neox, use_qk_norm, creation_context, model_creation_config);

  // attn_output_gate: out = o_proj(attn_out * sigmoid(gate_proj(x)))。Ref: HF Qwen3NextAttention.
  const BaseModelConfig* base_cfg = creation_context.base_cfg;
  if (base_cfg->use_linear_attn && base_cfg->gdn != nullptr && base_cfg->gdn->attn_output_gate) {
    const std::string gate_name = layer_prefix + ".self_attn.attn_gate.weight";
    attn_gate_proj_ = std::make_shared<Linear>(gate_name, creation_context,
                                               model_creation_config.attn_config.layer_info.quant_backend);
  }
}

Status MultiHeadAttention::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                   std::vector<Tensor>& reduce_buffer_tensors, const bool is_multi_token_forward,
                                   ForwardingContext& forwarding_context) {
  // attn_output_gate: project the (still-normed) input hidden states before the
  // qkv MatMul overwrites them. The raw g_proj output lands in the layer-shared
  // attn_gate_buffer (not the shared workspace), so it survives the attention
  // compute; CommonAttention applies the fused sigmoid+mul via MlaOutputGateLayer.
  std::optional<TensorBufferScope> gate_scope;
  std::vector<Tensor>* gate_tensors = nullptr;
  if (attn_gate_proj_) {
    gate_scope.emplace(forwarding_context.GetForwardingBuffers()->attn_gate_buffer, "attn_gate_buffer");
    gate_tensors = &gate_scope->GetTensors();
    STATUS_CHECK_RETURN(attn_gate_proj_->Forward(hidden_buffer_tensors_0[0], (*gate_tensors)[0]));
  }

  {
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
    // Attn proj MatMul
    STATUS_CHECK_RETURN(attn_qkv_projs_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));

    if (add_qkv_bias_) {
      STATUS_CHECK_RETURN(adds_->Forward(hidden_buffer_tensors_1[0], qkv_bais_, hidden_buffer_tensors_1));
    }

    std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
  }
  // Common attention
  STATUS_CHECK_RETURN(attentions_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward,
                                           forwarding_context, gate_tensors));

  return Status();
}

}  // namespace ksana_llm
