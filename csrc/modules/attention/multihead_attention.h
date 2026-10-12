/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "configure/environment.h"
#include "models/common/common_model.h"
#include "runtime/forward_request.h"
#include "utils/status.h"
#include "utils/utils.h"

#include "modules/basic/add.h"
#include "modules/basic/linear.h"

#include "modules/attention/common_attention.h"

namespace ksana_llm {

class MultiHeadAttention {
 public:
  MultiHeadAttention(int layer_idx, bool is_neox, bool add_qkv_bias, bool use_qk_norm,
                     LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config);
  ~MultiHeadAttention() {}

  // Input tensors: hidden_buffer_tensors_0
  // Output tensors: hidden_buffer_tensors_0
  //                 or reduce_buffer_tensors if have forwarding_context.GetModelCommunicator()
  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 const bool is_multi_token_forward, ForwardingContext& forwarding_context);

 private:
  std::shared_ptr<CommonAttention> attentions_;

  std::shared_ptr<Add> adds_;

  bool add_qkv_bias_;
  Tensor qkv_bais_;
  std::shared_ptr<Linear> attn_qkv_projs_;

  // attn_output_gate（config: use_linear_attn && attn_output_gate）：
  // out = o_proj(attn_out * sigmoid(gate_proj(x)))。Ref: HF Qwen3NextAttention。
  // buffer 存原始 g_proj 输出，sigmoid+mul 由 CommonAttention 内的 MlaOutputGateLayer 融合完成。
  // buffer 本身跨层共享，见 ForwardingBuffers::attn_gate_buffer。
  std::shared_ptr<Linear> attn_gate_proj_;
};

}  // namespace ksana_llm
