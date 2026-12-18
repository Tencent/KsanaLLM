/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "modules/basic/add.h"
#include "modules/basic/flash_attention.h"
#include "modules/basic/linear.h"
#include "modules/basic/paged_attention.h"
#include "modules/basic/silu_mul.h"

#include "layers/gather_first_dim_layer.h"
#include "layers/mla_output_gate_layer.h"

#include "models/base/forwarding_context.h"
#include "models/common/common_model.h"

namespace ksana_llm {

class CommonAttention {
 public:
  CommonAttention(int layer_idx, bool is_neox, bool use_qk_norm, LayerCreationContext& creation_context,
                  ModelCreationConfig& model_creation_config);

  // `attn_gate`, when non-null, holds the raw g_proj output (unactivated);
  // it is fused-gated (out = attn_out * sigmoid(gate)) just before o_proj
  // (Qwen3.5/3.6 full attention). Null for every other model.
  //
  // Ref: HF transformers Qwen3NextAttention — out = o_proj(attn_out * sigmoid(gate)).
  // Physical constraint: the multiply must sit between attention and o_proj, both
  // sealed inside this Forward — cannot move out without duplicating the layer.
  // Default nullptr: every non-Qwen3.5 caller skips the multiply (zero impact).
  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 const bool is_multi_token_forward, ForwardingContext& forwarding_context,
                 std::vector<Tensor>* attn_gate = nullptr);

 private:
  // Shared eager attention path. Piecewise Graph execution supplies its stable
  // KV workspace copy; ordinary execution borrows the workspace only for decode.
  Status ForwardAttentionKernels(std::vector<Tensor>& hidden_buffer_tensors_0,
                                 std::vector<Tensor>& hidden_buffer_tensors_1,
                                 std::vector<Tensor>& shared_buffer_tensors, ForwardingContext& forwarding_context,
                                 bool wait_input_events, Tensor* kv_cache_buffer_tensor = nullptr);

  int layer_idx_;
  size_t attention_output_hidden_units_ = 0;
  std::shared_ptr<FlashAttention> flash_attentions_;
  std::shared_ptr<PagedAttention> paged_attentions_;

  // Used to switch between shared/full modes for batch shared
  std::unique_ptr<GatherFirstDimLayer> gather_first_dim_layer_;

  Tensor query_layernorm_weight_;
  Tensor key_layernorm_weight_;

  std::shared_ptr<Linear> attn_o_projs_;
  // Fused attn_output_gate: out = attn_out * sigmoid(gate)（与 MLA 共用 MlaOutputGateLayer）。
  std::unique_ptr<MlaOutputGateLayer> attn_output_gate_;
};

}  // namespace ksana_llm
