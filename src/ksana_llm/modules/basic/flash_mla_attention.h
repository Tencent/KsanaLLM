/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "ksana_llm/models/base/layer_creation_context.h"

namespace ksana_llm {

template <typename T>
class FlashMlaAttention {
 public:
  // Disable a default constructor
  FlashMlaAttention(const size_t layer_idx, bool is_neox, const LayerCreationContext<T>& creation_context,
                    const AttentionCreationConfig& attn_config);

  ~FlashMlaAttention() = default;

  Status Forward(std::vector<Tensor>& hidden_buffer_0_, std::shared_ptr<ModelInput>& model_input_,
                 std::vector<Tensor>& hidden_buffer_1_, const AttentionForwardContext& attn_ctx_,
                 Tensor prefill_q_buffer_, Tensor q_rope_buffer_, Tensor kv_buffer_, Tensor k_rope_buffer_,
                 Tensor prefix_q_buffer_, Tensor prefix_k_buffer_, Tensor prefix_v_buffer_, Tensor prefix_o_buffer_,
                 Tensor prefix_kv_buffer_, Tensor prefix_k_up_buffer_, Tensor prefix_v_up_buffer_);

 protected:
  std::shared_ptr<BaseLayer> flash_mla_attention_layer_;
  std::shared_ptr<Context> context_;
  int rank_;

  Tensor kv_b_nope_proj_weight_;
  Tensor v_head_proj_weight_;
  Tensor attn_o_proj_weight_;
};
}  // namespace ksana_llm
