/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "ksana_llm/models/base/layer_creation_context.h"

namespace ksana_llm {

template <typename T>
class PagedMlaAttention {
 public:
  // Disable a default constructor
  PagedMlaAttention(const size_t layer_idx, bool is_neox, bool enable_compress_kv,
                    const LayerCreationContext<T>& creation_context, const AttentionCreationConfig& attn_config);

  ~PagedMlaAttention() = default;

  // TODO(robertyuan): param after output tensor should be removed
  Status Forward(std::vector<Tensor>& hidden_buffer_0_, std::shared_ptr<ModelInput>& model_input_,
                 std::vector<Tensor>& hidden_buffer_1_, const AttentionForwardContext& attn_ctx_, Tensor paged_buffer_,
                 Tensor decode_q_buffer_, Tensor q_rope_buffer_, Tensor kv_buffer_, Tensor k_rope_buffer_);

 protected:
  std::shared_ptr<BaseLayer> paged_mla_attention_layer_;

  Tensor kv_b_nope_proj_weight_;
  Tensor v_head_proj_weight_;
  Tensor attn_o_proj_weight_;

  Tensor attn_w_q_uk_weight_;
  Tensor attn_w_uv_o_weight_;
};
}  // namespace ksana_llm
