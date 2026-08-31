/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "modules/basic/add.h"
#include "modules/basic/flash_attention.h"
#include "modules/basic/linear.h"
#include "modules/basic/paged_attention.h"
#include "modules/basic/silu_mul.h"

#include "layers/gather_first_dim_layer.h"

#include "models/base/forwarding_context.h"
#include "models/common/common_model.h"

namespace ksana_llm {

class CommonAttention {
 public:
  CommonAttention(int layer_idx, bool is_neox, bool use_qk_norm, LayerCreationContext& creation_context,
                  ModelCreationConfig& model_creation_config);

  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 const bool is_multi_token_forward, ForwardingContext& forwarding_context);

 private:
  int layer_idx_;
  std::shared_ptr<FlashAttention> flash_attentions_;
  std::shared_ptr<PagedAttention> paged_attentions_;

  // Used to switch between shared/full modes for batch shared
  std::unique_ptr<GatherFirstDimLayer> gather_first_dim_layer_;

  Tensor query_layernorm_weight_;
  Tensor key_layernorm_weight_;

  std::shared_ptr<Linear> attn_o_projs_;
};

}  // namespace ksana_llm
