/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "ksana_llm/layers_pt/layer_base.h"

namespace ksana_llm {

template <typename T>
class MoE {
 public:
  // Disable a default constructor
  MoE(const std::string& up_gate_proj_weight_name,
      const std::string& down_proj_weight_name,
      const LayerCreationContext<T>& creation_context,
      MoeScaleNormMode moe_scale_norm_mode);

  ~MoE();

  Status Forward(Tensor hidden_states, Tensor gating_output,
                 std::vector<Tensor>& output_tensors);

 protected:
  std::shared_ptr<BaseLayer> moe_layer_;
  Tensor up_gate_proj_weight_;
  Tensor down_proj_weight_;
};
}  // namespace ksana_llm
