/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "models/base/layer_creation_context.h"

namespace ksana_llm {

// Fused Add and Norm operation. norm_type selects the fused kernel flavor:
// "rmsnorm" (default, legacy behavior) or "layernorm" (mean-subtracting,
// matching the legacy gpt_moe-branch fused add-layernorm kernel).
class AddNorm {
 public:
  // Disable a default constructor
  AddNorm(const std::string& weight_name, float norm_eps, const LayerCreationContext& creation_context,
          const std::string& norm_type_str = "rmsnorm");

  ~AddNorm();

  Status Forward(const Tensor* input, const Tensor* residual, Tensor* output);

 protected:
  std::shared_ptr<BaseLayer> add_norm_layer_;
  Tensor weight_;
};
}  // namespace ksana_llm
