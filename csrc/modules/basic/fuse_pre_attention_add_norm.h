/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "models/base/layer_creation_context.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/add_norm.h"

namespace ksana_llm {

class FusePreAttentionAddNorm {
 public:
  // Disable a default constructor
  FusePreAttentionAddNorm(const std::string& weight_name, float norm_eps, const LayerCreationContext& creation_context,
                          const std::string& norm_type_str = "rmsnorm");

  ~FusePreAttentionAddNorm();

  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& residual_buffer,
                bool need_add_residual_before_attn);

 protected:
  std::shared_ptr<Layernorm> layernorm_layer_;
  std::shared_ptr<AddNorm> add_norm_layer_;
  bool is_fusion_supported_dtype_ = false;
};
}  // namespace ksana_llm
