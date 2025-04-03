/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "ksana_llm/models/base/layer_creation_context.h"

namespace ksana_llm {

template <typename T>
class Layernorm {
 public:
  // Disable a default constructor
  Layernorm(const std::string& weight_name, float layernorm_eps, const LayerCreationContext<T>& creation_context);

  ~Layernorm();

  Status Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors);

 protected:
  std::shared_ptr<BaseLayer> layernorm_layer_;
  Tensor weight_;
};
}  // namespace ksana_llm
