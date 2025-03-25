/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "ksana_llm/modules/basic/layer_base.h"

namespace ksana_llm {

template <typename T>
class SiluMul {
 public:
  // Disable a default constructor
  explicit SiluMul(const LayerCreationContext<T>& creation_context);

  ~SiluMul();

  Status Forward(Tensor bias, Tensor gated_bias, std::vector<Tensor>& output_tensors);

 protected:
  std::shared_ptr<BaseLayer> silu_mul_layer_;
};
}  // namespace ksana_llm
