/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "ksana_llm/models/base/layer_creation_context.h"

namespace ksana_llm {

template <typename T>
class Add {
 public:
  // Disable a default constructor
  explicit Add(const LayerCreationContext<T>& creation_context);

  ~Add();

  Status Forward(Tensor A, Tensor B, std::vector<Tensor>& output_tensors);

 protected:
  std::shared_ptr<BaseLayer> add_layer_;
};
}  // namespace ksana_llm
