/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "utils/tensor.h"

namespace ksana_llm {

struct AttentionForwardContext {
  Tensor forward_shape;
  Tensor flag_tensor;
};

}  // namespace ksana_llm
