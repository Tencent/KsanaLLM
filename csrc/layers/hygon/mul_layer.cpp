/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/mul_layer.h"

namespace ksana_llm {

Status MulLayer::Forward(const Tensor* a, const Tensor* b, Tensor* output, const LayerExecContext& exec_ctx) {
  return Status(RET_UNDEFINED_REFERENCE, "MulLayer not supported on DCU.");
}

}  // namespace ksana_llm
