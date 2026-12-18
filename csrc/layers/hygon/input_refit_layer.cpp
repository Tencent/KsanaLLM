/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/input_refit_layer.h"

namespace ksana_llm {

Status InputRefitLayer::Forward(const std::vector<const Tensor*>& emb_tensors, const Tensor* pos_tensor, Tensor* output,
                                const LayerExecContext& exec_ctx) {
  if (emb_tensors.empty()) return Status();
  return Status(RET_UNDEFINED_REFERENCE, "InputRefitLayer not supported on DCU.");
}

}  // namespace ksana_llm
