/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/mla_output_gate_layer.h"

namespace ksana_llm {
Status MlaOutputGateLayer::Forward(const Tensor*, const Tensor*, Tensor*, const LayerExecContext&) {
  return Status(RET_UNDEFINED_REFERENCE, "Attention output gating is not supported on DCU.");
}
}  // namespace ksana_llm
