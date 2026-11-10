/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/concat_layer.h"

namespace ksana_llm {

Status ConcatLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                         std::shared_ptr<Context> context, int rank) {
  return Status(RET_UNDEFINED_REFERENCE, "ConcatLayer not supported on DCU.");
}

Status ConcatLayer::Forward(const Tensor* a, const Tensor* b, Tensor* output, const LayerExecContext& exec_ctx) {
  return Status(RET_UNDEFINED_REFERENCE, "ConcatLayer not supported on DCU.");
}

}  // namespace ksana_llm
