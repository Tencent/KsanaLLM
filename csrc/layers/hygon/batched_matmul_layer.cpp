/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/batched_matmul_layer.h"

namespace ksana_llm {

Status BatchedMatMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                std::shared_ptr<Context> context, int rank) {
  return Status(RET_UNDEFINED_REFERENCE, "BatchedMatMulLayer not supported on DCU.");
}

size_t BatchedMatMulLayer::GetWorkspaceSize() { return 0; }

Status BatchedMatMulLayer::Forward(const Tensor* a, const Tensor* b, Tensor* output, const LayerExecContext& exec_ctx) {
  return Status(RET_UNDEFINED_REFERENCE, "BatchedMatMulLayer not supported on DCU.");
}

}  // namespace ksana_llm
