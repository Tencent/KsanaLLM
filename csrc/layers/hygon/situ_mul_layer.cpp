/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/situ_mul_layer.h"

namespace ksana_llm {

Status SituMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                          std::shared_ptr<Context> context, int rank) {
  KLLM_THROW("SituMulLayer is not supported on DCU.");
}

Status SituMulLayer::Forward(const Tensor*, Tensor*, const LayerExecContext&) {
  KLLM_THROW("SituMulLayer is not supported on DCU.");
}

}  // namespace ksana_llm
