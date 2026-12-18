/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/mem_adjuster_layer.h"

namespace ksana_llm {

Status MemAdjusterLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                              std::shared_ptr<Context> context, int rank) {
  return Status(RET_UNDEFINED_REFERENCE, "MemAdjusterLayer not supported on DCU.");
}

Status MemAdjusterLayer::ExtractSubMatrix(const Tensor& input_tensor, Tensor& output_tensor, size_t input_offset,
                                          size_t output_n) {
  return Status(RET_UNDEFINED_REFERENCE, "MemAdjusterLayer::ExtractSubMatrix not supported on DCU.");
}

}  // namespace ksana_llm
