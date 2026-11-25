/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <any>
#include <cstddef>
#include <memory>
#include <vector>

#include "layers/matmul_base_layer.h"

namespace ksana_llm {

struct DcuInt8MatMulParameters {
  size_t max_tokens;
  size_t n;
  size_t k;
};

// Hygon W8A8 matmul with BF16 activations and per-channel FP32 weight scales.
// Activation quantization and INT32 GEMM scratch use the existing layer workspace.
class DcuInt8MatMulLayer : public MatMulBaseLayer {
 public:
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;
  size_t GetWorkspaceSize() override;
  Status Forward(const Tensor* input, const Tensor* weight, Tensor* output,
                 const LayerExecContext& exec_ctx = {}) override;

 private:
  DcuInt8MatMulParameters params_{};
};

}  // namespace ksana_llm
