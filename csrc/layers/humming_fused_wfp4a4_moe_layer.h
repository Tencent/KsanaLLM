/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

#include "layers/humming_grouped_wfp4a4_moe_layer.h"

namespace ksana_llm {
#ifdef ENABLE_CUDA
// MXFP4 INDEXED MoE: GEMM1 gathers token rows; GEMM2 gathers pair rows.
// Routing, dispatch, weight preparation and calibration are shared with the
// grouped layer; activations and scales stay in token/pair order here.
class HummingFusedWfp4A4MoeLayer : public HummingGroupedWfp4A4MoeLayer {
 public:
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& config, std::shared_ptr<Context> context,
              int rank) override;

 protected:
  llm_kernels::nvidia::humming::GemmType GetGemmType() const override {
    return llm_kernels::nvidia::humming::GemmType::INDEXED;
  }
  void RunLocalTokens(void* input, void* output, size_t tokens, const Tensor* w1, const Tensor* w2, const Meta* first,
                      const Meta* second, bool profile) override;
  bool sparse_quant_ = true;
};
#endif
}  // namespace ksana_llm
