/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <any>
#include <cstddef>
#include <memory>
#include <vector>

#include "layers/base_moe_layer.h"

namespace ksana_llm {

// Hygon INT8 experts with BF16 activations. Init validates the supported Qwen
// routed and fused shared-expert layouts through the existing MoeLayerParameters.
class DcuInt8MoeLayer : public BaseMoeLayer {
 public:
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;
  size_t GetWorkspaceSize() override;
  Status Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                 const Tensor* eplb_map, Tensor* output, Tensor* workspace, const Tensor* e_score_bias = nullptr,
                 const Tensor* input_ids = nullptr, const LayerExecContext& exec_ctx = {}) override;
  Status ForwardFusedSharedExpert(const Tensor* hidden_states, const Tensor* gating_output,
                                  const Tensor* shared_expert_gate, const Tensor* w1, const Tensor* w2, Tensor* output,
                                  Tensor* workspace, const LayerExecContext& exec_ctx = {}) override;

 private:
  size_t workspace_size_ = 0;
};

}  // namespace ksana_llm
