/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include <memory>

#include "layers/base_moe_layer.h"
#include "models/base/layer_creation_context.h"

namespace ksana_llm {

class ForwardingContext;

class MoE {
 public:
  // Disable a default constructor
  MoE(const int& layer_idx, const std::string& up_gate_proj_weight_name, const std::string& down_proj_weight_name,
      const LayerCreationContext& creation_context, MoeScaleNormMode moe_scale_norm_mode);

  MoE(const int& layer_idx, const std::string& up_gate_proj_weight_name, const std::string& down_proj_weight_name,
      const std::string& e_score_correction_bias_weight_name, const LayerCreationContext& creation_context,
      MoeScaleNormMode moe_scale_norm_mode);

  MoE(const int& layer_idx, const std::string& up_gate_proj_weight_name, const std::string& down_proj_weight_name,
      const std::string& e_score_correction_bias_weight_name, const std::string& e_score_correction_bias_vl_weight_name,
      int64_t image_token_id, const LayerCreationContext& creation_context, MoeScaleNormMode moe_scale_norm_mode);

  ~MoE();

  // input_ids is required by hash routing and by VL routing when VL bias is loaded.
  // For text-only VL batches, set exec_ctx.skip_vl_correction_bias to skip VL bias selection.
  Status Forward(Tensor hidden_states, Tensor gating_output, Tensor workspace_tensor,
                 std::vector<Tensor>& output_tensors, const Tensor* input_ids = nullptr,
                 const Tensor* shared_output = nullptr, LayerExecContext exec_ctx = {});

  Status ForwardFusedSharedExpert(Tensor hidden_states, Tensor gating_output, Tensor shared_expert_gate,
                                  Tensor workspace_tensor, std::vector<Tensor>& output_tensors);

  // Accessors for MoE precision dump helpers; returns the per-rank loaded weight tensors.
  const Tensor& GetUpGateProjWeight() const { return up_gate_proj_weight_; }
  const Tensor& GetDownProjWeight() const { return down_proj_weight_; }

  BaseMoeLayer* GetMoeLayer() { return moe_layer_.get(); }
  void SetModelPerfForwardingContext(ForwardingContext* forwarding_context) {
    moe_layer_->SetModelPerfForwardingContext(forwarding_context);
  }

  // True when the MoE output is already whole and identical on every TP rank (1/TP chunk
  // + AllGather), so the layer-boundary AllReduce would double-count it.
  bool IsTokenParallelMoeEnabled() const { return moe_layer_->IsTokenParallelMoeEnabled(); }

  bool CanAbsorbSharedExpert(const Tensor& hidden_states) const {
    return moe_layer_ &&
           moe_layer_->SupportsAbsorbSharedExpert(&hidden_states, &up_gate_proj_weight_, &down_proj_weight_);
  }

  bool CanFuseSharedOutput() const { return moe_layer_ && moe_layer_->SupportsSharedOutputFusion(); }

 private:
  void Init(const std::string& up_gate_proj_weight_name, const std::string& down_proj_weight_name,
            const LayerCreationContext& creation_context, MoeScaleNormMode moe_scale_norm_mode);

 protected:
  int layer_idx_;

  std::shared_ptr<BaseMoeLayer> moe_layer_;
  Tensor up_gate_proj_weight_;
  Tensor down_proj_weight_;
  Tensor eplb_expert_map_;

  bool use_e_score_correction_bias_;
  // Despite the name, this "gate extra weight" slot holds different tensors per model:
  //   - V3 / GLM4: gate.e_score_correction_bias (fp32 [num_experts])
  //   - DSv4 hash layers: gate.tid2eid (int32 [vocab, topk])
  // MoeLayer disambiguates via scoring_func_ + use_hash_. See MoE::Forward slot-5 comment.
  Tensor e_score_correction_bias_weight_;
  Tensor e_score_correction_bias_vl_weight_;
  bool use_vl_correction_bias_{false};
  int64_t image_token_id_{-1};
};
}  // namespace ksana_llm
