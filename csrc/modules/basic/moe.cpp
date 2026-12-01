/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/moe.h"

#include <vector>

#include "layers/base_moe_layer.h"

namespace ksana_llm {

MoE::MoE(const int& layer_idx, const std::string& up_gate_proj_weight_name, const std::string& down_proj_weight_name,
         const LayerCreationContext& creation_context, MoeScaleNormMode moe_scale_norm_mode)
    : use_e_score_correction_bias_(false), layer_idx_(layer_idx) {
  Init(up_gate_proj_weight_name, down_proj_weight_name, creation_context, moe_scale_norm_mode);
}

MoE::MoE(const int& layer_idx, const std::string& up_gate_proj_weight_name, const std::string& down_proj_weight_name,
         const std::string& e_score_correction_bias_weight_name, const LayerCreationContext& creation_context,
         MoeScaleNormMode moe_scale_norm_mode)
    : use_e_score_correction_bias_(true), layer_idx_(layer_idx) {
  Init(up_gate_proj_weight_name, down_proj_weight_name, creation_context, moe_scale_norm_mode);
  e_score_correction_bias_weight_ = creation_context.base_weight->GetModelWeights(e_score_correction_bias_weight_name);
}

MoE::MoE(const int& layer_idx, const std::string& up_gate_proj_weight_name, const std::string& down_proj_weight_name,
         const std::string& e_score_correction_bias_weight_name,
         const std::string& e_score_correction_bias_vl_weight_name, int64_t image_token_id,
         const LayerCreationContext& creation_context, MoeScaleNormMode moe_scale_norm_mode)
    : use_e_score_correction_bias_(true),
      layer_idx_(layer_idx),
      use_vl_correction_bias_(true),
      image_token_id_(image_token_id) {
  Init(up_gate_proj_weight_name, down_proj_weight_name, creation_context, moe_scale_norm_mode);
  e_score_correction_bias_weight_ = creation_context.base_weight->GetModelWeights(e_score_correction_bias_weight_name);
  e_score_correction_bias_vl_weight_ =
      creation_context.base_weight->GetModelWeights(e_score_correction_bias_vl_weight_name);
}

void MoE::Init(const std::string& up_gate_proj_weight_name, const std::string& down_proj_weight_name,
               const LayerCreationContext& creation_context, MoeScaleNormMode moe_scale_norm_mode) {
  moe_layer_ = creation_context.moe_layer_factory->AutoCreateMoeLayer(
      creation_context.base_weight, std::vector<std::string>{up_gate_proj_weight_name, down_proj_weight_name},
      creation_context.weight_type, creation_context.input_type, creation_context.output_type, layer_idx_,
      {moe_scale_norm_mode});

  moe_layer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(moe_layer_->GetWorkspaceSize()));
  auto moe_module_info = ConvertModelConfigToLayerCreateInfo(*creation_context.base_cfg);
  moe_layer_->Preprocess(moe_module_info, creation_context.runtime_config);

  up_gate_proj_weight_ = creation_context.base_weight->GetModelWeights(up_gate_proj_weight_name);
  down_proj_weight_ = creation_context.base_weight->GetModelWeights(down_proj_weight_name);
  const Status preprocess_weights_status = moe_layer_->PreprocessWeights(&up_gate_proj_weight_, &down_proj_weight_);
  KLLM_CHECK_WITH_INFO(preprocess_weights_status.OK(), preprocess_weights_status.GetMessage());
  eplb_expert_map_ = creation_context.base_weight->GetModelWeights("expert_map");
}

MoE::~MoE() {}

Status MoE::Forward(Tensor hidden_states, Tensor gating_output, Tensor workspace_tensor,
                    std::vector<Tensor>& output_tensors, const Tensor* input_ids, const Tensor* shared_output,
                    LayerExecContext exec_ctx) {
  const Tensor* e_score_bias_ptr = use_e_score_correction_bias_ ? &e_score_correction_bias_weight_ : nullptr;
  Tensor output = output_tensors[0];
  if (exec_ctx.residual_fused_out != nullptr) {
    *exec_ctx.residual_fused_out = false;
  }
  if (use_vl_correction_bias_ && !exec_ctx.skip_vl_correction_bias) {
    KLLM_CHECK_WITH_INFO(moe_layer_->SupportsVlRouting(),
                         "DeepSeek-V4.1 VL routing requires a MoE backend with VL correction-bias support");
    KLLM_CHECK_WITH_INFO(input_ids != nullptr, "DeepSeek-V4.1 VL routing requires input_ids");
    KLLM_CHECK_WITH_INFO(!e_score_correction_bias_vl_weight_.shape.empty(), "DeepSeek-V4.1 VL routing bias is missing");
    exec_ctx.vl_correction_bias = &e_score_correction_bias_vl_weight_;
    exec_ctx.image_token_id = image_token_id_;
  }
#ifdef ENABLE_KUNLUN
  // Kunlun does not use EPLB; reuse that input slot for the shared finalize input.
  const Tensor* eplb_map = shared_output;
#else
  const Tensor* eplb_map = &eplb_expert_map_;
#endif
  STATUS_CHECK_RETURN(moe_layer_->Forward(&hidden_states, &gating_output, &up_gate_proj_weight_, &down_proj_weight_,
                                          eplb_map, &output, &workspace_tensor, e_score_bias_ptr, input_ids, exec_ctx));
  if (exec_ctx.residual_fused_out == nullptr || !(*exec_ctx.residual_fused_out)) {
    output_tensors[0].shape = output.shape;
  }
  return Status();
}

Status MoE::ForwardFusedSharedExpert(Tensor hidden_states, Tensor gating_output, Tensor shared_expert_gate,
                                     Tensor workspace_tensor, std::vector<Tensor>& output_tensors) {
  Tensor output = output_tensors[0];
  STATUS_CHECK_RETURN(moe_layer_->ForwardFusedSharedExpert(&hidden_states, &gating_output, &shared_expert_gate,
                                                           &up_gate_proj_weight_, &down_proj_weight_, &output,
                                                           &workspace_tensor));
  output_tensors[0].shape = output.shape;
  return Status();
}

}  // namespace ksana_llm
