/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/bmm.h"

#include "layers/batched_matmul_layer.h"

namespace ksana_llm {

Bmm::Bmm(const std::string& weight_name, const LayerCreationContext& creation_context,
         const LinearComputeBackend& linear_compute_backend) {
  bmm_layer_ = creation_context.matmul_layer_factory->AutoCreateLayer(
      creation_context.base_weight, "", TYPE_VOID, creation_context.input_type, creation_context.output_type,
      linear_compute_backend, {});

  bmm_layer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(bmm_layer_->GetWorkspaceSize()));
  auto bmm_layer_info = ConvertModelConfigToLayerCreateInfo(*creation_context.base_cfg);
  bmm_layer_->Preprocess(bmm_layer_info, creation_context.runtime_config);

  context_ = creation_context.context;
  rank_ = creation_context.rank;

  weight_ = creation_context.base_weight->GetModelWeights(weight_name);
}

Status Bmm::Forward(const Tensor& input, Tensor& output) {
  if (input.shape[1] == weight_.shape[0] && input.shape[2] == weight_.shape[1]) {
    return bmm_layer_->Forward(&input, &weight_, &output);
  }

#ifdef ENABLE_KUNLUN
  // Kunlun: weight is stored as [B, N, K] (trans_b=true for xblas::fc_batch), and the
  // activation may carry a reserved RoPE tail in its last dim (input.shape[2] = K + D_in
  // for the fast-bf16 decode-q bmm), so the contraction dim is weight_.shape[2] and the
  // activation's last dim is >= it. BatchedMatMulLayer derives the stride from the shapes.
  // Check: input[B] == weight[B] && input[K] >= weight[K(dim2)]
  if (input.shape[1] == weight_.shape[0] && input.shape[2] >= weight_.shape[2]) {
    KLLM_LOG_DEBUG << fmt::format(
        "Bmm::Forward kunlun: input shape={} dtype={}, weight shape={} dtype={}, output shape={} dtype={}",
        Vector2Str(std::vector<size_t>(input.shape)), input.dtype,
        Vector2Str(std::vector<size_t>(weight_.shape)), weight_.dtype,
        Vector2Str(std::vector<size_t>(output.shape)), output.dtype);
    return bmm_layer_->Forward(&input, &weight_, &output);
  }
#endif

  KLLM_THROW("The input shapes: " + Vector2Str(std::vector<size_t>(input.shape)) + " and weight shapes: " +
             Vector2Str(std::vector<size_t>(weight_.shape)) + " of bmm that have not been implemented yet.");
  return Status();
}

}  // namespace ksana_llm
