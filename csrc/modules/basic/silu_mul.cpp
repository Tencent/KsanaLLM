/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/silu_mul.h"

#include "layers/silu_mul_layer.h"

namespace ksana_llm {

SiluMul::SiluMul(const LayerCreationContext& creation_context) {
  silu_mul_layer_ = std::make_shared<SiluMulLayer>();
  STATUS_CHECK_FAILURE(silu_mul_layer_->Init({creation_context.base_cfg->swiglu_limit}, creation_context.runtime_config,
                                             creation_context.context, creation_context.rank));
}

SiluMul::~SiluMul() {}

Status SiluMul::Forward(Tensor bias, Tensor gated_bias, std::vector<Tensor>& output_tensors,
                        const LayerExecContext& exec_ctx) {
  auto* typed = static_cast<SiluMulLayer*>(silu_mul_layer_.get());
  STATUS_CHECK_RETURN(typed->Forward(&bias, &gated_bias, &output_tensors[0], exec_ctx));
  return Status();
}

Status SiluMul::Forward(Tensor fused_tensor, std::vector<Tensor>& output_tensors, const LayerExecContext& exec_ctx) {
  auto* typed = static_cast<SiluMulLayer*>(silu_mul_layer_.get());
  STATUS_CHECK_RETURN(typed->Forward(&fused_tensor, &output_tensors[0], exec_ctx));
  return Status();
}

}  // namespace ksana_llm
