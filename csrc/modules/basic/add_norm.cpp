/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/add_norm.h"
#include "layers/add_norm_layer.h"
#include "layers/norm_type.h"
namespace ksana_llm {

AddNorm::AddNorm(const std::string& weight_name, float norm_eps, const LayerCreationContext& creation_context,
                 const std::string& norm_type_str) {
  NormType norm_type;
  if (norm_type_str == "layernorm") {
    norm_type = NormType::LAYERNORM;
  } else if (norm_type_str == "rmsnorm") {
    norm_type = NormType::RMSNORM;
  } else {
    KLLM_THROW(fmt::format("Unsupported norm function: {}", norm_type_str));
  }
  add_norm_layer_ = std::make_shared<AddNormLayer>();
  weight_ = creation_context.base_weight->GetModelWeights(weight_name);
  add_norm_layer_->Init({norm_eps, norm_type}, creation_context.runtime_config, creation_context.context,
                        creation_context.rank);
}

AddNorm::~AddNorm() {}

Status AddNorm::Forward(const Tensor* input, const Tensor* residual, Tensor* output) {
  auto* typed = static_cast<AddNormLayer*>(add_norm_layer_.get());
  STATUS_CHECK_RETURN(typed->Forward(input, residual, &weight_, output));
  return Status();
}

}  // namespace ksana_llm
