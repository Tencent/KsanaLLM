/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/modules/basic/layernorm.h"

#include "ksana_llm/layers/layernorm_layer.h"

namespace ksana_llm {

template <typename T>
Layernorm<T>::Layernorm(const std::string& weight_name, float layernorm_eps,
                        const LayerCreationContext<T>& creation_context) {
  layernorm_layer_ = std::make_shared<LayernormLayer<T>>();
  layernorm_layer_->Init({layernorm_eps}, creation_context.context, creation_context.rank);
  weight_ = creation_context.base_weight->GetModelWeights(weight_name);
}

template <typename T>
Layernorm<T>::~Layernorm() {}

template <typename T>
Status Layernorm<T>::Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  STATUS_CHECK_RETURN(layernorm_layer_->Forward({input_tensors[0], weight_}, output_tensors));
  return Status();
}

template class Layernorm<float>;
template class Layernorm<float16>;
#ifdef ENABLE_BFLOAT16
template class Layernorm<bfloat16>;
#endif

}  // namespace ksana_llm
