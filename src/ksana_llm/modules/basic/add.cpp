/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/modules/basic/add.h"

#include "ksana_llm/layers/add_layer.h"

namespace ksana_llm {

template <typename T>
Add<T>::Add(const LayerCreationContext<T>& creation_context) {
  add_layer_ = std::make_shared<AddLayer<T>>();
  add_layer_->Init({}, creation_context.context, creation_context.rank);
}

template <typename T>
Add<T>::~Add() {}

template <typename T>
Status Add<T>::Forward(Tensor A, Tensor B, std::vector<Tensor>& output_tensors) {
  STATUS_CHECK_RETURN(add_layer_->Forward({A, B}, output_tensors));
  return Status();
}

template class Add<float>;
template class Add<float16>;
#ifdef ENABLE_BFLOAT16
template class Add<bfloat16>;
#endif

}  // namespace ksana_llm
