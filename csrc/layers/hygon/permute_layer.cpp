/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/permute_layer.h"

namespace ksana_llm {

template <typename T>
std::vector<size_t> PermuteLayer<T>::FindPermutation(const std::vector<size_t>& input_shape,
                                                     const std::vector<size_t>& output_shape) {
  return {};
}

template <typename T>
Status PermuteLayer<T>::Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx) {
  return Status(RET_UNDEFINED_REFERENCE, "PermuteLayer not supported on DCU.");
}

template class PermuteLayer<float>;
template class PermuteLayer<float16>;
template class PermuteLayer<bfloat16>;

}  // namespace ksana_llm
