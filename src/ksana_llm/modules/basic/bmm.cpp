/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/modules/basic/bmm.h"
#include "ksana_llm/layers/batched_matmul_layer.h"
#include "ksana_llm/layers/permute_layer.h"

namespace ksana_llm {

template <typename T>
Bmm<T>::Bmm(const std::string& weight_name, const LayerCreationContext<T>& creation_context,
            const GroupQuantBackend& group_quant_backend) {
  bmm_layer_ = std::make_shared<BatchedMatMulLayer<T>>();
  bmm_layer_->Init({}, creation_context.context, creation_context.rank);
  permute_layer_ = std::make_shared<PermuteLayer<T>>();
  permute_layer_->Init({}, creation_context.context, creation_context.rank);
  context_ = creation_context.context;
  rank_ = creation_context.rank;

#ifdef ENABLE_ACL
  bmm_layer_->Init({}, creation_context.context, creation_context.rank);
#endif

  weight_ = creation_context.base_weight->GetModelWeights(weight_name);
}

template <typename T>
Bmm<T>::~Bmm() {}

template <typename T>
Status Bmm<T>::Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  // input_tensors[0]: hidden_states, input_tensors[1]: inter_buffer, input_tensors[2]: inter_buffer
  if (input_tensors[0].shape[0] != weight_.shape[0] && input_tensors[0].shape[1] == weight_.shape[0]) {
    std::vector<Tensor> permute_output_tmp_tensors = {input_tensors[1]};
    STATUS_CHECK_RETURN(permute_layer_->Forward({input_tensors[0]}, permute_output_tmp_tensors));

    std::vector<Tensor> bmm_output_tmp_tensors = {input_tensors[2]};
    STATUS_CHECK_RETURN(bmm_layer_->Forward({permute_output_tmp_tensors[0], weight_}, bmm_output_tmp_tensors));

    STATUS_CHECK_RETURN(permute_layer_->Forward(bmm_output_tmp_tensors, output_tensors));

  } else if (input_tensors[0].shape[0] == weight_.shape[0]) {
    STATUS_CHECK_RETURN(bmm_layer_->Forward({input_tensors[0], weight_}, output_tensors));
  } else {
    KLLM_THROW("The input shapes: " + Vector2Str(std::vector<size_t>(input_tensors[0].shape)) + " and weight shapes: " +
               Vector2Str(std::vector<size_t>(weight_.shape)) + " of bmm that have not been implemented yet.");
  }
  return Status();
}

template class Bmm<float>;
template class Bmm<float16>;
#ifdef ENABLE_BFLOAT16
template class Bmm<bfloat16>;
#endif

}  // namespace ksana_llm
