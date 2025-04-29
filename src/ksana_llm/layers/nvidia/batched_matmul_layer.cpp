/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/layers/batched_matmul_layer.h"

#include "ksana_llm/kernels/nvidia/kernel_wrapper.h"

namespace ksana_llm {

template <typename T>
Status BatchedMatMulLayer<T>::Init(const std::vector<std::any>& parameters, std::shared_ptr<Context> context,
                                   int rank) {
  context_ = context;
  rank_ = rank;
  return Status();
}

template <typename T>
Status BatchedMatMulLayer<T>::Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  KLLM_CHECK_WITH_INFO(input_tensors.size() == 2, "shoud have two input tensors.");
  KLLM_CHECK_WITH_INFO(input_tensors[0].shape.size() == 3, "input tensors shape size should be 3.");
  KLLM_CHECK_WITH_INFO(input_tensors[1].shape.size() == 3, "input tensors shape size should be 3.");
  KLLM_CHECK_WITH_INFO(input_tensors[0].shape[0] == input_tensors[1].shape[0], "input batch size should be equal.");
  KLLM_CHECK_WITH_INFO(input_tensors[0].shape[2] == input_tensors[1].shape[1],
                       "input and output k value should be equal.");

  int bs = input_tensors[0].shape[0];
  int m = input_tensors[0].shape[1];
  int n = input_tensors[1].shape[2];
  int k = input_tensors[0].shape[2];

  InvokeBatchedMatMul<T>(context_->ext->GetCublasHandles()[rank_], context_->ext->GetCublasLtHandles()[rank_], bs, m, n,
                         k, reinterpret_cast<const void*>(input_tensors[0].GetPtr<void>()),
                         reinterpret_cast<const void*>(input_tensors[1].GetPtr<void>()),
                         output_tensors[0].GetPtr<void>());

  output_tensors[0].shape = {bs, m, n};
  output_tensors[0].dtype = input_tensors[0].dtype;
  return Status();
}

template class BatchedMatMulLayer<float>;
template class BatchedMatMulLayer<half>;
#ifdef ENABLE_BFLOAT16
template class BatchedMatMulLayer<__nv_bfloat16>;
#endif

}  // namespace ksana_llm
