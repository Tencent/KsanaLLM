/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#ifdef ENABLE_FP8
#  include "ksana_llm/layers/blockwise_matmul_layer.h"

#  include "ksana_llm/kernels/nvidia/kernel_wrapper.h"
#  include "ksana_llm/kernels/nvidia/triton_wrapper.h"
#  include "ksana_llm/utils/singleton.h"

namespace ksana_llm {

template <typename T>
Status BlockwiseMatMulLayer<T>::Init(const std::vector<std::any>& parameters, std::shared_ptr<Context> context,
                                     int rank) {
  STATUS_CHECK_FAILURE(BaseLayer::Init(parameters, context, rank));
  int parameter_index = 0;
  max_m_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  max_k_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  block_size_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  return Status();
}

template <typename T>
size_t BlockwiseMatMulLayer<T>::GetWorkSpaceSize() {
  size_t input_size = max_m_ * max_k_ * GetTypeSize(TYPE_FP8_E4M3);
  size_t scale_size = max_m_ * DivRoundUp(max_k_, block_size_) * GetTypeSize(TYPE_FP32);
  size_t cutlass_buffer_size = max_m_ * max_k_ * GetTypeSize(TYPE_FP8_E4M3);
  workspace_size_ = input_size + scale_size + cutlass_buffer_size;
  KLLM_LOG_DEBUG << fmt::format("Rank[{}] Request {} for BlockwiseMatMulLayer", rank_, workspace_size_);
  return workspace_size_;
}

template <typename T>
Status BlockwiseMatMulLayer<T>::Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  int m = input_tensors[0].shape[0];
  int k = input_tensors[0].shape[1];
  int n = input_tensors[1].shape[0];
  if (workspace_size_ > workspace_buffer_->GetTotalBytes()) {
    KLLM_THROW(fmt::format("workspace size {} > buffer size {}", workspace_size_, workspace_buffer_->GetTotalBytes()));
  }
  T* a = static_cast<T*>(input_tensors[0].GetPtr<void>());
  void* a_q = workspace_buffer_->GetPtr<void>();
  float* a_s = static_cast<float*>(a_q + GetTypeSize(TYPE_FP8_E4M3) * m * k);
  void* cutlass_buffer = a_s + m * DivRoundUp(k, block_size_) * GetTypeSize(TYPE_FP32);
  size_t cutlass_buffer_size = m * k * GetTypeSize(TYPE_FP8_E4M3);

  Singleton<TritonWrapper>::GetInstance()->InvokePerTokenGroupQuantFP8<T>(a, a_q, a_s, m, k, true,
                                                                          context_->GetComputeStreams()[rank_].Get());

  void* b = input_tensors[1].GetPtr<void>();
  float* b_scale = static_cast<float*>(input_tensors[1].weight_scales->GetPtr<void>());

  T* output = static_cast<T*>(output_tensors[0].GetPtr<void>());
  output_tensors[0].shape = {static_cast<size_t>(m), static_cast<size_t>(n)};
  output_tensors[0].dtype = input_tensors[0].dtype;
  InvokeBlockGemm<T>(a_q, a_s, b, b_scale, output, m, k, n, context_->GetComputeStreams()[rank_].Get(), cutlass_buffer,
                     cutlass_buffer_size);
  return Status();
}

template class BlockwiseMatMulLayer<float>;
template class BlockwiseMatMulLayer<half>;
#  ifdef ENABLE_BFLOAT16
template class BlockwiseMatMulLayer<__nv_bfloat16>;
#  endif

}  // namespace ksana_llm
#endif
