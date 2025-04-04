/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models_new/communicator/tp_communicator.h"

#include "ksana_llm/utils/device_utils.h"

namespace ksana_llm {

template <typename T>
Status TpCommunicator<T>::AllReduce(const bool is_multi_token_forward, ForwardingContext<T>& forwarding_context_) {
  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!forwarding_context_.context_->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(forwarding_context_.model_output_->compute_ready_event,
                forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_]);
    StreamWaitEvent(forwarding_context_.context_->GetCommStreams()[forwarding_context_.rank_],
                    forwarding_context_.model_output_->compute_ready_event);
  }

  // AllReduceSum
  if (forwarding_context_.model_communicator_) {
    forwarding_context_.model_communicator_->ReduceSum(forwarding_context_.f_buffers_.reduce_buffer_,
                                                       forwarding_context_.f_buffers_.hidden_buffer_0_,
                                                       is_multi_token_forward, true);
  }
  return Status();
}

template <typename T>
Status TpCommunicator<T>::AllGather(Tensor& gather_tensor, Tensor& buffer, ForwardingContext<T>& forwarding_context_) {
  if (!forwarding_context_.model_communicator_) {
    return Status();
  }

  std::vector<Tensor> input{gather_tensor, buffer};
  std::vector<Tensor> output{gather_tensor};
  forwarding_context_.model_communicator_->AllGather(input, output);
  gather_tensor = std::move(output[0]);
  return Status();
}

template class TpCommunicator<float>;
template class TpCommunicator<float16>;
#ifdef ENABLE_BFLOAT16
template class TpCommunicator<bfloat16>;
#endif

}  // namespace ksana_llm
