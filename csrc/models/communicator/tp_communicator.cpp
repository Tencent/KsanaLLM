/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/communicator/tp_communicator.h"

#include <utility>
#include <vector>

#include "device/device_utils.h"
#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#elif defined(ENABLE_KUNLUN)
#  include "device/kunlun/bkcl_utils.h"
#endif

namespace ksana_llm {

Status TpCommunicator::AllReduce(std::vector<Tensor>& reduce_buffer_tensors,
                                 std::vector<Tensor>& hidden_buffer_tensors_0, const bool is_multi_token_forward,
                                 ForwardingContext& forwarding_context, bool use_attn_tp_scope,
                                 const bool use_custom_allreduce) {
  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  PROFILE_EVENT_SCOPE(AllReduce, fmt::format("TpCommunicator_AllReduce_seq{}", reduce_buffer_tensors[0].shape[0]));
  if (!forwarding_context.GetContext()->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(forwarding_context.GetModelOutput()->compute_ready_event,
                forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    StreamWaitEvent(forwarding_context.GetContext()->device->GetCommStream(),
                    forwarding_context.GetModelOutput()->compute_ready_event);
  }

  // AllReduceSum
  if (forwarding_context.GetModelCommunicator()) {
    // CP is CUDA/Kunlun only today (see NCCLParam::attn_tp_comm / BKCLParam::attn_tp_comm); other
    // backends never set cp_size_ > 1, so ReduceSum is called with no sub_comm at all there (its
    // overload for those backends doesn't even take the parameter -- see model_communicator.h).
#ifdef ENABLE_CUDA
    const NCCLSubComm* sub_comm = nullptr;
    const auto& model_input = forwarding_context.GetModelInput();
    if (use_attn_tp_scope && model_input != nullptr && model_input->cp_size_ > 1) {
      sub_comm = &forwarding_context.GetContext()->device->ext->GetNCCLParam().attn_tp_comm;
    }
    STATUS_CHECK_RETURN(forwarding_context.GetModelCommunicator()->ReduceSum(
        reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, use_custom_allreduce, sub_comm));
#elif defined(ENABLE_KUNLUN)
    const BKCLSubComm* sub_comm = nullptr;
    const auto& model_input = forwarding_context.GetModelInput();
    if (use_attn_tp_scope && model_input != nullptr && model_input->cp_size_ > 1) {
      sub_comm = &forwarding_context.GetContext()->device->ext->GetBKCLParam().attn_tp_comm;
    }
    STATUS_CHECK_RETURN(forwarding_context.GetModelCommunicator()->ReduceSum(
        reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, use_custom_allreduce, sub_comm));
#else
    STATUS_CHECK_RETURN(forwarding_context.GetModelCommunicator()->ReduceSum(
        reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, use_custom_allreduce));
#endif
  }
  return Status();
}

Status TpCommunicator::AllGather(Tensor& gather_tensor, Tensor& buffer, ForwardingContext& forwarding_context) {
  if (!forwarding_context.GetModelCommunicator()) {
    return Status();
  }

  std::vector<Tensor> input{gather_tensor, buffer};
  std::vector<Tensor> output{gather_tensor};
  forwarding_context.GetModelCommunicator()->AllGather(input, output);
  gather_tensor = std::move(output[0]);
  return Status();
}

}  // namespace ksana_llm
