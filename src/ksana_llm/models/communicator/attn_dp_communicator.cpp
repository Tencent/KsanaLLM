/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/communicator/attn_dp_communicator.h"

#include "ksana_llm/utils/device_utils.h"

namespace ksana_llm {

template <typename T>
Status AttnDpCommunicator<T>::PrepareInput(std::vector<Tensor>& dp_input_buffer_tensors,
                                           std::vector<Tensor>& hidden_buffer_tensors_0,
                                           ForwardingContext<T>& forwarding_context) {
  // Extract tokens of current dp group.
  if (Singleton<Environment>::GetInstance()->GetAttnDataParallelSize() > 1) {
    forwarding_context.perf_profiler_->PushProfileEvent("PostAttentionDataParallelDataPrepare");
    int dp_group_id = forwarding_context.model_input_->attn_dp_group_id_;
    std::vector<int> dp_token_offset = forwarding_context.model_input_->attn_dp_group_offsets_;
    int total_token_num = hidden_buffer_tensors_0[0].shape[0];
    size_t token_hidden_stat_bytes = hidden_buffer_tensors_0[0].GetTotalBytes() / total_token_num;
    int prefill_beg = dp_token_offset[dp_group_id * 4];
    int prefill_end = dp_token_offset[dp_group_id * 4 + 1];
    int decode_beg = dp_token_offset[dp_group_id * 4 + 2];
    int decode_end = dp_token_offset[dp_group_id * 4 + 3];
    if (prefill_beg != prefill_end) {
      MemcpyAsync(dp_input_buffer_tensors[0].GetPtr<void>(),
                  hidden_buffer_tensors_0[0].GetPtr<void>() + (prefill_beg * token_hidden_stat_bytes),
                  (prefill_end - prefill_beg) * token_hidden_stat_bytes, MEMCPY_DEVICE_TO_DEVICE,
                  forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_]);
    }
    if (decode_beg != decode_end) {
      MemcpyAsync(dp_input_buffer_tensors[0].GetPtr<void>() + (prefill_end - prefill_beg) * token_hidden_stat_bytes,
                  hidden_buffer_tensors_0[0].GetPtr<void>() + decode_beg * token_hidden_stat_bytes,
                  (decode_end - decode_beg) * token_hidden_stat_bytes, MEMCPY_DEVICE_TO_DEVICE,
                  forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_]);
    }
    dp_input_buffer_tensors[0].shape = hidden_buffer_tensors_0[0].shape;
    dp_input_buffer_tensors[0].shape[0] = (prefill_end - prefill_beg) + (decode_end - decode_beg);
    std::swap(hidden_buffer_tensors_0, dp_input_buffer_tensors);
    forwarding_context.perf_profiler_->PopProfileEvent();
  }

  return Status();
}

template <typename T>
Status AttnDpCommunicator<T>::ReorderOutput(std::vector<Tensor>& reduce_buffer_tensors,
                                            std::vector<Tensor>& hidden_buffer_tensors_0,
                                            std::vector<Tensor>& dp_input_buffer_tensors,
                                            ForwardingContext<T>& forwarding_context) {
  if (Singleton<Environment>::GetInstance()->GetAttentionTensorParallel() > 1) {
    // Skip if group is not active.
    int rank = forwarding_context.rank_;
    int attn_dp_atp_size = Singleton<Environment>::GetInstance()->GetAttentionTensorParallel();
    int attn_dp_group_id = rank / attn_dp_atp_size;
    if (Singleton<Environment>::GetInstance()->GetDataParaGroupStatus(attn_dp_group_id)) {
      GroupAllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, forwarding_context);
    }
  }

  if (Singleton<Environment>::GetInstance()->GetAttnDataParallelSize() > 1) {
    BatchAllGather(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0], forwarding_context);

    // Restore memory layout.
    // Note: Here should restore data of all dp groups.
    for (int dp_group_id = 0; dp_group_id < forwarding_context.model_input_->attn_dp_group_size_; ++dp_group_id) {
      int total_token_num = hidden_buffer_tensors_0[0].shape[0];
      size_t token_hidden_stat_bytes = hidden_buffer_tensors_0[0].GetTotalBytes() / total_token_num;

      std::vector<int> dp_token_offset = forwarding_context.model_input_->attn_dp_group_offsets_;
      int prefill_beg = dp_token_offset[dp_group_id * 4];
      int prefill_end = dp_token_offset[dp_group_id * 4 + 1];
      int decode_beg = dp_token_offset[dp_group_id * 4 + 2];
      int decode_end = dp_token_offset[dp_group_id * 4 + 3];

      std::vector<int> dp_token_gather_offset = forwarding_context.model_input_->attn_dp_group_gather_offsets_;
      int gather_prefill_beg = dp_token_gather_offset[dp_group_id * 4];
      int gather_prefill_end = dp_token_gather_offset[dp_group_id * 4 + 1];
      int gather_decode_beg = dp_token_gather_offset[dp_group_id * 4 + 2];
      int gather_decode_end = dp_token_gather_offset[dp_group_id * 4 + 3];

      if (prefill_beg != prefill_end) {
        MemcpyAsync(dp_input_buffer_tensors[0].GetPtr<void>() + (prefill_beg * token_hidden_stat_bytes),
                    hidden_buffer_tensors_0[0].GetPtr<void>() + (gather_prefill_beg * token_hidden_stat_bytes),
                    (gather_prefill_end - gather_prefill_beg) * token_hidden_stat_bytes, MEMCPY_DEVICE_TO_DEVICE,
                    forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_]);
      }
      if (decode_beg != decode_end) {
        MemcpyAsync(dp_input_buffer_tensors[0].GetPtr<void>() + (decode_beg * token_hidden_stat_bytes),
                    hidden_buffer_tensors_0[0].GetPtr<void>() + (gather_decode_beg * token_hidden_stat_bytes),
                    (gather_decode_end - gather_decode_beg) * token_hidden_stat_bytes, MEMCPY_DEVICE_TO_DEVICE,
                    forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_]);
      }
    }
    std::swap(hidden_buffer_tensors_0, dp_input_buffer_tensors);
  }

  return Status();
}

template <typename T>
Status AttnDpCommunicator<T>::GroupAllReduce(std::vector<Tensor>& reduce_buffer_tensors,
                                             std::vector<Tensor>& hidden_buffer_tensors_0,
                                             ForwardingContext<T>& forwarding_context) {
  // NOTE(karlluo): multiple event in nccl will cause performance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!forwarding_context.context_->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(forwarding_context.model_output_->compute_ready_event,
                forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_]);
    StreamWaitEvent(forwarding_context.context_->GetCommStreams()[forwarding_context.rank_],
                    forwarding_context.model_output_->compute_ready_event);
  }

  // AllReduceSum
  if (forwarding_context.model_communicator_) {
    forwarding_context.model_communicator_->GroupReduceSum(reduce_buffer_tensors, hidden_buffer_tensors_0,
                                                           /*use_custom*/ true);
  }
  return Status();
}

template <typename T>
Status AttnDpCommunicator<T>::BatchAllGather(Tensor& gather_tensor, Tensor& buffer,
                                             ForwardingContext<T>& forwarding_context) {
  if (!forwarding_context.model_communicator_) {
    return Status();
  }

  std::vector<Tensor> input{gather_tensor, buffer};
  std::vector<Tensor> output{gather_tensor};
  forwarding_context.model_communicator_->BatchAllGather(input, output);
  gather_tensor = std::move(output[0]);
  return Status();
}

template class AttnDpCommunicator<float>;
template class AttnDpCommunicator<float16>;
#ifdef ENABLE_BFLOAT16
template class AttnDpCommunicator<bfloat16>;
#endif

}  // namespace ksana_llm
