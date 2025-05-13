/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/layers/nccl_group_all_gather_layer.h"

#include "ksana_llm/kernels/nvidia/kernel_wrapper.h"

namespace ksana_llm {

template <typename T>
Status NcclGroupAllGatherLayer<T>::Forward(const std::vector<Tensor>& input_tensors,
                                           std::vector<Tensor>& output_tensors) {
  if (attn_dp_atp_size_ == 1) {
    return Status();
  }

  // Skip if current group is not active.
  if (!Singleton<Environment>::GetInstance()->GetDataParaGroupStatus(attn_dp_group_id_)) {
    return Status();
  }

  size_t h = input_tensors[0].shape[0];
  size_t w_per = input_tensors[0].shape[1];

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl stream just enable when IsRunContextDecodeAndDecodeSerially == false
  cudaStream_t* stream;
  if (context_->IsRunContextDecodeAndDecodeSerially()) {
    stream = &(context_->GetComputeStreams()[rank_].Get());
  } else {
    stream = &(context_->GetCommStreams()[rank_].Get());
  }

  size_t block_bytes = input_tensors[0].GetTotalBytes();
  size_t block_elements = input_tensors[0].GetElementNumber();

  int dst_dev_rank = attn_dp_group_id_ * attn_dp_atp_size_;

  // For every group, send data to id 0.
  if (attn_dp_rank_id_ == 0) {
    cudaMemcpyAsync(input_tensors[1].GetPtr<void>(), input_tensors[0].GetPtr<void>(), block_bytes,
                    cudaMemcpyDeviceToDevice, *stream);

    NCCL_CHECK(ncclGroupStart());
    for (int src_dp_atp_rank = 1; src_dp_atp_rank < attn_dp_atp_size_; ++src_dp_atp_rank) {
      int src_dev_rank = dst_dev_rank + src_dp_atp_rank;
      NCCL_CHECK(ncclRecv(input_tensors[1].GetPtr<void>() + (src_dp_atp_rank * block_bytes), block_elements,
                          GetNcclDataType<T>(), src_dev_rank, context_->ext->GetNCCLParam()[rank_].nccl_comm, *stream));
    }
    NCCL_CHECK(ncclGroupEnd());
  } else {
    NCCL_CHECK(ncclSend(input_tensors[0].GetPtr<void>(), block_elements, GetNcclDataType<T>(), dst_dev_rank,
                        context_->ext->GetNCCLParam()[rank_].nccl_comm, *stream));
  }

  // [m, n] and [m, n] to [m, 2*n]
  if (attn_dp_rank_id_ == 0) {
    InvokePermute<T>(input_tensors[1].GetPtr<void>(), output_tensors[0].GetPtr<void>(),
                     {static_cast<size_t>(attn_dp_atp_size_), h, w_per}, {1, 0, 2}, *stream);
  }

  // Set tensor shape on all devices.
  output_tensors[0].shape = {h, attn_dp_atp_size_ * w_per};
  return Status();
}

template class NcclGroupAllGatherLayer<float>;
template class NcclGroupAllGatherLayer<half>;
#ifdef ENABLE_BFLOAT16
template class NcclGroupAllGatherLayer<__nv_bfloat16>;
#endif

}  // namespace ksana_llm
