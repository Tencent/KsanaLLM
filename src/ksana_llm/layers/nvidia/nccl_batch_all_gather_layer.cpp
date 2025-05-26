/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/layers/nccl_batch_all_gather_layer.h"
#include "ksana_llm/kernels/nvidia/kernel_wrapper.h"
#include "ksana_llm/utils/device_types.h"

namespace ksana_llm {

static std::mutex s_mutext;
static std::shared_ptr<ThreadBarrier> s_barrier = nullptr;

static std::vector<size_t> s_device_shapes;

void ResetThreadBarrier() {
  std::lock_guard<std::mutex> lock(s_mutext);
  if (s_barrier == nullptr) {
    size_t tp_size = Singleton<Environment>::GetInstance()->GetTensorParallelSize();
    s_barrier = std::make_shared<ThreadBarrier>(tp_size);

    size_t dp_size = Singleton<Environment>::GetInstance()->GetAttnDataParallelSize();
    s_device_shapes.resize(dp_size * 2, 0);
  }
}

void Barrier() { s_barrier->Wait(); }

void SetGroupTensorShape(int dp_group_id, int m, int n) {
  s_device_shapes[dp_group_id * 2] = m;
  s_device_shapes[dp_group_id * 2 + 1] = n;
}

void GetGroupTensorShape(int dp_group_id, int& m, int& n) {
  m = s_device_shapes[dp_group_id * 2];
  n = s_device_shapes[dp_group_id * 2 + 1];
}

template <typename T>
Status NcclBatchAllGatherLayer<T>::Forward(const std::vector<Tensor>& input_tensors,
                                           std::vector<Tensor>& output_tensors) {
  if (tp_size_ == 1) {
    return Status();
  }

  size_t h = input_tensors[0].shape[0];
  size_t w_per = input_tensors[0].shape[1];

  ResetThreadBarrier();
  Barrier();

  // exchage shape of only active group.
  if (Singleton<Environment>::GetInstance()->GetDataParaGroupStatus(attn_dp_group_id_) && attn_dp_rank_id_ == 0) {
    SetGroupTensorShape(attn_dp_group_id_, h, w_per);
  }
  Barrier();

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl stream just enable when IsRunContextDecodeAndDecodeSerially == false
  cudaStream_t* stream;
  if (context_->IsRunContextDecodeAndDecodeSerially()) {
    stream = &(context_->GetComputeStreams()[rank_].Get());
  } else {
    stream = &(context_->GetCommStreams()[rank_].Get());
  }

  size_t seq_len = h;

  // For every dp group, send data on id 0 to rank 0.
  int dst_dev_rank = 0;
  if (rank_ == 0) {
    size_t offset = 0;
    if (Singleton<Environment>::GetInstance()->GetDataParaGroupStatus(attn_dp_group_id_)) {
      // Skip if they are same tensor.
      if (output_tensors[0].GetPtr<void>() != input_tensors[0].GetPtr<void>()) {
        cudaMemcpyAsync(output_tensors[0].GetPtr<void>(), input_tensors[0].GetPtr<void>(),
                        input_tensors[0].GetTotalBytes(), cudaMemcpyDeviceToDevice, *stream);
      }
      offset += input_tensors[0].GetTotalBytes();
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t src_dp_group_id = 1; src_dp_group_id < dp_size_; ++src_dp_group_id) {
      // Skip if group is not active.
      if (!Singleton<Environment>::GetInstance()->GetDataParaGroupStatus(src_dp_group_id)) {
        continue;
      }

      int m, n;
      GetGroupTensorShape(src_dp_group_id, m, n);
      seq_len += m;

      DataType dtype = input_tensors[0].dtype;
      int src_device_rank = src_dp_group_id * attn_dp_atp_size_;

      NCCL_CHECK(ncclRecv(output_tensors[0].GetPtr<void>() + offset, m * n, GetNcclDataType<T>(), src_device_rank,
                          context_->ext->GetNCCLParam()[rank_].nccl_comm, *stream));

      size_t src_bytes = m * n * GetTypeSize(dtype);
      offset += src_bytes;
    }
    NCCL_CHECK(ncclGroupEnd());
  } else {
    // Get total sql len of all groups.
    for (size_t src_dp_group_id = 0; src_dp_group_id < dp_size_; ++src_dp_group_id) {
      if (src_dp_group_id == attn_dp_group_id_) {
        continue;
      }

      // Skip if group is not active.
      if (!Singleton<Environment>::GetInstance()->GetDataParaGroupStatus(src_dp_group_id)) {
        continue;
      }

      int m, n;
      GetGroupTensorShape(src_dp_group_id, m, n);
      seq_len += m;
    }

    // Send to rank 0 only if group is active and attn_dp_rank_id_ is 0.
    if (Singleton<Environment>::GetInstance()->GetDataParaGroupStatus(attn_dp_group_id_) && attn_dp_rank_id_ == 0) {
      NCCL_CHECK(ncclGroupStart());
      NCCL_CHECK(ncclSend(input_tensors[0].GetPtr<void>(), h * w_per, GetNcclDataType<T>(), dst_dev_rank,
                          context_->ext->GetNCCLParam()[rank_].nccl_comm, *stream));
      NCCL_CHECK(ncclGroupEnd());
    }
  }

  // barrier before broadcast.
  Barrier();

  // broadcase rank 0 to all other rank.
  NCCL_CHECK(ncclBroadcast(output_tensors[0].GetPtr<void>(), output_tensors[0].GetPtr<void>(), seq_len * w_per,
                           GetNcclDataType<T>(), dst_dev_rank, context_->ext->GetNCCLParam()[rank_].nccl_comm,
                           *stream));

  output_tensors[0].shape = {seq_len, w_per};
  return Status();
}

template class NcclBatchAllGatherLayer<float>;
template class NcclBatchAllGatherLayer<half>;
#ifdef ENABLE_BFLOAT16
template class NcclBatchAllGatherLayer<__nv_bfloat16>;
#endif

}  // namespace ksana_llm
