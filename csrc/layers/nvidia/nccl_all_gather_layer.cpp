/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/nccl_all_gather_layer.h"
#include "kernels/nvidia/kernel_wrapper.h"
#include "profiler/profile_event.h"

namespace ksana_llm {

template <typename T>
Status NcclAllGatherLayer::ForwardT(const Tensor& local, Tensor& output, const Tensor* permute_buf,
                                    const LayerExecContext& exec_ctx, const NCCLSubComm* sub_comm) {
  // CP/DCP sub-groups gather over their own communicator and rank count instead of the node-wide
  // TP ones; a sub-group stays identity-sized (world_size 1, comm nullptr) while CP is disabled.
  ncclComm_t comm = context_->device->ext->GetNCCLParam().nccl_comm;
  size_t group_size = context_->global->GetTensorParallelSize();
  if (sub_comm != nullptr) {
    comm = sub_comm->comm;
    group_size = sub_comm->world_size;
  }
  if (group_size <= 1 || comm == nullptr) {
    return Status();
  }
  bool gather_along_dim_0 = (permute_buf == nullptr);

  size_t h = local.shape[0];
  size_t w_per = local.shape[1];

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl stream just enable when IsRunContextDecodeAndDecodeSerially == false
  cudaStream_t* stream;
  if (context_->global->IsRunContextDecodeAndDecodeSerially()) {
    stream = &(context_->device->GetPrimaryComputeStream().Get());
  } else {
    stream = &(context_->device->GetCommStream().Get());
  }

  {
    PROFILE_EVENT_SCOPE(nccl_allgather_, "nccl_allgather_{}", rank_);
    void* output_ptr = gather_along_dim_0 ? output.GetPtr<void>() : permute_buf->GetPtr<void>();
    // The dim-0 gather forwards the caller's own tensor, so it has to move exactly that tensor's element
    // width: PCP's tail boundary gathers TYPE_INT32 top-k and hierarchical-candidate rows through here
    // while inter_data_type_ is the 2-byte communication type, and casting the type down ships only half
    // of every row. It also leaves the gathered buffer stamped with the wrong dtype, which halves the row
    // stride GatherFirstDimLayer uses when it reorders those rows back into sequence order.
    const DataType nccl_dtype = gather_along_dim_0 ? local.dtype : inter_data_type_;
    NCCL_CHECK(ncclGroupStart());
    ncclResult_t ncclError =
        ncclAllGather(reinterpret_cast<const void*>(local.GetPtr<void>()), output_ptr, local.GetElementNumber(),
                      GetNcclDataType(nccl_dtype), comm, *stream);
    if (ncclError != ncclSuccess) {
      KLLM_LOG_ERROR << fmt::format("NCCL error: {}\n", ncclGetErrorString(ncclError));
      return Status(RetCode::RET_INFER_FAILED, "NCCL error");
    }
    NCCL_CHECK(ncclGroupEnd());
  }

  if (gather_along_dim_0) {
    output.shape = {group_size * h, w_per};
    // Describe what the collective actually wrote: every downstream row-stride computation reads this
    // dtype (GatherFirstDimLayer re-derives its stride from it), and callers may hand in INT32.
    output.dtype = local.dtype;
  } else {
    InvokePermute<T>(permute_buf->GetPtr<void>(), output.GetPtr<void>(), {group_size, h, w_per}, {1, 0, 2}, *stream);
    output.shape = {h, group_size * w_per};
  }
  return Status();
}

Status NcclAllGatherLayer::Forward(const Tensor* local, Tensor* output, const Tensor* permute_buf,
                                   const LayerExecContext& exec_ctx, const NCCLSubComm* sub_comm) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *local, *output, permute_buf, exec_ctx, sub_comm);
}

}  // namespace ksana_llm
