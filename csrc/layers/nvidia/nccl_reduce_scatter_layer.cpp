/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/nccl_reduce_scatter_layer.h"
#include "profiler/profile_event.h"

namespace ksana_llm {

template <typename T>
Status NcclReduceScatterLayer::ForwardT(const Tensor& input, Tensor& output, const LayerExecContext& exec_ctx,
                                        const NCCLSubComm* sub_comm) {
  ncclComm_t comm = context_->device->ext->GetNCCLParam().nccl_comm;
  size_t group_size = context_->global->GetTensorParallelSize();
  if (sub_comm != nullptr) {
    comm = sub_comm->comm;
    group_size = sub_comm->world_size;
  }
  if (group_size <= 1 || comm == nullptr) {
    return Status();
  }

  const size_t chunk_rows = input.shape[0] / group_size;
  const size_t w = input.shape[1];

  cudaStream_t stream = context_->global->IsRunContextDecodeAndDecodeSerially()
                            ? context_->device->GetPrimaryComputeStream().Get()
                            : context_->device->GetCommStream().Get();

  {
    PROFILE_EVENT_SCOPE(nccl_reduce_scatter_, "nccl_reduce_scatter_{}", rank_);
    // ncclReduceScatter's count is the per-rank chunk size on the OUTPUT side, unlike ncclAllGather
    // whose count describes the caller's own (input) contribution.
    NCCL_CHECK(ncclGroupStart());
    ncclResult_t ncclError =
        ncclReduceScatter(reinterpret_cast<const void*>(input.GetPtr<void>()), output.GetPtr<void>(),
                          output.GetElementNumber(), GetNcclDataType(inter_data_type_), ncclSum, comm, stream);
    if (ncclError != ncclSuccess) {
      KLLM_LOG_ERROR << fmt::format("NCCL error: {}\n", ncclGetErrorString(ncclError));
      return Status(RetCode::RET_INFER_FAILED, "NCCL error");
    }
    NCCL_CHECK(ncclGroupEnd());
  }

  output.shape = {chunk_rows, w};
  return Status();
}

Status NcclReduceScatterLayer::Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx,
                                       const NCCLSubComm* sub_comm) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *input, *output, exec_ctx, sub_comm);
}

}  // namespace ksana_llm
