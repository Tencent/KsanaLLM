/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/nccl_all_gather_layer.h"

#include "csrc/kernels/nvidia/all_gather/custom_all_gather.h"
#include "kernels/nvidia/kernel_wrapper.h"
#include "kernels/permute.h"
#include "layers/custom_all_reduce_sum_layer.h"
#include "profiler/profile_event.h"

namespace ksana_llm {
namespace {

// Output holds four input shards. Compare offsets to avoid pointer-end overflow.
bool AllGatherBuffersOverlap(const void* input, const void* output, size_t bytes) {
  const uintptr_t input_begin = reinterpret_cast<uintptr_t>(input);
  const uintptr_t output_begin = reinterpret_cast<uintptr_t>(output);
  return input_begin <= output_begin
             ? output_begin - input_begin < bytes
             : (input_begin - output_begin) / llm_kernels::nvidia::kCustomAllGatherRanks < bytes;
}

}  // namespace

Status NcclAllGatherLayer::Forward(const Tensor* local_tensor, Tensor* output_tensor, const Tensor* permute_buf,
                                   const LayerExecContext& exec_ctx, const NCCLSubComm* sub_comm) {
  const Tensor& local = *local_tensor;
  Tensor& output = *output_tensor;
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
  const size_t row_bytes = w_per * GetTypeSize(local.dtype);

  cudaStream_t* stream = &(context_->device->GetPrimaryComputeStream().Get());
  bool fused_permute = false;

  {
    PROFILE_EVENT_SCOPE(nccl_allgather_, "nccl_allgather_{}", rank_);
    const bool can_use_push =
        sub_comm == nullptr && custom_all_reduce_ != nullptr && custom_all_reduce_->CanAllGather(local);
    const bool output_overlaps_input =
        can_use_push &&
        AllGatherBuffersOverlap(local.GetPtr<void>(false), output.GetPtr<void>(false), local.GetTotalBytes());
    if (can_use_push && (!gather_along_dim_0 || !output_overlaps_input)) {
      fused_permute = !gather_along_dim_0 && row_bytes > 0 && row_bytes % 16 == 0;
      if (gather_along_dim_0) {
        STATUS_CHECK_RETURN(custom_all_reduce_->AllGather(local, output));
      } else if (fused_permute) {
        if (output_overlaps_input) {
          Tensor gather_output = *permute_buf;
          STATUS_CHECK_RETURN(custom_all_reduce_->AllGather(local, gather_output, row_bytes));
          CUDA_CHECK(cudaMemcpyAsync(output.GetPtr<void>(), gather_output.GetPtr<void>(),
                                     group_size * local.GetTotalBytes(), cudaMemcpyDeviceToDevice, *stream));
        } else {
          STATUS_CHECK_RETURN(custom_all_reduce_->AllGather(local, output, row_bytes));
        }
      } else {
        Tensor gather_output = *permute_buf;
        STATUS_CHECK_RETURN(custom_all_reduce_->AllGather(local, gather_output));
      }
    } else {
      void* output_ptr = gather_along_dim_0 ? output.GetPtr<void>() : permute_buf->GetPtr<void>();
      NCCL_CHECK(ncclGroupStart());
      ncclResult_t ncclError = ncclAllGather(reinterpret_cast<const void*>(local.GetPtr<void>()), output_ptr,
                                             local.GetElementNumber(), GetNcclDataType(local.dtype), comm, *stream);
      if (ncclError != ncclSuccess) {
        KLLM_LOG_ERROR << fmt::format("NCCL error: {}\n", ncclGetErrorString(ncclError));
        return Status(RetCode::RET_INFER_FAILED, "NCCL error");
      }
      NCCL_CHECK(ncclGroupEnd());
    }
  }

  if (gather_along_dim_0) {
    output.shape = {group_size * h, w_per};
  } else {
    if (!fused_permute) {
      Tensor gathered = *permute_buf;
      gathered.shape = {group_size, h, w_per};
      gathered.dtype = local.dtype;
      STATUS_CHECK_RETURN(Permute(gathered, output, {1, 0, 2}, context_->device->GetPrimaryComputeStream()));
    }
    output.shape = {h, group_size * w_per};
  }
  output.dtype = local.dtype;
  return Status();
}

}  // namespace ksana_llm
