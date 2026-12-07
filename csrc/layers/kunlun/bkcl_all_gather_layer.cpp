/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/bkcl_all_gather_layer.h"

#include "device/device_utils.h"
#include "device/kunlun/bkcl_utils.h"
#include "kernels/permute.h"

namespace ksana_llm {

Status BkclAllGatherLayer::Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                                   const LayerExecContext& exec_ctx, const BKCLSubComm* sub_comm) {
  // CP/DCP sub-groups gather over their own communicator and rank count instead of the node-wide
  // TP ones (mirrors NcclAllGatherLayer::ForwardT); a sub-group stays identity-sized (world_size 1,
  // comm nullptr) while CP is disabled.
  BKCLContext_t comm = context_->device->ext->GetBKCLParam().bkcl_comm;
  size_t group_size = context_->global->GetTensorParallelSize();
  if (sub_comm != nullptr) {
    comm = sub_comm->comm;
    group_size = static_cast<size_t>(sub_comm->world_size);
  }
  if (group_size <= 1 || comm == nullptr) {
    return Status();
  }

  XPUStream stream;
  if (context_->global->IsRunContextDecodeAndDecodeSerially()) {
    stream = context_->device->GetPrimaryComputeStream().Get();
  } else {
    stream = context_->device->GetCommStream().Get();
  }

  BKCLDataType dtype = GetBkclDataType(sub_comm != nullptr ? input_tensors[0].dtype : inter_data_type_);
  size_t send_count = input_tensors[0].GetElementNumber();

  // If input_tensors.size() == 1: gather along dim 0, output directly to output_tensors[0].
  // If input_tensors.size() >= 2: gather along dim 1 (hidden dimension).
  //   input_tensors[1] is used as a temp buffer for the all_gather result,
  //   then we permute [group_size, h, w_per] → [h, group_size, w_per] → reshape [h, group_size * w_per].
  //   This matches the NCCL path (nccl_all_gather_layer.cpp).
  bool gather_along_dim_0 = (input_tensors.size() == 1);

  size_t h = input_tensors[0].shape[0];
  size_t w_per = input_tensors[0].shape[1];

  void* gather_dst = gather_along_dim_0 ? output_tensors[0].GetPtr<void>() : input_tensors[1].GetPtr<void>();

  BKCLResult_t ret = bkcl_all_gather(comm, input_tensors[0].GetPtr<void>(), send_count, gather_dst, dtype, stream);
  if (ret != BKCL_SUCCESS) {
    KLLM_LOG_ERROR << fmt::format("BKCL allgather error: {}", GetBKCLErrorString(ret));
    return Status(RetCode::RET_INFER_FAILED, "BKCL allgather error");
  }

  if (gather_along_dim_0) {
    output_tensors[0].shape = {group_size * h, w_per};
  } else {
    // Permute [group_size, h, w_per] → [h, group_size, w_per] via xdnn::transpose kernel.
    // This is equivalent to the NVIDIA path's InvokePermute<T>(..., {1,0,2}, stream).
    auto& rearrange_stream = context_->global->IsRunContextDecodeAndDecodeSerially()
                                 ? context_->device->GetPrimaryComputeStream()
                                 : context_->device->GetCommStream();

    // Set up temp tensor with 3D shape for permute
    Tensor temp_3d = input_tensors[1];
    temp_3d.shape = {group_size, h, w_per};

    Tensor output_3d = output_tensors[0];
    output_3d.shape = {h, group_size, w_per};

    STATUS_CHECK_RETURN(Permute(temp_3d, output_3d, {1, 0, 2}, rearrange_stream,
                                context_->device->ext->GetXdnnContext(rearrange_stream.Get())));

    output_tensors[0].shape = {h, group_size * w_per};
  }
  output_tensors[0].dtype = input_tensors[0].dtype;
  return Status();
}

}  // namespace ksana_llm
