/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU port of csrc/layers/nvidia/nccl_all_gather_layer.cpp. Handles both
gather-along-dim-0 (single input tensor) and gather-along-dim-1 (two inputs:
data + workspace). The dim-1 path runs an on-device (1,0,2) permute after
the rccl gather to fold the tp-major buffer into the model's h-major layout.
==============================================================================*/

#include "layers/rccl_all_gather_layer.h"

#include "device/hygon/rccl_utils.h"
#include "kernels/hygon/kernel_wrapper.h"
#include "layers/hygon/custom_collectives.h"

namespace ksana_llm {

Status RcclAllGatherLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  if (!parameters.empty()) {
    custom_collectives_ = std::any_cast<std::shared_ptr<DcuCustomCollectives>>(parameters.at(0));
  }
  return Status();
}

Status RcclAllGatherLayer::Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  if (custom_collectives_ && custom_collectives_->CanGather(input_tensors) && custom_collectives_->EnsureReady()) {
    return custom_collectives_->Gather(input_tensors[0], output_tensors[0]);
  }
  size_t tp_size = context_->global->GetTensorParallelSize();
  if (tp_size == 1) {
    return Status();
  }
  const bool gather_along_dim_0 = input_tensors.size() == 1;

  const size_t h = input_tensors[0].shape[0];
  const size_t w_per = input_tensors[0].shape[1];

  hipStream_t* stream;
  if (context_->global->IsRunContextDecodeAndDecodeSerially()) {
    stream = &(context_->device->GetPrimaryComputeStream().Get());
  } else {
    stream = &(context_->device->GetCommStream().Get());
  }

  // dim-0 path: rccl writes directly into output[0]. dim-1 path: rccl writes
  // into input[1] (workspace), then a (1,0,2) permute folds it into output[0].
  void* gather_dst = gather_along_dim_0 ? output_tensors[0].GetPtr<void>() : input_tensors[1].GetPtr<void>();

  ncclResult_t ncclError = ncclAllGather(reinterpret_cast<const void*>(input_tensors[0].GetPtr<void>()), gather_dst,
                                         input_tensors[0].GetElementNumber(), GetNcclDataType(inter_data_type_),
                                         context_->device->ext->GetNCCLParam().nccl_comm, *stream);
  if (ncclError != ncclSuccess) {
    KLLM_LOG_ERROR << fmt::format("RCCL error: {}\n", ncclGetErrorString(ncclError));
    return Status(RetCode::RET_INFER_FAILED, "RCCL error");
  }

  if (gather_along_dim_0) {
    output_tensors[0].shape = {tp_size * h, w_per};
  } else {
    InvokePermute102(input_tensors[1].GetPtr<void>(), output_tensors[0].GetPtr<void>(), static_cast<int>(tp_size),
                     static_cast<int>(h), static_cast<int>(w_per), inter_data_type_, *stream);
    output_tensors[0].shape = {h, tp_size * w_per};
  }
  output_tensors[0].dtype = input_tensors[0].dtype;
  return Status();
}

}  // namespace ksana_llm
