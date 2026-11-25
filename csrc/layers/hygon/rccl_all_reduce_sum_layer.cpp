/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU port of csrc/layers/nvidia/nccl_all_reduce_sum_layer.cpp. RCCL is NCCL
API-compatible (same symbol names). This implementation chooses the compute or
communication stream from the runtime mode; it does not use the NVIDIA-specific
need_sync_ workaround.
==============================================================================*/

#include "layers/rccl_all_reduce_sum_layer.h"

#include "device/hygon/hip_utils.h"
#include "device/hygon/rccl_utils.h"
#include "kernels/hygon/kernel_wrapper.h"
#include "layers/hygon/custom_collectives.h"

namespace ksana_llm {

Status RcclAllReduceSumLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                   std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  if (!parameters.empty()) {
    custom_collectives_ = std::make_shared<DcuCustomCollectives>(std::any_cast<size_t>(parameters.at(0)),
                                                                 std::any_cast<size_t>(parameters.at(1)),
                                                                 runtime_config, context_, rank_);
  }
  return Status();
}

bool RcclAllReduceSumLayer::PrepareDecodeGraphCollective() {
  return tp_size_ <= 1 || (custom_collectives_ && custom_collectives_->PrepareGraph());
}

Status RcclAllReduceSumLayer::Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                                      bool is_multi_token_forward, bool use_custom) {
  if (custom_collectives_ && custom_collectives_->CanReduce(input_tensors[0], is_multi_token_forward, use_custom) &&
      custom_collectives_->EnsureReady()) {
    return custom_collectives_->Reduce(input_tensors[0], output_tensors[0]);
  }
  hipStream_t* stream;
  if (context_->global->IsRunContextDecodeAndDecodeSerially()) {
    stream = &(context_->device->GetPrimaryComputeStream().Get());
  } else {
    stream = &(context_->device->GetCommStream().Get());
  }

  if (context_->global->GetTensorParallelSize() > 1) {
    ncclResult_t ncclError =
        ncclAllReduce(reinterpret_cast<const void*>(input_tensors[0].GetPtr<void>()), output_tensors[0].GetPtr<void>(),
                      input_tensors[0].GetElementNumber(), GetNcclDataType(inter_data_type_), ncclSum,
                      context_->device->ext->GetNCCLParam().nccl_comm, *stream);
    if (ncclError != ncclSuccess) {
      KLLM_LOG_ERROR << fmt::format("RCCL error: {}\n", ncclGetErrorString(ncclError));
      return Status(RetCode::RET_INFER_FAILED, "RCCL error");
    }
  } else {
    void* src = input_tensors[0].GetPtr<void>();
    void* dst = output_tensors[0].GetPtr<void>();
    HIP_CHECK(hipMemcpyAsync(dst, src, input_tensors[0].GetTotalBytes(), hipMemcpyDeviceToDevice, *stream));
  }
  output_tensors[0].shape = input_tensors[0].shape;
  output_tensors[0].dtype = input_tensors[0].dtype;
  return Status();
}

}  // namespace ksana_llm
