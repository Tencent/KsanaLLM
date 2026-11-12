/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/bkcl_reduce_scatter_layer.h"

#include "device/kunlun/bkcl_utils.h"

namespace ksana_llm {

Status BkclReduceScatterLayer::Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx,
                                       const BKCLSubComm* sub_comm) {
  BKCLContext_t comm = context_->device->ext->GetBKCLParam().bkcl_comm;
  size_t group_size = context_->global->GetTensorParallelSize();
  if (sub_comm != nullptr) {
    comm = sub_comm->comm;
    group_size = static_cast<size_t>(sub_comm->world_size);
  }
  if (group_size <= 1 || comm == nullptr) {
    return Status();
  }

  const size_t chunk_rows = input->shape[0] / group_size;
  const size_t w = input->shape[1];

  XPUStream stream;
  if (context_->global->IsRunContextDecodeAndDecodeSerially()) {
    stream = context_->device->GetPrimaryComputeStream().Get();
  } else {
    stream = context_->device->GetCommStream().Get();
  }

  BKCLDataType dtype = GetBkclDataType(inter_data_type_);
  // bkcl_reduce_scatter's recvcnt is the per-rank chunk size on the OUTPUT side, unlike
  // bkcl_all_gather's sendcnt which describes the caller's own (input) contribution -- same
  // sendbuf-is-the-whole-group / recvbuf-is-this-rank's-slice convention as ncclReduceScatter (see
  // nccl_reduce_scatter_layer.cpp).
  BKCLResult_t ret = bkcl_reduce_scatter(comm, input->GetPtr<void>(), output->GetPtr<void>(),
                                        output->GetElementNumber(), dtype, BKCL_ADD, stream);
  if (ret != BKCL_SUCCESS) {
    KLLM_LOG_ERROR << fmt::format("BKCL reduce_scatter error: {}", GetBKCLErrorString(ret));
    return Status(RetCode::RET_INFER_FAILED, "BKCL reduce_scatter error");
  }

  output->shape = {chunk_rows, w};
  return Status();
}

}  // namespace ksana_llm
