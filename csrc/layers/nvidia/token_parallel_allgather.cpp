/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <nccl.h>

#include "layers/base_moe_layer.h"

#include "device/device_utils.h"
#include "device/nvidia/nccl_utils.h"
#include "utils/logger.h"

namespace ksana_llm {

Status TokenParallelAllGather(Tensor* inout, Tensor* workspace, size_t original_num_tokens,
                              const std::shared_ptr<Context>& context, int rank) {
  const size_t chunk_size = inout->shape[0];
  const size_t hidden_size = inout->shape[1];
  const size_t effective_tp = context->global->GetTensorParallelSize();
  const size_t padded_tokens = chunk_size * effective_tp;
  const size_t chunk_elems = chunk_size * hidden_size;
  // Copy back only the real tokens; the padded tail rows are discarded by the truncation below.
  const size_t useful_elems = original_num_tokens * hidden_size;

  // Workspace receives all padded elements; its capacity is guaranteed by the caller contract.
  workspace->dtype = inout->dtype;
  workspace->shape = {padded_tokens, hidden_size};

  auto& nccl_param = context->device->ext->GetNCCLParam();
  Stream& stream = context->device->GetPrimaryComputeStream();

  KLLM_LOG_DEBUG << fmt::format(
      "TokenParallelAllGather BEGIN rank={} chunk={} hidden={} tp={} padded_tokens={} orig_tokens={} "
      "inout_ptr={} ws_ptr={} chunk_elems={}",
      rank, chunk_size, hidden_size, effective_tp, padded_tokens, original_num_tokens, inout->GetPtr<void>(),
      workspace->GetPtr<void>(), chunk_elems);

  ncclResult_t nccl_err = ncclAllGather(inout->GetPtr<void>(), workspace->GetPtr<void>(), chunk_elems,
                                        GetNcclDataType(inout->dtype), nccl_param.nccl_comm, stream.Get());
  if (nccl_err != ncclSuccess) {
    KLLM_LOG_ERROR << fmt::format("ncclAllGather failed: {}", ncclGetErrorString(nccl_err));
    return Status(RetCode::RET_INFER_FAILED, "ncclAllGather failed in TokenParallelAllGather");
  }

  MemcpyAsync(inout->GetPtr<void>(), workspace->GetPtr<void>(), useful_elems * inout->GetDTypeSize(),
              MEMCPY_DEVICE_TO_DEVICE, stream);

  // Truncate back to the original token count.
  inout->shape = {original_num_tokens, hidden_size};
  return Status();
}

}  // namespace ksana_llm
