/* Copyright 2026 Tencent Inc.  All rights reserved. */

#include "layers/gather_first_dim_layer.h"

#include "fmt/format.h"
#include "kernels/hygon/gather_first_dim.h"
#include "utils/logger.h"

namespace ksana_llm {

template <typename T>
Status GatherFirstDimLayer::ForwardT(const Tensor& data, const Tensor& indices, Tensor& output) {
  if (data.shape.size() != 2 || data.dtype != inter_data_type_ || indices.shape.size() != 1 ||
      indices.dtype != TYPE_INT32) {
    return Status(RET_INVALID_ARGUMENT, "DCU GatherFirstDim expects matrix data and one-dimensional int32 indices.");
  }
  const size_t source_rows = data.shape[0];
  const size_t gathered_rows = indices.shape[0];
  if (source_rows == 0 && gathered_rows != 0) {
    return Status(RET_INVALID_ARGUMENT, "Cannot gather from an empty input tensor.");
  }
  output.shape = {gathered_rows, data.shape[1]};
  output.dtype = data.dtype;
  if (gathered_rows == 0 || data.shape[1] == 0) return Status();
  const size_t row_bytes = source_rows == 0 ? 0 : data.GetTotalBytes() / source_rows;
  const hipError_t error =
      InvokeHygonGatherFirstDim(data.GetPtr<void>(), indices.GetPtr<int32_t>(), gathered_rows, row_bytes,
                                output.GetPtr<void>(), context_->device->GetPrimaryComputeStream().Get());
  if (error != hipSuccess) {
    return Status(RET_INFER_FAILED, fmt::format("Hygon GatherFirstDim launch failed: {}", hipGetErrorString(error)));
  }
  output.shape = {gathered_rows, data.shape[1]};
  output.dtype = data.dtype;
  return Status();
}

Status GatherFirstDimLayer::Forward(const Tensor* data, const Tensor* indices, Tensor* output,
                                    const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *data, *indices, *output);
}

}  // namespace ksana_llm
