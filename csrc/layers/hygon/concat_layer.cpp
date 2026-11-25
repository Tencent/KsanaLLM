/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/concat_layer.h"

#include <hip/hip_runtime.h>

#include <functional>
#include <numeric>

namespace ksana_llm {

Status ConcatLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                         std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(BaseLayer::Init(parameters, runtime_config, context, rank));
  if (parameters.empty()) {
    return Status(RET_INVALID_ARGUMENT, "ConcatLayer requires a concat dimension");
  }
  concat_dim = std::any_cast<size_t>(parameters[0]);
  return Status();
}

Status ConcatLayer::Forward(const Tensor* a, const Tensor* b, Tensor* output, const LayerExecContext& exec_ctx) {
  if (!a || !b || !output || a->dtype != b->dtype || a->shape.size() != b->shape.size() ||
      concat_dim >= a->shape.size()) {
    return Status(RET_INVALID_ARGUMENT, "ConcatLayer input type or rank mismatch");
  }
  for (size_t i = 0; i < a->shape.size(); ++i) {
    if (i != concat_dim && a->shape[i] != b->shape[i]) {
      return Status(RET_INVALID_ARGUMENT, "ConcatLayer non-concat dimensions differ");
    }
  }

  const size_t inner =
      std::accumulate(a->shape.begin() + concat_dim + 1, a->shape.end(), size_t{1}, std::multiplies<size_t>());
  const size_t outer =
      std::accumulate(a->shape.begin(), a->shape.begin() + concat_dim, size_t{1}, std::multiplies<size_t>());
  const size_t element_bytes = a->GetDTypeSize();
  const size_t a_row_bytes = a->shape[concat_dim] * inner * element_bytes;
  const size_t b_row_bytes = b->shape[concat_dim] * inner * element_bytes;
  const size_t output_row_bytes = a_row_bytes + b_row_bytes;
  auto* output_ptr = static_cast<char*>(output->GetPtr<void>());
  auto stream = GetComputeStream(exec_ctx);
  hipError_t error = hipMemcpy2DAsync(output_ptr, output_row_bytes, a->GetPtr<void>(), a_row_bytes, a_row_bytes, outer,
                                      hipMemcpyDeviceToDevice, stream);
  if (error == hipSuccess) {
    error = hipMemcpy2DAsync(output_ptr + a_row_bytes, output_row_bytes, b->GetPtr<void>(), b_row_bytes, b_row_bytes,
                             outer, hipMemcpyDeviceToDevice, stream);
  }
  if (error != hipSuccess) {
    return Status(RET_INFER_FAILED, fmt::format("ConcatLayer copy failed: {}", hipGetErrorString(error)));
  }
  output->dtype = a->dtype;
  output->shape = a->shape;
  output->shape[concat_dim] += b->shape[concat_dim];
  return Status();
}

}  // namespace ksana_llm
