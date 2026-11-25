/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/mul_layer.h"

#include <ATen/ATen.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#include <torch/torch.h>

namespace ksana_llm {

Status MulLayer::Forward(const Tensor* a, const Tensor* b, Tensor* output, const LayerExecContext& exec_ctx) {
  if (a == nullptr || b == nullptr || output == nullptr || a->dtype != b->dtype || a->shape.size() != 2 ||
      b->shape.size() != 2) {
    return Status(RET_INVALID_ARGUMENT, "DCU MulLayer requires rank-2 tensors with the same dtype.");
  }
  const size_t rows = std::max(a->shape[0], b->shape[0]);
  const size_t cols = std::max(a->shape[1], b->shape[1]);
  if ((a->shape[0] != rows && a->shape[0] != 1) || (b->shape[0] != rows && b->shape[0] != 1) ||
      (a->shape[1] != cols && a->shape[1] != 1) || (b->shape[1] != cols && b->shape[1] != 1)) {
    return Status(RET_INVALID_ARGUMENT, "DCU MulLayer tensors are not broadcast-compatible.");
  }
  output->shape = {rows, cols};
  output->dtype = a->dtype;
  auto stream = GetComputeStream(exec_ctx);
  at::ScalarType dtype;
  if (a->dtype == TYPE_BF16) {
    dtype = at::kBFloat16;
  } else if (a->dtype == TYPE_FP16) {
    dtype = at::kHalf;
  } else if (a->dtype == TYPE_FP32) {
    dtype = at::kFloat;
  } else {
    return Status(RET_INVALID_ARGUMENT, "DCU MulLayer supports fp16/bf16/fp32 only.");
  }
  auto torch_stream = c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(rank_));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
  const auto opts = at::TensorOptions().dtype(dtype).device(torch::kCUDA, rank_);
  at::Tensor at_a =
      torch::from_blob(a->GetPtr<void>(), {static_cast<int64_t>(a->shape[0]), static_cast<int64_t>(a->shape[1])}, opts);
  at::Tensor at_b =
      torch::from_blob(b->GetPtr<void>(), {static_cast<int64_t>(b->shape[0]), static_cast<int64_t>(b->shape[1])}, opts);
  at::Tensor at_out =
      torch::from_blob(output->GetPtr<void>(), {static_cast<int64_t>(rows), static_cast<int64_t>(cols)}, opts);
  // Write the elementwise result directly into Ksana's output buffer.  The
  // expression form creates a temporary tensor and copy_ adds one 4 KiB D2D
  // graph node per decoder layer for the single-token shared-expert gate.
  at::mul_out(at_out, at_a, at_b);
  return Status();
}

}  // namespace ksana_llm
