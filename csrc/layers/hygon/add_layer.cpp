/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/add_layer.h"

#include <limits>

#include "kernels/hygon/kernel_wrapper.h"

namespace ksana_llm {

Status AddLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  return Status();
}

template <typename T>
Status AddLayer::ForwardT(const Tensor* a, const Tensor* b, Tensor* output) {
  if (a->shape.size() != 2 || b->shape.empty() || b->shape.size() > 2 || a->dtype != inter_data_type_ ||
      b->dtype != a->dtype || a->shape[0] > std::numeric_limits<int>::max() ||
      a->shape[1] > std::numeric_limits<int>::max()) {
    return Status(RET_INVALID_ARGUMENT, "DCU Add expects matching dtypes and a two-dimensional input.");
  }
  const bool residual = a->shape == b->shape;
  const bool bias = (b->shape.size() == 1 && b->shape[0] == a->shape[1]) ||
                    (b->shape.size() == 2 && b->shape[0] == 1 && b->shape[1] == a->shape[1]);
  if (!residual && !bias) {
    return Status(RET_INVALID_ARGUMENT, "DCU Add supports equal shapes or a single-row bias only.");
  }
  if (a->GetElementNumber() == 0) {
    output->shape = a->shape;
    output->dtype = a->dtype;
    return Status();
  }
  if (!residual && a->shape[0] > 1 && output->GetPtr<void>() == b->GetPtr<void>()) {
    return Status(RET_INVALID_ARGUMENT, "DCU Add cannot overwrite a broadcast bias.");
  }
  const void* a_ptr = a->GetPtr<void>();
  const void* b_ptr = b->GetPtr<void>();
  if (residual) {
    InvokeAddBiasResidual<T>(a_ptr, b_ptr, nullptr, static_cast<int>(a->shape[0]), static_cast<int>(a->shape[1]),
                             output->GetPtr<void>(), context_->device->GetPrimaryComputeStream().Get());
  } else {
    InvokeAddBiasResidual<T>(a_ptr, nullptr, b_ptr, static_cast<int>(a->shape[0]), static_cast<int>(a->shape[1]),
                             output->GetPtr<void>(), context_->device->GetPrimaryComputeStream().Get());
  }
  output->shape = a->shape;
  output->dtype = a->dtype;
  return Status();
}

Status AddLayer::Forward(const Tensor* a, const Tensor* b, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, a, b, output);
}

}  // namespace ksana_llm
