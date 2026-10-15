/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/concat_layer.h"
#include "device/kunlun/kunlun_device_context_impl.h"

#include "kernels/kunlun/basic_kernel_wrapper.h"

namespace ksana_llm {

namespace xpukernel = xpytorch::xpu::api;

Status ConcatLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                         std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  concat_dim = std::any_cast<const size_t>(parameters[0]);
  return Status();
}

Status ConcatLayer::Forward(const Tensor* a, const Tensor* b, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, a, b, output);
}

template <typename T>
Status ConcatLayer::ForwardT(const Tensor* a, const Tensor* b, Tensor* output) {
  auto* xpuctx = static_cast<xpukernel::Context*>(
      context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));

  // Input consistency checks, aligned with nvidia/concat_layer.cpp. concat_dim is validated here
  // (not in Init) because the input rank is only known at Forward time.
  KLLM_CHECK_WITH_INFO(concat_dim < a->shape.size() && concat_dim < b->shape.size(),
                       fmt::format("ConcatLayer: concat_dim {} out of range. a={}, b={}", concat_dim, a->ToString(),
                                   b->ToString()));
  KLLM_CHECK_WITH_INFO(a->dtype == b->dtype,
                       fmt::format("ConcatLayer: inputs must share a dtype. {} vs {}", a->ToString(), b->ToString()));
  KLLM_CHECK_WITH_INFO(a->shape.size() == b->shape.size(),
                       fmt::format("ConcatLayer: inputs must share a rank. {} vs {}", a->ToString(), b->ToString()));
  for (size_t d = 0; d < a->shape.size(); ++d) {
    if (d == concat_dim) continue;
    KLLM_CHECK_WITH_INFO(a->shape[d] == b->shape[d],
                         fmt::format("ConcatLayer: non-concat dim {} mismatch. {} vs {}", d, a->ToString(),
                                     b->ToString()));
  }

  output->dtype = a->dtype;
  output->shape = a->shape;
  output->shape[concat_dim] = a->shape[concat_dim] + b->shape[concat_dim];

  std::vector<int64_t> shape_a(a->shape.begin(), a->shape.end());
  std::vector<int64_t> shape_b(b->shape.begin(), b->shape.end());

  std::vector<const T*> x_list = {a->GetPtr<T>(), b->GetPtr<T>()};
  int ret =
      XpuConcat<T>(xpuctx, x_list, output->GetPtr<T>(), {shape_a, shape_b}, static_cast<int64_t>(concat_dim));
  if (ret != 0) {
    KLLM_LOG_ERROR << "ConcatLayer: XpuConcat failed, ret=" << ret;
    return Status(RET_RUNTIME_FAILED, "ConcatLayer: XpuConcat failed");
  }
  return Status();
}

}  // namespace ksana_llm
