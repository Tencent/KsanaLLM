/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/gather_first_dim_layer.h"

#include "kernels/kunlun/basic_kernel_wrapper.h"

namespace xpukernel = xpytorch::xpu::api;

namespace ksana_llm {

template <typename T>
Status GatherFirstDimLayer::ForwardT(const Tensor& data, const Tensor& indices, Tensor& output) {
  // Gather rows along axis 0: output[i, :] = data[indices[i], :].
  //
  // Used by BatchShared (intra-batch prefix de-duplication): the same op both
  // shrinks (full -> shared, drop duplicate prefix) and expands (shared -> full,
  // restore) the token dimension depending on the index map. This mirrors the
  // NVIDIA GatherFirstDim / the Kunlun AssembleTokensHiddenLayer (both are an
  // axis-0 index_select) and reuses the already-instantiated XpuIndexSelect.
  const int64_t token_num = static_cast<int64_t>(data.shape[0]);
  const int64_t hidden_size = static_cast<int64_t>(data.shape[1]);
  const int64_t gathered_token_num = static_cast<int64_t>(indices.shape[0]);

  // Publish output metadata before launching the kernel so the error path never
  // leaves the caller inspecting the previous forward's stale shape.
  output.shape = {static_cast<size_t>(gathered_token_num), static_cast<size_t>(hidden_size)};
  output.dtype = data.dtype;

  if (gathered_token_num == 0) {
    return Status();
  }

  // Caller (BatchShared shared-prefix tree) must guarantee 0 <= idx < token_num.
  // Index tensor is TYPE_INT32 (see model_input.cpp shared_idx_from_full_tensor /
  // full_idx_from_shared_tensor). Assert to fail loudly if the upstream dtype changes.
  KLLM_CHECK_WITH_INFO(indices.dtype == TYPE_INT32, "GatherFirstDimLayer on Kunlun expects TYPE_INT32 indices.");

  auto* xpuctx = static_cast<xpukernel::Context*>(
      context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));

  int ret = XpuIndexSelect<T, int32_t>(xpuctx, data.GetPtr<T>(), indices.GetPtr<int32_t>(), output.GetPtr<T>(),
                                       {token_num, hidden_size}, gathered_token_num, /*axis=*/0);
  if (ret != 0) {
    KLLM_LOG_ERROR << "GatherFirstDimLayer: XpuIndexSelect failed, ret=" << ret;
    return Status(RET_RUNTIME_FAILED, "XpuIndexSelect failed in GatherFirstDimLayer.");
  }
  return Status();
}

Status GatherFirstDimLayer::Forward(const Tensor* data, const Tensor* indices, Tensor* output,
                                    const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *data, *indices, *output);
}

}  // namespace ksana_llm
