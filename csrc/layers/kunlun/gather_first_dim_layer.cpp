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

  // XpuIndexSelect silently corrupts the result when output overlaps data (measured: 8.8k-50.8k wrong elements
  // of 921.6k at the V4.1 tail shape, varying run to run). Callers must gather into a distinct buffer, so reject
  // an overlap here instead of returning plausible-looking rows.
  const uintptr_t data_start = reinterpret_cast<uintptr_t>(data.GetPtr<void>());
  const uintptr_t data_end = data_start + static_cast<size_t>(token_num * hidden_size) * sizeof(T);
  const uintptr_t out_start = reinterpret_cast<uintptr_t>(output.GetPtr<void>());
  const uintptr_t out_end = out_start + static_cast<size_t>(gathered_token_num * hidden_size) * sizeof(T);
  KLLM_CHECK_WITH_INFO(out_start >= data_end || data_start >= out_end,
                       "GatherFirstDimLayer on Kunlun requires non-overlapping data and output buffers.");

  auto& compute_stream = context_->device->GetPrimaryComputeStream();
  auto* xpuctx = static_cast<xpukernel::Context*>(
      context_->device->ext->GetXpuKernelContext(compute_stream.Get()));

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
  KLLM_CHECK_WITH_INFO(data->shape.size() == 2 && indices->shape.size() == 1,
                       "GatherFirstDimLayer expects 2-D data and 1-D indices.");
  KLLM_CHECK_WITH_INFO(data->shape[0] > 0 || indices->shape[0] == 0,
                       "GatherFirstDimLayer cannot gather from empty data.");
  // Dispatch on the *data* dtype instead of inter_data_type_: besides BatchShared's BF16 hidden states this layer
  // is used as a pure row-memory operator by the V4.1 replay tail, which gathers INT32 top-k indices and FP32 h_pre
  // coefficients. The tensor dtype is authoritative there, so the INT32 branch is required.
  switch (data->dtype) {
    case DataType::TYPE_FP16:
      return ForwardT<float16>(*data, *indices, *output);
    case DataType::TYPE_BF16:
      return ForwardT<bfloat16>(*data, *indices, *output);
    case DataType::TYPE_FP32:
      return ForwardT<float>(*data, *indices, *output);
    case DataType::TYPE_INT32:
      return ForwardT<int32_t>(*data, *indices, *output);
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, data->dtype));
  }
}

}  // namespace ksana_llm
