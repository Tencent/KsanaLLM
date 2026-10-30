/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/copy_layer.h"

#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "utils/logger.h"

namespace xpukernel = xpytorch::xpu::api;

namespace ksana_llm {

template <typename T>
Status CopyLayer::ForwardT(const Tensor& src, Tensor& dst) {
  const int64_t len = static_cast<int64_t>(src.GetTotalBytes() / sizeof(T));
  // Copying through a launched kernel rather than xpu_memcpy_async DMA: kernel launches
  // share one in-stream FIFO with the surrounding kernels, DMA does not.
  auto* xpuctx = static_cast<xpukernel::Context*>(
      context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));
  const int ret = XpuCopy<T>(xpuctx, src.GetPtr<T>(), dst.GetPtr<T>(), len);
  if (ret != 0) {
    KLLM_LOG_ERROR << "CopyLayer: XpuCopy failed, ret=" << ret;
    return Status(RET_RUNTIME_FAILED, "XpuCopy failed in CopyLayer.");
  }
  dst.shape = src.shape;
  dst.dtype = src.dtype;
  return Status();
}

template <typename T>
Status CopyLayer::Forward2DT(const Tensor& src, Tensor& dst, size_t dst_col_offset, size_t dst_row_width) {
  const int64_t rows = static_cast<int64_t>(src.shape[0]);
  const int64_t cols = static_cast<int64_t>(src.shape[1]);
  KLLM_CHECK_WITH_INFO(dst_col_offset + static_cast<size_t>(cols) <= dst_row_width,
                       "CopyLayer 2-D copy overflows its destination row.");
  // src rows are contiguous (ldx = cols); dst rows are dst_row_width wide and the copy
  // starts dst_col_offset elements into each row.
  auto* xpuctx = static_cast<xpukernel::Context*>(
      context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));
  const int ret = XpuCopy2d<T>(xpuctx, src.GetPtr<T>(), dst.GetPtr<T>() + dst_col_offset, rows, cols,
                               static_cast<int64_t>(dst_row_width), cols);
  if (ret != 0) {
    KLLM_LOG_ERROR << "CopyLayer: XpuCopy2d failed, ret=" << ret;
    return Status(RET_RUNTIME_FAILED, "XpuCopy2d failed in CopyLayer.");
  }
  return Status();
}

Status CopyLayer::Forward(const Tensor* src, Tensor* dst, size_t dst_col_offset, size_t dst_row_width,
                          const LayerExecContext& exec_ctx) {
  if (dst_row_width > 0) {
    KLLM_CHECK_WITH_INFO(src->shape.size() == 2,
                         fmt::format("CopyLayer 2-D copy requires a 2-D src, got {}-D.", src->shape.size()));
    KLLM_CHECK_WITH_INFO(
        dst->shape.size() == 2 && dst->shape[1] == dst_row_width,
        fmt::format("CopyLayer 2-D copy: dst_row_width ({}) must equal dst.shape[1]; dst has {} dims, last dim {}.",
                    dst_row_width, dst->shape.size(), dst->shape.empty() ? 0 : dst->shape.back()));
    DISPATCH_BY_3_DTYPE(src->dtype, Forward2DT, *src, *dst, dst_col_offset, dst_row_width);
  } else {
    DISPATCH_BY_3_DTYPE(src->dtype, ForwardT, *src, *dst);
  }
}

}  // namespace ksana_llm
