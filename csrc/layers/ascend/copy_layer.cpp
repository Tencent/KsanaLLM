/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/copy_layer.h"

#include "device/device_utils.h"
#include "utils/logger.h"

namespace ksana_llm {

template <typename T>
Status CopyLayer::ForwardT(const Tensor& src, Tensor& dst) {
  MemcpyAsync(dst.GetPtr<void>(), src.GetPtr<void>(), src.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              context_->device->GetPrimaryComputeStream());
  dst.shape = src.shape;
  dst.dtype = src.dtype;
  return Status();
}

template <typename T>
Status CopyLayer::Forward2DT(const Tensor& src, Tensor& dst, size_t dst_col_offset, size_t dst_row_width) {
  const size_t rows = src.shape[0];
  const size_t row_bytes = src.shape[1] * sizeof(T);
  const size_t dst_row_bytes = dst_row_width * sizeof(T);
  KLLM_CHECK_WITH_INFO(dst_col_offset * sizeof(T) + row_bytes <= dst_row_bytes,
                       "CopyLayer 2-D copy overflows its destination row.");
  Memcpy2DAsync(static_cast<char*>(dst.GetPtr<void>()) + dst_col_offset * sizeof(T), dst_row_bytes,
                src.GetPtr<void>(), row_bytes, row_bytes, rows, MEMCPY_DEVICE_TO_DEVICE,
                context_->device->GetPrimaryComputeStream());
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
    if (src->dtype == DataType::TYPE_INT32) return Forward2DT<int32_t>(*src, *dst, dst_col_offset, dst_row_width);
    DISPATCH_BY_3_DTYPE(src->dtype, Forward2DT, *src, *dst, dst_col_offset, dst_row_width);
  } else {
    if (src->dtype == DataType::TYPE_INT32) return ForwardT<int32_t>(*src, *dst);
    DISPATCH_BY_3_DTYPE(src->dtype, ForwardT, *src, *dst);
  }
}

}  // namespace ksana_llm
