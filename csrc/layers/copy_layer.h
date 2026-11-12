/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/base_layer.h"

namespace ksana_llm {

// Device-to-device buffer copy for fp32/fp16/bf16/int32 tensors.
//
// This exists because KUNLUN's xpu_memcpy_async is a DMA-engine submission that is not
// ordered against the kernel-launch queue even on the same stream: a copy sandwiched
// between two kernels can read data the producer kernel has not written yet, or land
// after the consumer kernel already ran (the EAGLE3 aux/chain hidden races, and the PCP
// gather/scatter copies). The KUNLUN backend therefore copies by launching a copy KERNEL
// (XpuCopy/XpuCopy2d); every other backend keeps MemcpyAsync/Memcpy2DAsync, whose stream
// ordering is already correct there.
//
// Forward picks between two copy shapes at runtime:
//  - Flat 1-D copy (dst_row_width == 0): copies src's bytes into dst and updates
//    dst's shape and dtype to match src after the copy is successfully submitted.
//  - 2-D strided copy (dst_row_width > 0): src must be a contiguous [rows, cols]
//    tensor; each row's `cols` elements are written dst_col_offset elements into rows
//    of `dst_row_width` elements of dst. dst's shape and dtype are preserved.
//
// Offsets and widths are counted in elements of src.dtype, and the dispatch dtype is
// taken from src (not inter_data_type_): the hidden buffers this layer copies are
// allocated with weight_data_type, which must not silently disagree with the template.
class CopyLayer : public BaseLayer {
 public:
  // dst_row_width == 0 selects the flat 1-D copy; otherwise the 2-D strided copy runs.
  Status Forward(const Tensor* src, Tensor* dst, size_t dst_col_offset = 0, size_t dst_row_width = 0,
                 const LayerExecContext& exec_ctx = {});

 private:
  template <typename T>
  Status ForwardT(const Tensor& src, Tensor& dst);

  template <typename T>
  Status Forward2DT(const Tensor& src, Tensor& dst, size_t dst_col_offset, size_t dst_row_width);
};

}  // namespace ksana_llm
