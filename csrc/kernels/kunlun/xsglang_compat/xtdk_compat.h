/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once
#include <xpu/kernel/cluster.h>
#include <xpu/kernel/xtdk_sdnn_p800.h>

// Older XTDK headers lack the names used by XHPC 706. Keep these fallbacks as
// templates so overload resolution prefers the SDK's non-template definitions.
template <typename = void>
static inline __device__ void sdnn_rs_col_fp32_mode0(void* dst, const void* src, int len) {
  __builtin_xpu2_rs_col(dst, src, len, 0);
}
template <typename = void>
static inline __device__ void sdnn_rs_col_fp16_mode0(void* dst, const void* src, int len) {
  __builtin_xpu2_rs_col(dst, src, len, 1);
}
