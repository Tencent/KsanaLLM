/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// XHPC 706 calls these helpers sdnn_rs_col_*_mode0; the installed XTDK 15
// exposes the identical mode-0 intrinsics without the sdnn_ prefix.
#pragma once
#include <xpu/kernel/cluster.h>

static inline __device__ void sdnn_rs_col_fp32_mode0(void* dst, const void* src, int len) {
  __builtin_xpu2_rs_col(dst, src, len, 0);
}
static inline __device__ void sdnn_rs_col_fp16_mode0(void* dst, const void* src, int len) {
  __builtin_xpu2_rs_col(dst, src, len, 1);
}
