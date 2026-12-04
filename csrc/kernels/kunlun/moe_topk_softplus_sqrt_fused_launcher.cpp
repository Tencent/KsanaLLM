/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "kernels/kunlun/moe_topk_softplus_sqrt_fused_launcher.h"

#include <xpu/runtime.h>

__attribute__((global)) void moe_topk_softplus_sqrt_fused(const void*, int, const float*, const float*, const int32_t*,
                                                          float*, int32_t*, int32_t*, int64_t, int, int, bool, float,
                                                          int);

extern "C" int launch_moe_topk_softplus_sqrt_fused(const void* logits, int input_dtype, const float* bias,
                                                   const float* vl_bias, const int32_t* image_mask, float* weights,
                                                   int32_t* indices, int32_t* block_statistic, int64_t rows,
                                                   int64_t experts, int64_t topk, bool renormalize, float routed_scale,
                                                   int clusters, int64_t block_num, void* stream) {
  if (rows < 0 || experts <= 0 || experts > 384 || experts % 16 || topk <= 0 || topk > 8 || topk > experts ||
      input_dtype < 0 || input_dtype > 2 || clusters <= 0 || (block_num != 0 && block_num != clusters) ||
      (block_num && !block_statistic)) {
    return 1;
  }
  // A zero-row batch still launches when statistics are requested, so stale
  // workspace histograms cannot survive a graph replay.
  if (rows == 0 && block_num == 0) return 0;
  if (rows && (!logits || !weights || !indices)) return 1;
  return moe_topk_softplus_sqrt_fused<<<clusters, 64, static_cast<XPUStream>(stream)>>>(
      logits, input_dtype, bias, vl_bias, image_mask, weights, indices, block_statistic, rows,
      static_cast<int>(experts), static_cast<int>(topk), renormalize, routed_scale, static_cast<int>(block_num));
}
