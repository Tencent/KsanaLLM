/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <xpu/runtime.h>

#include "kernels/kunlun/dspark_kernels_launcher.h"

__attribute__((global)) void dspark_capture_mean_reduce_kernel(void*, const uint16_t*, int, int, int64_t, int);
__attribute__((global)) void dspark_logits_add_kernel(const uint16_t*, const uint16_t*, float*, int64_t);

extern "C" int launch_dspark_capture_mean_reduce(void* dst, const void* src, int num_tokens, int hc_mult,
                                                 int hidden_dim, int64_t dst_pitch_bytes, void* stream) {
  if (num_tokens == 0) return 0;
  if (hc_mult != 4) {
    return -1;
  }
  constexpr int kCores = 12 * 64;
  const auto tasks = [=](int tile) {
    return static_cast<int64_t>(num_tokens) * ((static_cast<int64_t>(hidden_dim) + tile - 1) / tile);
  };
  // Small batches use finer hidden tiles; keep 512-element DMAs once cores need multiple tasks.
  const int tile_size = tasks(128) <= kCores ? 128 : (tasks(256) <= kCores ? 256 : 512);
  return dspark_capture_mean_reduce_kernel<<<12, 64, static_cast<XPUStream>(stream)>>>(
      dst, static_cast<const uint16_t*>(src), num_tokens, hidden_dim, dst_pitch_bytes, tile_size);
}

extern "C" int launch_dspark_logits_add(const void* logits, const void* bias, float* out, int batch_size,
                                        int vocab_size, void* stream) {
  if (batch_size == 0) return 0;
  return dspark_logits_add_kernel<<<12, 64, static_cast<XPUStream>(stream)>>>(
      static_cast<const uint16_t*>(logits), static_cast<const uint16_t*>(bias), out,
      static_cast<int64_t>(batch_size) * vocab_size);
}
