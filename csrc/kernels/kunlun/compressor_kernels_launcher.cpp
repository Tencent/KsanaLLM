/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <xpu/runtime.h>

#include "kernels/kunlun/compressor_kernels_launcher.h"

__attribute__((global)) void pcp_c2_restore_state_kernel(const uint16_t*, const int64_t*, float*, int64_t);

extern "C" int launch_pcp_c2_restore_state(const uint16_t* projected, const int64_t* copies, float* state,
                                           int64_t count, int num_clusters, void* stream) {
  if (count == 0) return 0;
  const int64_t active_clusters = (count - 1) / 64 + 1;
  if (active_clusters < num_clusters) num_clusters = static_cast<int>(active_clusters);
  return pcp_c2_restore_state_kernel<<<num_clusters, 64, static_cast<XPUStream>(stream)>>>(projected, copies, state,
                                                                                           count);
}

__attribute__((global)) void compressor_rope_kv_insert_small_kernel(const uint16_t*, const float*, const int64_t*,
                                                                    const int64_t*, uint16_t*, int64_t, uint32_t,
                                                                    int64_t, int64_t);
__attribute__((global)) void compressor_rope_kv_insert_prefill_kernel(const uint16_t*, const float*, const int64_t*,
                                                                      const int64_t*, uint16_t*, int64_t, uint32_t,
                                                                      int64_t, int64_t);

extern "C" int launch_compressor_rope_kv_insert(const void* latent, const float* cos_sin, const int64_t* positions,
                                                const int64_t* slots, void* cache, int64_t num_tokens,
                                                int64_t page_size, int64_t page_stride, int compress_ratio,
                                                int num_clusters, void* stream) {
  if (num_tokens == 0) return 0;
  if (num_tokens < 0 || latent == nullptr || cos_sin == nullptr || positions == nullptr || slots == nullptr ||
      cache == nullptr || page_size <= 0 || (page_size & (page_size - 1)) != 0 || page_stride <= 0 ||
      num_clusters <= 0 || (compress_ratio != 1 && compress_ratio != 2)) {
    return -1;
  }
  const uint32_t page_bits = __builtin_ctzll(static_cast<uint64_t>(page_size));
  const int64_t position_mask = ~static_cast<int64_t>(compress_ratio - 1);
  const int64_t active_clusters = (num_tokens - 1) / 64 + 1;
  if (active_clusters < num_clusters) num_clusters = static_cast<int>(active_clusters);
  // Use the row pipeline once any core needs more than one token.
  if (num_tokens <= static_cast<int64_t>(num_clusters) * 64) {
    return compressor_rope_kv_insert_small_kernel<<<num_clusters, 64, static_cast<XPUStream>(stream)>>>(
        static_cast<const uint16_t*>(latent), cos_sin, positions, slots, static_cast<uint16_t*>(cache), num_tokens,
        page_bits, page_stride, position_mask);
  }
  return compressor_rope_kv_insert_prefill_kernel<<<num_clusters, 64, static_cast<XPUStream>(stream)>>>(
      static_cast<const uint16_t*>(latent), cos_sin, positions, slots, static_cast<uint16_t*>(cache), num_tokens,
      page_bits, page_stride, position_mask);
}
