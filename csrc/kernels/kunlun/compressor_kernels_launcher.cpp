/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <xpu/runtime.h>

#include <climits>

#include "kernels/kunlun/compressor_kernels_launcher.h"

__attribute__((global)) void pcp_c2_restore_state_kernel(const uint16_t*, const int64_t*, void*, int64_t, bool);

extern "C" int launch_pcp_c2_restore_state(const uint16_t* projected, const int64_t* copies, void* state,
                                           int64_t count, bool use_fp32, int num_clusters, void* stream) {
  if (count == 0) return 0;
  const int64_t active_clusters = (count - 1) / 64 + 1;
  if (active_clusters < num_clusters) num_clusters = static_cast<int>(active_clusters);
  return pcp_c2_restore_state_kernel<<<num_clusters, 64, static_cast<XPUStream>(stream)>>>(projected, copies, state,
                                                                                           count, use_fp32);
}

template <typename TX>
__attribute__((global)) void compressor_c2_save_compress_norm_kernel(const TX*, const int64_t*, TX*, const int64_t*,
                                                                     const int32_t*, const int32_t*, const uint16_t*,
                                                                     uint16_t*, float, int32_t, int32_t, int32_t,
                                                                     int32_t, int32_t, int32_t);

extern "C" int launch_compressor_c2_save_compress_norm(const void* input, const int64_t* positions, void* state,
                                                       const int64_t* slot_mapping, const int32_t* query_start_loc,
                                                       const int32_t* token_to_req, const void* norm_weight,
                                                       void* latent, float eps, int64_t num_tokens, int64_t num_reqs,
                                                       int64_t state_blocks, int64_t state_stride0,
                                                       int64_t state_stride1, int64_t ring_size, bool use_fp32,
                                                       int num_clusters, void* stream) {
  if (num_tokens == 0) return 0;
  if (num_tokens < 0 || num_tokens > INT_MAX || num_reqs <= 0 || num_reqs >= 4096 || state_blocks <= 0 ||
      ring_size < 2 || ring_size > INT_MAX / 1024 || (ring_size & (ring_size - 1)) != 0 || state_stride1 != 1024 ||
      state_stride0 < ring_size * state_stride1 || state_stride0 > INT_MAX || input == nullptr ||
      positions == nullptr || state == nullptr || slot_mapping == nullptr || query_start_loc == nullptr ||
      token_to_req == nullptr || norm_weight == nullptr || latent == nullptr || !(eps > 0.f) || num_clusters <= 0) {
    return -1;
  }
  if (use_fp32) {
    return compressor_c2_save_compress_norm_kernel<float><<<num_clusters, 64, static_cast<XPUStream>(stream)>>>(
        static_cast<const float*>(input), positions, static_cast<float*>(state), slot_mapping, query_start_loc,
        token_to_req, static_cast<const uint16_t*>(norm_weight), static_cast<uint16_t*>(latent), eps,
        static_cast<int32_t>(num_tokens), static_cast<int32_t>(num_reqs), 1024, static_cast<int32_t>(state_stride0),
        static_cast<int32_t>(state_stride1), static_cast<int32_t>(ring_size));
  }
  return compressor_c2_save_compress_norm_kernel<uint16_t><<<num_clusters, 64, static_cast<XPUStream>(stream)>>>(
      static_cast<const uint16_t*>(input), positions, static_cast<uint16_t*>(state), slot_mapping, query_start_loc,
      token_to_req, static_cast<const uint16_t*>(norm_weight), static_cast<uint16_t*>(latent), eps,
      static_cast<int32_t>(num_tokens), static_cast<int32_t>(num_reqs), 1024, static_cast<int32_t>(state_stride0),
      static_cast<int32_t>(state_stride1), static_cast<int32_t>(ring_size));
}

__attribute__((global)) void compressor_rope_kv_insert_small_kernel(const uint16_t*, const float*, const int64_t*,
                                                                    const int64_t*, uint16_t*, int64_t, uint32_t,
                                                                    int64_t, int64_t);
__attribute__((global)) void compressor_rope_kv_insert_prefill_kernel(const uint16_t*, const float*, const int64_t*,
                                                                      const int64_t*, uint16_t*, int64_t, uint32_t,
                                                                      int64_t, int64_t);

__attribute__((global)) void indexer_norm_rope_kv_insert_kernel(uint16_t*, const uint16_t*, float, const float*,
                                                                const int64_t*, const int64_t*, uint16_t*, int64_t,
                                                                uint32_t, int64_t);

extern "C" int launch_indexer_norm_rope_kv_insert(void* key, const void* weight, float eps, const float* cos_sin,
                                                  const int64_t* positions, const int64_t* slots, void* cache,
                                                  int64_t num_tokens, int64_t page_size, int64_t page_stride,
                                                  int num_clusters, void* stream) {
  if (num_tokens == 0) return 0;
  if (num_tokens < 0 || key == nullptr || weight == nullptr || cos_sin == nullptr || positions == nullptr ||
      slots == nullptr || cache == nullptr || !(eps > 0.f) || page_size <= 0 || (page_size & (page_size - 1)) != 0 ||
      page_stride < page_size * 128 * int64_t{2} || num_clusters <= 0) {
    return -1;
  }
  const int64_t active_clusters = (num_tokens - 1) / 64 + 1;
  if (active_clusters < num_clusters) num_clusters = static_cast<int>(active_clusters);
  return indexer_norm_rope_kv_insert_kernel<<<num_clusters, 64, static_cast<XPUStream>(stream)>>>(
      static_cast<uint16_t*>(key), static_cast<const uint16_t*>(weight), eps, cos_sin, positions, slots,
      static_cast<uint16_t*>(cache), num_tokens, __builtin_ctzll(static_cast<uint64_t>(page_size)), page_stride);
}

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
