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

__attribute__((global)) void dspark_embed_confidence_kernel_32(uint16_t*, float*, const uint32_t*, const uint16_t*,
                                                               const uint16_t*, const uint16_t*, int, int, int, int);

__attribute__((global)) void dspark_embed_confidence_kernel_16(uint16_t*, float*, const uint32_t*, const uint16_t*,
                                                               const uint16_t*, const uint16_t*, int, int, int, int);

__attribute__((global)) void dspark_embed_confidence_kernel_8(uint16_t*, float*, const uint32_t*, const uint16_t*,
                                                              const uint16_t*, const uint16_t*, int, int, int, int);

__attribute__((global)) void dspark_embed_confidence_kernel_4(uint16_t*, float*, const uint32_t*, const uint16_t*,
                                                              const uint16_t*, const uint16_t*, int, int, int, int);

extern "C" int launch_dspark_embed_confidence(void* embed_out, float* out, const uint32_t* token_ids,
                                              const void* hidden, const void* emb_table, const void* weight,
                                              int batch_size, int hidden_dim, int markov_rank, int vocab_size,
                                              int out_stride, void* stream) {
  if (batch_size == 0) return 0;
  if (batch_size < 0 || hidden_dim <= 0 || markov_rank <= 0 || vocab_size <= 0 || out_stride <= 0 || !embed_out ||
      !out || !token_ids || !hidden || !emb_table || !weight)
    return -1;
  constexpr int kClusters = 12, kCoresPerCluster = 64;
  const int cores_per_row = batch_size <= 24 ? 32 : (batch_size <= 48 ? 16 : (batch_size <= 96 ? 8 : 4));
  const int clusters = batch_size < kClusters ? batch_size : kClusters;
  const int64_t wanted_cores = ((static_cast<int64_t>(batch_size) + clusters - 1) / clusters) * cores_per_row;
  int cores = wanted_cores < kCoresPerCluster ? wanted_cores : kCoresPerCluster;
  if (cores_per_row == 4) cores = ((cores + 15) / 16) * 16;
  auto* e = static_cast<uint16_t*>(embed_out);
  const auto* h = static_cast<const uint16_t*>(hidden);
  const auto* t = static_cast<const uint16_t*>(emb_table);
  const auto* w = static_cast<const uint16_t*>(weight);
  const auto xpu_stream = static_cast<XPUStream>(stream);
  if (cores_per_row == 32)
    return dspark_embed_confidence_kernel_32<<<clusters, cores, xpu_stream>>>(e, out, token_ids, h, t, w, batch_size,
                                                                              hidden_dim, markov_rank, out_stride);
  if (cores_per_row == 16)
    return dspark_embed_confidence_kernel_16<<<clusters, cores, xpu_stream>>>(e, out, token_ids, h, t, w, batch_size,
                                                                              hidden_dim, markov_rank, out_stride);
  if (cores_per_row == 8)
    return dspark_embed_confidence_kernel_8<<<clusters, cores, xpu_stream>>>(e, out, token_ids, h, t, w, batch_size,
                                                                             hidden_dim, markov_rank, out_stride);
  return dspark_embed_confidence_kernel_4<<<clusters, cores, xpu_stream>>>(e, out, token_ids, h, t, w, batch_size,
                                                                           hidden_dim, markov_rank, out_stride);
}
