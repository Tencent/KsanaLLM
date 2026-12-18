/* Copyright 2026 Tencent Inc.  All rights reserved.

 * custom_kernels_launcher.cpp — Host-side kernel launch wrappers
 *
 * 这个文件用 xpu-clang 的 "-x xpu --xpu-host-only -fxpu-launch-return" 模式编译，
 * 因为它包含 <<<>>> launch 语法。普通 g++ 无法处理这个语法。
 *
 * 编译 (由 CMake 自动调用):
 *   ${XTDK_DIR}/bin/clang -std=c++17 -O2 -x xpu --xpu-host-only -fxpu-launch-return
 *     --target=x86_64-baidu-linux-gnu -fPIC
 *     -I${XMLIR_DIR}/xre/include -I${PROJECT_SOURCE_DIR}/csrc
 *     -c custom_kernels_launcher.cpp -o custom_kernels_launcher.o
==============================================================================*/

#include <xpu/runtime.h>

#include <cstdint>

// 前向声明：设备端 kernel（定义在 custom_kernels.xpu 里）
__attribute__((global)) void sparse_mla_store_chain_kernel(const uint16_t* packed, uint16_t* cache,
                                                           const int32_t* block_table, const int32_t* seq_lens,
                                                           int64_t tokens_per_seq, int64_t batch, int64_t num_blocks,
                                                           int64_t table_cols, int64_t block_token_num,
                                                           int64_t kv_lora_rank, int64_t block_stride_elems);
__attribute__((global)) void kda_row_copy_kernel(uint8_t* dst, const uint8_t* src, const int32_t* dst_rows,
                                                 const int32_t* src_rows, int64_t num_rows, int64_t row_bytes,
                                                 int64_t src_row_stride, int64_t dst_row_stride);
__attribute__((global)) void kda_split_fused_a_kernel(const uint16_t* src, uint16_t* qkv, uint16_t* beta, uint16_t* f_a,
                                                      uint16_t* g_a, int64_t num_tokens, int64_t src_stride,
                                                      int64_t qkv_cols, int64_t beta_cols, int64_t gate_dim);
__attribute__((global)) void kda_split_qkv_kernel(const uint16_t* qkv, uint16_t* q, uint16_t* k, uint16_t* v,
                                                  int64_t num_tokens, int64_t qkv_stride, int64_t channels);
__attribute__((global)) void replace_last_token_kernel(int32_t* input_ids, const int64_t* cur_pairs,
                                                       const int64_t* prev_ring, int64_t batch_size,
                                                       int64_t input_ids_len);
__attribute__((global)) void write_ring_kernel(int64_t* ring, const int64_t* prev_ring, const int64_t* cur_pairs,
                                               const uint32_t* sampled_tokens, const int64_t* evict_ids,
                                               int64_t evict_count, int64_t batch_size, int64_t ring_capacity);
__attribute__((global)) void add_one_i32_kernel(int32_t* x, int n);
__attribute__((global)) void add_one_i64_kernel(int64_t* x, int n);
__attribute__((global)) void sparse_mla_store_kernel(const uint16_t* packed, uint16_t* cache,
                                                     const int32_t* block_table, const int32_t* seq_lens,
                                                     int64_t batch, int64_t num_blocks, int64_t table_cols,
                                                     int64_t block_token_num, int64_t kv_lora_rank,
                                                     int64_t block_stride_elems);

__attribute__((global)) void sparse_mla_prefill_store_kernel(const uint16_t* packed, uint16_t* cache,
                                                              const int32_t* block_table, const int32_t* qlod,
                                                              int64_t tokens, int64_t batch, int64_t num_blocks,
                                                              int64_t table_cols, int64_t block_tokens,
                                                              int64_t width, int64_t block_stride);

__attribute__((global)) void sparse_mla_prefill_store_prefix_kernel(const uint16_t* packed, uint16_t* cache,
                                                                    const int32_t* block_table, const int32_t* qlod,
                                                                    int64_t tokens, int64_t batch, int64_t num_blocks,
                                                                    int64_t table_cols, int64_t block_tokens,
                                                                    int64_t width, int64_t block_stride,
                                                                    const uint64_t* prefix_lod);

__attribute__((global)) void sparse_mla_global_indices_kernel(const int32_t* local, int32_t* global,
                                                              const int32_t* qlod, const int32_t* kvlod,
                                                              int64_t queries, int64_t width, int64_t batch);
__attribute__((global)) void glm5_int8_prefill_loc_kernel(int32_t* loc, const int32_t* block_table, const int32_t* qlod,
                                                         const uint64_t* prefix_lod, int64_t tokens, int64_t batch,
                                                         int64_t num_blocks, int64_t table_cols, int64_t block_tokens);
__attribute__((global)) void glm5_int8_decode_loc_kernel(int32_t* loc, const int32_t* block_table,
                                                        const int32_t* seq_lens, int64_t batch, int64_t num_blocks,
                                                        int64_t table_cols, int64_t block_tokens);
__attribute__((global)) void glm5_int8_paged_indices_kernel(const int32_t* local, int32_t* physical,
                                                           const int32_t* block_table, const int32_t* qlod,
                                                           const int32_t* kvlod, int64_t queries, int64_t width,
                                                           int64_t out_width, int64_t batch, int64_t table_cols,
                                                           int64_t block_tokens, int64_t num_blocks);
__attribute__((global)) void glm5_int8_dequant_gather_kernel(const int8_t* cache, uint16_t* dense,
                                                            const int32_t* block_table, const int32_t* kvlod,
                                                            int64_t batch, int64_t table_cols, int64_t block_tokens,
                                                            int64_t num_blocks, int64_t kv_lora);
__attribute__((global)) void glm5_int8_expand_slots_kernel(int32_t* slots, const int32_t* block_table,
                                                          const int32_t* kvlod, int64_t batch, int64_t num_cols,
                                                          int64_t table_cols, int64_t block_tokens, int64_t num_blocks);
__attribute__((global)) void glm5_int8_fold_slots_kernel(const int32_t* in, int32_t* out, int64_t rows,
                                                        int64_t in_width, int64_t out_width, int64_t num_slots);
__attribute__((global)) void glm5_int8_zero_bytes_kernel(uint8_t* dst, int64_t bytes);

// ═══════════════════════════════════════════════════════════════
// Host launchers: 被 basic_kernel_wrapper.cpp 里的 XpuReplaceLastToken /
// XpuWriteRing 调用 (build-ahead Phase 1, 见 basic_kernel_wrapper.h)。
// batch_size 极小 (concurrency=1 => batch_size==1)，单 cluster/单 core 即够。
// ═══════════════════════════════════════════════════════════════
extern "C" int launch_replace_last_token_kernel(int32_t* input_ids, const int64_t* cur_pairs, const int64_t* prev_ring,
                                                int64_t batch_size, int64_t input_ids_len, void* stream) {
  return replace_last_token_kernel<<<1, 1, (XPUStream)stream>>>(input_ids, cur_pairs, prev_ring, batch_size,
                                                                input_ids_len);
}

extern "C" int launch_write_ring_kernel(int64_t* ring, const int64_t* prev_ring, const int64_t* cur_pairs,
                                        const uint32_t* sampled_tokens, const int64_t* evict_ids, int64_t evict_count,
                                        int64_t batch_size, int64_t ring_capacity, void* stream) {
  return write_ring_kernel<<<1, 1, (XPUStream)stream>>>(ring, prev_ring, cur_pairs, sampled_tokens, evict_ids,
                                                        evict_count, batch_size, ring_capacity);
}

extern "C" int launch_sparse_mla_store_kernel(const uint16_t* packed, uint16_t* cache, const int32_t* block_table,
                                               const int32_t* seq_lens, int64_t batch, int64_t num_blocks,
                                               int64_t table_cols, int64_t block_token_num, int64_t kv_lora_rank,
                                               int64_t block_stride_elems, void* stream) {
  // Decode stores one row per request (batch * ceil(kv_lora / 256) tiles, so 64
  // tasks at batch 32), which is why this keeps the 4x8 grid while the prefill
  // store next to it covers tokens * topk and needed 16x32. Widen it only with a
  // measurement, the way that one was measured at 100 ms per layer.
  return sparse_mla_store_kernel<<<4, 8, (XPUStream)stream>>>(packed, cache, block_table, seq_lens, batch,
                                                              num_blocks, table_cols, block_token_num, kv_lora_rank,
                                                              block_stride_elems);
}

extern "C" int launch_sparse_mla_prefill_store_kernel(const uint16_t* packed, uint16_t* cache,
                                                      const int32_t* block_table, const int32_t* qlod,
                                                      int64_t tokens, int64_t batch, int64_t num_blocks,
                                                      int64_t table_cols, int64_t block_tokens,
                                                      int64_t width, int64_t block_stride, void* stream) {
  return sparse_mla_prefill_store_kernel<<<16, 32, (XPUStream)stream>>>(
      packed, cache, block_table, qlod, tokens, batch, num_blocks, table_cols, block_tokens, width, block_stride);
}

extern "C" int launch_sparse_mla_prefill_store_prefix_kernel(const uint16_t* packed, uint16_t* cache,
                                                             const int32_t* block_table, const int32_t* qlod,
                                                             int64_t tokens, int64_t batch, int64_t num_blocks,
                                                             int64_t table_cols, int64_t block_tokens, int64_t width,
                                                             int64_t block_stride, const uint64_t* prefix_lod,
                                                             void* stream) {
  return sparse_mla_prefill_store_prefix_kernel<<<16, 32, (XPUStream)stream>>>(
      packed, cache, block_table, qlod, tokens, batch, num_blocks, table_cols, block_tokens, width, block_stride,
      prefix_lod);
}

extern "C" int launch_glm5_int8_prefill_loc_kernel(int32_t* loc, const int32_t* block_table, const int32_t* qlod,
                                                   const uint64_t* prefix_lod, int64_t tokens, int64_t batch,
                                                   int64_t num_blocks, int64_t table_cols, int64_t block_tokens,
                                                   void* stream) {
  return glm5_int8_prefill_loc_kernel<<<4, 8, (XPUStream)stream>>>(loc, block_table, qlod, prefix_lod, tokens, batch,
                                                                  num_blocks, table_cols, block_tokens);
}

extern "C" int launch_glm5_int8_decode_loc_kernel(int32_t* loc, const int32_t* block_table, const int32_t* seq_lens,
                                                  int64_t batch, int64_t num_blocks, int64_t table_cols,
                                                  int64_t block_tokens, void* stream) {
  return glm5_int8_decode_loc_kernel<<<4, 8, (XPUStream)stream>>>(loc, block_table, seq_lens, batch, num_blocks,
                                                                 table_cols, block_tokens);
}

extern "C" int launch_glm5_int8_paged_indices_kernel(const int32_t* local, int32_t* physical,
                                                    const int32_t* block_table, const int32_t* qlod,
                                                    const int32_t* kvlod, int64_t queries, int64_t width,
                                                    int64_t out_width, int64_t batch, int64_t table_cols,
                                                    int64_t block_tokens, int64_t num_blocks, void* stream) {
  return glm5_int8_paged_indices_kernel<<<16, 32, (XPUStream)stream>>>(
      local, physical, block_table, qlod, kvlod, queries, width, out_width, batch, table_cols, block_tokens,
      num_blocks);
}

extern "C" int launch_glm5_int8_dequant_gather_kernel(const int8_t* cache, uint16_t* dense, const int32_t* block_table,
                                                     const int32_t* kvlod, int64_t batch, int64_t table_cols,
                                                     int64_t block_tokens, int64_t num_blocks, int64_t kv_lora,
                                                     void* stream) {
  return glm5_int8_dequant_gather_kernel<<<16, 32, (XPUStream)stream>>>(
      cache, dense, block_table, kvlod, batch, table_cols, block_tokens, num_blocks, kv_lora);
}

extern "C" int launch_glm5_int8_fold_slots_kernel(const int32_t* in, int32_t* out, int64_t rows, int64_t in_width,
                                                 int64_t out_width, int64_t num_slots, void* stream) {
  return glm5_int8_fold_slots_kernel<<<16, 32, (XPUStream)stream>>>(in, out, rows, in_width, out_width, num_slots);
}

extern "C" int launch_sparse_mla_global_indices_kernel(const int32_t* local, int32_t* global, const int32_t* qlod,
                                                       const int32_t* kvlod, int64_t queries, int64_t width,
                                                       int64_t batch, void* stream) {
  // queries * width reaches a few million on a multi-request prefill (e.g. 1610
  // tokens x 2112 topk columns), so 4x8 threads leaves the grid-stride loop far
  // too long: measured 100 ms per layer. Widen the grid the way the other
  // element-wise launchers here do, without exceeding the 16-cluster limit.
  return sparse_mla_global_indices_kernel<<<16, 32, (XPUStream)stream>>>(local, global, qlod, kvlod, queries, width,
                                                                         batch);
}

extern "C" int launch_add_one_i32_kernel(int32_t* x, int n, void* stream) {
  if (n <= 0) {
    return 0;
  }
  return add_one_i32_kernel<<<4, 8, (XPUStream)stream>>>(x, n);
}

extern "C" int launch_add_one_i64_kernel(int64_t* x, int n, void* stream) {
  if (n <= 0) {
    return 0;
  }
  return add_one_i64_kernel<<<4, 8, (XPUStream)stream>>>(x, n);
}

extern "C" int launch_sparse_mla_store_chain_kernel(const uint16_t* packed, uint16_t* cache, const int32_t* block_table,
                                                    const int32_t* seq_lens, int64_t tokens_per_seq, int64_t batch,
                                                    int64_t num_blocks, int64_t table_cols, int64_t block_token_num,
                                                    int64_t kv_lora_rank, int64_t block_stride_elems, void* stream) {
  return sparse_mla_store_chain_kernel<<<8, 16, (XPUStream)stream>>>(packed, cache, block_table, seq_lens,
                                                                     tokens_per_seq, batch, num_blocks, table_cols,
                                                                     block_token_num, kv_lora_rank, block_stride_elems);
}

extern "C" int launch_kda_row_copy_kernel(uint8_t* dst, const uint8_t* src, const int32_t* dst_rows,
                                          const int32_t* src_rows, int64_t num_rows, int64_t row_bytes,
                                          int64_t src_row_stride, int64_t dst_row_stride, void* stream) {
  if (num_rows <= 0 || row_bytes <= 0) return 0;
  if (row_bytes % 512 != 0) return -1;
  return kda_row_copy_kernel<<<16, 32, (XPUStream)stream>>>(dst, src, dst_rows, src_rows, num_rows, row_bytes,
                                                            src_row_stride, dst_row_stride);
}

extern "C" int launch_kda_split_fused_a_kernel(const uint16_t* src, uint16_t* qkv, uint16_t* beta, uint16_t* f_a,
                                               uint16_t* g_a, int64_t num_tokens, int64_t src_stride,
                                               int64_t qkv_cols, int64_t beta_cols, int64_t gate_dim, void* stream) {
  if (num_tokens <= 0) return 0;
  // Scale grid by total tile work (tokens * column chunks) rather than token count alone.
  const int64_t total_cols = qkv_cols + beta_cols + 2 * gate_dim;
  const int64_t tiles_per_row = (total_cols + 255) / 256;
  const int64_t work_units = num_tokens * (tiles_per_row > 1 ? tiles_per_row : 1);
  if (work_units <= 64) {
    return kda_split_fused_a_kernel<<<4, 8, (XPUStream)stream>>>(src, qkv, beta, f_a, g_a, num_tokens, src_stride,
                                                                 qkv_cols, beta_cols, gate_dim);
  }
  return kda_split_fused_a_kernel<<<16, 32, (XPUStream)stream>>>(src, qkv, beta, f_a, g_a, num_tokens, src_stride,
                                                                 qkv_cols, beta_cols, gate_dim);
}

extern "C" int launch_kda_split_qkv_kernel(const uint16_t* qkv, uint16_t* q, uint16_t* k, uint16_t* v,
                                           int64_t num_tokens, int64_t qkv_stride, int64_t channels, void* stream) {
  if (num_tokens <= 0) return 0;
  const int64_t tiles_per_row = (3 * channels + 255) / 256;
  const int64_t work_units = num_tokens * (tiles_per_row > 1 ? tiles_per_row : 1);
  if (work_units <= 64) {
    return kda_split_qkv_kernel<<<4, 8, (XPUStream)stream>>>(qkv, q, k, v, num_tokens, qkv_stride, channels);
  }
  return kda_split_qkv_kernel<<<16, 32, (XPUStream)stream>>>(qkv, q, k, v, num_tokens, qkv_stride, channels);
}
