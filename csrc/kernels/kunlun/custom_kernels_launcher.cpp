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
