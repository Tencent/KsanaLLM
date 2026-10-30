/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <xpu/runtime.h>

#include "kernels/kunlun/indexer_kernels_launcher.h"

__attribute__((global)) void transform_indexer_indices_kernel(const int32_t* indices, int32_t* output,
                                                              const int32_t* lengths, const int32_t* block_table,
                                                              const int32_t* batch_indices, int64_t request_count,
                                                              int64_t rows, int64_t extend_len, int64_t topk,
                                                              int64_t pages, int64_t block_token_num,
                                                              int32_t block_shift, int64_t rows_per_block);

extern "C" int launch_transform_indexer_indices_kernel(const int32_t* indices, int32_t* output, const int32_t* lengths,
                                                       const int32_t* block_table, const int32_t* batch_indices,
                                                       int64_t request_count, int64_t rows, int64_t extend_len,
                                                       int64_t topk, int64_t pages, int64_t block_token_num,
                                                       int32_t block_shift, int64_t rows_per_block, void* stream) {
  if (rows <= 0) return 0;
  constexpr int64_t kMaxIndex = 0x7fffffff;
  if (block_token_num <= 0 || block_token_num > kMaxIndex || (block_token_num & (block_token_num - 1)) != 0 ||
      block_shift < 0 || block_shift > 30 || (int64_t{1} << block_shift) != block_token_num || topk <= 0 ||
      topk > kMaxIndex || pages <= 0 || pages > kMaxIndex || rows_per_block <= 0 || rows_per_block > kMaxIndex ||
      (batch_indices == nullptr && extend_len <= 0)) {
    return -1;
  }
  return transform_indexer_indices_kernel<<<12, 64, (XPUStream)stream>>>(
      indices, output, lengths, block_table, batch_indices, request_count, rows, extend_len, topk, pages,
      block_token_num, block_shift, rows_per_block);
}
