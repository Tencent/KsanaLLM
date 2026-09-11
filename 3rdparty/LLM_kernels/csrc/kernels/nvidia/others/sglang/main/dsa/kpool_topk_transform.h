/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace llm_kernels {
namespace nvidia {
namespace kpool {

// -----------------------------------------------------------------------------
// launch_kpool_topk_transform
// -----------------------------------------------------------------------------
// Pool-level radix top-K for the DSA kpool indexer: select pool groups at pool
// granularity, expand each group to `pool_size` token indices, and optionally
// transform those indices through a page table or ragged offset.
//
//   score                : [batch_size, score_stride]              float    (device)
//   lengths              : [batch_size]                            int32_t  (device)
//   dst_token_indices    : [batch_size, out_cols]                  int32_t  (device)
//   dst_stride           : row stride (in elements) of `dst_token_indices`
//   pool_size            : tokens per pool group (must be > 1)
//   out_cols             : last-dim size of `dst_token_indices`
//   page_table (opt)     : [page_table_rows, page_table_stride]    int32_t  (device)
//                          page (block) table: entry p maps the page covering
//                          raw tokens [p << page_bits, (p+1) << page_bits);
//                          pass nullptr to skip the transform.
//   page_table_stride    : row stride (in elements) of `page_table`
//   page_bits            : log2(page size) in tokens (page size must be a
//                          power of two).
//   batch_indices (opt)  : [batch_size] int32_t per-work batch id (prefill path,
//                          direct O(1) lookup). Pass nullptr to use decode
//                          dispatch.
//   extend_len           : scalar, uniform work count per batch (decode). When
//                          `batch_indices != nullptr` this is ignored (set 0).
//   row_starts (opt)     : [batch_size] int32_t score row start offsets.
//   seq_lens (opt)       : [batch_size] int32_t sequence lengths; enables tail
//                          append (reserves `pool_size - 1` tail columns).
//   batch_size           : number of rows.
//   stream               : CUDA stream on which to launch.
//
// The pool-level top-K (number of groups selected per row) is a compile-time
// constant (default 512, overridable via -DSGL_GROUP_TOPK).
void launch_kpool_topk_transform(const float* score, int64_t score_stride, const int32_t* lengths,
                                 int32_t* dst_token_indices, int64_t dst_stride, int32_t pool_size, int32_t out_cols,
                                 const int32_t* page_table, int64_t page_table_stride, uint32_t page_bits,
                                 const int32_t* batch_indices, uint32_t extend_len, const int32_t* row_starts,
                                 const int32_t* seq_lens, uint32_t batch_size, cudaStream_t stream);

}  // namespace kpool
}  // namespace nvidia
}  // namespace llm_kernels
