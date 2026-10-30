/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

// Transform logical top-k positions through the request block table directly to cache rows using the caller's stream.
// Prefill uses batch_indices[row] as the original request-table row.
// Decode uses row / extend_len within a uniform query-length bucket.
// Short rows select every visible token in order. Invalid indices and remaining columns are -1.
// Indices and output may alias. rows_per_block == block_token_num emits physical token slots.
extern "C" int launch_transform_indexer_indices_kernel(const int32_t* indices, int32_t* output, const int32_t* lengths,
                                                       const int32_t* block_table, const int32_t* batch_indices,
                                                       int64_t request_count, int64_t rows, int64_t extend_len,
                                                       int64_t topk, int64_t pages, int64_t block_token_num,
                                                       int32_t block_shift, int64_t rows_per_block, void* stream);
