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

// SWA write-slot flattening on device: slot_mapping[t] = (raw_out_loc[t] / block_token_num) *
// rows_per_block + (raw_out_loc[t] % block_token_num) (Dsv4SwaPoolFlatRow). raw_out_loc: [rows]
// int32 device; slot_mapping: [rows] int64 device. No-op (returns 0) when rows <= 0.
extern "C" int launch_build_flat_slot_mapping_kernel(const int32_t* raw_out_loc, int64_t* slot_mapping,
                                                     int64_t rows, int64_t block_token_num, int64_t rows_per_block,
                                                     void* stream);

// Pitched row copy over 2-byte elements: dst[t * dst_pitch + i] = src[t * src_pitch + i] for
// i < row_elems. No-op (returns 0) when rows <= 0 or row_elems <= 0.
extern "C" int launch_copy_pitched_rows_u16_kernel(const uint16_t* src, uint16_t* dst, int64_t rows,
                                                   int64_t src_pitch, int64_t dst_pitch, int64_t row_elems,
                                                   void* stream);
