/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace llm_kernels::nvidia::moe {

// Expert-contiguous GROUPED_CONTIGUOUS row layout and inverse pair mapping.
void InvokeHummingMoeCountScan(const int32_t* topk_ids, int32_t* expert_layout, int32_t* rank_ctr,
                               int numel, int experts, cudaStream_t stream);
void InvokeHummingMoeAssignPairs(const int32_t* topk_ids, int32_t* rank_ctr, int32_t* src_pair,
                                 int32_t* pair_to_row, int numel, int experts, cudaStream_t stream);
// Builds layout and initializes only expert padding plus tail_rows after the
// exact total. Valid rows are filled by AssignPairs on the same stream.
void InvokeHummingMoeBuildLayout(const int32_t* topk_ids, int32_t* expert_layout, int32_t* rank_ctr,
                                int32_t* src_pair, int numel, int experts, int max_rows, int tail_rows,
                                cudaStream_t stream);
void InvokeHummingMoeGatherFp4(const void* src, void* dst, const void* src_sf, void* dst_sf,
                               const int32_t* src_pair, const int32_t* total_m_ptr, int topk,
                               int width, int src_rows, int dst_rows, cudaStream_t stream);

// Includes the final consumer tile's scale-load padding. BuildLayout must
// initialize src_pair through device total_m + tail_rows before this call.
void InvokeHummingMoeGatherFp4Padded(const void* src, void* dst, const void* src_sf, void* dst_sf,
                                    const int32_t* src_pair, const int32_t* total_m_ptr, int topk,
                                    int width, int src_rows, int dst_rows, int tail_rows, cudaStream_t stream);

// MXFP4 values and m-major E8M0 scales. width must be a multiple of 128.
void InvokeHummingMoeFp4Quant(const __nv_bfloat16* input, void* packed, void* scales, int width, int rows,
                              bool silu, float swiglu_limit, const int32_t* valid_rows,
                              const int32_t* src_pair, cudaStream_t stream);
// Directly quantize selected source token rows (silu=false), or contiguous
// GEMM1 rows (silu=true). Stop at device total_m + tail_rows; tail_rows must
// cover the consumer GEMM block_m so vector scale loads see identity padding.
// rows remains the allocated m-major scale stride, not the active row count.
void InvokeHummingMoeFp4QuantContiguous(const __nv_bfloat16* input, void* packed, void* scales,
                                       int width, int rows, bool silu, float limit,
                                       const int32_t* total_m, const int32_t* src_pair,
                                       int topk, int tail_rows, cudaStream_t stream);

// INDEXED uses row-major packed scale words. The sparse SiLU path traverses
// the aligned routing list but only reads/writes valid pair rows.
void InvokeHummingMoeFp4QuantKMajor(const __nv_bfloat16* input, void* packed, void* scales, int width, int rows,
                                    bool silu, float limit, const int32_t* topk_ids, cudaStream_t stream,
                                    int max_ctas = 2048);
void InvokeHummingMoeFp4SiluQuantIndexed(const __nv_bfloat16* input, void* packed, void* scales, int width, int rows,
                                         float limit, const int32_t* sorted_ids, const int32_t* padded_rows,
                                         int sorted_capacity, cudaStream_t stream, int max_ctas = 2048);
void InvokeHummingFp4IndexedMulSum(const __nv_bfloat16* input, const float* weights, const int32_t* topk_ids,
                                   __nv_bfloat16* output, int tokens, int topk, int hidden, cudaStream_t stream);

// Reduce GEMM2's expert-contiguous rows without a pair-order intermediate.
void InvokeHummingFp4MoeMulSum(const __nv_bfloat16* input, const float* weights,
                               const int32_t* pair_to_row, __nv_bfloat16* output,
                               int tokens, int topk, int hidden, cudaStream_t stream);

}  // namespace llm_kernels::nvidia::moe
