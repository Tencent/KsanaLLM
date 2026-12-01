/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <string>

namespace llm_kernels::nvidia::moe {

// Quantizes a row-major blockwise-FP8 weight matrix `[rows, cols]` with FP32 blockwise scales
// `[ceil(rows / block_n), ceil(cols / block_k)]` into raw MXFP4 packed weights
// `[rows, cols / 2]` (uint8, low nibble = even col, high nibble = odd col) and
// E8M0 per-32 scales `[rows, cols / 32]` (uint8, exponent bias 127) using MSE-optimal
// 2-candidate exponent search (`exp_cov` vs `exp_cov - 1`).
cudaError_t LaunchQuantizeFp8BlockwiseToMxfp4(
    cudaStream_t stream, const void* fp8_weight, const float* fp32_block_scales, void* out_fp4_packed,
    uint8_t* out_e8m0_scales, int64_t rows, int64_t cols, int64_t block_n, int64_t block_k,
    int64_t dst_fp4_row_stride_bytes = -1, int64_t dst_scale_row_stride = -1, std::string* err_msg = nullptr);

}  // namespace llm_kernels::nvidia::moe
