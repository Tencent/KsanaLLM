/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

// Private launch ABI. Input dtype: 0=float, 1=IEEE fp16, 2=IEEE bf16.
// Output weights and biases remain fp32; indices/statistics remain int32.
extern "C" int launch_moe_topk_softplus_sqrt_fused(const void* logits, int input_dtype, const float* bias,
                                                   const float* vl_bias, const int32_t* image_mask, float* weights,
                                                   int32_t* indices, int32_t* block_statistic, int64_t rows,
                                                   int64_t experts, int64_t topk, bool renormalize, float routed_scale,
                                                   int clusters, int64_t block_num, void* stream);
