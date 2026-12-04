/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

// BF16 RMSNorm + per-token INT8 quantization without intermediate BF16 rounding.
// scales stores FP32 norm absmax, not absmax/127.
extern "C" int launch_rms_norm_quant(const void* input, const void* weight, int8_t* quantized, float* scales,
                                     int64_t rows, int64_t width, float eps, int clusters, void* stream);
