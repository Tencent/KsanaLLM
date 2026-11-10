/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <string>

namespace ksana_llm {

// Invoke AITER's allocation-free FP16 LayerNorm on the supplied HIP stream.
// bias may be null; input, weight and output must be device pointers.
bool InvokeAiterLayerNormFp16(const void* input, const void* weight, const void* bias, float epsilon, int m, int n,
                              void* output, hipStream_t stream, std::string* error);

}  // namespace ksana_llm
