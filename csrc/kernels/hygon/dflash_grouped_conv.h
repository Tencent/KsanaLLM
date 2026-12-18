/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

namespace ksana_llm {

// hidden/output: [tokens, hidden_size], BF16
// delta: [tokens, 2, taps, hidden_size / group_size], BF16
// base: [2, taps, hidden_size], BF16
hipError_t InvokeDFlashGroupedConvBf16(const void* hidden, const void* delta, const void* base, void* output,
                                       int tokens, int hidden_size, int block_size, int group_size, int taps, int side,
                                       hipStream_t stream);

}  // namespace ksana_llm
