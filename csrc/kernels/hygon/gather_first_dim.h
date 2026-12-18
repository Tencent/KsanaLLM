/* Copyright 2026 Tencent Inc.  All rights reserved. */
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ksana_llm {

// Gather rows from a contiguous two-dimensional device tensor. Indices are
// int32 to match ModelInput's compact batch-sharing metadata.
hipError_t InvokeHygonGatherFirstDim(const void* input, const int32_t* indices, size_t gathered_rows, size_t row_bytes,
                                     void* output, hipStream_t stream);

}  // namespace ksana_llm
