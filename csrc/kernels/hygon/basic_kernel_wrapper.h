/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

#include "device/device_types.h"
#include "utils/status.h"

namespace ksana_llm {

// The device buffers must not overlap and must remain alive until the stream completes.
Status CastFp32ToFp16(const float* input, void* output, size_t element_count, hipStream_t stream);

Status CastBf16ToFp16(const void* input, void* output, size_t element_count, hipStream_t stream);

Status CastWeightType(const void* input, DataType input_dtype, void* output, DataType output_dtype,
                      size_t element_count, hipStream_t stream);

}  // namespace ksana_llm
