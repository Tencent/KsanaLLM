/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace llm_kernels {
namespace hygon {

// Computes one numerically stable target-token probability per logits row.
// Logits is row-major FP32 and is not modified.
void InvokePromptProbabilities(const float* logits, const int32_t* target_ids, int32_t row_count, int32_t vocab_size,
                               float* output, hipStream_t stream);

// FP16 variants read the padded LM-head output without materializing FP32 logits.
void InvokePromptProbabilitiesFp16(const void* logits, const int32_t* target_ids, int32_t row_count, int32_t vocab_size,
                                   int32_t vocab_stride, float* output, hipStream_t stream);

void InvokeExpandPromptScores(const float* unique_scores, const int32_t* output_to_unique, int32_t output_count,
                              float* output, hipStream_t stream);

// In-place row-wise softmax over FP32 logits for the general TOKEN_ID path.
// Keeping the operation in HIP avoids a second full probability tensor.
void InvokeSoftmax(float* logits, int32_t row_count, int32_t vocab_size, hipStream_t stream);

// Gather one FP32 value from each device pointer into a contiguous device
// buffer. The sampler uses this before a single D2H copy for compact
// GATHER_TOKEN_ID responses.
void InvokeCopyElements(float* const* source_ptrs, float* output, int32_t count, hipStream_t stream);

}  // namespace hygon
}  // namespace llm_kernels
