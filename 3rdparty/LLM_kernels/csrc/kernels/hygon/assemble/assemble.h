/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llm_kernels {
namespace hygon {

// Gather selected hidden rows from inputs into output.
// inputs: [total_tokens, hidden_units]
// logits_idx: [accepted_tokens_size], size_t row indices into inputs (matches NVIDIA's
// uint64 `logits_idx_uint64_tensor` passed in from common_model.cpp).
// output: [accepted_tokens_size, hidden_units]
template <typename T>
void AssembleTokensHidden(T* output, const T* inputs, const size_t* logits_idx, int32_t accepted_tokens_size,
                          uint32_t hidden_units, hipStream_t stream);

// Casts a bf16/fp16/fp32 logits tensor to float32. Input is [data_size/vocab_size_pad, vocab_size_pad];
// only the first vocab_size columns of each row are copied to the output. Output buffer is assumed
// sized [data_size/vocab_size_pad, vocab_size]. This mirrors nvidia's DataToFloat.
template <typename T>
void DataToFloat(const T* input, int32_t data_size, int32_t vocab_size, int32_t vocab_size_pad, float* output,
                 hipStream_t stream);

}  // namespace hygon
}  // namespace llm_kernels
