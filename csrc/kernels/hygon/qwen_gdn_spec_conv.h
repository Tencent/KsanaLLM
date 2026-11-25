/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace ksana_llm {

// BF16 Qwen GDN varlen verify. The state holds (kernel_width - 1) history
// tokens plus the speculative window for each request slot.
// With gate_output, write contiguous Q/K/V planes and B/A planes for native GDN.
// Otherwise retain the packed [tokens, channels] output for the generic backend.
hipError_t InvokeQwenGdnSpecConv(const void* mixed_qkv, const void* weight, void* conv_state, const int32_t* slots,
                                 const int32_t* num_accepted, const int32_t* query_start, void* output,
                                 int request_count, int token_count, int channel_count, int mixed_stride,
                                 int kernel_width, int state_width, int slot_stride, hipStream_t stream,
                                 int key_size = 0, int value_heads = 0, const void* ba = nullptr,
                                 void* gate_output = nullptr);

}  // namespace ksana_llm
