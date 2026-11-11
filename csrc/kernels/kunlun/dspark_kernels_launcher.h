/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

// Host entry points compiled by xpu-clang. All launches use the caller's stream.
// Capture input/output are BF16 with hc_mult=4; other nonempty HC combinations return -1.
extern "C" int launch_dspark_capture_mean_reduce(void* dst, const void* src, int num_tokens, int hc_mult,
                                                 int hidden_dim, int64_t dst_pitch_bytes, void* stream);

// Logits and bias are BF16. Addition outputs FP32.
extern "C" int launch_dspark_logits_add(const void* logits, const void* bias, float* out, int batch_size,
                                        int vocab_size, void* stream);

// BF16 inputs and weight; sigmoid of the projection outputs FP32 confidence.
extern "C" int launch_dspark_confidence(float* out, const void* hidden, const void* markov_embed, const void* weight,
                                       int batch_size, int hidden_dim, int markov_rank, int out_stride, void* stream);
