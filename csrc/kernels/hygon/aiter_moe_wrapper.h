/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <string>

namespace ksana_llm {

// Resolve and validate AITER_ASM_DIR once during model initialization. Explicit overrides are preserved.
bool InitializeAiterAsmEnvironment(std::string* error);

// Convert logical fp16 expert weights in place to AITER ASM's shuffled layout.
// This is a one-time initialization operation; it synchronizes the supplied
// stream before returning so later graph capture or eager streams can consume
// the converted weights safely.
bool ShuffleAiterAsmGptMoeWeightsFp16(void* w1, void* w2, size_t hidden_size, size_t inter_size, size_t expert_num,
                                      int device_rank, hipStream_t stream, std::string* error);

// Execute the fp16 GPT-MoE contract with AITER precompiled W16A16 ASM kernels.
// Tensor shapes remain w1=[E,I,H] and w2=[E,H,I], but their storage must first
// be converted by ShuffleAiterAsmGptMoeWeightsFp16. The gfx936 path uses
// KsanaLLM's vendored shuffle tuning table.
bool InvokeAiterAsmGptMoeFp16(const void* hidden_states, const void* gating_output, const void* w1, const void* w2,
                              void* output, size_t token_num, size_t hidden_size, size_t inter_size, size_t expert_num,
                              size_t topk, bool renormalize, float routed_scaling_factor, int device_rank,
                              hipStream_t stream, std::string* error);

}  // namespace ksana_llm
