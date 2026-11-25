/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <string>

namespace at {
class Tensor;
}

namespace ksana_llm {

// Initialize AITER's required ASM path from the installed package once during model initialization.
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

bool InvokeAiterAsmQwenW8A8Stage(at::Tensor& output, at::Tensor& input, at::Tensor& weight, at::Tensor& input_scale,
                                 at::Tensor& weight_scale, at::Tensor& sorted_ids, at::Tensor& routing_weights,
                                 at::Tensor& sorted_experts, at::Tensor& num_valid, int stage, int device_rank,
                                 int solution, int block_size, int expert_num, int topk, hipStream_t stream,
                                 std::string* error);
bool InvokeAiterAsmQwenMoeBf16(const void* hidden_states, const void* gating_output, const void* w1, const void* w2,
                               void* output, size_t token_num, size_t hidden_size, size_t inter_size, size_t expert_num,
                               size_t topk, bool renormalize, float routed_scaling_factor, int device_rank,
                               hipStream_t stream, std::string* error);
bool InvokeAiterAsmQwenMoeBf16FusedShared(const void* hidden_states, const void* gating_output,
                                          const void* shared_expert_gate, const void* w1, const void* w2, void* output,
                                          size_t token_num, size_t hidden_size, size_t inter_size,
                                          size_t routed_expert_num, size_t routed_topk, bool renormalize,
                                          int device_rank, hipStream_t stream, std::string* error);

}  // namespace ksana_llm
