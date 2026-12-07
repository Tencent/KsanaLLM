/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "device/device_types.h"
#include "utils/logger.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// DCU kernel wrapper - Phase-1 implementations cover the Qwen2 forward path.
// The function signatures mirror nvidia/basic_kernel_wrapper.h so that layer
// code can be near-identical. Unsupported void APIs throw through the model execution error boundary.

// ===== Phase-1 core kernels =====

// Gather output[i] = emb[input_ids[i]] for tokens that belong to this rank's vocab shard.
// Parameters match nvidia's LookupEmbedding signature for layer-level compatibility. For Qwen2
// path, learned position embeddings are optional and use_emb_scale/emb_scale are honored.
template <typename T>
void LookupEmbedding(const void* input_ids, const void* ids_offsets, const void* prefix_offsets, const void* emb,
                     const void* pos, const void* steps, void* output, bool use_emb_scale, float emb_scale,
                     int vocab_size, int hidden_size, int bs, int vocab_id, hipStream_t stream,
                     void* workspace_ptr = nullptr);

template <typename T>
void InvokeFusedAddRMSNorm(const void* input, void* residual, const void* weight, float layernorm_eps, int m, int n,
                           void* output, hipStream_t stream);

template <typename T>
Status InvokeLayerNorm(const void* input, const void* weight, const void* bias, float layernorm_eps, int m, int n,
                       void* output, hipStream_t stream);

template <typename T>
void InvokeRMSNorm(void* input, void* weight, float layernorm_eps, int m, int n, void* output, hipStream_t stream);

template <typename T>
hipblasStatus_t InvokeMatMul(hipblasLtHandle_t handle, int m, int n, int k, const void* a_ptr, const void* b_ptr,
                             void* c_ptr, hipStream_t stream, void* workspace_ptr, size_t workspace_size);

template <typename T>
void InvokeAddBiasResidual(const void* input_a, const void* input_b, const void* bias, int m, int n, void* output,
                           hipStream_t stream);

template <template <typename T> class Activation, typename T>
void InvokeRowBasedGatedActivation(const void* input, int m, int n, void* output, hipStream_t stream);

template <template <typename T> class Activation, typename T>
void InvokeGatedActivation(const void* input, const void* bias, const void* gated_weights, const void* gated_bias,
                           int m, int n, void* output, hipStream_t stream);

template <typename T>
void AssembleTokensHidden(const void* inputs, const void* logits_idx, int batch_size, int hidden_units_num,
                          void* output, hipStream_t stream);

template <typename T>
void DataToFloat(const void* input, int data_size, size_t vocab_size, size_t vocab_size_pad, void* output,
                 hipStream_t stream);

// output = input1 * scale1 + input2 * scale2. Scales are fp32 (unlike the NVIDIA wrapper which
// takes T — `T scale = static_cast<T>(1.0f)` truncates when T is uint16_t on DCU, so we diverge
// here and let the caller pass the stored float directly).
template <typename T>
void InvokeMulThenAdd(const void* input1, const void* input2, float scale1, float scale2, int m, int n, void* output,
                      hipStream_t stream);

size_t GetArgMaxWorkspaceSize(int32_t max_batch_size);

// Greedy argmax over the last dim.
// input: [batch, vocab] of type T, output: [batch] uint32. When workspace is
// non-null, large rows use the multi-block reduction path.
template <typename T>
void InvokeArgMax(const void* input, const int32_t batch_size, const int32_t vocab_size, void* output,
                  hipStream_t stream, void* workspace = nullptr);

void InvokeCopyElements(float* const* source_ptrs, float* output, int32_t count, hipStream_t stream);

// Permute (1, 0, 2) on a row-major [tp_size, h, w_per] tensor — swap the
// outer two dims, leave the last dim contiguous. Used by RcclAllGatherLayer's
// gather-along-dim-1 path. `dtype` selects per-element byte width; the
// underlying kernel treats the row as opaque bytes.
void InvokePermute102(const void* in, void* out, int tp_size, int h, int w_per, DataType dtype, hipStream_t stream);

// Activation tag types — used as the template-template parameter of InvokeGatedActivation /
// InvokeRowBasedGatedActivation. Only SiluActivation is actually implemented on DCU.
template <typename T>
struct SiluActivation {};
template <typename T>
struct GeluActivation {};
template <typename T>
struct ReluActivation {};

// Unimplemented device operations fail only when non-empty work is requested.
Status WriteTokenRing(int64_t* ring, const int64_t* cur_pairs, const uint32_t* sampled_tokens, int batch_size,
                      hipStream_t stream);
Status ReplaceLastToken(int32_t* input_ids, const int64_t* cur_pairs, const int64_t* previous_ring, int batch_size,
                        hipStream_t stream);
Status BroadcastTokenRing(int64_t* ring, size_t elements, hipStream_t stream);
Status ApplyTokenBitmask(float* logits, const int32_t* bitmask, int vocab_size,
                         const std::vector<size_t>& logits_offsets, hipStream_t stream);

Status InvokeGreedySampling(float* logits, uint32_t* output_tokens, int batch_size, int vocab_size, const int* top_ks,
                            const float* top_ps, const float* temperatures, Stream& stream, void* workspace = nullptr);

Status InvokeSamplingSoftmax(float* logits, int batch_size, int vocab_size, const float* top_ps,
                             const float* temperatures, hipStream_t stream);

Status InvokeRepetitionPenalty(float* logits, const float* penalties, int vocab_size, hipStream_t stream);

Status AddNoRepeatBias(float* logits, const float* bias, int vocab_size, hipStream_t stream);

// Nonzero logical outputs may include shared rows, not contiguous local logits.
// The current implementation rejects them without reading any input storage.
Status CalcLogprobs(const float* logits, const float* temperatures, int vocab_size, int requested_output_rows,
                    int top_num, float* logprobs, int64_t* token_ids, hipStream_t stream);

Status CalcInputLogprobs(float* logits, const float* temperatures, int vocab_size, int row_count,
                         std::vector<std::vector<std::pair<int, float>>>& output, int top_num, hipStream_t stream);

}  // namespace ksana_llm
