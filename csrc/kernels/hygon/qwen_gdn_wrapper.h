/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

#include <hip/hip_runtime.h>

#include <string>

#include "utils/tensor.h"

namespace ksana_llm {

struct GdnPrefillSnapshot;

struct QwenGdnSpecDecodeParams {
  const Tensor* num_accepted = nullptr;       // [decode requests]
  const Tensor* rec_state_indices = nullptr;  // [decode requests, 1 + mtp]
  const Tensor* query_start = nullptr;        // [decode requests + 1]
  int request_count = 0;
  int state_versions = 0;
};

// Preloads a matching mandatory Qwen3.6 BF16 decode specialization. Calling
// this during model construction keeps module loading outside graph capture.
bool PrepareQwenGdnDecodeBf16(int key_heads, int value_heads, int key_dim, int value_dim, int rank, std::string* error);

// Preloads the mandatory packed-prefill pipeline before graph capture.
bool PrepareQwenGdnPrefillBf16(int key_heads, int value_heads, int key_dim, int value_dim, int rank,
                               std::string* error);

// Executes causal-conv, gated delta-rule state update and gated RMSNorm for
// one Qwen3.5/3.6 GDN layer. Pool strides are measured in BF16 elements for
// convolution state and FP32 elements for recurrent state, including slot padding.
bool InvokeQwenGdnBf16(const Tensor& qkvz, const Tensor& ba, const Tensor& conv_weight, const Tensor& a_log,
                       const Tensor& dt_bias, const Tensor& norm_weight, Tensor& output, void* conv_state,
                       void* recurrent_state, int num_state_slots, int conv_slot_stride, int conv_state_width,
                       int recurrent_slot_stride, const Tensor& state_indices, const Tensor* cu_seqlens,
                       const Tensor* chunk_indices, const Tensor* chunk_offsets, const Tensor* has_initial_state,
                       int max_seqlen, int key_heads, int value_heads, int key_dim, int value_dim, int conv_width,
                       float norm_eps, int rank, hipStream_t stream, std::string* error,
                       const QwenGdnSpecDecodeParams* spec_decode = nullptr,
                       const GdnPrefillSnapshot* snapshots = nullptr, size_t snapshot_count = 0,
                       const int32_t* cu_seqlens_host = nullptr);

}  // namespace ksana_llm
