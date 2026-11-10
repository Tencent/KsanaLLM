/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llm_kernels {
namespace hygon {

// Phase-1 minimal embedding lookup. Gathers output_hidden[i, :] = embedding_table[input_ids[i], :]
// for tokens that belong to this rank's vocab shard (range [vocab_id * vocab_size, (vocab_id+1) * vocab_size)).
// Optional token embedding scaling; learned position embeddings use the entry point below.
template <typename T>
void LookupEmbedding(T* output_hidden_units, const T* embedding_table, const int32_t* input_ids, int32_t total_tokens,
                     uint32_t hidden_units, size_t vocab_size, size_t vocab_id, hipStream_t stream,
                     bool use_emb_scale = false, float emb_scale = 1.0f);

// Fused token and learned-absolute-position embedding lookup. `steps` contains
// one zero-based position per token, matching KsanaLLM's CUDA embedding API.
template <typename T>
void LookupEmbeddingWithPosition(T* output_hidden_units, const T* embedding_table, const T* position_table,
                                 const int32_t* input_ids, const size_t* steps, int32_t total_tokens,
                                 uint32_t hidden_units, size_t vocab_size, size_t vocab_id, bool use_emb_scale,
                                 float emb_scale, hipStream_t stream);

}  // namespace hygon
}  // namespace llm_kernels
