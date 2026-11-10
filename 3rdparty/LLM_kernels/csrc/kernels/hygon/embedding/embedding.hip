/* Copyright 2026 Tencent Inc.  All rights reserved.

Phase-2 DCU embedding lookup. Gathers per-token rows from an embedding table.
Vocabulary-parallel (TP) sharding is handled by zero-filling tokens whose ID
is outside this rank's [vocab_id * vocab_size, (vocab_id+1) * vocab_size)
range; an all-reduce after the lookup (standard TP flow) then sums across
ranks to recover the full row. For TP=1 (Phase-2 default) every token lands
in-range and no zero-fill is exercised.

Optional embedding scaling is applied before storing the token embedding.
==============================================================================*/
#include "embedding.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llm_kernels {
namespace hygon {

namespace {

// One block per (token, hidden-tile), each thread copies one element. Grid y
// tiles the hidden dim so we can stay at 256 threads regardless of hidden
// size. For Qwen2-7B hidden_units=3584, that's 14 tiles per token.
template <typename T>
__global__ void LookupEmbeddingKernel(T* __restrict__ output, const T* __restrict__ embedding_table,
                                      const int32_t* __restrict__ input_ids, uint32_t hidden_units, int64_t vocab_lo,
                                      int64_t vocab_hi, bool use_emb_scale, float emb_scale) {
  const int token_idx = blockIdx.x;
  const int tile_base = blockIdx.y * blockDim.x;
  const int h = tile_base + threadIdx.x;
  if (h >= static_cast<int>(hidden_units)) return;

  const int64_t gid = static_cast<int64_t>(input_ids[token_idx]);
  T value;
  if (gid >= vocab_lo && gid < vocab_hi) {
    const int64_t local_id = gid - vocab_lo;
    value = embedding_table[local_id * static_cast<int64_t>(hidden_units) + h];
    if (use_emb_scale) value = static_cast<T>(static_cast<float>(value) * emb_scale);
  } else {
    // Zero-initialize in target dtype. Using a memset-style path keeps the
    // kernel dtype-agnostic for the three supported T.
    value = T{};
  }
  output[static_cast<int64_t>(token_idx) * static_cast<int64_t>(hidden_units) + h] = value;
}

template <typename T>
__global__ void LookupEmbeddingWithPositionKernel(T* __restrict__ output, const T* __restrict__ embedding_table,
                                                  const T* __restrict__ position_table,
                                                  const int32_t* __restrict__ input_ids,
                                                  const size_t* __restrict__ steps, uint32_t hidden_units,
                                                  int64_t vocab_lo, int64_t vocab_hi, bool use_emb_scale,
                                                  float emb_scale) {
  const int token_idx = blockIdx.x;
  const int h = blockIdx.y * blockDim.x + threadIdx.x;
  if (h >= static_cast<int>(hidden_units)) return;

  const int64_t gid = static_cast<int64_t>(input_ids[token_idx]);
  T value{};
  if (gid >= vocab_lo && gid < vocab_hi) {
    const int64_t local_id = gid - vocab_lo;
    const int64_t token_offset = local_id * static_cast<int64_t>(hidden_units) + h;
    const int64_t position_offset = static_cast<int64_t>(steps[token_idx]) * static_cast<int64_t>(hidden_units) + h;
    float token_value = static_cast<float>(embedding_table[token_offset]);
    if (use_emb_scale) token_value *= emb_scale;
    value = static_cast<T>(token_value + static_cast<float>(position_table[position_offset]));
  }
  output[static_cast<int64_t>(token_idx) * static_cast<int64_t>(hidden_units) + h] = value;
}

}  // namespace

template <typename T>
void LookupEmbedding(T* output_hidden_units, const T* embedding_table, const int32_t* input_ids, int32_t total_tokens,
                     uint32_t hidden_units, size_t vocab_size, size_t vocab_id, hipStream_t stream, bool use_emb_scale,
                     float emb_scale) {
  if (total_tokens <= 0 || hidden_units == 0) return;

  const int threads = 256;
  const int tiles = static_cast<int>((hidden_units + threads - 1) / threads);
  dim3 grid(total_tokens, tiles);

  const int64_t vocab_lo = static_cast<int64_t>(vocab_id) * static_cast<int64_t>(vocab_size);
  const int64_t vocab_hi = vocab_lo + static_cast<int64_t>(vocab_size);

  LookupEmbeddingKernel<T><<<grid, threads, 0, stream>>>(output_hidden_units, embedding_table, input_ids, hidden_units,
                                                         vocab_lo, vocab_hi, use_emb_scale, emb_scale);
}

template <typename T>
void LookupEmbeddingWithPosition(T* output_hidden_units, const T* embedding_table, const T* position_table,
                                 const int32_t* input_ids, const size_t* steps, int32_t total_tokens,
                                 uint32_t hidden_units, size_t vocab_size, size_t vocab_id, bool use_emb_scale,
                                 float emb_scale, hipStream_t stream) {
  if (total_tokens <= 0 || hidden_units == 0) return;

  const int threads = 256;
  const int tiles = static_cast<int>((hidden_units + threads - 1) / threads);
  const int64_t vocab_lo = static_cast<int64_t>(vocab_id) * static_cast<int64_t>(vocab_size);
  const int64_t vocab_hi = vocab_lo + static_cast<int64_t>(vocab_size);
  LookupEmbeddingWithPositionKernel<T><<<dim3(total_tokens, tiles), threads, 0, stream>>>(
      output_hidden_units, embedding_table, position_table, input_ids, steps, hidden_units, vocab_lo, vocab_hi,
      use_emb_scale, emb_scale);
}

#define INSTANTIATE_LOOKUP_EMBEDDING(T)                                                                             \
  template void LookupEmbedding<T>(T * output_hidden_units, const T* embedding_table, const int32_t* input_ids,     \
                                   int32_t total_tokens, uint32_t hidden_units, size_t vocab_size, size_t vocab_id, \
                                   hipStream_t stream, bool use_emb_scale, float emb_scale);                        \
  template void LookupEmbeddingWithPosition<T>(                                                                     \
      T * output_hidden_units, const T* embedding_table, const T* position_table, const int32_t* input_ids,         \
      const size_t* steps, int32_t total_tokens, uint32_t hidden_units, size_t vocab_size, size_t vocab_id,         \
      bool use_emb_scale, float emb_scale, hipStream_t stream);

INSTANTIATE_LOOKUP_EMBEDDING(float)
INSTANTIATE_LOOKUP_EMBEDDING(__half)
INSTANTIATE_LOOKUP_EMBEDDING(hip_bfloat16)
#undef INSTANTIATE_LOOKUP_EMBEDDING

}  // namespace hygon
}  // namespace llm_kernels
