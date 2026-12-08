/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

#include "layers/base_layer.h"

namespace ksana_llm {

// -----------------------------------------------------------------------------
// DSparkLayer
// -----------------------------------------------------------------------------
//   - CaptureMeanReduce: reduce-mean over hc_mult axis into dspark hidden buffer.
//   - InjectKV: fused weighted-RMSNorm + RoPE + paged-cache store.
//   - LogitsAdd: cast<float>(BF16 logits) + cast<float>(BF16 bias) -> fp32 output.
//   - MarkovEmbedConfidence: gather BF16 Markov rows and optionally compute
//     sigmoid(dot(concat(pre-norm hidden, markov embedding), weight)).
class DSparkLayer : public BaseLayer {
 public:
  Status ForwardCaptureMeanReduce(void* dst, const void* src, int num_tokens, int hc_mult, int hidden_dim,
                                  int64_t dst_pitch_bytes);

  Status ForwardInjectKV(void* kv_in, const void* kv_norm_weight, void* swa_kv_cache, const int64_t* positions,
                         const void* cos_sin_cache, const int32_t* raw_out_loc, float norm_eps, int num_tokens,
                         int64_t page_stride, int page_bits, DataType kv_cache_dtype, int64_t num_blocks = 0);

  Status ForwardLogitsAdd(const void* logits, const void* bias, float* out, int batch_size, int vocab_size);

  // A null confidence output requests only the embedding lookup.
  Status ForwardMarkovEmbedConfidence(void* embed_out, float* out, const uint32_t* token_ids, const void* hidden,
                                      const void* emb_table, const void* weight, int batch_size, int hidden_dim,
                                      int markov_rank, int vocab_size, int out_stride);
};

}  // namespace ksana_llm
